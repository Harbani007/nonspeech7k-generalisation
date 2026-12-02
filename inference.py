"""Load trained checkpoints and classify a raw Nonspeech7k waveform (used by the demo notebook, predict.py and
demo_app.py).

Scores returned are RAW SOFTMAX outputs of each network. They are not calibrated probabilities: no temperature
scaling or other calibration was fitted, so a 0.9 score does not mean the model is right 90% of the time.

Every classifier takes a mono 32 kHz waveform (the rate of the Nonspeech7k audio) and returns (scores, seconds).
Each one sees the same part of a long input that it saw in training: the CNN a centred 4 s crop, AST and the speech
models the first 4 s. For longer recordings, classify sliding windows instead (`windows`, `predict.py --window`).
"""
import time
from math import gcd

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from dl_data import CLASSES, logmel, mel_filters

SR_IN = 32000   # sample rate every classifier here expects
CLIP_S = 4.0    # clip length the models were trained on


def _load_ckpt(ckpt):
    """A best.pt path, or a checkpoint dict that is already loaded."""
    return ckpt if isinstance(ckpt, dict) else torch.load(ckpt, weights_only=False, map_location="cpu")


class CNNClassifier:
    kind = "cnn"

    def __init__(self, ckpt_path, device="cpu"):
        from train_cnn import LogMelCNN
        ck = _load_ckpt(ckpt_path)
        self.device = torch.device(device)
        self.classes = list(ck["classes"])
        self.model = LogMelCNN(len(ck["classes"]), ck["width"]).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device)
        self.mu, self.sd, self.fb, self.info = ck["mu"], ck["sd"], mel_filters(), ck
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def features(self, wave32k):
        return logmel(wave32k, self.fb)

    @torch.no_grad()
    def predict(self, wave32k):
        t = time.perf_counter()
        x = torch.from_numpy((self.features(wave32k) - self.mu) / self.sd)[None].to(self.device)
        s = F.softmax(self.model(x), 1)[0].cpu().numpy()
        return s, time.perf_counter() - t


class ASTClassifier:
    """Pretrained AST layers 0..K-1 (frozen) + the trained top (layers K..11, LayerNorm, head) from a run."""
    kind = "ast"

    def __init__(self, ckpt_path, device="cpu"):
        from ast_finetune import ASTTop, load_ast
        ck = _load_ckpt(ckpt_path)
        self.device = torch.device(device)
        self.classes = list(ck["classes"])
        self.fe, self.ast = load_ast()
        self.k = ck["freeze_k"]
        self.top = ASTTop(self.ast, self.k, len(ck["classes"])).eval()
        self.top.load_state_dict(ck["state_dict"])
        self.ast.to(self.device)
        self.top.to(self.device)
        self.info = ck
        self.n_params = sum(p.numel() for p in self.ast.parameters()) + sum(p.numel() for p in self.top.head.parameters())

    @torch.no_grad()
    def predict(self, wave32k):
        from ast_finetune import embed
        t = time.perf_counter()
        x = self.fe([resample_poly(wave32k, 1, 2).astype(np.float32)], sampling_rate=16000, return_tensors="pt")["input_values"]
        h = embed(self.ast, x.to(self.device))
        for layer in self.ast.layers[:self.k]:
            h = layer(h, None)
        s = F.softmax(self.top(h), 1)[0].cpu().numpy()
        return s, time.perf_counter() - t


class SpeechClassifier:
    """Whisper-small / WavLM Base+ checkpoints from ssl_finetune.py (encoder + mean pooling + linear head)."""

    def __init__(self, ckpt_path, device="cpu"):
        from ssl_models import SSLScorer
        ck = _load_ckpt(ckpt_path)
        self.device = torch.device(device)
        self.classes = list(ck["classes"])
        self.kind = ck["arch"]
        self.scorer = SSLScorer(ck, self.device)
        self.info = ck
        self.n_params = sum(p.numel() for p in self.scorer.model.parameters())

    def predict(self, wave32k):
        t = time.perf_counter()
        w16 = resample_poly(wave32k, 1, 2).astype(np.float32)
        s = self.scorer.probs([w16], bs=1)[0]
        return s, time.perf_counter() - t


def checkpoint_kind(ck):
    """'cnn', 'ast', 'whisper' or 'wavlm' from the keys each training script writes into best.pt."""
    if "arch" in ck:
        return ck["arch"]
    if "width" in ck:
        return "cnn"
    if "freeze_k" in ck:
        return "ast"
    raise ValueError("not a best.pt from train_cnn.py, ast_finetune.py or ssl_finetune.py (no arch / width / freeze_k key)")


def load_classifier(ckpt_path, device="cpu"):
    """Any best.pt from this project -> a classifier with .predict(wave32k), .classes and .kind."""
    ck = _load_ckpt(ckpt_path)
    kind = checkpoint_kind(ck)
    if kind == "cnn":
        return CNNClassifier(ck, device)
    if kind == "ast":
        return ASTClassifier(ck, device)
    return SpeechClassifier(ck, device)


def to_mono_32k(x, sr):
    """(samples,) or (samples, channels) at any rate -> mono float32 at 32 kHz."""
    x = np.asarray(x, np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR_IN:
        g = gcd(int(sr), SR_IN)
        x = resample_poly(x, SR_IN // g, int(sr) // g).astype(np.float32)
    return x


def load_audio(path):
    """Any file soundfile reads (wav, flac, ogg, and mp3 with libsndfile >= 1.1) -> mono float32 at 32 kHz."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return to_mono_32k(x, sr)


def windows(n_samples, win_s=CLIP_S, hop_s=None, sr=SR_IN):
    """(start, end) sample ranges of sliding windows that cover the whole input; the last one ends at the end.
    An input no longer than one window gives a single window."""
    win, hop = int(round(win_s * sr)), int(round((hop_s or win_s) * sr))
    if win <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if n_samples <= win:
        return [(0, n_samples)]
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    return [(s, s + win) for s in starts]


__all__ = ["CNNClassifier", "ASTClassifier", "SpeechClassifier", "CLASSES", "SR_IN", "CLIP_S",
           "checkpoint_kind", "load_classifier", "load_audio", "to_mono_32k", "windows"]
