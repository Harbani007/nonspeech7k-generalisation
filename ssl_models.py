"""Speech-pretrained encoders (Whisper-small encoder, WavLM Base+) behind one interface, plus a scorer for the probes.

Pre-registered in docs/PREREGISTRATION_SPEECH_MODELS.md. Both models take the 16 kHz 4 s waveform (64,000 samples,
zero-padded) and return a 768-d clip embedding (mean-pooled encoder output); a new linear head gives the 7 classes.

Whisper: transformers' WhisperEncoder only accepts 3000 mel frames (30 s). Each 4 s clip is therefore padded to 30 s by
WhisperFeatureExtractor (faithful to pretraining), the encoder runs on all 1500 output frames, and ONLY the first
ceil(4 s * 50 frames/s) = 200 frames (the ones covering real audio) are mean-pooled. Positional embeddings are not cut.
WavLM: waveform in, mean-pool over all frames; layerdrop and SpecAugment masking are off (the AST runs have no
stochastic depth or masking).
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
CLIP_SAMPLES = 4 * SR
WHISPER_FRAMES_PER_S = 50  # 10 ms mel hop, stride-2 convolution
HF_NAMES = {"whisper": "openai/whisper-small", "wavlm": "microsoft/wavlm-base-plus"}
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# ---- pure helpers (unit-tested) -------------------------------------------------------------------------------------
def whisper_keep_frames(n_samples, sr=SR):
    """Whisper encoder output frames that cover real audio (50 per second): 4 s -> 200 of 1500."""
    return int(math.ceil(n_samples / sr * WHISPER_FRAMES_PER_S))


def pool_first(h, n_keep):
    """Mean over the first n_keep frames of h (B, T, D)."""
    assert 0 < n_keep <= h.shape[1], f"cannot pool {n_keep} of {h.shape[1]} frames"
    return h[:, :n_keep].mean(1)


def normalise_waves(x, do_normalize, eps=1e-7):
    """Per-clip zero mean / unit variance (WavLM feature-extractor convention) when the checkpoint asks for it."""
    if not do_normalize:
        return x
    return (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + eps)


def layer_index(name):
    m = _LAYER.search(name)
    return int(m.group(1)) if m else None


def is_trainable(arch, name, n_layers, top_n):
    """Is encoder parameter `name` updated when the top `top_n` transformer layers are fine-tuned?
    Always frozen (as AST's patch/position embeddings): Whisper conv1/conv2/embed_positions, WavLM CNN feature encoder
    and the mask embedding. Whisper's final LayerNorm is always trained. WavLM's feature projection, relative
    position convolution and encoder LayerNorm are trained only when all layers are (top_n == n_layers)."""
    assert 1 <= top_n <= n_layers, f"top_n must be in 1..{n_layers}"
    i = layer_index(name)
    if i is not None:
        return i >= n_layers - top_n
    if arch == "whisper":
        return not name.startswith(("conv1", "conv2", "embed_positions"))
    if arch == "wavlm":
        if name.startswith(("feature_extractor", "masked_spec_embed")):
            return False
        return top_n == n_layers
    raise ValueError(arch)


def tiny_encoder(arch):
    """Small random-initialised encoder of the same class (for tests and plumbing checks without downloads)."""
    if arch == "whisper":
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        cfg = WhisperConfig(d_model=32, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=64,
                            decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=64, num_mel_bins=80)
        return WhisperEncoder(cfg).float()
    from transformers import WavLMConfig, WavLMModel
    cfg = WavLMConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                      conv_dim=(16,) * 7, num_feat_extract_layers=7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                      layerdrop=0.0, apply_spec_augment=False, num_buckets=16, max_bucket_distance=32,
                      conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2))
    return WavLMModel(cfg)


# ---- model -----------------------------------------------------------------------------------------------------------
def build_encoder(arch, hf_name=None, pretrained=True, tiny=False):
    """Returns (encoder module, feature extractor or None, do_normalize)."""
    hf_name = hf_name or HF_NAMES[arch]
    if tiny:
        from transformers import WhisperFeatureExtractor
        return tiny_encoder(arch), (WhisperFeatureExtractor() if arch == "whisper" else None), False
    if arch == "whisper":
        from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(hf_name)
        if pretrained:
            enc = WhisperModel.from_pretrained(hf_name).encoder
        else:
            from transformers.models.whisper.modeling_whisper import WhisperEncoder
            enc = WhisperEncoder(WhisperConfig.from_pretrained(hf_name))
        return enc.float(), fe, False
    if arch == "wavlm":
        from transformers import AutoFeatureExtractor, WavLMConfig, WavLMModel
        fe = AutoFeatureExtractor.from_pretrained(hf_name)
        cfg = WavLMConfig.from_pretrained(hf_name)
        cfg.layerdrop, cfg.apply_spec_augment = 0.0, False
        enc = WavLMModel.from_pretrained(hf_name, config=cfg) if pretrained else WavLMModel(cfg)
        return enc, None, bool(getattr(fe, "do_normalize", False))
    raise ValueError(f"unknown architecture {arch}")


def whisper_features(fe, waves, device):
    """(B, T) float waveforms -> (B, 80, 3000) log-mel, padded to 30 s. The STFT runs on `device` when the
    feature extractor supports it."""
    arr = [np.asarray(w, np.float32) for w in waves]
    try:
        out = fe(arr, sampling_rate=SR, return_tensors="pt", device=str(device))
    except TypeError:
        out = fe(arr, sampling_rate=SR, return_tensors="pt")
    return out["input_features"].to(device)


class SSLClassifier(nn.Module):
    """encoder + mean pooling + linear head. `waves`: (B, T) float tensor (16 kHz)."""

    def __init__(self, arch, encoder, fe, do_normalize, top_n=12, n_classes=7, hf_name=None):
        super().__init__()
        self.arch, self.fe, self.do_normalize = arch, fe, do_normalize
        self.hf_name = hf_name or HF_NAMES[arch]
        self.encoder = encoder
        cfg = encoder.config
        self.n_layers = cfg.encoder_layers if arch == "whisper" else cfg.num_hidden_layers
        self.dim = cfg.d_model if arch == "whisper" else cfg.hidden_size
        self.top_n = top_n or self.n_layers  # 0 = all transformer layers
        top_n = self.top_n
        self.head = nn.Linear(self.dim, n_classes)
        for n, p in self.encoder.named_parameters():
            p.requires_grad = is_trainable(arch, n, self.n_layers, top_n)

    @property
    def freeze_k(self):
        """Number of frozen lower transformer layers (the AST runs' naming), recorded in checkpoints."""
        return self.n_layers - self.top_n

    def pooled(self, waves):
        if self.arch == "whisper":
            with torch.autocast(waves.device.type, enabled=False):  # log-mel in fp32 (mel matmul would be fp16 under autocast)
                feats = whisper_features(self.fe, waves.detach().float().cpu().numpy(), waves.device)
            h = self.encoder(feats).last_hidden_state  # (B, 1500, D), final LayerNorm applied
            return pool_first(h, whisper_keep_frames(waves.shape[1]))
        x = normalise_waves(waves.float(), self.do_normalize)
        return self.encoder(x).last_hidden_state.mean(1)

    def forward(self, waves):
        return self.head(self.pooled(waves))

    def encoder_named_trainable(self):
        return [(n, p) for n, p in self.encoder.named_parameters() if p.requires_grad]


def make_classifier(arch, top_n=12, n_classes=7, hf_name=None, pretrained=True, tiny=False):
    enc, fe, norm = build_encoder(arch, hf_name, pretrained, tiny)
    return SSLClassifier(arch, enc, fe, norm, top_n, n_classes, hf_name)


def ckpt_arch(ck):
    """'ast' for the older AST checkpoints (no arch key), else 'whisper' / 'wavlm'."""
    return ck.get("arch", "ast")


class SSLScorer:
    """Loads an ssl_finetune.py best.pt and returns class probabilities for raw waveforms (probe interface)."""

    def __init__(self, ck, dev, tiny=False):
        self.dev = dev
        self.arch = ck["arch"]
        self.model = make_classifier(self.arch, ck["top_n"], len(ck["classes"]), ck["hf_name"], pretrained=False, tiny=tiny or bool(ck.get("tiny", False)))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(dev).eval()

    @torch.no_grad()
    def probs(self, waves, bs=32):
        out = []
        for i in range(0, len(waves), bs):
            x = torch.from_numpy(pad_batch(waves[i:i + bs])).to(self.dev)
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                p = F.softmax(self.model(x).float(), 1)
            out.append(p.cpu().numpy())
        return np.concatenate(out)


def pad_batch(waves, n=CLIP_SAMPLES):
    """Stack variable-length waveforms into (B, n), zero-padded / truncated to the 4 s the models were trained on."""
    out = np.zeros((len(waves), n), np.float32)
    for i, w in enumerate(waves):
        w = np.asarray(w, np.float32)[:n]
        out[i, :len(w)] = w
    return out
