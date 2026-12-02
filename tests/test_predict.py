"""predict.py / inference.py / demo_app.py plumbing, with a random-initialised CNN and a tiny WavLM checkpoint
(no downloads, no trained runs needed)."""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo_app import gradio_audio_to_32k  # noqa: E402
from dl_data import CLASSES  # noqa: E402
from inference import SR_IN, checkpoint_kind, load_classifier, to_mono_32k, windows  # noqa: E402
from predict import find_audio, main, resolve_ckpt  # noqa: E402


def make_ckpts(d):
    from dl_data import FRAMES, N_MELS
    from ssl_models import make_classifier
    from train_cnn import LogMelCNN
    torch.manual_seed(0)
    os.makedirs(os.path.join(d, "cnn_run"))
    os.makedirs(os.path.join(d, "wavlm_run"))
    cnn = LogMelCNN(len(CLASSES), 4)
    torch.save(dict(state_dict=cnn.state_dict(), width=4, classes=CLASSES,
                    mu=np.zeros((N_MELS, FRAMES), np.float32), sd=np.ones((N_MELS, FRAMES), np.float32)),
               os.path.join(d, "cnn_run", "best.pt"))
    ssl = make_classifier("wavlm", 12, len(CLASSES), tiny=True)
    torch.save(dict(state_dict=ssl.state_dict(), arch="wavlm", hf_name=ssl.hf_name, top_n=ssl.top_n, freeze_k=0,
                    classes=CLASSES, tiny=True), os.path.join(d, "wavlm_run", "best.pt"))
    return os.path.join(d, "cnn_run"), os.path.join(d, "wavlm_run", "best.pt")


class PureTest(unittest.TestCase):
    def test_windows_cover_input(self):
        self.assertEqual(windows(1000, 4.0), [(0, 1000)])
        w = windows(int(10 * SR_IN), 4.0, 2.0)
        self.assertEqual(w[0], (0, 4 * SR_IN))
        self.assertEqual(w[-1][1], 10 * SR_IN)
        self.assertTrue(all(e - s == 4 * SR_IN for s, e in w))
        self.assertEqual(len(w), 4)  # 0, 2, 4, 6 s
        self.assertEqual(windows(int(9 * SR_IN), 4.0)[-1], (5 * SR_IN, 9 * SR_IN))  # tail window ends at the end
        with self.assertRaises(ValueError):
            windows(100, 0)

    def test_to_mono_32k(self):
        st = np.stack([np.ones(16000), -np.ones(16000)], 1)
        y = to_mono_32k(st, 16000)
        self.assertEqual(len(y), 32000)
        self.assertAlmostEqual(float(np.abs(y).max()), 0.0, places=5)
        self.assertEqual(len(to_mono_32k(np.zeros(44100), 44100)), 32000)
        self.assertEqual(to_mono_32k(np.zeros(10), SR_IN).dtype, np.float32)

    def test_gradio_int16_scaled(self):
        y = gradio_audio_to_32k((SR_IN, np.full(100, 32767, np.int16)))
        self.assertAlmostEqual(float(y.max()), 1.0, places=4)

    def test_checkpoint_kind(self):
        self.assertEqual(checkpoint_kind({"width": 16}), "cnn")
        self.assertEqual(checkpoint_kind({"freeze_k": 0, "mode": "finetune"}), "ast")
        self.assertEqual(checkpoint_kind({"arch": "whisper", "freeze_k": 0}), "whisper")
        with self.assertRaises(ValueError):
            checkpoint_kind({"model": {}})

    def test_find_audio(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "sub"))
            for f in ["a.wav", "sub/b.FLAC", "notes.txt"]:
                open(os.path.join(d, f), "w").close()
            got = [os.path.relpath(p, d).replace("\\", "/") for p in find_audio([d])]
            self.assertEqual(got, ["a.wav", "sub/b.FLAC"])
            with self.assertRaises(FileNotFoundError):
                find_audio([os.path.join(d, "missing.wav")])
            with self.assertRaises(FileNotFoundError):
                resolve_ckpt(d)


class EndToEndTest(unittest.TestCase):
    def test_cli_window_ensemble_csv(self):
        with tempfile.TemporaryDirectory() as d:
            cnn_dir, ssl_pt = make_ckpts(d)
            self.assertEqual(load_classifier(ssl_pt).kind, "wavlm")
            rng = np.random.default_rng(0)
            sf.write(os.path.join(d, "long.flac"), 0.1 * rng.standard_normal((44100 * 6, 2)).astype(np.float32), 44100)
            sf.write(os.path.join(d, "short.flac"), 0.1 * rng.standard_normal(8000).astype(np.float32), 16000)
            out = os.path.join(d, "preds.csv")
            rc = main([d, "--ckpt", cnn_dir, "--ckpt", ssl_pt, "--window", "4", "--hop", "2", "--out", out, "--quiet"])
            self.assertEqual(rc, 0)
            df = pd.read_csv(out)
            # long: 6 s -> windows at 0 and 2 s; short: 1 window. Each: 2 models + ensemble.
            self.assertEqual(len(df), (2 + 1) * 3)
            self.assertEqual(sorted(df.model.unique()), ["cnn_run", "ensemble", "wavlm_run"])
            cols = [f"p_{c}" for c in CLASSES]
            np.testing.assert_allclose(df[cols].to_numpy().sum(1), 1.0, atol=1e-3)
            for _, g in df.groupby(["file", "start_s"]):
                ens = g[g.model == "ensemble"][cols].to_numpy()[0]
                mean = g[g.model != "ensemble"][cols].to_numpy().mean(0)
                np.testing.assert_allclose(ens, mean, atol=2e-4)
            self.assertTrue(set(df.prediction) <= set(CLASSES))

    def test_long_file_without_window_is_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            cnn_dir, _ = make_ckpts(d)
            sf.write(os.path.join(d, "x.wav"), np.zeros(SR_IN * 8, np.float32), SR_IN)
            out = os.path.join(d, "p.csv")
            main([os.path.join(d, "x.wav"), "--ckpt", cnn_dir, "--out", out, "--quiet"])
            notes = pd.read_csv(out).notes[0]
            self.assertIn("near-silent", notes)
            self.assertIn("use --window", notes)


if __name__ == "__main__":
    unittest.main()
