import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ssl_models import (CLIP_SAMPLES, SSLScorer, ckpt_arch, is_trainable, layer_index,  # noqa: E402
                        make_classifier, normalise_waves, pad_batch, pool_first, whisper_features, whisper_keep_frames)


class PureTest(unittest.TestCase):
    def test_whisper_keep_frames(self):
        self.assertEqual(whisper_keep_frames(CLIP_SAMPLES), 200)
        self.assertEqual(whisper_keep_frames(16000), 50)
        self.assertEqual(whisper_keep_frames(16001), 51)

    def test_pool_first_ignores_padding_frames(self):
        h = torch.zeros(2, 10, 3)
        h[:, :4] = 1.0
        h[:, 4:] = 1000.0
        self.assertTrue(torch.allclose(pool_first(h, 4), torch.ones(2, 3)))
        with self.assertRaises(AssertionError):
            pool_first(h, 11)

    def test_normalise(self):
        x = torch.randn(3, 100) * 5 + 2
        y = normalise_waves(x, True)
        self.assertTrue(torch.allclose(y.mean(1), torch.zeros(3), atol=1e-5))
        self.assertTrue(torch.allclose(y.std(1, unbiased=False), torch.ones(3), atol=1e-3))
        self.assertIs(normalise_waves(x, False), x)

    def test_layer_index(self):
        self.assertEqual(layer_index("layers.7.fc1.weight"), 7)
        self.assertEqual(layer_index("encoder.layers.11.attention.k_proj.bias"), 11)
        self.assertIsNone(layer_index("layer_norm.weight"))
        self.assertIsNone(layer_index("encoder.layer_norm.weight"))

    def test_trainable_rules(self):
        for top_n in (12, 4, 1):
            self.assertFalse(is_trainable("whisper", "conv1.weight", 12, top_n))
            self.assertFalse(is_trainable("whisper", "embed_positions.weight", 12, top_n))
            self.assertTrue(is_trainable("whisper", "layer_norm.weight", 12, top_n))
        self.assertTrue(is_trainable("whisper", "layers.0.fc1.weight", 12, 12))
        self.assertFalse(is_trainable("whisper", "layers.7.fc1.weight", 12, 4))
        self.assertTrue(is_trainable("whisper", "layers.8.fc1.weight", 12, 4))
        self.assertFalse(is_trainable("wavlm", "feature_extractor.conv_layers.0.conv.weight", 12, 12))
        self.assertFalse(is_trainable("wavlm", "masked_spec_embed", 12, 12))
        self.assertTrue(is_trainable("wavlm", "feature_projection.projection.weight", 12, 12))
        self.assertFalse(is_trainable("wavlm", "feature_projection.projection.weight", 12, 11))
        self.assertTrue(is_trainable("wavlm", "encoder.layers.11.attention.q_proj.weight", 12, 1))
        self.assertFalse(is_trainable("wavlm", "encoder.layers.10.attention.q_proj.weight", 12, 1))
        with self.assertRaises(AssertionError):
            is_trainable("wavlm", "encoder.layers.0.x", 12, 13)

    def test_pad_batch(self):
        out = pad_batch([np.ones(10), np.ones(CLIP_SAMPLES + 5)])
        self.assertEqual(out.shape, (2, CLIP_SAMPLES))
        self.assertEqual(out[0, :10].sum(), 10)
        self.assertEqual(out[0, 10:].sum(), 0)
        self.assertEqual(ckpt_arch({}), "ast")
        self.assertEqual(ckpt_arch({"arch": "wavlm"}), "wavlm")


class TinyModelTest(unittest.TestCase):
    def _model(self, arch, top_n=2):
        torch.manual_seed(0)
        return make_classifier(arch, top_n, 7, tiny=True)

    def test_forward_shapes_and_trainable_counts(self):
        for arch in ("whisper", "wavlm"):
            m = self._model(arch).eval()
            x = torch.randn(2, CLIP_SAMPLES) * 0.1
            self.assertEqual(m(x).shape, (2, 7))
            self.assertEqual(m.pooled(x).shape, (2, m.dim))
            self.assertEqual(m.freeze_k, 0)
            self.assertTrue([n for n, p in m.encoder.named_parameters() if not p.requires_grad], arch)
            m1 = self._model(arch, top_n=1)
            self.assertEqual(m1.freeze_k, 1)
            n_all = sum(p.numel() for p in m.encoder.parameters() if p.requires_grad)
            n_top = sum(p.numel() for p in m1.encoder.parameters() if p.requires_grad)
            self.assertLess(n_top, n_all)

    def test_whisper_pools_only_real_frames(self):
        m = self._model("whisper").eval()
        x = torch.randn(1, CLIP_SAMPLES) * 0.1
        with torch.no_grad():
            h = m.encoder(whisper_features(m.fe, x.numpy(), x.device)).last_hidden_state
            self.assertEqual(h.shape[1], 1500)
            self.assertTrue(torch.allclose(m.pooled(x), h[:, :200].mean(1), atol=1e-6))
            self.assertFalse(torch.allclose(m.pooled(x), h.mean(1), atol=1e-4))

    def test_scorer_roundtrip(self):
        for arch in ("whisper", "wavlm"):
            m = self._model(arch).eval()
            ck = dict(state_dict=m.state_dict(), arch=arch, top_n=2, classes=list("abcdefg"), hf_name="x")
            sc = SSLScorer(ck, torch.device("cpu"), tiny=True)
            w = [np.random.default_rng(i).normal(0, 0.1, 30000 + 1000 * i).astype(np.float32) for i in range(3)]
            p = sc.probs(w, bs=2)
            self.assertEqual(p.shape, (3, 7))
            self.assertTrue(np.allclose(p.sum(1), 1, atol=1e-5))
            with torch.no_grad():
                ref = torch.softmax(m(torch.from_numpy(pad_batch(w))), 1).numpy()
            self.assertTrue(np.allclose(p, ref, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
