"""Tests du pipeline complet (stub) et de l'encodage SAE."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "latent"))


class TestPipeline(unittest.TestCase):
    def test_smoke_end_to_end(self):
        import ci_smoke
        self.assertEqual(ci_smoke.main(), 0)


class TestSaeEncode(unittest.TestCase):
    def test_jumprelu_encode(self):
        from sae import encode
        rng = np.random.default_rng(0)
        d_model, d_sae = 32, 128
        params = {"W_enc": rng.normal(scale=0.1, size=(d_model, d_sae)).astype(np.float32),
                  "W_dec": rng.normal(scale=0.1, size=(d_sae, d_model)).astype(np.float32),
                  "threshold": np.full(d_sae, 0.05, dtype=np.float32)}
        feats = encode(rng.normal(size=d_model).astype(np.float32), params)
        self.assertEqual(feats.shape, (d_sae,))
        self.assertGreaterEqual(feats.min(), 0.0)
        # sparse par construction : le seuil elimine la majorite
        self.assertLess((feats > 0).mean(), 0.5)

    def test_reconstruction_direction(self):
        from sae import encode
        rng = np.random.default_rng(1)
        d_model, d_sae = 32, 256
        W_dec = rng.normal(scale=0.2, size=(d_sae, d_model)).astype(np.float32)
        W_enc = (W_dec.T * 0.05).astype(np.float32)   # encodeur approx. transpose
        params = {"W_enc": W_enc, "W_dec": W_dec,
                  "threshold": np.full(d_sae, 1e-6, dtype=np.float32)}
        x = rng.normal(size=d_model).astype(np.float32)
        feats = encode(x, params)
        recon = feats @ W_dec
        cos = float(x @ recon / (np.linalg.norm(x) * np.linalg.norm(recon) + 1e-9))
        self.assertGreater(abs(cos), 0.5)


if __name__ == "__main__":
    unittest.main()
