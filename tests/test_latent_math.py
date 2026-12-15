"""Tests mathematiques des sondes ridge sur donnees synthetiques : la sonde doit
retrouver une carte lineaire connue, et le theme doit se lire dans le vecteur."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "latent"))


def synthetic(n_pairs=512, n_layers=8, dim=32, n_themes=5, noise=1.0):
    rng = np.random.default_rng(0)
    lab = rng.integers(0, n_themes, n_pairs)
    final = rng.normal(size=(n_pairs, dim))
    for i, t in enumerate(lab):
        final[i] += 2.0 * np.random.default_rng(int(t)).normal(size=dim)
    W_true = rng.normal(size=(dim, dim)) * 0.5
    hidden = np.linalg.solve(W_true.T @ W_true + 0.1 * np.eye(dim), W_true.T @ final.T).T
    pooled = np.zeros((n_pairs, n_layers, dim), dtype=np.float32)
    for l in range(n_layers):
        src = hidden if l == 0 else final * 0.5
        pooled[:, l, :] = src + rng.normal(scale=noise / (l + 1), size=(n_pairs, dim))
    pooled[:, -1, :] = final
    return pooled, lab


def ridge_probe(pooled, layer, dim):
    X_final = pooled[:, -1, :] - pooled[:, -1, :].mean(axis=0, keepdims=True)
    X = pooled[:, layer, :]
    return np.linalg.solve(X.T @ X + 1e-3 * np.eye(dim), X.T @ X_final)


class TestRidge(unittest.TestCase):
    def test_probe_recovers_map(self):
        pooled, _ = synthetic()
        dim = pooled.shape[2]
        X_final = pooled[:, -1, :] - pooled[:, -1, :].mean(axis=0, keepdims=True)
        W = ridge_probe(pooled, 0, dim)
        pred = pooled[:, 0, :] @ W
        cos = np.mean(np.sum(pred * X_final, 1) /
                      (np.linalg.norm(pred, axis=1) * np.linalg.norm(X_final, axis=1) + 1e-9))
        self.assertGreater(cos, 0.5)

    def test_theme_reads_from_final(self):
        pooled, lab = synthetic()
        final = pooled[:, -1, :]
        cents = np.stack([final[lab == k].mean(0) for k in range(5)])
        acc = (np.linalg.norm(final[:, None, :] - cents[None, :, :], axis=2).argmin(1) == lab).mean()
        self.assertGreater(acc, 0.8)


if __name__ == "__main__":
    unittest.main()
