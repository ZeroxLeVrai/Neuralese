"""Sondes lineaires (ridge, forme fermee) couche -> representation finale.
Produit runs/probes.npz (une matrice W_l par couche). Reprend si probes.npz existe.
Usage : python latent/probe.py [--force]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    runs = os.path.join(os.path.dirname(HERE), cfg["out_dir"])
    corpus_dir = os.path.join(runs, "corpus")
    out_path = os.path.join(runs, "probes.npz")
    if os.path.exists(out_path) and not args.force:
        print("probes.npz existe deja (--force pour recalculer)")
        return 0
    if not os.path.isdir(corpus_dir):
        print("corpus absent — lancez latent/corpus.py ou night.sh d'abord")
        return 1

    shards = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz"))
    pooled = np.concatenate([np.load(os.path.join(corpus_dir, f))["pooled"] for f in shards])
    n_pairs, n_layers, dim = pooled.shape
    print(f"{n_pairs} paires, {n_layers} couches, dim {dim}")

    X_final = pooled[:, -1, :]                       # cible : representation finale
    center = X_final.mean(axis=0, keepdims=True)
    X_final = X_final - center

    probes, cosines = {}, []
    for layer in range(n_layers - 1):
        X = pooled[:, layer, :]
        Xc = X - X.mean(axis=0, keepdims=True)
        ridge = 1e-3 * np.eye(dim)
        W = np.linalg.solve(Xc.T @ Xc + ridge, Xc.T @ X_final)  # (dim, dim)
        pred = Xc @ W
        cos = np.mean(np.sum(pred * X_final, axis=1) /
                      (np.linalg.norm(pred, axis=1) * np.linalg.norm(X_final, axis=1) + 1e-9))
        probes[f"W_{layer}"] = W
        cosines.append(float(cos))
        if layer % 4 == 0 or layer == n_layers - 2:
            print(f"couche {layer:2d}: cos(moyenne) = {cos:.3f}")

    probes["center"] = center
    probes["cosines"] = np.array(cosines)
    np.savez(out_path, **probes)
    best = int(np.argmax(cosines))
    print(f"probes.npz ecrit — meilleure couche : {best} (cos {max(cosines):.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
