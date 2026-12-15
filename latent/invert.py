"""Inversion vector -> texte : plus proches voisins du corpus + vote de theme.
Usage : python latent/invert.py vecteur.npy --layer 12 --k 5
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="vecteur .npy/.npz")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    corpus_dir = os.path.join(os.path.dirname(HERE), cfg["out_dir"], "corpus")
    shards = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz"))
    if not shards:
        print("corpus absent — lancez latent/night.sh d'abord")
        return 1

    pool = []
    for f in shards:
        d = np.load(os.path.join(corpus_dir, f), allow_pickle=False)
        for text, theme, vec in zip(d["texts"], d["themes"], d["pooled"][:, args.layer, :]):
            pool.append((text, theme, vec))

    vec = np.load(args.input)
    if vec.ndim == 2:
        vec = vec[args.layer]

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    scored = sorted(((cos(vec, v), t, th) for t, th, v in pool), reverse=True)
    votes = Counter(th for _, _, th in scored[:args.k])
    print(f"theme dominant : {votes.most_common(1)[0][0]}  (votes {dict(votes)})")
    for score, text, theme in scored[:args.k]:
        print(f"  [{score:.3f}] ({theme}) {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
