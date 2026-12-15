"""NeuraleseBench : mesure honnete de la lecture de theme par couche.
Etats : MEASURED (chiffres produits) / FAILED (prerequis absents). Jamais
d'estimation inventee : le bench ne tourne que sur des corpus reels.
Usage : python latent/bench.py [--json bench.json]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config  # noqa: E402


def measure():
    cfg = load_config()
    corpus_dir = os.path.join(os.path.dirname(HERE), cfg["out_dir"], "corpus")
    probes_path = os.path.join(os.path.dirname(HERE), cfg["out_dir"], "probes.npz")
    shards = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz"))
    if not shards or not os.path.exists(probes_path):
        return {"status": "FAILED",
                "reason": "corpus ou probes absent — lancez latent/night.sh"}

    pooled = np.concatenate([np.load(os.path.join(corpus_dir, f))["pooled"] for f in shards])
    themes = np.concatenate([np.load(os.path.join(corpus_dir, f))["themes"] for f in shards])
    probes = np.load(probes_path)
    n_pairs, n_layers, dim = pooled.shape
    model = str(np.load(os.path.join(corpus_dir, shards[0]))["model"])

    eval_idx = np.linspace(0, n_pairs - 1, min(int(cfg["eval_pairs"]), n_pairs)).astype(int)
    cents = defaultdict(list)
    for i, t in enumerate(themes):
        cents[t].append(pooled[i, -1, :])
    names = sorted(cents)
    C = np.stack([np.mean(cents[t], axis=0) for t in names])

    def classify(vecs):
        return np.array([names[i] for i in
                         np.linalg.norm(vecs[:, None, :] - C[None, :, :], axis=2).argmin(axis=1)])

    X_final = pooled[eval_idx, -1, :] - probes["center"]
    acc_final = float((classify(X_final) == themes[eval_idx]).mean())
    per_layer = []
    for layer in range(n_layers - 1):
        X = pooled[eval_idx, layer, :]
        pred = (X - X.mean(axis=0, keepdims=True)) @ probes[f"W_{layer}"]
        per_layer.append({"layer": layer, "cos": round(float(probes["cosines"][layer]), 3),
                          "theme_acc": round(float((classify(pred) == themes[eval_idx]).mean()), 4)})
    best = max(per_layer, key=lambda r: r["theme_acc"])
    return {"status": "MEASURED", "model": model, "pairs": n_pairs,
            "theme_acc_from_true_final": round(acc_final, 4), "best_layer": best,
            "per_layer": per_layer}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    result = measure()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
    return 0 if result["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
