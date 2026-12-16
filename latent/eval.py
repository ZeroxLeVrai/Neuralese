"""Evaluation autonome : chaque couche predit la representation finale, on mesure
cosinus + classification de theme via plus proche centroide. Ecrit runs/report.md.
Usage : python latent/eval.py
"""
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config  # noqa: E402


def main() -> int:
    cfg = load_config()
    runs = os.path.join(os.path.dirname(HERE), cfg["out_dir"])
    corpus_dir = os.path.join(runs, "corpus")
    probes_path = os.path.join(runs, "probes.npz")
    if not os.path.exists(probes_path):
        print("probes.npz absent — lancez latent/probe.py ou night.sh d'abord")
        return 1

    shards = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz"))
    pooled = np.concatenate([np.load(os.path.join(corpus_dir, f))["pooled"] for f in shards])
    themes = np.concatenate([np.load(os.path.join(corpus_dir, f))["themes"] for f in shards])
    probes = np.load(probes_path)
    cosines = probes["cosines"]
    n_pairs, n_layers, dim = pooled.shape

    n_eval = min(int(cfg["eval_pairs"]), n_pairs)
    eval_idx = np.linspace(0, n_pairs - 1, n_eval).astype(int)
    themes_eval = themes[eval_idx]

    X_final_all = pooled[:, -1, :] - probes["center"]
    centroids = defaultdict(list)
    for i, t in enumerate(themes):
        centroids[t].append(X_final_all[i])
    cents = {t: np.mean(v, axis=0) for t, v in centroids.items()}
    names = sorted(cents)
    C = np.stack([cents[t] for t in names])

    def classify(vecs):
        d = np.linalg.norm(vecs[:, None, :] - C[None, :, :], axis=2)
        return np.array([names[i] for i in d.argmin(axis=1)])

    truth = classify(X_final_all[eval_idx])
    acc_truth = float((truth == themes_eval).mean())

    lines = ["# Rapport latent — decodeur de vecteurs residuels\n",
             f"modele : {str(np.load(os.path.join(corpus_dir, shards[0]))['model'])}  ",
             f"paires : {n_pairs} (eval {n_eval})  couches : {n_layers}\n",
             f"precision theme depuis la VRAIE representation finale : {acc_truth:.1%}\n",
             "| couche | cos -> finale | theme predit correct |",
             "|---|---|---|"]
    best_acc, best_layer = 0.0, 0
    for layer in range(n_layers - 1):
        X = pooled[eval_idx, layer, :]
        pred = (X - X.mean(axis=0, keepdims=True)) @ probes[f"W_{layer}"]
        acc = float((classify(pred) == themes_eval).mean())
        if acc > best_acc:
            best_acc, best_layer = acc, layer
        lines.append(f"| {layer} | {cosines[layer]:.3f} | {acc:.1%} |")
    lines.append(f"\n**Meilleure couche : {best_layer} — theme lu dans le vecteur avec "
                 f"{best_acc:.1%} de precision.**")

    out = os.path.join(runs, "report.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[-2:]))
    print(f"rapport : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
