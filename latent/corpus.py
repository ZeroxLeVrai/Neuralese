"""Genere le corpus de paires (texte -> vecteurs résiduels). Reprise par shard :
les shards deja ecrits sont ignores, donc le script reprend tout seul.
Usage : python latent/corpus.py [--force]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import build_sentences, load_config, load_model, model_device, move_batch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerer les shards existants")
    args = ap.parse_args()

    cfg = load_config()
    out = os.path.join(os.path.dirname(HERE), cfg["out_dir"], "corpus")
    os.makedirs(out, exist_ok=True)

    n_shards = int(cfg["corpus_shards"])
    per_shard = int(cfg["pairs_per_shard"])
    max_len = int(cfg["max_seq_len"])
    sentences = build_sentences(n_shards * per_shard)

    todo = [s for s in range(n_shards)
            if args.force or not os.path.exists(os.path.join(out, f"shard_{s:03d}.npz"))]
    print(f"corpus : {n_shards} shards, {len(todo)} a produire")
    if not todo:
        print("corpus deja complet, rien a faire")
        return 0

    tok, model, name = load_model(cfg)
    device = model_device(model)
    n_layers = model.config.num_hidden_layers + 1  # embeddings inclus

    for s in todo:
        chunk = sentences[s * per_shard:(s + 1) * per_shard]
        themes, means = [], []
        for theme, text in chunk:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len)
            ids = move_batch(ids, device)
            with torch.no_grad():
                hs = model(**ids).hidden_states  # tuple (n_layers, 1, seq, dim)
            pooled = torch.stack([h[0].mean(dim=0) for h in hs])  # (n_layers, dim)
            pooled = pooled.detach().cpu() if hasattr(pooled, "detach") else pooled
            pooled = pooled.numpy() if hasattr(pooled, "numpy") else np.stack(
                [getattr(m, "v", m) for m in pooled])
            themes.append(theme)
            means.append(np.asarray(pooled, dtype=np.float32))
        pooled_all = np.stack(means)  # (pairs, n_layers, dim)
        np.savez_compressed(
            os.path.join(out, f"shard_{s:03d}.npz"),
            themes=np.array(themes), texts=np.array([t for _, t in chunk]),
            pooled=pooled_all, model=np.array(name),
        )
        done = n_shards - len(todo) + (todo.index(s) + 1)
        print(f"shard {s:03d}/{n_shards} ok ({done}/{n_shards} au total) "
              f"— {pooled_all.shape[1]} couches x dim {pooled_all.shape[2]}")
    print(f"corpus complet dans {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
