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
    batch_size = int(os.environ.get("NEURALESE_BATCH", "16"))

    def to_np(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(getattr(x, "v", x))

    for s in todo:
        chunk = sentences[s * per_shard:(s + 1) * per_shard]
        themes, means = [], []
        for i in range(0, len(chunk), batch_size):
            sub = chunk[i:i + batch_size]
            enc = tok([t for _, t in sub], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len)
            enc = move_batch(enc, device)
            with torch.no_grad():
                hs = model(**enc).hidden_states  # tuple (n_layers, B, seq, dim)
            mask = to_np(enc["attention_mask"]).astype(np.float32)  # (B, seq)
            counts = np.clip(mask.sum(axis=1), 1.0, None)[:, None]
            layers = []
            for h in hs:  # (B, seq, dim)
                h0 = to_np(h)
                layers.append((h0 * mask[:, :, None]).sum(axis=1) / counts)
            pooled = np.stack(layers, axis=1)  # (B, n_layers, dim)
            for (theme, _), row in zip(sub, pooled):
                themes.append(theme)
                means.append(row.astype(np.float32))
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
