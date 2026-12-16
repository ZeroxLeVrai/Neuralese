"""Logit lens interactif : lit un texte (ou un vecteur .npy) couche par couche.
Usage :
  python latent/logit_lens.py "le serveur plante a chaque requete"
  python latent/logit_lens.py vecteur.npy --layer 12
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config, load_model, model_device, move_batch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="texte entre guillemets, ou chemin .npy/.npz")
    ap.add_argument("--layer", type=int, default=None,
                    help="couche (defaut : toutes, 6 premieres lignes)")
    args = ap.parse_args()

    cfg = load_config()
    tok, model, name = load_model(cfg)
    n_layers = model.config.num_hidden_layers + 1
    W_U = model.get_output_embeddings().weight.detach().cpu().numpy()

    if os.path.isfile(args.input) and args.input.endswith((".npy", ".npz")):
        vec = np.load(args.input)
        if vec.ndim == 2:  # corpus pooled (n_layers, dim)
            vec = vec[args.layer if args.layer is not None else -1]
        vectors = [("vecteur fourni", vec)]
    else:
        ids = tok(args.input, return_tensors="pt")
        ids = move_batch(ids, model_device(model))
        import torch
        with torch.no_grad():
            hs = model(**ids).hidden_states
        vectors = [
            (f"couche {l}", (hs[l][0].mean(dim=0).detach().cpu().numpy()
                             if hasattr(hs[l][0].mean(dim=0), "numpy")
                             else hs[l][0].mean(dim=0).v))
            for l in range(n_layers)
        ]

    layers = ([args.layer] if args.layer is not None
              else list(range(n_layers)))[: args.layer + 1 if args.layer is not None else 6]
    print(f"modele : {name}")
    for l in layers:
        label, vec = vectors[l] if l < len(vectors) else vectors[-1]
        logits = W_U @ vec
        top = np.argsort(logits)[-5:][::-1]
        toks = [tok.decode([int(t)]) for t in top]
        print(f"{label:>14} : {' | '.join(repr(t) for t in toks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
