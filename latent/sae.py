"""Etage SAE : decompose un vecteur residuel en features (Gemma Scope / Qwen-Scope).
Fail-closed : sans SAE disponible, le statut est SKIPPED et rien n'est invente.
Usage :
  python latent/sae.py vecteur.npy --repo google/gemma-scope-2b-pt-res --layer 12
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_sae(repo: str, filename: str, cache_dir: str):
    """Telecharge (hf_hub) puis charge un SAE JumpReLU au format Gemma Scope."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo, filename=filename, cache_dir=cache_dir)
    from safetensors.numpy import load_file

    params = load_file(path)
    # Gemma Scope : W_enc (d_model, d_sae), W_dec, threshold, b_dec
    for key in ("W_enc", "W_dec", "threshold"):
        if key not in params:
            raise KeyError(f"parametre SAE manquant : {key} (format non supporte)")
    return params


def encode(vec: np.ndarray, params: dict) -> np.ndarray:
    """JumpReLU : z = ReLU(W_enc x) * (z > threshold)."""
    pre = vec @ params["W_enc"]
    return np.maximum(pre, 0) * (pre > params["threshold"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="vecteur .npy/.npz (couche unique, dim d_model)")
    ap.add_argument("--repo", default=None, help="depot SAE (ex: google/gemma-scope-2b-pt-res)")
    ap.add_argument("--layer", type=int, default=None, help="couche du vecteur")
    ap.add_argument("--width", default="16k", help="taille SAE (ex: 16k)")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    report = {"status": "FAILED", "features": []}
    try:
        vec = np.load(args.input)
        if vec.ndim == 2:
            if args.layer is None:
                raise ValueError("fichier multi-couches : precisez --layer")
            vec = vec[args.layer]
        repo = args.repo
        if repo is None:
            cfg_model = json.load(open(os.path.join(HERE, "config.json")))["model"]
            raise ValueError("precisez --repo ; aucun SAE configure pour " + cfg_model)
        size = int(args.width.rstrip("k")) * 1024
        filename = (f"layer_{args.layer}/widths/{size}/sae_weights.safetensors"
                    if "gemma" in repo else f"layer_{args.layer}.safetensors")
        params = load_sae(repo, filename, os.path.join(os.path.dirname(HERE), ".sae_cache"))
        feats = encode(vec.astype(np.float32), params)
        top = np.argsort(feats)[-args.top:][::-1]
        report = {
            "status": "MEASURED",
            "model": repo,
            "layer": args.layer,
            "l0": float((feats > 0).sum()),
            "features": [{"index": int(i), "activation": float(feats[i])} for i in top],
        }
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
