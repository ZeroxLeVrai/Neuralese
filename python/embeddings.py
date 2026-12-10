#!/usr/bin/env python3
"""embeddings : empreinte des vecteurs latents "neuralese" (stdlib only).

Le neuralese au sens strict (cf. Wikipedia, Axios 2025-2026) est un
echange de vecteurs continus entre modeles au lieu de tokens : du
float16/float32/float64 empile. On ne peut pas le "traduire" sans le
modele d'origine (chaque modele a son propre espace latent), mais on
peut en faire l'empreinte : dtype, dimension, nombre de vecteurs,
statistiques, similarites. C'est l'equivalent d'un `file`/`strings`
pour les payloads neuralese.

Usage :
    python3 embeddings.py dump.bin [--dtype float32] [--dim 4096]
    python3 embeddings.py activation.npy
    python3 embeddings.py dump.bin --pairs 5   # similarites cosinus
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from typing import Callable

DTYPES = {
    "float16": (2, "e"),
    "float32": (4, "f"),
    "float64": (8, "d"),
}

NPY_MAGIC = b"\x93NUMPY"


def parse_npy(data: bytes) -> tuple[str, int, int, int] | None:
    """Retourne (dtype, dim, count, offset_donnees) ou None."""
    if not data.startswith(NPY_MAGIC):
        return None
    major = data[6]
    header_len = struct.unpack_from("<H" if major == 1 else "<I", data, 8)[0]
    header = data[8 + (2 if major == 1 else 4):8 + (2 if major == 1 else 4) + header_len]
    header = header.decode("latin-1")
    offset = 8 + (2 if major == 1 else 4) + header_len
    descr = "float32"
    shape: tuple[int, ...] = ()
    for token in header.replace("{", " ").replace("}", " ").split(","):
        token = token.strip()
        if token.startswith("'descr'") or token.startswith('"descr"'):
            descr = token.split(":", 1)[1].strip(" '\"")
        if token.startswith("'shape'") or token.startswith('"shape"'):
            shape_part = token.split(":", 1)[1].strip(" ()'")
            shape = tuple(int(x) for x in shape_part.split(",") if x.strip())
    name = descr.lstrip("<>|=")
    if name not in DTYPES:
        return None
    if not shape:
        return (name, 1, 0, offset)
    dim = shape[-1]
    count = 1
    for s in shape[:-1]:
        count *= s
    return (name, dim, count, offset)


def detect_layout(data: bytes, dtype_arg: str | None, dim_arg: int | None):
    """Devine dtype et dimension a partir de la taille du fichier."""
    if dtype_arg and dim_arg:
        return dtype_arg, dim_arg
    size = len(data)
    if dim_arg:
        for name in ("float32", "float16", "float64"):
            itemsize = DTYPES[name][0]
            if size % itemsize == 0 and (size // itemsize) % dim_arg == 0:
                return name, dim_arg
    if dtype_arg:
        itemsize = DTYPES[dtype_arg][0]
        if size % itemsize == 0:
            return dtype_arg, dim_arg or 0
    # heuristique : float32 d'abord (le plus courant), dimensions courantes des modeles
    for itemsize, name in ((4, "float32"), (2, "float16"), (8, "float64")):
        if size % itemsize:
            continue
        total = size // itemsize
        for d in (4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 128, 64):
            if total % d == 0:
                return name, d
    return None


def load_floats(data: bytes, dtype: str) -> list[float]:
    _, fmt = DTYPES[dtype]
    n = len(data) // struct.calcsize(fmt)
    return list(struct.unpack(f"<{n}{fmt}", data[:n * struct.calcsize(fmt)]))


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    return {
        "count": n,
        "mean": round(mean, 6),
        "std": round(math.sqrt(var), 6),
        "min": min(values),
        "max": max(values),
        "nan": sum(1 for x in values if x != x),
        "inf": sum(1 for x in values if math.isinf(x)),
    }


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Empreinte de payloads neuralese (vecteurs latents).")
    parser.add_argument("target", help="fichier .npy ou binaire brut de floats")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default=None)
    parser.add_argument("--dim", type=int, default=None, help="dimension d'un vecteur (ex: 4096)")
    parser.add_argument("--pairs", type=int, default=3, help="similarites cosinus entre les N premiers vecteurs")
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args(argv)

    data = open(args.target, "rb").read()
    npy = parse_npy(data)
    offset = 0
    if npy:
        dtype, dim, count, offset = npy
        layout = f".npy detecte : dtype={dtype}, shape={count} x {dim}"
    else:
        guess = detect_layout(data, args.dtype, args.dim)
        if not guess:
            print("format non reconnu : ni .npy ni binaire de floats alignes.")
            print("precisez --dtype et --dim.")
            return 2
        dtype, dim = guess
        total = len(data) // DTYPES[dtype][0]
        count = total // dim if dim else 0
        layout = f"binaire brut suppose : dtype={dtype}, dim={dim}, {count} vecteurs"

    floats = load_floats(data[offset:], dtype)
    if dim and len(floats) % dim == 0:
        vectors = [floats[i:i + dim] for i in range(0, len(floats), dim)]
    else:
        vectors = [floats]

    report = {
        "file": args.target,
        "layout": layout,
        "size_bytes": len(data),
        "stats_per_tensor": stats(floats),
    }
    if len(vectors) > 1 and dim:
        norms = [round(math.sqrt(sum(x * x for x in v)), 4) for v in vectors[:16]]
        report["normes_16_premiers"] = norms
        pairs = []
        for i in range(min(args.pairs, len(vectors))):
            for j in range(i + 1, min(args.pairs, len(vectors))):
                pairs.append(f"v{i}·v{j}={cosine(vectors[i], vectors[j]):.4f}")
        report["similarite_cosinus"] = pairs
        report["note"] = (
            "similarite ~1.0 = vecteurs quasi identiques (communication redondante) ; "
            "sans le modele d'origine, le contenu semantique reste opaque."
        )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(report["file"])
        print(report["layout"])
        for k, v in report.items():
            if k in ("file", "layout"):
                continue
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
