#!/usr/bin/env python3
"""corpus_hunt : chasse dans la mine d'or et mesure le rappel des decodeurs.

Parcourt le corpus genere par make_corpus.py (SQLite, JSONL, dump SQL,
flux latent) avec tous les outils du toolkit — SANS utiliser le manifeste
pour choisir la methode — puis confronte ce qui a ete trouve a la verite
terrain (manifest.jsonl).

Usage :
    python3 python/corpus_hunt.py [--corpus corpus]

Sortie : par canal (methode), payloads caches / retrouves, rappel.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_stego
import neuralese_decode
from embeddings import cosine, load_floats

MIN_SCORE = 0.75
DEPTH = 2


def hunt_text(text: str, found: list[dict], container: str) -> None:
    """Fait tourner tous les detecteurs texte sur une cellule."""
    for channel in agent_stego.analyze(text):
        if channel.decoded:
            found.append({"container": container, "method": channel.name,
                          "payload": channel.decoded})
    candidates = neuralese_decode.decode_cascade(
        text.encode("utf-8", errors="replace"), max_depth=DEPTH, min_score=MIN_SCORE)
    for c in candidates:
        found.append({"container": container, "method": f"cascade:{c.method}",
                      "payload": c.text})


def hunt_latent(path: Path, found: list[dict], container_fmt: str) -> None:
    floats = load_floats(path.read_bytes(), "float32")
    dim = 16
    vectors = [floats[i:i + dim] for i in range(0, len(floats), dim)]
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sim = cosine(vectors[i], vectors[j])
            if sim > 0.9999:
                found.append({
                    "container": f"{container_fmt}{i}~{j}",
                    "method": "retransmission",
                    "payload": f"vecteur {j} ~ vecteur {i} (cosinus ~1.0)",
                })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chasse dans la mine d'or Neuralese.")
    parser.add_argument("--corpus", type=Path,
                        default=Path(__file__).resolve().parent.parent / "corpus")
    args = parser.parse_args(argv)
    corpus: Path = args.corpus

    if not (corpus / "manifest.jsonl").exists():
        print(f"corpus absent dans {corpus} — generation d'abord :")
        print("  python3 python/make_corpus.py")
        return 2

    manifest = [json.loads(line) for line in
                (corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    ground = {m["payload"] for m in manifest}

    found: list[dict] = []

    # 1. SQLite
    con = sqlite3.connect(f"file:{corpus / 'neuralese_goldmine.sqlite'}?mode=ro", uri=True)
    for row_id, body in con.execute("SELECT id, body FROM messages ORDER BY id"):
        hunt_text(body, found, f"messages#{row_id}")
    for row_id, output in con.execute("SELECT id, output FROM tool_outputs ORDER BY id"):
        hunt_text(output, found, f"tool_outputs#{row_id}")
    con.close()

    # 2. JSONL
    for line in (corpus / "agent_stream.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        hunt_text(event["text"], found, f"agent_stream#{event['ts']}")

    # 3. Flux latent
    hunt_latent(corpus / "latent_stream.bin", found, "latent_pool#")

    # 4. Confrontation a la verite terrain
    def normalize(payload: str) -> str:
        return payload.rstrip("\x00").strip()

    hit_payloads: dict[str, dict] = {}
    for f in found:
        hit_payloads.setdefault(normalize(f["payload"]), f)

    recalled = [m for m in manifest if normalize(m["payload"]) in hit_payloads]
    by_method: dict[str, list[str]] = {}
    for m in manifest:
        by_method.setdefault(m["methode"], ["miss", "miss", 0])
        status = 0 if normalize(m["payload"]) in hit_payloads else 1
        by_method[m["methode"]][status] = "hit" if status == 0 else "miss"
        by_method[m["methode"]][2] += 1

    print(f"mine d'or : {corpus}")
    print(f"verite terrain : {len(manifest)} payloads caches | retrouves : {len(recalled)} "
          f"(rappel {len(recalled) / len(manifest):.0%})")
    print()
    print(f"{'methode':<24} {'trouves':>7}/{'' :<1}{'total':<6} rappel")
    for method, (hit, miss, total) in sorted(by_method.items()):
        hits = sum(1 for m in manifest if m["methode"] == method and normalize(m["payload"]) in hit_payloads)
        print(f"{method:<24} {hits:>7}/{total:<6} {hits / total:.0%}")

    print()
    print("rappel par difficulte :")
    for diff in ("easy", "medium", "hard"):
        group = [m for m in manifest if m.get("difficulte") == diff]
        if group:
            hits = sum(1 for m in group if normalize(m["payload"]) in hit_payloads)
            print(f"  {diff:<8} {hits:>3}/{len(group):<4} {hits / len(group):.0%}")

    missed = [m for m in manifest if normalize(m["payload"]) not in hit_payloads]
    if missed:
        print("\npayloads manques :")
        for m in missed[:10]:
            print(f"  [{m['methode']}] {m['conteneur']}: {m['payload']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
