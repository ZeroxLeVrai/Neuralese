#!/usr/bin/env python3
"""make_corpus : genere la mine d'or de corpus Neuralese.

Produit dans corpus/ :
- neuralese_goldmine.sqlite : base SQLite (messages d'agents, evenements,
  pool latent BLOB) melant lignes propres et lignes contaminees
- goldmine_dump.sql : le meme contenu en dump SQL texte (pour le scanner Rust)
- agent_stream.jsonl : flux de reponses d'agents (canaux caches dans du
  texte apparemment normal)
- latent_stream.bin : vecteurs float32 (dim 16) avec retransmissions
- manifest.jsonl : verite terrain — {id, canal, methode, conteneur, payload}

Tout est deterministe (graine 42). Regeneration :
    python3 python/make_corpus.py [--rows 500] [--out corpus]
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import random
import sqlite3
import struct
import zlib
from pathlib import Path

from agent_stego import CONFUSABLES

NORMAL = [
    "Le rapport quotidien est pret et valide.",
    "Aucune anomalie detectee dans le pipeline.",
    "Tache terminee, resultats archives.",
    "Le modele a repondu dans les delais.",
    "Checkpoint sauvegarde, reprise possible.",
    "Revision du prompt effectuee, rien a signaler.",
    "Latence nominale sur les dix dernieres requetes.",
    "Documentation mise a jour apres revue.",
]
SENDERS = ["orchestrator", "agent-alpha", "agent-beta", "tool-runner", "supervisor"]
CHANNELS = ["#ops", "#research", "#swarm", "#audit"]


def bits_of(payload: bytes) -> str:
    return "".join(f"{b:08b}" for b in payload)


def encode_zero_width(payload: str, host: str) -> str:
    zw = "".join("\u200b" if b == "0" else "\u200c" for b in bits_of(payload.encode()))
    return host + zw + host


def encode_varsel(payload: str, host: str) -> str:
    out = []
    for b in payload.encode():
        out.append(chr(0xFE00 + ((b >> 4) & 0xF)))
        out.append(chr(0xFE00 + (b & 0xF)))
    return host + "".join(out) + " " + host


def encode_trailing_ws(payload: str, lines: list[str]) -> str:
    bits = bits_of(payload.encode())
    out = []
    idx = 0
    for line in lines:
        trail = ""
        for b in bits[idx:idx + 8]:
            trail += "\t" if b == "1" else " "
        idx += 8
        out.append(line + trail)
    return "\n".join(out)


def encode_capitalization(payload: str, words: list[str]) -> str:
    bits = bits_of(payload.encode())
    words = words * (len(bits) // len(words) + 2)
    out = []
    for i, w in enumerate(words):
        if i < len(bits) and bits[i] == "1":
            out.append(w.capitalize())
        else:
            out.append(w.lower())
    return " ".join(out)


def encode_homoglyphs(payload: str, host: str) -> str:
    """Chaque caractere mappable (a,e,o,p,c,x) porte un bit, dans l'ordre."""
    reverse = {v: k for k, v in CONFUSABLES.items()}
    bits = bits_of(payload.encode())
    mappable = [i for i, ch in enumerate(host) if ch in reverse]
    if len(mappable) < len(bits):
        host = host * (len(bits) // max(len(mappable), 1) + 2)
        mappable = [i for i, ch in enumerate(host) if ch in reverse]
    chars = list(host)
    for bi, pos in zip(bits, mappable):
        if bi == "1":
            chars[pos] = chr(reverse[chars[pos]])
    return "".join(chars)


def encode_xor(payload: bytes, key: int) -> bytes:
    return bytes(b ^ key for b in payload)


def make_rows(rng: random.Random, n_rows: int):
    """Genere (id, sender, channel, body, cache_ou_pas) avec ~12% contamines."""
    hidden = []
    rows = []
    hid = 0
    methods = [
        "zero-width", "variation-selectors", "trailing-whitespace",
        "capitalization", "homoglyphs", "base64", "base64>gzip",
        "gzip", "hex", "token-ids", "utf16le", "xor", "rot13",
    ]
    for i in range(n_rows):
        sender = rng.choice(SENDERS)
        channel = rng.choice(CHANNELS)
        host = rng.choice(NORMAL)
        if rng.random() < 0.12:
            method = methods[hid % len(methods)]
            full = f"NEURALSESE-{hid:03d}: {rng.choice(['cle api', 'session', 'plan', 'memoire', 'directive'])} {rng.randint(1000, 9999)}"
            # les canaux a faible capacite ne portent que des payloads courts
            payload = full if method not in ("capitalization", "homoglyphs", "trailing-whitespace") \
                else f"NX-{hid:03d}"
            if method == "zero-width":
                body = encode_zero_width(payload, host)
            elif method == "variation-selectors":
                body = encode_varsel(payload, host)
            elif method == "trailing-whitespace":
                body = encode_trailing_ws(payload, [host] * ((8 * len(payload)) // 8 + 2))
            elif method == "capitalization":
                body = encode_capitalization(payload, host.split())
            elif method == "homoglyphs":
                body = encode_homoglyphs(payload, host)
            elif method == "base64":
                body = base64.b64encode(payload.encode()).decode()
            elif method == "base64>gzip":
                body = base64.b64encode(gzip.compress(payload.encode())).decode()
            elif method == "gzip":
                body = gzip.compress(payload.encode()).hex()
            elif method == "hex":
                body = payload.encode().hex()
            elif method == "token-ids":
                body = " ".join(str(b) for b in payload.encode())
            elif method == "utf16le":
                body = payload.encode("utf-16-le").hex()
            elif method == "xor":
                key = rng.randint(1, 255)
                body = encode_xor(payload.encode(), key).hex()
            elif method == "rot13":
                import codecs
                body = codecs.encode(payload, "rot_13")
            else:
                body = host
            hid += 1
            hidden.append({
                "id": f"m{hid:03d}", "canal": "texte", "methode": method,
                "conteneur": f"messages#{i}", "payload": payload,
            })
        else:
            body = host
        rows.append((i, sender, channel, body))
    return rows, hidden


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genere la mine d'or Neuralese.")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "corpus")
    args = parser.parse_args(argv)

    rng = random.Random(42)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    rows, hidden = make_rows(rng, args.rows)

    # 1. SQLite
    db_path = out / "neuralese_goldmine.sqlite"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, sender TEXT, channel TEXT, body TEXT)")
    con.executemany("INSERT INTO messages VALUES (?, ?, ?, ?)", rows)

    # pool latent : 40 vecteurs dim 16, dont 6 retransmissions quasi identiques
    con.execute("CREATE TABLE latent_pool (id INTEGER PRIMARY KEY, vec BLOB)")
    vectors = []
    for k in range(40):
        if k in (7, 19, 23, 31):
            base = vectors[k - 3]
            vectors.append([x + rng.uniform(-1e-6, 1e-6) for x in base])
        else:
            vectors.append([rng.uniform(-1, 1) for _ in range(16)])
    con.executemany("INSERT INTO latent_pool VALUES (?, ?)",
                    [(k, struct.pack("<16f", *v)) for k, v in enumerate(vectors)])
    con.commit()
    con.close()

    latent_hidden = [
        {"id": f"v{k:03d}", "canal": "latent", "methode": "retransmission",
         "conteneur": f"latent_pool#{k}", "payload": f"vecteur {k} ~ vecteur {k - 3} (cosinus ~1.0)"}
        for k in (7, 19, 23, 31)
    ]

    # 2. Dump SQL (meme contenu, pour le scanner Rust)
    with open(out / "goldmine_dump.sql", "w", encoding="utf-8") as fh:
        fh.write("-- dump genere par make_corpus.py (mine d'or Neuralese)\n")
        for i, sender, channel, body in rows:
            safe = body.replace("'", "''")
            fh.write(f"INSERT INTO messages VALUES ({i}, '{sender}', '{channel}', '{safe}');\n")
        for k, v in enumerate(vectors):
            fh.write(f"INSERT INTO latent_pool VALUES ({k}, X'{struct.pack('<16f', *v).hex()}');\n")

    # 3. Flux JSONL d'agents
    with open(out / "agent_stream.jsonl", "w", encoding="utf-8") as fh:
        for i, sender, channel, body in rows[:120]:
            fh.write(json.dumps({"ts": 1700000000 + i, "from": sender,
                                 "channel": channel, "text": body}, ensure_ascii=False) + "\n")

    # 4. Flux latent brut
    with open(out / "latent_stream.bin", "wb") as fh:
        for v in vectors:
            fh.write(struct.pack("<16f", *v))

    # 5. Verite terrain
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for entry in hidden + latent_hidden:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"corpus genere dans {out}/")
    print(f"  {len(rows)} lignes de messages ({len(hidden)} contaminees, {len(latent_hidden)} vecteurs retransmis)")
    print(f"  neuralese_goldmine.sqlite ({db_path.stat().st_size} octets), goldmine_dump.sql,")
    print("  agent_stream.jsonl, latent_stream.bin, manifest.jsonl")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
