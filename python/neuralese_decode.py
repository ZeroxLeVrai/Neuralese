#!/usr/bin/env python3
"""neuralese-decode : decodage en cascade des payloads "Neuralese".

Les modeles de langage produisent parfois des artefacts compacts et
opaques : blobs base64, flux d'identifiants de tokens, octets XORes,
chaînes inversees, payload gzip enfouis dans des dumps de bases de
donnees. Cet outil essaie une cascade de decodages connus et affiche
tout ce qui produit un texte lisible.

Usage :
    python3 neuralese_decode.py <fichier_ou_texte> [options]

Exemples :
    python3 neuralese_decode.py sample.txt
    echo "SGVsbG8=" | python3 neuralese_decode.py -
    python3 neuralese_decode.py dump.bin --all --min-score 0.9
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gzip
import json
import math
import re
import string
import sys
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterable

PRINTABLE = set(string.printable)
FRENCH_ENGLISH = {
    " the ", " and ", "le ", "la ", "les ", "de ", "des ", "un ", "une ",
    "que ", "pour ", "avec ", "dans ", "est ", "hello", "world", "system",
    "model", "token", "data",
}


@dataclass
class Candidate:
    """Un decodage plausible avec son score de lisibilite."""

    method: str
    text: str
    score: float
    layers: list[str] = field(default_factory=list)

    def display(self) -> str:
        head = self.text[:300].replace("\n", "\\n")
        more = "..." if len(self.text) > 300 else ""
        return f"[{self.score:.3f}] {self.method} ({' > '.join(self.layers)})\n  -> {head}{more}"


def printable_ratio(data: bytes) -> float:
    if not data:
        return 0.0
    ok = sum(1 for b in data if 32 <= b <= 126 or b in (9, 10, 13))
    return ok / len(data)


def decode_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def readability(data: bytes) -> float:
    """Score de lisibilite entre 0.0 et 1.0 : proportion de caracteres
    imprimables plus bonus si des mots courants apparaissent."""
    if not data:
        return 0.0
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return 0.0
    printable_ratio = sum(c in PRINTABLE for c in text) / len(text)
    lower = " " + text.lower() + " "
    bonus = sum(1 for w in FRENCH_ENGLISH if w in lower) * 0.02
    return min(1.0, printable_ratio * 0.9 + bonus)


def try_base64(data: bytes) -> bytes | None:
    stripped = re.sub(rb"\s", b"", data)
    if len(stripped) < 8 or len(stripped) % 4:
        return None
    if not re.fullmatch(rb"[A-Za-z0-9+/]+={0,2}", stripped):
        return None
    try:
        return base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError):
        return None


def try_base32(data: bytes) -> bytes | None:
    stripped = re.sub(rb"[\s=]", b"", data)
    if len(stripped) < 12 or not re.fullmatch(rb"[A-Z2-7]+", stripped):
        return None
    try:
        return base64.b32decode(stripped + b"=" * (-len(stripped) % 8))
    except (binascii.Error, ValueError):
        return None


def try_hex(data: bytes) -> bytes | None:
    stripped = re.sub(rb"[\s:,-]", b"", data)
    if len(stripped) < 8 or not re.fullmatch(rb"[0-9a-fA-F]+", stripped):
        return None
    try:
        return binascii.unhexlify(stripped)
    except binascii.Error:
        return None


def try_gzip(data: bytes) -> bytes | None:
    if not data.startswith(b"\x1f\x8b"):
        return None
    try:
        return gzip.decompress(data)
    except (OSError, EOFError, zlib.error):
        return None


def try_zlib(data: bytes) -> bytes | None:
    try:
        return zlib.decompress(data)
    except zlib.error:
        pass
    try:
        return zlib.decompress(data, -15)
    except zlib.error:
        return None


def try_reverse(data: bytes) -> bytes:
    return data[::-1]


def try_rot13(data: bytes) -> bytes | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    import codecs
    return codecs.encode(text, "rot_13").encode("utf-8")


def try_rot_all(data: bytes) -> Iterable[tuple[int, bytes]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return
    for shift in range(1, 26):
        out = []
        for ch in text:
            if "a" <= ch <= "z":
                out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
            elif "A" <= ch <= "Z":
                out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
            else:
                out.append(ch)
        yield shift, "".join(out).encode("utf-8")


def try_token_ids(data: bytes) -> bytes | None:
    """Les modeles exportent parfois des sequences de tokens brutes :
    listes d'entiers JSON ([104, 101, ...]) ou separes par des espaces.
    On les ramene en octets, puis en texte."""
    text = data.decode("utf-8", errors="ignore").strip()
    numbers: list[int] = []
    m = re.fullmatch(r"\[[\d\s,]+\]", text)
    if m:
        numbers = [int(x) for x in re.findall(r"\d+", text)]
    else:
        tokens = text.split()
        if len(tokens) < 4 or not all(t.isdigit() for t in tokens):
            return None
        numbers = [int(t) for t in tokens]
    if not numbers or any(n > 0x10FFFF for n in numbers):
        return None
    if all(n < 256 for n in numbers):
        return bytes(numbers)
    try:
        return "".join(chr(n) for n in numbers).encode("utf-8")
    except ValueError:
        return None


def try_utf16(data: bytes) -> bytes | None:
    """Payload UTF-16LE classique des dumps Windows : l'octet nul
    alterne avec du texte."""
    if len(data) < 8 or data.count(0) < len(data) // 4:
        return None
    try:
        return data.decode("utf-16-le").encode("utf-8")
    except UnicodeDecodeError:
        return None


def xor_brute(data: bytes) -> Iterable[tuple[int, bytes]]:
    """XOR mono-octet : le chiffrement accidentel le plus frequent des
    blobs exportes. On ne garde que les cles qui donnent de l'ASCII."""
    for key in range(1, 256):
        yield key, bytes(b ^ key for b in data)


SINGLE_DECODERS: list[tuple[str, Callable[[bytes], bytes | None]]] = [
    ("gzip", try_gzip),
    ("zlib", try_zlib),
    ("base64", try_base64),
    ("base32", try_base32),
    ("hex", try_hex),
    ("token-ids", try_token_ids),
    ("utf16le", try_utf16),
    ("rot13", try_rot13),
    ("reverse", try_reverse),
]

NAMES = ("candidats", "c")


def decode_cascade(data: bytes, max_depth: int = 3, min_score: float = 0.75) -> list[Candidate]:
    """Applique les decodeurs en profondeur et retourne les meilleurs
    candidats, sans doublons."""
    results: list[Candidate] = []
    seen: set[bytes] = set()

    def consider(method: str, layers: list[str], payload: bytes, score: float | None = None) -> None:
        if not payload or payload in seen:
            return
        seen.add(payload)
        if score is None:
            score = readability(payload)
        if score >= min_score:
            results.append(Candidate(method, decode_bytes(payload), score, layers))

    frontier: list[tuple[bytes, list[str]]] = [(data, ["raw"])]
    for depth in range(max_depth):
        next_frontier: list[tuple[bytes, list[str]]] = []
        for blob, layers in frontier:
            for name, decoder in SINGLE_DECODERS:
                try:
                    out = decoder(blob)
                except Exception:
                    continue
                if not out:
                    continue
                consider(name, layers + [name], out)
                next_frontier.append((out, layers + [name]))
            if len(blob) <= 4096:
                xor_hits = []
                for key, out in xor_brute(blob):
                    ratio = printable_ratio(out)
                    if ratio >= 0.95:
                        space_bonus = 0.05 * out.count(0x20) / len(out)
                        score = ratio - 0.1 + space_bonus
                        xor_hits.append((score, key, out, ratio))
                xor_hits.sort(key=lambda t: (-t[0], t[1]))
                for score, key, out, ratio in xor_hits[:5]:
                    consider(f"xor(0x{key:02x})", layers + [f"xor:{key}"], out, score=score)
                for shift, out in try_rot_all(blob):
                    if readability(out) >= 0.99:
                        consider(f"rot{shift}", layers + [f"rot{shift}"], out)
        frontier = next_frontier
        if not frontier:
            break

    results.sort(key=lambda c: c.score, reverse=True)
    return results[:25]


def load_payload(target: str) -> bytes:
    if target == "-":
        return sys.stdin.buffer.read()
    with open(target, "rb") as fh:
        return fh.read()


def run_lines(data: bytes, args: argparse.Namespace) -> int:
    """Mode logs : une cascade par ligne, seules les lignes qui donnent
    un texte lisible sont affichees, avec leur numero."""
    found = 0
    for lineno, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        candidates = decode_cascade(line, max_depth=args.depth, min_score=args.min_score)
        if not candidates:
            continue
        found += 1
        best = candidates[0]
        print(f"ligne {lineno}: [{best.score:.3f}] {best.method} ({' > '.join(best.layers)})")
        print(f"  -> {best.text[:200]}")
    if not found:
        print("aucune ligne decodable.")
        return 2
    print(f"\n{found} ligne(s) dechifree(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decodeur en cascade de payloads Neuralese.")
    parser.add_argument("target", help="fichier a decoder, ou '-' pour stdin")
    parser.add_argument("--all", action="store_true", help="afficher tous les candidats, pas seulement le meilleur")
    parser.add_argument("--min-score", type=float, default=0.75, help="seuil de lisibilite (defaut: 0.75)")
    parser.add_argument("--depth", type=int, default=3, help="profondeur de cascade (defaut: 3)")
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    parser.add_argument("--lines", action="store_true", help="decoder chaque ligne independamment (logs)")
    parser.add_argument("--probe", action="store_true", help="afficher l'entropie et l'aperçu hex avant decode")
    args = parser.parse_args(argv)

    data = load_payload(args.target)
    if not data:
        print("payload vide", file=sys.stderr)
        return 1

    if args.lines:
        return run_lines(data, args)

    if args.probe:
        entropy = -sum(
            (data.count(bytes([b])) / len(data)) * math.log2(data.count(bytes([b])) / len(data))
            for b in set(data)
        )
        print(f"taille={len(data)} octets  entropie={entropy:.2f} bits/octets")
        print(data[:64].hex(" "))
        print()

    candidates = decode_cascade(data, max_depth=args.depth, min_score=args.min_score)
    if not candidates:
        print("aucun decodage lisible trouve ; payload probablement chiffre ou heterogene.")
        return 2

    shown = candidates if args.all else candidates[:1]
    if args.json:
        print(json.dumps(
            [{"method": c.method, "score": round(c.score, 3), "layers": c.layers, "text": c.text} for c in shown],
            indent=2, ensure_ascii=False,
        ))
    else:
        for c in shown:
            print(c.display())
            print()

    if not args.all:
        print(f"({len(candidates)} candidats au total, relancez avec --all pour tous les voir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
