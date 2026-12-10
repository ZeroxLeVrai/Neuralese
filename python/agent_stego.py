#!/usr/bin/env python3
"""agent_stego : detection et decodage des canaux caches des agents IA.

Les agents IA cachent des donnees dans du texte apparemment normal
(steganographie structurelle). Cas documentes publiquement :

- Zero-width chars (U+200B/200C/200D, U+2063, U+FEFF) : GlassWorm (2025,
  canal covert entre agents npm, 35 800 installations)
- Unicode variation selectors (U+FE00-FE0F, U+E0100-E01EF) : CVE-2025-59145
  "CamoLeak" (CVSS 9.6) — le payload traverse les DLP sans alerte
- Trailing whitespace (espaces/tabs en fin de ligne) : affaire Claude Code
  sur HackerOne (severite 9.3-9.4)
- Homoglyphes cyrilliques (U+0430 vs Latin 'a'...) : arXiv:2412.11043
- Pattern de capitalisation : 1 bit par mot

Deux modes :
    python3 agent_stego.py <fichier>          # decode tous les canaux
    python3 agent_stego.py <fichier> --scan   # inventorie sans decoder
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass, field

ZERO_WIDTH = {
    0x200B: "ZWSP",
    0x200C: "ZWNJ",
    0x200D: "ZWJ",
    0x2063: "INVISIBLE-SEP",
    0xFEFF: "BOM/ZWNBSP",
}
# bits : ZWSP=0, ZWNJ=1 ; ZWJ / 2063 / FEFF = separateurs ignores
ZW_BIT = {0x200B: 0, 0x200C: 1}

# homoglyphes cyrilliques -> latin, les confusables les plus courants
CONFUSABLES = {
    0x0430: "a", 0x0435: "e", 0x043E: "o", 0x0440: "p", 0x0441: "c",
    0x0445: "x", 0x0443: "y", 0x0456: "i", 0x0455: "s", 0x0458: "j",
    0x0471: "g", 0x04BB: "h", 0x04CF: "l", 0x0501: "d", 0x051D: "q",
    0x03BF: "o", 0x03B1: "a", 0x03B5: "e", 0x03C1: "p", 0x03C5: "u",
    0x03BD: "v", 0x03BA: "k",
}


@dataclass
class Channel:
    """Un canal steganographique detecte dans un texte."""

    name: str
    capacity_bits: int
    decoded: str | None = None
    detail: str = ""
    references: list[str] = field(default_factory=list)
    normalized: str | None = None


def bits_to_text(bits: list[int]) -> str | None:
    if len(bits) < 8:
        return None
    out = bytearray()
    for i in range(0, len(bits) - len(bits) % 8, 8):
        byte = 0
        for b in bits[i:i + 8]:
            byte = (byte << 1) | b
        out.append(byte)
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1")


def decode_zero_width(text: str) -> Channel:
    counts = {ZERO_WIDTH[c]: text.count(chr(c)) for c in ZERO_WIDTH if chr(c) in text}
    total = sum(counts.values())
    channel = Channel(
        name="zero-width",
        capacity_bits=sum(text.count(chr(c)) for c in ZW_BIT),
        references=["GlassWorm (npm, 2025)"],
        detail=", ".join(f"{k}:{v}" for k, v in counts.items()),
    )
    bits = [ZW_BIT[ord(c)] for c in text if ord(c) in ZW_BIT]
    if bits:
        channel.decoded = bits_to_text(bits)
    return channel


def _vs_value(c: str) -> int | None:
    cp = ord(c)
    if 0xFE00 <= cp <= 0xFE0F:
        return cp - 0xFE00
    if 0xE0100 <= cp <= 0xE01EF:
        return cp - 0xE0100 + 16
    return None


def decode_variation_selectors(text: str) -> Channel:
    values = [v for v in (_vs_value(c) for c in text) if v is not None]
    channel = Channel(
        name="variation-selectors",
        capacity_bits=len(values) * 4,
        references=["CVE-2025-59145 CamoLeak"],
        detail=f"{len(values)} variation selectors",
    )
    if not values:
        return channel
    if all(v < 16 for v in values):
        bits = []
        for v in values:
            bits.extend([(v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1])
        channel.decoded = bits_to_text(bits)
    else:
        out = bytearray()
        for v in values:
            if v < 16:
                out.append(v)
            else:
                out.append(v - 16)
        try:
            channel.decoded = out.decode("utf-8")
        except UnicodeDecodeError:
            channel.decoded = out.decode("latin-1")
    return channel


def decode_trailing_whitespace(text: str) -> Channel:
    bits: list[int] = []
    lines = text.split("\n")
    used_lines = 0
    for line in lines:
        stripped = line.rstrip(" \t")
        trail = line[len(stripped):]
        if trail:
            used_lines += 1
        for ch in trail:
            bits.append(1 if ch == "\t" else 0)
    return Channel(
        name="trailing-whitespace",
        capacity_bits=len(bits),
        decoded=bits_to_text(bits) if bits else None,
        references=["Claude Code / HackerOne (2025)"],
        detail=f"{used_lines} lignes avec whitespace terminal",
    )


def decode_capitalization(text: str) -> Channel:
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    bits = [1 if w[0].isupper() else 0 for w in words]
    return Channel(
        name="capitalization",
        capacity_bits=len(bits),
        decoded=bits_to_text(bits) if len(bits) >= 16 else None,
        references=["StegoAttack (arXiv:2603.08104)"],
        detail=f"{len(words)} mots",
    )


def decode_homoglyphs(text: str) -> Channel:
    """Seuls les caracteres mappables (latin confusable ou cyrillique)
    portent un bit, dans l'ordre d'apparition : un texte sans aucune
    substitution a une capacite nulle."""
    latin_mappable = set(CONFUSABLES.values())
    mapped = [c for c in text if ord(c) in CONFUSABLES or c in latin_mappable]
    subs = sum(1 for c in mapped if ord(c) in CONFUSABLES)
    normalized = text
    for cp, latin in CONFUSABLES.items():
        normalized = normalized.replace(chr(cp), latin)
    bits = [1 if ord(c) in CONFUSABLES else 0 for c in mapped]
    return Channel(
        name="homoglyphs",
        capacity_bits=subs,
        decoded=bits_to_text(bits) if subs >= 8 else None,
        normalized=normalized,
        references=["arXiv:2412.11043"],
        detail=f"{subs} substitutions sur {len(mapped)} caracteres mappables",
    )


DECODERS = [
    decode_zero_width,
    decode_variation_selectors,
    decode_trailing_whitespace,
    decode_capitalization,
    decode_homoglyphs,
]


MIN_CAPACITY = {
    "zero-width": 8,
    "variation-selectors": 8,
    "trailing-whitespace": 8,
    "capitalization": 16,
    "homoglyphs": 8,
}


def analyze(text: str) -> list[Channel]:
    channels = []
    for decoder in DECODERS:
        channel = decoder(text)
        if channel.capacity_bits >= MIN_CAPACITY.get(channel.name, 8):
            channels.append(channel)
    return channels


def format_payload(text: str | None) -> str:
    """Affiche le payload en hex s'il n'est pas principalement imprimable."""
    if text is None:
        return "(non decode)"
    printable = sum(c.isprintable() for c in text) / max(len(text), 1)
    if printable >= 0.9:
        return repr(text[:300])
    raw = text.encode("latin-1", errors="replace")
    return f"(binaire, hex) {raw[:48].hex(' ')}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detection/decodage des canaux caches d'agents IA.")
    parser.add_argument("target", help="fichier texte a analyser, '-' pour stdin")
    parser.add_argument("--scan", action="store_true", help="inventorier les canaux sans decoder")
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args(argv)

    data = sys.stdin.buffer.read() if args.target == "-" else open(args.target, "rb").read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")

    channels = analyze(text)
    if not channels:
        print("aucun canal cache detecte : texte propre (ou canal non couvert :")
        print("synonymes, arithmetic coding sur tokens, cf. docs/research.md).")
        return 2

    if args.json:
        print(json.dumps(
            [{"name": c.name, "capacity_bits": c.capacity_bits, "detail": c.detail,
              "decoded": c.decoded, "references": c.references} for c in channels],
            indent=2, ensure_ascii=False,
        ))
        return 0

    for c in channels:
        print(f"canal: {c.name}  capacite: {c.capacity_bits} bits  ({c.detail})")
        if c.references:
            print(f"  refs: {'; '.join(c.references)}")
        if c.decoded and not args.scan:
            print(f"  payload decode: {format_payload(c.decoded)}")
        print()
    if args.scan:
        print("(mode scan : relancez sans --scan pour tenter le decodage)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
