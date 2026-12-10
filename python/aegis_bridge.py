#!/usr/bin/env python3
"""aegis_bridge : pont entre le toolkit Neuralese et Aegis-bv 0.1.0.

Aegis-bv (ZeroxLeVrai/Aegis-bv) est un superoptimiseur bitvector
certifie Lean 4. Ce pont soumet les noyaux de decodage du toolkit
(`aegis/specs/neuralese_kernels.ll`) a Aegis-bv et rapporte, bloc par
bloc, si un programme equivalent moins cher a ete certifie.

Semantique fail-closed heritee d'Aegis-bv :
- FAILED ici signifie generalement « pas de gain certifie trouve » —
  localement, sans Lean 4, aucune livraison n'est possible meme quand
  Bitwuzla prouve l'equivalence (le juge Lean 4 fait foi) ;
- la certification complete se fait dans la CI GitHub via
  .github/workflows/aegis.yml (action ZeroxLeVrai/Aegis-bv@main).

Usage :
    python3 python/aegis_bridge.py                    # noyaux du depot
    python3 python/aegis_bridge.py --profile max      # eco|balanced|max|extreme
    python3 python/aegis_bridge.py --spec mon_fichier.ll
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

BLOCK_RE = re.compile(
    r"▶\s+(?P<block>\S+)\s+spec=(?P<spec>\d+)\s+→\s+(?P<status>\w+)(?:\s+coût=(?P<cost>\S+))?"
)

DEFAULT_SPEC = Path(__file__).resolve().parent.parent / "aegis" / "specs" / "neuralese_kernels.ll"


def kernel_names(spec_path: Path) -> dict[str, str]:
    """Mappe les noms de blocs aegis (blk_<fonction>_0) vers les fonctions
    declarees dans le fichier de specs."""
    text = spec_path.read_text(encoding="utf-8")
    return {
        f"blk_{m.group(1).lstrip('@')}_0": m.group(1).lstrip("@")
        for m in re.finditer(r"define i64 (@[\w]+)", text)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pont Aegis-bv pour les noyaux Neuralese.")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="fichier .ll de specs")
    parser.add_argument("--profile", choices=["eco", "balanced", "max", "extreme"], default="eco")
    parser.add_argument("--max-cost", default="8")
    parser.add_argument("--aegis-bin", default="aegis-bv", help="chemin du binaire aegis-bv")
    args = parser.parse_args(argv)

    if not args.spec.exists():
        print(f"specs introuvables : {args.spec}")
        return 2
    if shutil.which(args.aegis_bin) is None and "/" not in args.aegis_bin:
        print("aegis-bv introuvable. Installation :")
        print("  git clone https://github.com/ZeroxLeVrai/Aegis-bv && pip install ./Aegis-bv")
        print("(optionnel pour la preuve SMT : pip install bitwuzla==0.11.1)")
        return 2

    proc = subprocess.run(
        [args.aegis_bin, "--scan-file", str(args.spec),
         "--profile", args.profile, "--max-cost", args.max_cost],
        capture_output=True, text=True, timeout=3600,
    )
    output = proc.stdout + proc.stderr
    names = kernel_names(args.spec)

    rows = []
    for m in BLOCK_RE.finditer(output):
        func = names.get(m.group("block"), m.group("block"))
        rows.append((func, int(m.group("spec")), m.group("status"), m.group("cost")))

    if not rows:
        print("aucun bloc rapporte par aegis-bv. Sortie brute :")
        print(output[-2000:])
        return 3

    print(f"specs : {args.spec.name}  profil : {args.profile}")
    print(f"{'noyau':<16} {'cout spec':>9}  {'statut':<10} cout certifie")
    gains = 0
    for func, spec_cost, status, cost in rows:
        certified = cost if cost not in (None, "None") else "-"
        if cost not in (None, "None") and int(cost) < spec_cost:
            gains += 1
        print(f"{func:<16} {spec_cost:>9}  {status:<10} {certified}")

    print()
    if gains:
        print(f"{gains} noyau(x) avec un programme certifie moins cher — "
              "recuperez l'IR optimise dans la CI (workflow aegis-certify).")
    else:
        print("aucun gain certifie localement.")
        print("Rappel fail-closed : sans Lean 4, Aegis ne livre rien meme si")
        print("Bitwuzla prouve l'equivalence — la certification complete tourne")
        print("dans la CI via .github/workflows/aegis.yml (ZeroxLeVrai/Aegis-bv@main).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
