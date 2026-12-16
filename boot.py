#!/usr/bin/env python3
"""Amorce Neuralese (decodeur de latents) — UNE seule commande Colab :

    !curl -fsSL -o /tmp/boot.py https://raw.githubusercontent.com/ZeroxLeVrai/Neuralese/main/boot.py && python /tmp/boot.py

Fait tout : recupere le depot, installe les dependances manquantes, lance
corpus -> probe -> eval, puis affiche le rapport. Fonctionne aussi hors
Colab (n'importe quel Linux avec python3 + git).

Variables : NEURALESE_REPO / NEURALESE_DIR / NEURALESE_BRANCH.
GPU Colab : Executer > Modifier le type d'execution > T4 (optionnel mais
plus rapide). Gemma-3-270m est gate ; sans jeton HF, repli automatique
sur EleutherAI/pythia-70m (aucune action requise). Pour gemma, definir
HF_TOKEN (ou Colab > Secrets) puis relancer.
"""
import importlib.util
import os
import subprocess
import sys

REPO = os.environ.get("NEURALESE_REPO", "ZeroxLeVrai/Neuralese")
DIR = os.path.expanduser(os.environ.get("NEURALESE_DIR", "~/Neuralese"))
BRANCH = os.environ.get("NEURALESE_BRANCH", "main")

BANNER = " Neuralese — decodeur de vecteurs latents · amorce tout-en-un"


def run(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd).returncode


def fetch_repo():
    if os.path.isdir(os.path.join(DIR, "latent")):
        print(f"  depot deja present : {DIR} — mise a jour")
        code = run(["git", "-C", DIR, "pull", "--ff-only"])
        if code != 0:
            print("  ! mise a jour impossible — on continue avec la version locale")
        return True
    parent = os.path.dirname(DIR)
    os.makedirs(parent, exist_ok=True)
    code = run(["git", "clone", "--depth", "1", "-b", BRANCH,
                f"https://github.com/{REPO}.git", DIR])
    if code != 0:
        print(f"  ✗ clone impossible (code {code})")
        return False
    return True


def missing(pkgs):
    out = []
    for pkg, mod in pkgs:
        if importlib.util.find_spec(mod) is None:
            out.append(pkg)
    return out


def install_deps():
    needed = missing([("numpy", "numpy"), ("torch", "torch"),
                      ("transformers", "transformers"),
                      ("safetensors", "safetensors"),
                      ("huggingface_hub", "huggingface_hub")])
    if not needed:
        print("  dependances deja presentes")
        return True
    print(f"  installation : {' '.join(needed)}")
    return run([sys.executable, "-m", "pip", "install", "-q", *needed]) == 0


def stage(name, script, cwd):
    print(f"\n── {name} ─────────────────────────────────────")
    code = run([sys.executable, script], cwd=cwd)
    if code != 0:
        print(f"  ✗ {name} a echoue (code {code}) — pipeline interrompu.")
        print("  Les shards deja ecrits restent valides : relancer boot.py reprend.")
        return False
    return True


def main() -> int:
    print("╔" + "═" * 60 + "╗")
    print("║" + BANNER.ljust(61)[:61] + "║")
    print("╚" + "═" * 60 + "╝")
    try:
        import google.colab  # noqa: F401
        in_colab = True
    except ImportError:
        in_colab = False
    if in_colab:
        print("  Colab detecte — GPU conseille : Executer > Modifier le type")
        print("  d'execution > T4 GPU (sinon CPU, plus lent mais fonctionne).")

    print("\n[1/4] depot")
    if not fetch_repo():
        return 1

    print("\n[2/4] dependances")
    if not install_deps():
        return 1

    print("\n[3/4] pipeline (corpus -> probe -> eval)")
    for name, script in (("corpus", "latent/corpus.py"),
                         ("probe", "latent/probe.py"),
                         ("eval", "latent/eval.py")):
        if not stage(name, script, DIR):
            return 1

    print("\n[4/4] rapport")
    report = os.path.join(DIR, "latent", "runs", "report.md")
    if os.path.isfile(report):
        with open(report, encoding="utf-8") as fh:
            print(fh.read())
    else:
        print(f"  ✗ rapport absent : {report}")
        return 1

    print("Suite possible :")
    print(f"  python latent/logit_lens.py \"le serveur plante\"   (lens couche par couche)")
    print(f"  python latent/invert.py latent/runs/corpus/shard_000.npz")
    print(f"  python latent/bench.py --report   (NeuraleseBench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
