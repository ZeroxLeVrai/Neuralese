"""Smoke CI du module latent : pipeline complet avec modele factice deterministe.
Aucun telechargement, aucun torch reel requis : remplace torch/transformers par
des stubs avant import. Fail-closed : tout echec = exit 1.
Usage : python latent/ci_smoke.py
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NL, DIM, SEQ = 8, 32, 12

STUB = f'''
import sys, types, contextlib, numpy as np
torch = types.ModuleType("torch"); torch.float32 = np.dtype("float32")
torch.no_grad = contextlib.nullcontext
torch.stack = np.stack
sys.modules["torch"] = torch
tr = types.ModuleType("transformers")
class Arr:
    def __init__(self, v): self.v = v
    def __getitem__(self, i): return Arr(self.v[i])
    def mean(self, dim=0): return Arr(self.v.mean(axis=dim))
class M:
    config = types.SimpleNamespace(num_hidden_layers={NL}-1)
    def eval(self): return self
    def __call__(self, **kw):
        ids = kw["input_ids"]
        seeds = ids.sum(axis=1)
        B = ids.shape[0]
        base = np.zeros((B, 8, {SEQ}, {DIM}), dtype="float32")
        for b in range(B):
            seed = int(seeds[b])
            rng = np.random.default_rng(seed)
            theme = seed % 5
            base[b] = rng.normal(scale=0.3, size=(8, {SEQ}, {DIM}))
            base[b] += 2.0 * np.eye({DIM}, dtype="float32")[theme]
        return types.SimpleNamespace(hidden_states=[Arr(base[:, i]) for i in range(8)])
class T:
    def __call__(self, t, **kw):
        if isinstance(t, list):
            return {{"input_ids": np.array([[abs(hash(x)) % 999 + 1] * {SEQ} for x in t]),
                    "attention_mask": np.ones((len(t), {SEQ}), dtype="int64")}}
        return {{"input_ids": np.array([[abs(hash(t)) % 999 + 1] * {SEQ}]),
                "attention_mask": np.ones((1, {SEQ}), dtype="int64")}}
tr.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda n: T())
tr.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda n, **kw: M())
sys.modules["transformers"] = tr
'''


def main() -> int:
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "latent"))
    for f in os.listdir(HERE):
        if f.endswith((".py", ".json")):
            shutil.copy(os.path.join(HERE, f), os.path.join(tmp, "latent", f))
    cfg = json.load(open(os.path.join(HERE, "config.json")))
    cfg.update({"model": "stub/stub", "fallback_model": None,
                "corpus_shards": 2, "pairs_per_shard": 64,
                "out_dir": os.path.join(tmp, "runs")})
    json.dump(cfg, open(os.path.join(tmp, "latent", "config.json"), "w"))
    with open(os.path.join(tmp, "latent", "_stub.py"), "w") as fh:
        fh.write(STUB)

    def run(script):
        code = (f"import sys; sys.path.insert(0, {tmp!r} + '/latent'); "
                f"import _stub; import {script}; sys.exit({script}.main())")
        return subprocess.run([sys.executable, "-c", code], cwd=tmp,
                              capture_output=True, text=True)

    checks, fail = [], False
    for script in ("corpus", "probe", "eval"):
        r = run(script)
        ok = r.returncode == 0
        fail |= not ok
        checks.append(f"[{'OK' if ok else 'FAIL'}] {script}: "
                      + (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]))
        if not ok:
            print("\n".join(checks))
            return 1
    r = run("corpus")
    resume_ok = "deja complet" in r.stdout
    fail |= not resume_ok
    checks.append(f"[{'OK' if resume_ok else 'FAIL'}] reprise: relancer corpus ne refait rien")

    report = open(os.path.join(tmp, "runs", "report.md")).read()
    best_ok = "Meilleure couche" in report
    fail |= not best_ok
    checks.append(f"[{'OK' if best_ok else 'FAIL'}] report.md contient la meilleure couche")

    print("\n".join(checks))
    print("SMOKE", "FAIL" if fail else "OK")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
