"""Inversion complete : vecteur latent -> texte francais (style vec2text).
Optimise une sequence de tokens pour que la representation moyenne-pool du
modele se rapproche du vecteur cible. Contrairement a invert.py (retrieval
dans le corpus), cette version peut decoder des vecteurs jamais vus.

Sources de vecteur acceptees :
  --payload <base64>   payload Neuralese (decode puis encode en latent)
  --text "..."         aller-retour : texte -> vecteur -> texte (auto-test)
  vecteur.npy/.npz     fichier (pooled (n_layers, dim) ou vecteur (dim,))

Statuts honnetes : DECODE (cos >= seuil), APPROCHE, PARTIEL. Jamais d'invention.
Usage :
  python latent/invert2.py --payload "SGVsbG8gTmV1cmFsZXNlLCBsYW5nYWdlIGRlcyBJQTA="
  python latent/invert2.py --text "il pleut sur la ville"
"""
import argparse
import base64
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_neur import load_config, load_model, model_device, move_batch  # noqa: E402


def target_from_args(args, tok, model, device, layer, corpus_dir):
    """Construit le vecteur cible et, si possible, une amorce de tokens."""
    import torch

    def encode(text):
        ids = move_batch(tok(text, return_tensors="pt", truncation=True,
                             max_length=48), device)
        with torch.no_grad():
            hs = model(**ids).hidden_states
        return hs[layer][0].mean(dim=0).float().detach().cpu().numpy()

    if args.payload:
        text = base64.b64decode(args.payload).decode("utf-8", "replace")
        print(f"payload decode : {text!r}")
        return encode(text), None
    if args.text:
        return encode(args.text), None
    vec = np.load(args.vector)
    if vec.ndim == 2:
        vec = vec[min(layer, vec.shape[0] - 1)]
    return np.asarray(vec, dtype=np.float32), None


def corpus_stats(corpus_dir, layer):
    """Moyenne du corpus a la couche cible (centre l'espace) + textes pour l'amorce."""
    if not os.path.isdir(corpus_dir):
        return None, []
    shards = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz"))
    if not shards:
        return None, []
    pooled, texts = [], []
    for f in shards:
        z = np.load(os.path.join(corpus_dir, f))
        pooled.append(z["pooled"][:, min(layer, z["pooled"].shape[1] - 1), :])
        texts.extend(t for t in z["texts"])
    P = np.concatenate(pooled)
    return P.mean(axis=0), texts


NEUTRAL = [
    "le temps passe vite dans cette ville",
    "une maison au bord de la riviere",
    "les enfants jouent dans le jardin",
    "il travaille toute la nuit sur ce projet",
    "le train arrive enfin a la gare",
    "elle chante une vieille chanson",
    "la mer est calme ce matin",
    "un livre ouvert sur la table",
    "les oiseaux quittent le toit",
    "la lumiere du soir entre par la fenetre",
    "il range ses outils dans le garage",
    "le marche du samedi est plein de monde",
    "une longue route descend vers le port",
    "le chat dort pres du feu",
    "elles preparent le repas du soir",
    "la montagne se couvre de neige",
    "il repare la vieille voiture",
    "les feuilles tombent dans le vent",
    "le telephone sonne sans arret",
    "une tasse de cafe fume sur le bureau",
    "les tourists visitent le vieux quartier",
    "la porte grince a chaque passage",
    "il note ses idees sur un carnet",
    "le jardin a besoin de pluie",
]


def onthefly_mean(tok, model, device, layer):
    """Centre de reference quand le corpus est absent (sinon cos trivial).
    Renvoie (centre, vecteurs des phrases neutres) — ces vecteurs servent
    aussi d'amorce retrieval."""
    import torch

    vs = []
    with torch.no_grad():
        for t in NEUTRAL:
            ids = move_batch(tok(t, return_tensors="pt", truncation=True,
                                 max_length=48), device)
            hs = model(**ids).hidden_states
            vs.append(hs[layer][0].mean(dim=0).float().cpu().numpy())
    V = np.stack(vs)
    return V.mean(axis=0), V


def optimize(tok, model, device, target, layer, steps, n_tokens, tau0,
             mean, seed_tokens, vocab_ids, restarts=4):
    """Gumbel-softmax straight-through sur les one-hot de tokens.
    `restarts` candidats optimises en parallele dans un seul batch : meme
    temps par pas, exploration multi-departs."""
    import torch
    import torch.nn.functional as F

    tgt = torch.tensor(target, dtype=torch.float32, device=device)
    if mean is not None:
        tgt = tgt - torch.tensor(mean, dtype=torch.float32, device=device)
    E = model.get_input_embeddings().weight.detach()
    n = max(len(seed_tokens) if seed_tokens else 0, n_tokens)
    ids0 = [int(t) for t in (seed_tokens if seed_tokens else vocab_ids[:n])]
    ids0 = (ids0 + list(vocab_ids) * 10)[:n]

    R = max(1, int(restarts))
    logits = torch.zeros((R, n, E.shape[0]), device=device, requires_grad=True)
    with torch.no_grad():
        bias = E[torch.tensor(ids0, device=device)] @ E.T  # amorce : tokens voisins
        logits.copy_(4.0 * bias[None])
    lr0, best = 0.4, (None, -2.0)
    opt = torch.optim.Adam([logits], lr=lr0)
    att = torch.ones((R, n), dtype=torch.long, device=device)
    pos = torch.arange(n, device=device)[None].expand(R, n)

    def forward(emb):
        return model(inputs_embeds=emb, attention_mask=att,
                     position_ids=pos, output_hidden_states=True).hidden_states

    def eval_best():
        with torch.no_grad():
            ids = logits.argmax(dim=-1)  # (R, n)
            pb = forward(E[ids])[layer].mean(dim=1).float()
            if mean is not None:
                pb = pb - torch.tensor(mean, dtype=torch.float32, device=device)
            cos = F.cosine_similarity(pb, tgt[None].expand(R, -1), dim=-1)
            j = int(cos.argmax())
            return tok.decode(ids[j].tolist()).strip(), float(cos[j])

    cycle = max(60, steps // 4)
    for step in range(steps):
        t_in_cycle = step % cycle
        for g in opt.param_groups:
            g["lr"] = lr0 * (1 - 0.7 * t_in_cycle / cycle)
        if t_in_cycle == 0 and step > 0:
            with torch.no_grad():
                logits.add_(0.5 * torch.randn_like(logits))
        tau = max(0.3, tau0 * (1 - t_in_cycle / cycle))
        hard = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)  # (R, n, V)
        hs = forward(hard.to(E.dtype) @ E)
        pooled = hs[layer].mean(dim=1).float()  # (R, dim)
        if mean is not None:
            pooled = pooled - torch.tensor(mean, dtype=torch.float32, device=device)
        loss = (1 - F.cosine_similarity(pooled, tgt[None].expand(R, -1), dim=-1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 25 == 0 or step == steps - 1:
            cand = eval_best()
            if cand[1] > best[1]:
                best = cand
        if step % 50 == 0 or step == steps - 1:
            print(f"  pas {step:3d}  cos {best[1]:.3f}  {best[0]!r}")
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", help="payload Neuralese base64")
    ap.add_argument("--text", help="texte : aller-retour vecteur -> texte")
    ap.add_argument("--vector", help="fichier .npy/.npz du vecteur cible")
    ap.add_argument("--layer", type=int, default=None,
                    help="couche cible (defaut : meilleure du rapport)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--restarts", type=int, default=4,
                    help="candidats optimises en parallele (batch GPU)")
    args = ap.parse_args()
    if not (args.payload or args.text or args.vector):
        ap.error("une source requise : --payload, --text ou --vector")

    cfg = load_config()
    runs = os.path.join(os.path.dirname(HERE), cfg["out_dir"])
    layer = args.layer
    if layer is None:
        try:
            probes = np.load(os.path.join(runs, "probes.npz"))
            layer = int(np.argmax(probes["cosines"]))
        except Exception:
            layer = -1
    tok, model, name = load_model(cfg)
    device = model_device(model)
    if layer < 0:
        layer = model.config.num_hidden_layers
    print(f"couche cible : {layer}")
    import torch
    with torch.no_grad():
        vocab_ids = tok.encode(
            "le la il elle un une de du et dans sur avec pour je nous il "
            "pleut pluie soleil vent temps jour nuit maison ville eau feu "
            "serveur code donnees reseau train gare avion medecin pain")
        vocab_ids = [t for t in vocab_ids if t >= 0][:64]

    target, seed_tokens = target_from_args(args, tok, model, device, layer,
                                           os.path.join(runs, "corpus"))
    mean, texts = corpus_stats(os.path.join(runs, "corpus"), layer)
    neutral_vecs = None
    if mean is None:
        mean, neutral_vecs = onthefly_mean(tok, model, device, layer)
        print("corpus absent : centre de reference calcule a la volee")
    if seed_tokens is None:
        from numpy.linalg import norm
        if texts:
            cvecs, cand = _corpus_vecs(runs, layer), texts
        elif neutral_vecs is not None:
            cvecs, cand = neutral_vecs, NEUTRAL
        else:
            cvecs, cand = [], []
        if len(cvecs):
            t0 = target - mean
            sims = [(float(t @ t0 / (norm(t) * norm(t0) + 1e-9)), str(txt))
                    for t, txt in zip(cvecs, cand)]
            seed_tokens = tok.encode(max(sims)[1])[:24]
            print(f"amorce retrieval : {max(sims)[1]!r}")

    n_tok = max(len(seed_tokens) if seed_tokens else 0, args.tokens)
    print(f"inversion : {args.steps} pas, {n_tok} tokens x {args.restarts} candidats")
    text, cos = optimize(tok, model, device, target, layer, args.steps,
                         args.tokens, 2.0, mean, seed_tokens, vocab_ids,
                         restarts=args.restarts)
    verdict = "DECODE" if cos >= 0.95 else ("APPROCHE" if cos >= 0.8 else "PARTIEL")
    print(f"\n[{verdict}] cos {cos:.3f}")
    print(f"traduction : {text!r}")
    return 0


def _corpus_vecs(runs, layer):
    corpus_dir = os.path.join(runs, "corpus")
    out = []
    for f in sorted(f for f in os.listdir(corpus_dir) if f.endswith(".npz")):
        z = np.load(os.path.join(corpus_dir, f))
        out.extend(z["pooled"][:, min(layer, z["pooled"].shape[1] - 1), :])
    return out


if __name__ == "__main__":
    sys.exit(main())
