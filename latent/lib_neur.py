"""Bibliotheque partagee du module latent : config, corpus de themes, modele."""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

THEMES = {
    "meteo": [
        "il pleut fortement sur la ville aujourd'hui",
        "le ciel est couvert et l'air est humide",
        "un orage violent eclate en fin de journee",
        "la neige tombe depuis ce matin sans s'arreter",
        "le vent souffle tres fort sur la cote",
        "apres la pluie vient un beau soleil",
        "la canicule frappe la region cette semaine",
        "le brouillard couvre la vallee entiere",
    ],
    "cuisine": [
        "je prepare une soupe de legumes maison",
        "le pain sort du four et sent tres bon",
        "elle assaisonne la sauce avec des herbes fraiches",
        "on fait griller le poisson au barbecue",
        "la recette demande du beurre et de l'ail",
        "le gateau au chocolat cuit pendant trente minutes",
        "il fait bouillir l'eau pour les pates",
        "un bon repas se partage entre amis",
    ],
    "voyage": [
        "le train part de la gare a sept heures",
        "nous prenons l'avion pour Lisbonne demain",
        "l'hotel donne sur une place calme",
        "la valise contient des vetements d'ete",
        "ils visitent le vieux port a pied",
        "le passeport est dans le sac a dos",
        "une croisiere traverse la mer pendant une semaine",
        "la carte indique un chemin vers la montagne",
    ],
    "informatique": [
        "le serveur plante a chaque requete http",
        "je compile le programme avec gcc",
        "un bug de memoire corrompt la base de donnees",
        "le reseau local fonctionne a nouveau",
        "elle debogue le code python toute la nuit",
        "les fichiers sont chiffres avec une cle",
        "le processeur chauffe pendant le rendu",
        "il installe linux sur le vieux pc",
    ],
    "sante": [
        "le medecin prescrit un antibiotique",
        "il faut dormir huit heures par nuit",
        "la marche quotidienne ameliore le coeur",
        "elle boit beaucoup d'eau apres le sport",
        "la fievre tombe au bout de deux jours",
        "une alimentation equastre garde la forme",
        "le vaccin protege contre la grippe",
        "il arrete de fumer pour ses poumons",
    ],
}

SLOTS = ["", " ce matin", " hier soir", " chaque jour", " sans pause", " encore une fois"]


def build_sentences(count: int, seed: int = 1234):
    """Sentences thematiques deterministes : `count` paires au total, tous themes."""
    rng = random.Random(seed)
    names = list(THEMES)
    items = []
    for i in range(count):
        theme = names[i % len(names)]
        base = THEMES[theme]
        sentence = base[(i // len(names)) % len(base)] + rng.choice(SLOTS)
        items.append((theme, sentence))
    rng.shuffle(items)
    return items


def load_config():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    for key, env in (("model", "NEURALESE_MODEL"),
                     ("corpus_shards", "NEURALESE_SHARDS"),
                     ("pairs_per_shard", "NEURALESE_PAIRS"),
                     ("dtype", "NEURALESE_DTYPE")):
        if os.environ.get(env):
            val = os.environ[env]
            cfg[key] = int(val) if key in ("corpus_shards", "pairs_per_shard") else val
    return cfg


def model_device(model):
    """Device du modele ; repli CPU pour les stubs sans parametres."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return "cpu"


def move_batch(batch, device):
    """Deplace les tenseurs du batch si possible (les numpy restent tels quels)."""
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def load_model(cfg):
    """Charge le modele configure, avec repli sur un modele non-gate."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def _cuda_ok():
        cuda = getattr(torch, "cuda", None)
        return bool(cuda and cuda.is_available())

    want = cfg.get("device", "cpu")
    if want == "auto":
        want = "cuda" if _cuda_ok() else "cpu"
    device = want if want.startswith("cuda") and _cuda_ok() else "cpu"

    last_err = None
    dtype_name = str(cfg.get("dtype", "float32"))
    dtype = getattr(torch, dtype_name, torch.float32)
    for name in (cfg["model"], cfg.get("fallback_model")):
        if not name:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=dtype, output_hidden_states=True
            )
            model.eval()
            if device != "cpu":
                model = model.to(device)
            print(f"modele charge : {name} (device: {device})")
            return tok, model, name
        except Exception as err:  # gated, absent du cache, reseau down...
            last_err = err
            print(f"[repli] {name} indisponible ({type(err).__name__})")
    raise RuntimeError(f"aucun modele charge ; derniere erreur : {last_err}")
