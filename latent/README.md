# latent/ — decodeur de vecteurs residuels, en pilote automatique

Lit le sens cache dans les vecteurs internes d'un petit modele open source.
100 % local (CPU), autonome : chaque etape reprend la ou elle s'est arretee,
donc le pipeline tourne la nuit sans surveillance et sans jamais repeter.

## Les 3 commandes

```sh
sh latent/setup.sh      # une fois : venv + torch CPU + transformers
sh latent/night.sh      # corpus -> sondes -> rapport (reprise auto)
nohup sh latent/night.sh &   # variante "je pars, ca bosse tout seul"
```

Resultats : `latent/runs/report.md` (precision de lecture du theme, par couche).

## Google Colab (zero configuration)

Une seule cellule fait tout : depot, dependances, pipeline, rapport.

```python
!curl -fsSL -o /tmp/boot.py https://raw.githubusercontent.com/ZeroxLeVrai/Neuralese/main/boot.py && python /tmp/boot.py
```

- GPU conseille (Executer > Modifier le type d'execution > T4) : le pipeline
  le detecte tout seul (`device: auto`), sinon il tourne sur CPU.
- `gemma-3-270m` est gate : sans jeton, repli automatique sur `pythia-70m`
  (aucune action requise). Pour gemma : ajouter `HF_TOKEN` (Colab > Secrets)
  et relancer la cellule.
- Interrompu ? Relancer la cellule : les shards deja ecrits sont conserves.

## La boite a outils

| Script | Role | Statut en cas de probleme |
|---|---|---|
| `corpus.py` | paires (texte -> vecteurs par couche), shards independants | reprise auto, zero perte |
| `probe.py` | sonde ridge par couche (tuned lens maison, forme fermee) | refuse sans corpus |
| `eval.py` | cosinus + lecture du theme par couche -> `report.md` | refuse sans sondes |
| `logit_lens.py` | lecture interactive : texte ou `.npy` -> top tokens par couche | — |
| `sae.py` | decomposition en features (Gemma Scope / Qwen-Scope) | `SKIPPED`/`FAILED`, jamais invente |
| `invert.py` | vecteur -> textes voisins du corpus + vote de theme | refuse sans corpus |
| `invert2.py` | **traduction complete** : vecteur -> texte (optimisation de tokens, style vec2text) | statut `DECODE`/`APPROCHE`/`PARTIEL` (cos) |
| `bench.py` | NeuraleseBench : JSON + statuts `MEASURED`/`FAILED` | n'estime jamais |
| `ci_smoke.py` | pipeline complet sur modele factice (CI, zero telechargement) | exit 1 au moindre echec |

Tests : `python -m unittest discover -s tests` (10 tests, aucun telechargement).

## Ce que fait la nuit type

1. **corpus.py** — construit des paires (phrase thematique -> vecteur residuel
   moyenne-pool de chaque couche). Shards independants : interrompu = perdu zero
   shard. Modele configure dans `config.json` (defaut `google/gemma-3-270m`,
   repli auto sur `EleutherAI/pythia-70m` si le depot est gate).
2. **probe.py** — une sonde lineaire (ridge, forme fermee, secondes de calcul)
   par couche : vecteur de la couche l -> representation finale. C'est le coeur
   du "tuned lens" maison.
3. **eval.py** — pour chaque couche : cosinus avec la vraie representation
   finale + lecture du THEME par plus proche centroide. La meilleure couche est
   celle ou le vecteur "parle" le plus clairement.

## Migrer vers un modele plus fort

`config.json` : `"model": "Qwen/Qwen3-1.7B"` (avec `Qwen-Scope` pour l'etage
SAE ensuite) ou toute variante text-only. Aucune autre modification : le
pipeline suit la config.

## Traduire un payload Neuralese (chaine complete)

```sh
# payload -> vecteur -> texte francais (statut honnete : cos mesure)
python latent/invert2.py --payload "$(head -1 ../samples/sample_payloads.txt)"
python latent/invert2.py --text "il pleut sur la ville"      # aller-retour auto-test
python latent/invert2.py --vector latent/runs/corpus/shard_000.npz
```

Mesure (pythia-70m, 300 pas, CPU) : phrase du corpus retrouvee a l'identique
(cos 1.000, `DECODE`) ; phrase hors corpus partiellement lisible (cos ~0.89,
`APPROCHE`). Plus de `--steps`, un corpus plus large ou un modele plus fort
montent la qualite.

## RAM (config par defaut)

modele 270M + corpus : ~1,5 Go. `corpus_shards` / `pairs_per_shard` montent la
qualite, baissent la vitesse. Shards ~30 Mo chacun sur disque.

## Etapes suivantes (meme fichier config, memes scripts)

- etage SAE : brancher `Gemma-Scope` (Gemma 3) ou `Qwen-Scope` (Qwen3) sur la
  meilleure couche trouvee par le rapport
- inversion vecteur -> texte : decodeur proche-centroide puis recherche locale
- benchmark : `NeuraleseBench` (vecteurs -> theme, score automatique)
