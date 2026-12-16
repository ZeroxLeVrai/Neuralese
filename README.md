# Neuralese Decoder

Toolkit pour **decoder le "Neuralese"** : les artefacts opaques que les modeles
de langage laissent derriere eux — blobs base64 dans les logs, payloads gzip
enfouis dans des dumps de base de donnees, listes de token IDs exportees,
octets XORes par accident, hex das les colonnes `BLOB`.

Deux outils complementaires :

| Outil | Langage | Role |
|---|---|---|
| `python/neuralese_decode.py` | Python 3 (stdlib uniquement) | Decodage en cascade multi-couches d'un payload |
| `rust/neuralese-scanner` | Rust (1 dependance) | Scan rapide de gros dumps a la recherche de payloads decodables |
| `latent/` | Python 3 (torch CPU) | Decodeur de vecteurs latents : corpus, sondes, SAE, bench — pilote automatique |

## Le workflow typique

1. **Scanner** un dump complet avec le scanner Rust : il liste les offsets
   et un apercu de chaque payload decodable.
2. **Decoder en profondeur** les candidats interessants avec le decodeur
   Python : il empile les couches (base64 > zlib > rot13 > ...) jusqu'a
   ce que du texte lisible apparaisse.

## Le module latent (vecteurs internes des modeles)

Lit le sens cache dans les vecteurs residuels d'un petit modele open source
(defaut : `gemma-3-270m`, repli auto `pythia-70m`). 100 % local, CPU,
autonome — chaque etape reprend la ou elle s'est arretee :

```sh
sh latent/setup.sh           # une fois
sh latent/night.sh           # corpus -> sondes -> rapport (tourne seul)
cat latent/runs/report.md    # precision de lecture du theme, par couche
```

Ou **une seule cellule Colab** (GPU T4 gratuit, zero configuration) :

```python
!curl -fsSL -o /tmp/boot.py https://raw.githubusercontent.com/ZeroxLeVrai/Neuralese/main/boot.py && python /tmp/boot.py
```

Outils inclus : `logit_lens.py` (lecture couche par couche), `sae.py`
(decomposition en features, Gemma Scope / Qwen-Scope, fail-closed),
`invert.py` (vecteur -> textes voisins + vote de theme), `invert2.py`
(**traduction complete** : vecteur -> texte par optimisation de tokens,
style vec2text — payload Neuralese -> francais), `bench.py`
(NeuraleseBench : statuts MEASURED/FAILED, jamais d'estimation inventee).
CI dediee : `.github/workflows/latent.yml` (10 tests + smoke, zero telechargement).

```bash
# 1. scan du dump
./rust/neuralese-scanner/target/release/neuralese-scanner dump.sql --min-run 24

# 2. decodage du payload a l'offset qui interesse
dd if=dump.sql bs=1 skip=$((0x0000000154)) count=200 2>/dev/null | \
    python3 python/neuralese_decode.py - --all
```

## python/neuralese_decode.py

Decodage en cascade : chaque couche produite re-passe dans tous les
decodeurs, jusqu'a une profondeur de 3. Les resultats sont classes par
un score de lisibilite (proportion de caracteres imprimables + presence
de mots courants FR/EN).

Decodeurs inclus :

- `base64`, `base32`, `hex`
- `gzip`, `zlib` (deflate brut inclus)
- `token-ids` : sequences d'entiers JSON `[104, 101, ...]` ou espacees
- `utf16le` : payload Windows classique
- `rot13`, `rot1..25`, `reverse`
- `xor(0x01..0xff)` : XOR mono-octet brute-force

```bash
python3 python/neuralese_decode.py payload.txt          # meilleur candidat
python3 python/neuralese_decode.py payload.txt --all    # tous les candidats
echo "SGVsbG8=" | python3 python/neuralese_decode.py -  # via stdin
python3 python/neuralese_decode.py blob.bin --probe     # entropie + hex avant decode
python3 python/neuralese_decode.py blob.bin --json      # sortie machine
```

Options utiles : `--min-score 0.9` (seuil de lisibilite), `--depth 5`
(profondeur de cascade), `--lines` (decode chaque ligne independamment :
ideal pour miner des logs ou des exports ligne par ligne).

## rust/neuralese-scanner

Concu pour les grosses mines d'or : fichiers de plusieurs Go, dumps SQL,
exports de bases de donnees. Lecture par blocs de 1 Mo avec recouvrement,
donc consommation memoire constante.

Detecte :

- les **runs base64** decodables dont le contenu est majoritairement imprimable
- les **flux gzip** (magic `1f 8b`) et les gonfle a la volee
- produit : offset hexa, type, taille decodee, apercu de 120 caracteres

```bash
cd rust/neuralese-scanner
cargo build --release
./target/release/neuralese-scanner /chemin/vers/dump.sql --min-run 24 --max-hits 500
```

Puis rejouez les offsets trouves dans le decodeur Python pour les couches
supplementaires (token-ids, XOR, multi-couches).

## Tests

```bash
python3 python/neuralese_decode.py samples/sample_payloads.txt --lines
python3 python/neuralese_decode.py samples/sample_gzip_b64.txt --all
python3 python/neuralese_decode.py samples/sample_token_ids.txt
cargo test --manifest-path rust/neuralese-scanner/Cargo.toml
```

## Limite honnete

Le "Neuralese" des modeles n'est pas un langage stable avec un dictionnaire
officiel : c'est une famille d'encodages internes (tokens, embeddings serialises,
chiffrements accidentels). Ce toolkit couvre les formes *observables et
reversibles*. Un payload chiffre avec une cle inconnue ou un embedding brut
float32 restera opaque — dans ce cas l'entropie affichee par `--probe` vous
le dira (8 bits/octets = chiffre ou compresse, ~4-5 = texte).
