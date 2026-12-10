# Neuralese Decoder

Toolkit pour **decoder le "Neuralese"** : les canaux de communication des
agents IA que les humains ne lisent pas. Deux familles, toutes deux
documentees publiquement (cf. [docs/research.md](docs/research.md)) :

1. **Neuralese latent** : les agents echangent des vecteurs continus
   (embeddings float16/32) au lieu de tokens — rapide, mais illisible
2. **Canaux caches** : donnees dissimulees dans du texte normal via
   zeros-caracteres, variation selectors Unicode, whitespace, homoglyphes
   (GlassWorm, CamoLeak CVE-2025-59145, affaire Claude Code/HackerOne)

Quatre outils complementaires :

| Outil | Langage | Role |
|---|---|---|
| `python/neuralese_decode.py` | Python 3 (stdlib uniquement) | Decodage en cascade multi-couches d'un payload |
| `python/agent_stego.py` | Python 3 (stdlib uniquement) | Detection/decodage des canaux caches steganographiques |
| `python/embeddings.py` | Python 3 (stdlib uniquement) | Empreinte des dumps de vecteurs latents (dtype, dim, cosinus) |
| `rust/neuralese-scanner` | Rust | Scan rapide de gros dumps : base64, gzip, zeros-caracteres |


## python/agent_stego.py — les canaux caches

Les agents cachent des donnees dans du texte apparemment normal. Ce module
inventorie et decode les cinq canaux documentes publiquement :

```bash
python3 python/agent_stego.py rapport.txt          # decode tous les canaux
python3 python/agent_stego.py rapport.txt --scan   # inventaire sans decodage
python3 python/agent_stego.py rapport.txt --json
```

Chaque resultat cite son cas documente (GlassWorm, CamoLeak, Claude Code...).

## python/embeddings.py — le neuralese latent

Pour les dumps de vecteurs (`.npy` ou binaire brut float16/32/64) :

```bash
python3 python/embeddings.py activation.npy
python3 python/embeddings.py dump.bin --dim 4096 --pairs 5
```

Sortie : dtype, dimension, nombre de vecteurs, stats, normes, similarites
cosinus. Une similarite ~1.0 entre deux vecteurs = communication redondante.
La traduction semantique exige le modele d'origine — on fait l'empreinte,
pas la traduction (détails dans [docs/research.md](docs/research.md)).

## Le workflow typique

1. **Scanner** un dump complet avec le scanner Rust : il liste les offsets
   et un apercu de chaque payload decodable.
2. **Decoder en profondeur** les candidats interessants avec le decodeur
   Python : il empile les couches (base64 > zlib > rot13 > ...) jusqu'a
   ce que du texte lisible apparaisse.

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
- les **runs de zeros-caracteres** (U+200B/U+200C, canal GlassWorm) et les
  decode en bits
- produit : offset hexa, type, taille decodee, apercu de 120 caracteres

```bash
cd rust/neuralese-scanner
cargo build --release
./target/release/neuralese-scanner /chemin/vers/dump.sql --min-run 24 --max-hits 500
```

Puis rejouez les offsets trouves dans le decodeur Python pour les couches
supplementaires (token-ids, XOR, multi-couches).

## corpus/ — la mine d'or

Une base de donnees Neuralese generatrice de cas d'ecole, avec verite
terrain, pour tester les decodeurs et mesurer leur rappel :

| Fichier | Contenu |
|---|---|
| `neuralese_goldmine.sqlite` | 1000 messages d'agents (126 contamines) + 60 sorties d'outils (14 contaminees) + pool de 80 vecteurs latents |
| `goldmine_dump.sql` | le meme contenu en dump SQL texte (cible du scanner Rust) |
| `agent_stream.jsonl` | flux de reponses d'agents |
| `latent_stream.bin` | 80 vecteurs float32 dim 16, dont 8 retransmissions |
| `manifest.jsonl` | verite terrain : 148 payloads caches (canal, methode, difficulte, conteneur) |

Les 16 methodes cachees, taggees par difficulte :
- **easy** : base64, hex, token-ids, rot13
- **medium** : gzip, utf16le, xor, zero-width, variation-selectors,
  trailing-whitespace, capitalization, homoglyphes, retransmissions latentes
- **hard** (multi-couches) : base64>gzip, hex>gzip, base64>xor

```bash
# regenerer (deterministe, graine 42)
python3 python/make_corpus.py --rows 1000

# chasser et mesurer le rappel de tous les decodeurs
python3 python/corpus_hunt.py
# verite terrain : 148 payloads caches | retrouves : 148 (rappel 100%)
#   easy 36/36, medium 81/81, hard 31/31
```

Le chasseur n'utilise JAMAIS le manifeste pour choisir la methode : il fait
tourner tous les detecteurs sur toutes les cellules, puis confronte. C'est
le benchmark de non-regression du toolkit.

## Aegis-bv : superoptimisation certifiee des noyaux

Les noyaux bit-precision du toolkit (decodage base64 sans branchement,
inversion de bits, popcount...) sont specifiees en LLVM IR dans
`aegis/specs/neuralese_kernels.ll` et soumises a
**[Aegis-bv 0.1.0](https://github.com/ZeroxLeVrai/Aegis-bv)** —
superoptimiseur bitvector multi-largeur certifie Lean 4 (`bv_decide`,
zero `sorry`, fail-closed : rien n'est livre sans preuve machine).

- **En local** : `python3 python/aegis_bridge.py` soumet les noyaux et
  rapporte bloc par bloc (installe au prealable : `git clone
  https://github.com/ZeroxLeVrai/Aegis-bv && pip install ./Aegis-bv`,
  optionnel `pip install bitwuzla==0.11.1` pour la preuve SMT)
- **En CI** : le workflow `.github/workflows/aegis.yml` lance l'action
  `ZeroxLeVrai/Aegis-bv@main` avec Lean 4.28.0 — seul un programme
  prouve equivalent et moins cher est livre

## Démarrage rapide

Tout vérifier en une commande (génération du corpus, chasse, build/test
Rust + scan du dump, pont Aegis) :

```bash
make check
```

Cibles : `make corpus`, `make hunt`, `make rust`, `make aegis`.

## Tests

```bash
python3 python/neuralese_decode.py samples/sample_payloads.txt --lines
python3 python/neuralese_decode.py samples/sample_gzip_b64.txt --all
python3 python/neuralese_decode.py samples/sample_token_ids.txt
python3 python/agent_stego.py samples/sample_stego_vs.txt
python3 python/agent_stego.py samples/sample_stego_zw.txt
python3 python/agent_stego.py samples/sample_homoglyphs.txt
python3 python/embeddings.py samples/sample_latent_vectors.bin --dim 8 --pairs 3
cargo test --manifest-path rust/neuralese-scanner/Cargo.toml
```

## Limite honnete

Le neuralese latent n'a pas de dictionnaire : sans le modele emetteur, un
dump de vecteurs se fingerprint mais ne se traduit pas. Un payload chiffre
avec une cle inconnue reste opaque — l'entropie affichee par `--probe` vous
le dira (8 bits/octets = chiffre ou compresse, ~4-5 = texte). Les canaux de
steganographie par choix de synonymes ou arithmetic coding sur tokens
requierent le vocabulaire du modele (cf. docs/research.md, section 4).
