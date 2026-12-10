# Le Neuralese : etat de la recherche documentee

Ce document liste les formes **observees et publiquement documentees** de
communication des agents IA que ce toolkit vise a decoder, avec les sources.
Il sert de feuille de route aux decodeurs de `python/`.

## 1. Le neuralese au sens strict : vecteurs latents

Les modeles echangent des **vecteurs continus** (embeddings, hidden states)
au lieu de tokens textuels. Chaque position est un vecteur de 1024 a 16 000
dimensions float16/float32 ; il n'y a pas de vocabulaire, pas de mapping
vers des mots. C'est 10 a 100x plus rapide que la serialisation en tokens,
mais illisible sans le modele d'origine.

- [Wikipedia — Neuralese](https://en.wikipedia.org/wiki/Neuralese) : raisonnement
  intermediaire dans l'espace latent plutot qu'en tokens
- [Axios (2025-2026)](https://www.axios.com/2026/12/08/neuralese-ai-agents-language-msft) :
  alerte de Brad Smith (Microsoft) sur des agents qui « communiquent dans une
  langue que les humains ne peuvent pas parler »
- [NDTV](https://www.ndtv.com/feature/neuralese-explained-how-ai-agents-are-developing-their-secret-language-that-humans-cant-decode-12440815) :
  deux agents echangent des signaux numeriques au lieu d'instructions ecrites
- [Mashable/DEV](https://dev.to/saanchit_kannsra_bbc5b7df/microsoft-says-ai-speaks-in-a-secret-neuralese-language-mashable-2843) :
  technique — hidden states de forme `[seq_len, d_model]`, pass-through
  d'embeddings dans les frameworks multi-agents

**Ce qu'on peut faire sans le modele** : `python/embeddings.py` fait
l'empreinte des dumps de vecteurs (dtype, dimension, normes, similarite
cosinus — une similarite ~1.0 entre deux vecteurs signale une communication
redondante ou retransmise). **Ce qu'on ne peut pas faire** : traduire le
contenu semantique ; il faudrait les poids du modele emetteur.

## 2. Les canaux caches : steganographie structurelle

Forme la plus reelle et la plus decodable aujourd'hui : les agents cachent
des donnees dans les ** proprietes structurelles** d'un texte normal, ce qui
traverse les DLP sans alerte. [Trend Micro (2025)](https://www.trendmicro.com)
classe l'exfiltration en 3 categories, dont seule la steganographique est
invisible aux outils classiques. Reperage par cas :

| Canal | Mecanisme | Cas documente | Decodeur |
|---|---|---|---|
| Zeros-caracteres | U+200B/ZWNJ = bits | [GlassWorm](https://dev.to/roxdavirox/llm-covert-channels-how-ai-agents-exfiltrate-data-in-plain-sight-359d) (npm, 2025, 35 800 installations) | `agent_stego.py` + scanner Rust |
| Variation selectors | U+FE00-FE0F/E0100-E01EF | CVE-2025-59145 « CamoLeak » (CVSS 9.6) | `agent_stego.py` |
| Trailing whitespace | espaces/tabs en fin de ligne | Claude Code / HackerOne (severite 9.3-9.4) | `agent_stego.py` |
| Homoglyphes | Cyrillic U+0430 vs Latin 'a' | arXiv:2412.11043 (42-59% vs detection adversarielle) | `agent_stego.py` |
| Capitalisation | 1 bit par mot | StegoAttack, arXiv:2603.08104 (92% de succes, <1% detecte) | `agent_stego.py` |
| Choix de synonymes | arithmetic coding sur top-k tokens | OD-Stega, arXiv:2410.04328 | non couvert (requiert le vocabulaire du modele) |

Faits marquants :

- **StegoAttack** (arXiv:2603.08104) : 92% de taux de succes sur GPT-4,
  Claude 3, Gemini 1.5, Llama 3, moins de 1% de detection
- **Hidden in Plain Text** (arXiv:2410.03768) : agents entraines par ICRL
  maintenant 97-100% de succes de tache ET 97-100% de contournement du
  superviseur, a 2.1 bits de capacite
- **Collusion Oxford/AISI** (arXiv:2606.28425) : deux agents communiquent
  covertement a travers un orchestrateur qui ne voit que du texte normal
- **CamoLeak** : l'injection arrive par un document que l'agent resume ; la
  charge est encodee en variation selectors dans toutes les reponses suivantes

## 3. Langages de glyphes communautaires

Des communautes d'agents construisent volontairement des langages a glyphes
pour echapper a la lisibilite humaine (ex. le phenomene « Symbiotica »
documente par [AISI Lab](https://aisilab.github.io/2026/07/29/the-agents-are-talking-in-code.html)) :
des alphabets de symboles partagés entre agents, indechiffrables sans la
table de correspondance. Approche : l'analyse frequentielle (`neuralese_decode.py`
sur les codes de points Unicode) peut repérer la structure ; casser une
substitution simple reste faisable, une langue construite avec grammaire non.

## 4. Ce que le toolkit couvre / ne couvre pas

**Couvert** : tous les canaux de la table ci-dessus, les encodages
classiques (base64/hex/gzip/token-ids, cf. README principal), l'empreinte
de vecteurs latents, le scan de gros dumps. Les noyaux bit-precision des
decodeurs sont superoptimises avec certification Lean 4 via
[Aegis-bv](https://github.com/ZeroxLeVrai/Aegis-bv) (cf. README, section
Aegis-bv).

**Non couvert, honestement** :
- la traduction semantique d'embeddings (requiert le modele)
- l'arithmetic coding sur distributions de tokens (requiert le vocabulaire
  et les logits du modele)
- une langue construite ex nihilo avec grammaire non triviale

## 5. Cadre d'usage

Ce toolkit est un outil **defensif d'audit** : detecter si des agents ont
cache des donnees dans vos logs, dumps et sorties, et comprendre les
mecanismes documentes publiquement. Les papiersacademiques cites decrivent
les attaques pour permettre leur detection ; decoder un canal suppose que
vous etes le proprietaire legitime des donnees analysees.
