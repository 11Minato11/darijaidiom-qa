# DarijaIdiom-QA

**Un système de questions-réponses sur les proverbes marocains en darija, fondé sur un livre de référence.**

*A question-answering system for Moroccan Darija idioms based on a reference book. A user asks, in Darija
(Arabic script), about a Moroccan proverb; the system retrieves it from the book « Un bouquet de proverbes
marocains » and explains its meaning, usage or origin in French, citing the page. Retrieval: character TF-IDF
combined with a contrastively fine-tuned DarijaBERT (97.3 % balanced accuracy on the test set, no wrong proverb
returned). Generation: Qwen2.5-0.5B-Instruct with prompting only, plus a faithfulness guard (90 % correct answers
in a manual evaluation).*

Mini-projet de NLP (6 semaines), EMI. L'utilisateur choisit ce qu'il veut savoir (le **sens**, l'**usage** ou
l'**origine**) et écrit le proverbe ou sa question en darija. Le système retrouve le proverbe dans le livre
*Un bouquet de proverbes marocains* (M. Kabbaj et M. Cherradi Fadili, 1981) et l'explique en français, avec la page.

```
Question en darija + demande (sens / usage / origine)
   │
   ├─ 1. Normalisation (harakat, alef, ة→ه, lettres répétées…)
   ├─ 2. Retriever : 0,4 × TF-IDF caractères + 0,6 × DarijaBERT fine-tuné → meilleur proverbe
   ├─ 3. Seuil : score ≥ 0,574 → trouvé ; sinon « non trouvé » (+ proverbes proches proposés)
   ├─ 4. Générateur : Qwen2.5-0.5B-Instruct lit la fiche du livre (en français) et rédige 1 à 3 phrases
   │     └─ garde-fou : si la réponse s'éloigne de la fiche, on affiche la réponse composée à partir de la fiche
   └─ 5. Le code ajoute le proverbe en arabe, la page et la section (jamais générés par le modèle)
```

## Résultats

| Partie | Mesure | Résultat |
|---|---|---|
| Normalisation (S3) | Questions où le proverbe s'écrit exactement comme dans le livre | 51,9 % → **83,0 %** |
| Représentations (S4) | Top-1 sur la validation, sans apprentissage | TF-IDF caractères **99,9 %** ; DarijaBERT brut 93,3 % ; Word2Vec 89,4 % |
| Fine-tuning DarijaBERT (S5) | Top-1 / mots-clés seuls (validation) | 93,3 % → **99,6 %** / 45 % → **94,5 %** |
| **Retriever final (test)** | Précision équilibrée (bon proverbe trouvé + piège rejeté) | **97,3 %**, 0 piège accepté sur 79, aucun mauvais proverbe |
| Générateur (test, 576 réponses) | Fidélité à la fiche (0.5B) | prompt simple 30 % → **85 %** (v2) |
| **Générateur v2.1** | Réponses correctes, annotation manuelle de 60 réponses | **90 %** [IC 95 % : 80–95 %] |

Points marquants :
- Le système est **prudent** : ses erreurs sont des « non trouvé », jamais un mauvais proverbe.
- **Qwen2.5-0.5B bat le 1.5B** pour cette tâche : il reformule plus fidèlement la fiche, alors que le 1.5B ajoute ses propres connaissances (faux équivalents, interprétations).
- Un **bug de décodage** a été trouvé et corrigé : `no_repeat_ngram_size` de Hugging Face s'applique aussi au prompt et empêchait le modèle de recopier la fiche. Ce correctif explique à lui seul la moitié du gain du 0.5B.
- ⚠️ L'annotation manuelle a été faite par un LLM (Claude) selon une grille fixe, sur un échantillon qui n'avait pas servi à régler le garde-fou ; elle reste à confirmer par un locuteur natif.

Détails, chiffres et analyses : [`docs/projet_darijaidiom_qa.md`](docs/projet_darijaidiom_qa.md) et les rapports de [`results/`](results/).

## Organisation du dépôt

```
├── app/                      Application S6
│   ├── pipeline.py           le système complet (classe DarijaQA)
│   ├── server.py             API FastAPI
│   └── static/index.html     interface web
├── src/                      Scripts du pipeline, dans l'ordre des semaines
│   ├── normalize.py          S3 : normalisation de la darija
│   ├── process_web.py        S2 : traitement des données réelles du web
│   ├── build_d2.py           S2 : questions pour le retriever + clés d'index
│   ├── eval_s3.py            S3 : effet de la normalisation
│   ├── s4_representations.py S4 : BoW, TF-IDF, Word2Vec, FastText, DarijaBERT
│   ├── s4_tokenisation.py    S4 : tokenisation WordPiece de DarijaBERT
│   ├── s5_finetune.py        S5 : fine-tuning contrastif de DarijaBERT
│   ├── s5_evaluate.py        S5 : évaluation finale du retriever sur le test
│   ├── build_d3.py           S5 : fiches + réponses de référence pour le générateur
│   ├── s5_generate.py        S5 : générateur Qwen2.5 (v1, v2, v2.1) et son évaluation
│   └── extract_calligraphy.py   images pour l'interface
├── data/
│   ├── book_entries.json     les 91 fiches du livre (proverbe, traduction, usage, explication, page…)
│   ├── d2/                   index (284 clés) + questions train / validation / test du retriever
│   ├── d3/                   données du générateur (fiche → réponse de référence)
│   └── web/                  données réelles du web (orthographes, tournures, pièges)
├── annotation/               grilles et scripts de l'évaluation manuelle du générateur
├── results/                  tous les rapports de mesures (.md) et figures
└── docs/                     document de suivi du projet (décisions, résultats, explications)
```

### Les données

| Donnée | Fichier | Taille | Rôle |
|---|---|---|---|
| Fiches du livre | `data/book_entries.json` | 91 proverbes | le savoir du système |
| **Clés indexées** | `data/d2/index_keys.jsonl` | 284 (proverbe entier, début, moitiés) | ce que le retriever compare à la question |
| Entraînement | `data/d2/train_pairs.csv` | 6 075 triplets (question, proverbe, négatif difficile) | fine-tuning de DarijaBERT (81 proverbes) |
| Validation | `data/d2/val_questions.jsonl` | 1 365 questions + 56 pièges | choix du seuil, du poids, de l'epoch |
| Test | `data/d2/test_questions.jsonl` | 1 750 questions + 79 pièges | score final, utilisé une seule fois |
| Proverbes jamais vus | `data/d2/heldout_proverbs.json` | 10 | mesurer la généralisation |
| Web | `data/web/real_*.jsonl` | 81 orthographes, 50 tournures, 38 pièges réels | réalisme des questions |
| Générateur | `data/d3/*.jsonl` | 1 620 / 364 / 576 | exemples du prompt et évaluation |

Les questions sont générées à partir de modèles de phrases, avec 12 variantes (fautes, darija moderne,
mots-clés seuls, vraies orthographes du web…) et des pièges (proverbes absents du livre, questions sans rapport).
L'index ne contient que le texte arabe des proverbes ; les questions ne sont jamais indexées.

## Installation

Python 3.11, GPU NVIDIA conseillé (testé sur RTX 4060 8 Go ; le générateur tourne aussi sur CPU, plus lentement).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # adapter à votre CUDA
pip install -r requirements.txt
```

Les modèles de base (`SI2M-Lab/DarijaBERT`, `Qwen/Qwen2.5-0.5B-Instruct`) sont téléchargés depuis Hugging Face au
premier lancement.

### 1. Entraîner le retriever (≈ 10 min sur RTX 4060)

Le modèle fine-tuné (565 Mo) n'est pas versionné. Pour le recréer :

```bash
python -X utf8 src/s5_finetune.py          # → models/darijabert-proverbes-v1
```

### 2. Lancer l'application

```bash
python -X utf8 -m uvicorn app.server:app --port 8000
```

puis ouvrir http://localhost:8000. Le chargement des modèles prend 10 à 15 s.

API : `POST /api/ask` avec `{"question": "ادهن السير يسير", "intent": "meaning" | "usage" | "origin" | null}`
(`null` = demande déduite de la question), `GET /api/proverbes`, `GET /api/health`.

### 3. Reproduire les mesures

```bash
python -X utf8 src/process_web.py         # données web → data/web/real_*.jsonl (nécessite data/web/raw/, non versionné)
python -X utf8 src/build_d2.py            # questions et index → data/d2/
python -X utf8 src/eval_s3.py             # S3 → results/s3_*
python -X utf8 src/s4_representations.py --bert --finetuned models/darijabert-proverbes-v1   # S4
python -X utf8 src/s5_finetune.py         # S5 : fine-tuning
python -X utf8 src/s5_evaluate.py         # S5 : retriever sur le test → results/s5_test.md
python -X utf8 src/build_d3.py            # données du générateur → data/d3/
python -X utf8 src/s5_generate.py gen --model qwen0.5 --prompt v2.1
python -X utf8 src/s5_generate.py eval --split test   # → results/s5_generateur_test.md
python -X utf8 annotation/score_grid.py --grid annotation/grille_v2.1_nouvel_echantillon.xlsx --gen gen_qwen0.5_v2.1_test.jsonl
```

`build_d2.py` et `build_d3.py` sont déterministes (graine fixe) : ils redonnent exactement les fichiers du dépôt.

## Ce qui n'est pas dans le dépôt

- **Le PDF de l'extrait du livre et les 91 calligraphies** (droit d'auteur). Placer `images_calligraphie_91.zip`
  dans `data/source/` puis lancer `python src/extract_calligraphy.py` pour les afficher dans l'interface ; sans
  elles, l'application fonctionne sans les images.
- **Les modèles fine-tunés** (`models/`, 2,2 Go avec les checkpoints) : à recréer avec `src/s5_finetune.py`.
- **Les textes bruts du web** (`data/web/raw/`) : seuls les fichiers dérivés (`real_*.jsonl`) sont publiés.

## Limites

- Le livre complet compte environ 326 pages ; seuls 91 proverbes (extrait de 47 pages) sont couverts.
- Les questions sont en grande partie générées ; les données réelles du test restent peu nombreuses
  (19 orthographes réelles, 7 pièges réels, 1 vraie question).
- Les questions faites seulement de mots-clés déformés tombent souvent sous le seuil (le système propose alors
  des proverbes proches).
- Certains proverbes du livre reflètent des stéréotypes d'une autre époque ; l'application le signale, comme le
  livre, en les présentant comme témoignage culturel.

## Remerciements

DarijaBERT (SI2M-Lab), Qwen2.5 (Alibaba), sentence-transformers, Hugging Face Transformers, FastAPI.
Le contenu des fiches provient de *Un bouquet de proverbes marocains* (M. Kabbaj et M. Cherradi Fadili,
Imprimerie Idéale, Casablanca, 1981 / 1988) ; il est reproduit ici à des fins d'enseignement et de recherche.
