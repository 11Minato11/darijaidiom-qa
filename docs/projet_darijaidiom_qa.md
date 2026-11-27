# Projet DarijaIdiom-QA — Contexte complet

> Document de reprise : il résume tout ce qui a été décidé et fait jusqu'au 25/11/2026.
> À coller au début d'une nouvelle discussion pour continuer le projet.

> **Organisation du dépôt (depuis le 27/11) :** les scripts sont dans `src/`, les données dans `data/` (`data/book_entries.json`, `data/d2/`, `data/d3/`, `data/web/`), ce document dans `docs/`. Les chemins `d2/…`, `d3/…`, `web/…` cités plus bas se lisent donc `data/d2/…`, etc. Voir le `README.md` à la racine.

---

## 1. Présentation

- **Étudiant :** Othmane Boudi
- **Cadre :** Mini-projet NLP, 6 semaines (S1 → S6), un rapport PDF par semaine (`Boudi-wN.pdf`)
- **Titre :** *DarijaIdiom-QA: A Question-Answering System for Moroccan Darija Idioms Based on a Reference Book*
- **Idée :** l'utilisateur pose une question en **darija** sur un **proverbe marocain**. Le système retrouve le proverbe dans un **livre de référence** et **explique** son sens, son usage et son origine, en citant la page.

### Plan des semaines (cours)
| Semaine | Contenu | État |
|---|---|---|
| S1 | Définition du problème | ✅ Fait (`Boudi-w1_2.pdf`) |
| S2 | Collecte et compréhension des données | ✅ Rapport fait sur l'échantillon (page 10), **à mettre à jour avec les 91 proverbes** |
| S3 | Nettoyage et normalisation du texte | ✅ Code et mesures faits (`normalize.py`, `results/`), **rapport à rédiger** |
| S4 | Représentations (BoW, TF-IDF, Word2Vec/FastText, embeddings DarijaBERT) | ✅ Tout mesuré (`s4_representations.py`, `s4_tokenisation.py`) ; rapport à rédiger |
| S5 | Modélisation et évaluation (≥ 3 approches comparées) | ✅ Retriever (combinaison TF-IDF + DarijaBERT fine-tuné, 97,3 % sur le test) et générateur (Qwen2.5 0.5B vs 1.5B avec prompt ; retenu : 0.5B v2, fidélité 85 %, 0,23 s) évalués ; rapport à rédiger |
| S6 | Application (API FastAPI + interface web) | ✅ Application qui fonctionne en local (`app/`), testée dans le navigateur ; rapport à rédiger |

Contrainte du cours : **au moins 500 observations**. L'unité d'observation est la paire *question → proverbe*.

---

## 2. Livre de référence

- **Titre :** باقة من الأمثال المغربية — *Un bouquet de proverbes marocains ou l'authenticité du Maroc à travers ses proverbes*
- **Auteurs :** Mohamed Kabbaj et feu Mohamed Cherradi Fadili (محمد القباج، المرحوم محمد الشرادي الفاضلي)
- **Édition :** Imprimerie Idéale, Casablanca, 1ʳᵉ éd. 1981, 2ᵉ éd. 1988 ; environ 326 pages, 30 cm
- **Structure d'une entrée :**
  1. le proverbe en **darija, écriture arabe** (calligraphie maghrébine avec voyelles) ;
  2. la **traduction française** (italique) ;
  3. la **note d'usage** entre parenthèses (gras), par exemple « (Quand le négligeable devient très précieux) » ;
  4. l'**explication culturelle** en français ;
  5. parfois des **définitions** (« «Hammam» : bain maure ») et des **équivalents** dans d'autres langues (« FRANÇAIS.- … », « LATIN.- … »).
- **3 sections :** « De nos mœurs ancestrales », « De l'humour d'antan », « De la vie rustique ».
- **Disponibilité :** la seule version numérique trouvée en ligne est un **extrait de 47 pages** (archive.org et autres sites). L'étudiant **possède le livre papier complet** et peut scanner le reste.

---

## 3. Décisions de conception (validées)

### Architecture : RAG (retriever + générateur)
```
Question (darija, écriture arabe)
  → Nettoyage / normalisation
  → RETRIEVER : DarijaBERT fine-tuné (encodeur)
        → trouve la fiche du proverbe (ou « non trouvé » si le score est sous un seuil)
  → GÉNÉRATEUR : petit décodeur (LLM instruct) ou mT5
        reçoit le TEXTE de la question + le proverbe + la traduction + l'explication FR du livre
        → rédige sa propre explication
  → Affichage : proverbe (darija) + explication générée + page du livre
```
- **Le retriever trouve, le générateur rédige.** Les vecteurs servent seulement à chercher ; le générateur reçoit du texte.
- Si le retriever ne trouve rien (score trop bas), **on n'appelle pas le générateur** : on répond « proverbe non trouvé » (pas d'hallucination).

### Langues
- **V1 :** questions et proverbes en **darija, écriture arabe uniquement** (c'est la langue de DarijaBERT).
- **V2 (plus tard) :** une couche de **translittération arabizi → arabe** devant le retriever (règles + dictionnaire DODa ; testée : l'erreur passe de 17 % à 8 % de CER, et le bon idiome sort premier dans 94 % des cas).
- **Explications du livre :** gardées **en français, telles quelles**.
- **Réponse générée :** en **français** pour la V1 (le générateur reformule le français du livre). La darija est une amélioration possible plus tard.

### Retriever : DarijaBERT (`SI2M-Lab/DarijaBERT`)
- C'est un encodeur BERT pré-entraîné par **mot masqué (MLM)** sur de la darija en écriture arabe, sans NSP.
- Il **ne comprend pas** le sens figuré des proverbes : son rôle est de **retrouver** le proverbe, pas de l'expliquer.
- Il **ne lit pas le français** : on n'encode que le proverbe en darija.
- **Fine-tuning contrastif** (pas par masquage) avec `sentence-transformers` :
  - paires *(question, proverbe)* ;
  - *mean pooling* → un vecteur par phrase ;
  - perte **MultipleNegativesRankingLoss** : les autres proverbes du batch servent de négatifs. Sans négatifs, le modèle s'effondrerait (même vecteur pour tout) ;
  - option : **négatifs difficiles** (proverbes proches, trouvés par TF-IDF sur caractères) ;
  - ⚠️ avec 91 proverbes, utiliser `BatchSamplers.NO_DUPLICATES`, pour éviter qu'un même proverbe apparaisse deux fois dans un batch (faux négatifs).
- Version arabizi disponible plus tard : `SI2M-Lab/DarijaBERT-arabizi`.

### Générateur
- **Choix :** un **petit décodeur instruct** (ex. Qwen 0.5–2B Instruct, Llama 3.2 1B Instruct, Gemma 2B), utilisable avec un simple prompt et fine-tunable avec LoRA.
- **Alternatives à comparer :** **mT5** (encodeur-décodeur ; doit obligatoirement être fine-tuné, car brut il ne fait que remplir des trous `<extra_id_0>`), et **mT0** (mT5 déjà entraîné à suivre des consignes).
- Les **explications de référence** (dataset D3) servent au fine-tuning et à l'évaluation du générateur : rédigées, puis **validées** par rapport au livre.

### Plan de fine-tuning
1. **Maintenant :** fine-tuning sur les **91 proverbes** de l'extrait (47 pages) → `darijabert-proverbes-v1-47pages`.
2. **Plus tard :** scanner le reste du livre, puis refaire le fine-tuning **depuis DarijaBERT d'origine** sur toutes les données → `v2-complet`. Ne pas ré-entraîner seulement sur les nouvelles données (oubli catastrophique).
3. **Expérience bonus :** tester la v1 sur les nouveaux proverbes jamais vus, pour mesurer la généralisation.
4. Garder **le même jeu de test** et **les mêmes hyperparamètres** entre v1 et v2.

---

## 4. Données

### Fichier principal : `book_entries.json` (91 proverbes, extrait de 47 pages)
Obtenu à partir du PDF de l'extrait (document Word) :
- le **français** vient de la couche texte du PDF (quelques fautes d'OCR d'origine : « lege », « khcrnrnass »…) ;
- l'**arabe** était stocké sous forme d'**images de calligraphie** : les 91 images ont été extraites (`pdfimages`) et **transcrites sans voyelles**, et la correspondance avec la traduction a été vérifiée par le sens ;
- répartition : 28 + 32 + 31 proverbes dans les 3 sections ; usage 75, explication 48, équivalents 47, définitions 14 ; pages 3–45 du PDF ; proverbes de 3 à 11 mots (moyenne 6).

Format d'une fiche :
```json
{
  "entry_id": "BPM-002",
  "section": "De nos mœurs ancestrales",
  "page": 3,
  "proverb_ar": "قديم وغشيم، في حال حمار السانية",
  "proverb_ar_image": "calligraphy/BPM-002.jpg",
  "translation_fr": "Aussi âgé que naïf, comme l'âne de la noria.",
  "usage_fr": null,
  "explanation_fr": "Dans certaines villes, en particulier à Salé, ...",
  "glosses": [],
  "equivalents": [],
  "flags": [],
  "status": "to_review"
}
```
**Flags :**
- `ar_check` : plus aucun. Le 25/11, les 91 transcriptions ont été relues sur les images : 88 étaient exactes, 2 ont été corrigées (n° 17 آلفقيه!, avec le vocatif ; n° 24 مذاخر, avec ذ) et les 5 lectures douteuses ont été confirmées (n° 5 ياديها, 16 ماتشوف, 53 الطنة, 87 ينده, 89 بوزداع / كن را بنادم) ;
- `sensitive_review` : 9 proverbes avec des stéréotypes (sur les femmes, les juifs…), à présenter avec contexte.

Un fichier `verification.pdf` montre chaque image de calligraphie à côté de sa transcription, pour contrôle.

### Les jeux de données du projet
| Nom | Contenu | Usage |
|---|---|---|
| **D1** | Fiches du livre (`book_entries.json`) | Index du retriever et contexte du générateur |
| **D2** | Questions en darija → `entry_id` (≈ 40 par proverbe : environ 9 modèles de questions × 5 variantes) + questions pièges `NO_PROVERB` / `NOT_FOUND` | Fine-tuning et évaluation du retriever |
| **D3** | (question + texte de la fiche) → explication de référence en français | Fine-tuning et évaluation du générateur |
| **D4** | DODa (Darija Open Dataset, CC BY-NC) : environ 86 000 paires arabizi ↔ arabe, 49 idiomes, 14 proverbes | Translittération (V2), idiomes absents du livre pour tester « non trouvé », corpus pour Word2Vec/FastText |
| **D5** | Web réel (Google via Apify) : orthographes réelles de nos proverbes, formulations réelles de questions, vraies questions sur d'autres proverbes (`web/`) | Variante `real` et modèles R.. dans D2, pièges `not_found_web` |

- **Modèles de questions** (exemples) : « شنو كيعني {p}؟ », « آش معنى المثل {p}؟ », « بغيت نسولك على هاد المثل: {p} », « عافاك شرح ليا {p} », « فوقاش كنقولو {p}؟ », « منين جا المثل {p}؟ ».
- **Variantes du proverbe :** exact, avec voyelles, début seul (environ 60 % des mots), autre orthographe (ة→ه, في→ف…), faute de frappe.
- **Séparation :** **par modèle de question**, pas par proverbe (tous les proverbes sont dans l'index) : environ 70 % entraînement, 15 % validation, 15 % test. Le test contient aussi des **questions écrites à la main**.
- Les questions `NO_PROVERB` / `NOT_FOUND` ne servent **pas** au fine-tuning : elles servent à **régler le seuil** de « non trouvé ».
- **Taille estimée :** 91 × environ 40 ≈ **3 800 questions**, bien au-dessus du minimum de 500.

**D2 généré le 25/11, version réaliste (`build_d2.py` → dossier `d2/`, graine 2026, reproductible) :**
- **27 modèles synthétiques où le proverbe est cité** (T01–T10, T12–T14, T21–T24, T26–T27 entraînement ; T15, T16, T29 validation ; T18–T20, T31–T32 test), dont : le proverbe seul suivi de « ؟ » et du contexte (« مي ديما كتقول… », « السلام عليكم، عافاك… »). **Tout est en darija, en écriture arabe** : les 5 modèles avec du français (T11, T17, T25, T28, T30) ont été retirés le 25/11, parce que DarijaBERT lit mal le français et qu'ils déséquilibraient la validation (21 % de questions en français, 0 % dans le test). Le mélange darija / français reviendra en V2, avec l'arabizi.
- **8 types de demande** (champ `intent`, qui correspondent aux champs du livre pour D3) : `meaning` (sens), `usage` (quand l'utiliser, peut-on le dire à quelqu'un), `origin` (histoire), `word` (sens d'un mot du proverbe → `glosses`), `equivalent` (équivalent français → `equivalents`), `translate` (→ `translation_fr`), `example` (exemple d'emploi), `generic`. **5 modèles par mots-clés** (K01–K03, K04, K05), où l'utilisateur ne se souvient que de deux mots rares du proverbe, dans l'ordre du proverbe (« المثل اللي فيه حمار والسانية »). Aucune question par mots-clés n'est ambiguë.
- **12 types de variantes :** `exact` ; `partial_start` et `partial_end` (environ 60 % des premiers ou des derniers mots) ; `spelling` (ة→ه, ى→ي, أ→ا, في→ف collé, اللي→لي…) ; `modern` (darija moderne, table faite à la main sur les 429 mots des proverbes : في حال→بحال, إذا→إلا, كل→كول, راسه→راسو, لا تفرح→ماتفرحش…, applicable à 50 proverbes sur 91) ; **`real` (orthographes réelles trouvées sur le web, voir D5)** ; `drop_word` (un mot oublié) ; `swap` (moitiés inversées) ; `typo` (une faute, surtout des lettres confondues : س/ص, ت/ط, ق/ك…) ; `noisy` (harakat, tatweel, lettres répétées) ; `messy` (forme moderne + faute) ; `keywords`.
- **Données réelles du web (D5, voir plus bas) intégrées :** 25 formulations réelles de questions (modèles R01–R26 : 17 en entraînement, 4 en validation, 4 en test), 64 orthographes réelles de 33 proverbes (variante `real`, chaque orthographe dans un seul jeu), 15 vraies questions `NOT_FOUND` (`source: not_found_web`, 8 en validation, 7 en test) et 1 vraie question sur un de nos proverbes (`source: web_real`, test).
- **Moins de redondance :** 2 variantes tirées par modèle, au lieu de toutes les combinaisons. Environ 75 questions d'entraînement par proverbe, 15 en validation, 19 en test.
- **Proverbes jamais vus (généralisation) :** 10 proverbes mis de côté, tirés au hasard par section (3 + 4 + 3), listés dans `d2/heldout_proverbs.json` : BPM-001, 014, 026, 030, 034, 056, 058, 066, 071, 077. Ils n'ont **aucune** question d'entraînement dans `train_pairs.csv` et ne servent jamais de négatif (vérifié : 0 fuite). Ils restent dans l'index, la validation et le test (champ `seen_in_train: false`). En S5, on rapportera les scores séparément pour les proverbes vus et jamais vus.
- **Deux fichiers d'entraînement :** `train_pairs.csv` (81 proverbes, 6 075 paires) pour les **expériences** de S5, et `train_pairs_full.csv` (91 proverbes, 6 825 paires) pour entraîner le **modèle final** de l'application (S6), une fois les hyperparamètres choisis.
- **Validation :** 1 365 paires (1 215 sur des proverbes vus, 150 jamais vus) + 44 `NOT_FOUND` (dont 8 réels) + 12 `NO_PROVERB`. **Test :** 1 729 questions générées + 20 questions libres + 1 vraie question du web (en tout 1 558 sur des proverbes vus, 192 jamais vus) + 67 `NOT_FOUND` (dont 7 réels) + 12 `NO_PROVERB`. Total : **10 075 questions**, aucune avec des lettres latines.
- **Négatif difficile** (colonnes `negative_ar`, `negative_id`) pour chaque question : un des 3 proverbes les plus proches du bon selon TF-IDF sur caractères (par exemple, pour إذا جعت كل الرمان : les autres proverbes en إذا…), jamais un proverbe mis de côté. Pour MNRL, on utilise les colonnes (question, proverb_ar, negative_ar).
- `NOT_FOUND` : 24 vrais proverbes marocains absents du livre (12 en validation, 12 en test), posés avec tous les modèles de leur jeu et une variante. `NO_PROVERB` : 24 questions sans proverbe (12 + 12).
- **Non couvert :** les fautes et formulations que seuls de vrais utilisateurs produiraient en grand nombre (une collecte auprès de locuteurs reste la meilleure source pour le test), l'arabizi (darija en lettres latines, prévu en V2) et les questions qui décrivent seulement le sens sans citer de mots du proverbe. DarijaBERT n'encode que le proverbe en darija, donc il ne peut pas les retrouver par le sens.
- Les 20 questions libres du test sont un **brouillon écrit par Claude**, à relire et compléter à la main. Elles sont volontairement plus difficiles : darija moderne (بحال, إلا, كول, عندو), proverbe incomplet ou cité de façon indirecte.
- `index_keys.jsonl` : 284 clés (91 `exact`, 91 `partial`, 102 `half` = chaque moitié des proverbes coupés par une virgule, sans répéter une moitié identique au début). Aucune question ni clé n'est partagée entre deux fiches.
- Réalisme : un « début de proverbe » ne s'arrête jamais sur un petit mot (في، لوكان، إذا, ولا…). Pour un proverbe court, on ajoute un mot (« العاتق في الدار ») ; pour « زوجوني ولا نسلم », la variante est désactivée. Dans les mots-clés, « وال » devient « ال » (« الرفا والشرفا », pas « والرفا والشرفا »).
- Les textes sont **bruts** : la normalisation (S3) s'applique au moment de l'encodage, de la même façon aux questions et aux clés.
- Fichiers : `train_pairs.csv`, `train_pairs_full.csv`, `val_pairs.csv` (colonnes `qid, question, proverb_ar, negative_ar, entry_id, negative_id, template_id, intent, variant, seen_in_train` ; `proverb_ar` = le positif pour MNRL), `val_questions.jsonl` et `test_questions.jsonl` (avec les pièges, champs `split`, `source`, `seen_in_train`), `index_keys.jsonl`, `heldout_proverbs.json`. Le champ `intent` servira pour D3.

### D5 : données réelles du web (25/11)
- **Collecte :** recherches Google via Apify (`apify/google-search-scraper`, pays MA, environ 3 $), sur les 228 segments de nos proverbes (forme du livre et forme moderne, `web/queries_proverbes.txt`) et sur 120 formulations de questions, sur Facebook, TikTok, YouTube, X et le web (`web/queries_questions.txt`). En tout : 522 pages, 2 844 résultats, 376 recherches associées.
- **Stockage :** `web/raw/*_textes.json` ne garde que le titre, l'extrait et le domaine. Pas de nom, pas de pseudo, pas de lien.
- **Traitement (`web/process_web.py`) :** découpage en phrases (les phrases coupées par Google « … » sont repérées), filtre darija marocaine (au moins un marqueur marocain : كيعني, ديال, بزاف, واش, المغاربة… ; et aucun marqueur irakien, du golfe, égyptien, algérien ou tunisien), puis appariement approximatif avec nos proverbes (fenêtre glissante, similarité ≥ 0,8).
- **Résultats :**
  - `web/real_spellings.jsonl` : 81 orthographes réelles de 40 proverbes, dont 65 différentes du livre. Exemples : « قديم وغشيم بحال حمار السانية », « فحال اللي سرق غطات السيد يبات يجري ويصبح فبابو », et des variantes régionales : « التلم الأعوج من الثور الكبير », « كذب اللوز وصدق المشماش », « رخيصة موتة الفار بتهريس الخابية », « مدابزة الخماسة ».
  - `web/real_templates.jsonl` : 50 formulations réelles (« شنو أصل المثل {p} » 58 fois, « شنو معنى المثل المغربي: {p} » 41 fois, « منين جا المثل {p} » 33 fois…). 25 ont été retenues à la main (les autres sont du bruit).
  - `web/real_not_found.jsonl` : 38 questions réelles sur d'autres proverbes, dont 15 retenues à la main (« منين جا المثل المغربي "ماقدو فيل زادوه فيلة" », « شنو معنى المثل المغربي: اللي سبقك بليلة سبقك بحيلة »…).
  - Seulement 1 vraie question sur un de nos proverbes (« شنو كيعنيو بـ "دهن السير يسير" ») : ces proverbes anciens sont rarement discutés en ligne.
- **Limite :** l'appariement est automatique. Les orthographes et formulations retenues ont été relues par Claude, mais pas encore par un locuteur.

### Fichiers d'indexation
```
book_entries.json   ← fiches complètes (non encodées, lues après la recherche)
index_keys.jsonl    ← textes à encoder, une ligne par clé :
    {"key_id": "K0004", "entry_id": "BPM-002", "type": "exact",    "text": "قديم وغشيم في حال حمار السانيه"}
    {"key_id": "K0005", "entry_id": "BPM-002", "type": "spelling", "text": "قديم وغشيم فحال حمار السانيه"}
    {"key_id": "K0006", "entry_id": "BPM-002", "type": "partial",  "text": "قديم وغشيم في حال"}
index_vectors.npy   ← matrice (n_clés × 768), float32, lignes normalisées
index_meta.json     ← {"model", "normalization", "dim", "n_keys", "n_entries", "key_to_entry": [...]}
```
- On encode **seulement le proverbe en darija normalisé**, éventuellement plusieurs clés par proverbe. On garde le **meilleur score par fiche**.
- **Recherche :** `scores = index_vectors @ q` (produit scalaire = cosinus, car les vecteurs sont normalisés). Pour 91 proverbes, c'est instantané. Pour un très grand corpus, on utiliserait FAISS (HNSW / IVF), un index inversé (BM25) ou une recherche en deux étapes (rerank).
- Si le modèle ou la normalisation changent, il faut **reconstruire l'index**.

---

## 5. Normalisation de la darija en écriture arabe (S3)
Appliquée **de la même façon** aux questions et aux proverbes :
- supprimer les diacritiques (harakat) et le tatweel (ـ) ;
- unifier les alefs : أ إ آ → ا ; ة → ه ; ى → ي ; ڭ / گ → ك (ou garder une seule forme) ;
- في → ف (ou séparer la préposition) ; réduire les lettres répétées (مزيااان → مزيان) ;
- retirer la ponctuation ;
- optionnel, à tester : retirer les mots de remplissage (« شنو كيعني », « بغيت نسولك على »).

**Implémenté le 25/11 :** `normalize.py`, fonction `normaliser(texte, rules=DEFAULT_RULES, filler=False)`. Les 8 règles (`harakat`, `alef`, `ta_marbuta`, `alef_maqsura`, `gaf`, `punct`, `repeats`, `fi`) peuvent être activées séparément. في → ف **colle** la préposition au mot suivant (فحال), ce qui donne la même forme que l'écriture des utilisateurs. L'option `filler=True` retire, **dans les questions seulement**, 55 mots des modèles d'entraînement (T.., K01–K03, R..) qui n'apparaissent ni dans les proverbes, ni dans leurs formes modernes, ni dans leurs orthographes réelles (كيعني، فوقاش، ترجم، اصل…). Les mots présents dans un proverbe ou une de ses formes (شنو، الكلام، شي، مي، بيه، بغا، بحال، ولا، ليا) sont gardés.

**Mesure (`eval_s3.py` → `results/s3_normalisation.md` et `results/s3_marge_par_variante.png`), sur la validation (1 365 questions, 12 types de variantes dont les orthographes réelles, + 56 pièges dont 8 réels), avec un retriever TF-IDF sur n-grammes de caractères :**

| | Correspondance exacte | Marge moyenne | Top-1 | AUC trouvé / piège |
|---|---|---|---|---|
| Brut | 51,9 % | 0,555 | 99,9 % | 0,996 |
| Normalisé | 83,0 % | 0,587 | 99,9 % | 0,996 |
| Normalisé + remplissage retiré | 83,0 % | 0,622 | 99,9 % | 0,997 |

- Règles les plus utiles (ablation) : ponctuation (−18,4 points de correspondance si on la retire) et harakat/tatweel (−7,0). Les autres apportent moins de 2 points. ڭ/گ n'a aucun effet mesuré (absents des données), mais on la garde pour les utilisateurs.
- Vocabulaire : 5 082 → 2 060 mots distincts (−60 %).
- La variante `noisy` en profite le plus (marge 0,51 → 0,67). **La variante `real` (orthographes réelles du web) est la plus difficile** : correspondance 48 % → 60 % seulement, marge la plus basse après les mots-clés. La normalisation ne corrige ni la darija moderne ou régionale (`modern` 75 %, `messy` 64 %) ni les mots-clés : c'est au modèle (DarijaBERT fine-tuné) d'apprendre ces formes.
- Premières erreurs de TF-IDF en Top-1, sur les mots-clés seuls (98,9 %). La correspondance exacte est plus basse qu'avec la première version de D2 (96,5 %) : c'est voulu, les nouvelles variantes ne recopient plus le proverbe mot pour mot.
- ⚠️ **Le Top-1 reste à 100 %**, même pour les mots-clés seuls : avec 91 proverbes au vocabulaire très distinctif, deux mots rares suffisent à identifier le bon. Ce n'est pas un défaut des données, c'est la nature de la tâche (index fermé et petit). En S5, les retrievers se départageront sur la **marge**, la **détection du « non trouvé »** (AUC 0,99, donc plus parfaite) et les **questions libres** écrites à la main. L'écart deviendra plus visible avec la v2 (livre complet, plus de proverbes proches).
- **Décision :** normalisation complète pour les questions et les clés. Le retrait des mots de remplissage sera testé à nouveau avec DarijaBERT en S5.

---

## 5 bis. Représentations (S4)

**`s4_representations.py` → `results/s4_representations.md` et `results/s4_top1_par_representation.png`.** Les représentations encodent les 284 clés de l'index et les questions de validation (1 365 questions, dont 150 sur des proverbes jamais vus, + 56 pièges). Toutes voient les mêmes textes normalisés ; recherche par cosinus, meilleur score par fiche ; aucun fine-tuning. Word2Vec et FastText (skip-gram, 100 dimensions, fenêtre 5, 30 epochs) sont entraînés sur environ 12 000 phrases : questions d'entraînement, proverbes du livre et texte du web (D5). Ni la validation ni le test n'y sont.

| Représentation | Top-1 | MRR | AUC trouvé / piège | Top-1 mots-clés seuls | Top-1 jamais vus |
|---|---|---|---|---|---|
| BoW (mots) | 95,5 % | 0,970 | 0,946 | 40,7 % | 95,3 % |
| TF-IDF (mots) | 99,0 % | 0,993 | 0,957 | 91,2 % | 98,7 % |
| **TF-IDF (caractères 2-4)** | **99,9 %** | **1,000** | **0,996** | **98,9 %** | **100 %** |
| Word2Vec (moyenne) | 89,4 % | 0,919 | 0,906 | 6,6 % | 71,3 % |
| Word2Vec (moyenne pondérée IDF) | 93,9 % | 0,955 | 0,950 | 31,9 % | 85,3 % |
| FastText (moyenne) | 93,0 % | 0,953 | 0,925 | 27,5 % | 89,3 % |
| FastText (moyenne pondérée IDF) | 97,1 % | 0,983 | 0,968 | 67,0 % | 98,0 % |
| DarijaBERT sans fine-tuning (moyenne des tokens) | 93,3 % | 0,947 | 0,947 | 45,1 % | 94,7 % |
| **DarijaBERT fine-tuné (S5)** | **99,6 %** | **0,997** | **0,994** | **94,5 %** | **99,3 %** |

- **Meilleure représentation sans apprentissage : TF-IDF sur caractères.** Les n-grammes de caractères résistent aux fautes, aux variantes d'orthographe et aux formes modernes. C'est la baseline à battre en S5.
- **Les mots-clés seuls séparent les méthodes.** Une moyenne de vecteurs de mots noie les 2 mots du proverbe parmi les mots de la question (« شنو معنى المثل اللي فيه… »). La pondération IDF corrige en partie : FastText passe de 27,5 % à 67 % sur cette variante, et de 93,0 % à 97,1 % au total.
- **Proverbes jamais vus :** Word2Vec chute (71 %), car il a rarement vu leurs mots. FastText résiste (89 %, puis 98 % pondéré) grâce aux morceaux de mots (n-grammes de caractères).
- La marge n'est comparable qu'entre représentations du même type (creuses ou denses).
- **DarijaBERT sans fine-tuning** (93,3 %) est en dessous de FastText : il a été entraîné à deviner des mots masqués, pas à comparer une question et un proverbe. Les avertissements `UNEXPECTED` / `MISSING` au chargement sont normaux (tête MLM et « pooler » non utilisés).
- **Tokenisation (`s4_tokenisation.py` → `results/s4_tokenisation.md`) :** vocabulaire WordPiece de 80 000 tokens. Aucun `[UNK]` sur les proverbes ni sur les orthographes du web ; 1,3 à 1,5 token par mot (par exemple « السانيه » → « السان ##يه »). Sur les questions brutes, 0,73 % de `[UNK]` (harakat, tatweel, lettres répétées), 0 % après normalisation, et la fragmentation baisse (1,33 → 1,24 token par mot) : la normalisation de S3 aide aussi DarijaBERT.

## 5 ter. Fine-tuning de DarijaBERT (S5)

**`s5_finetune.py` → `models/darijabert-proverbes-v1`, `results/s5_finetune.md`.** Fine-tuning contrastif avec `sentence-transformers` sur `train_pairs.csv` (6 075 triplets question / bon proverbe / négatif difficile, 81 proverbes) : mean pooling, `MultipleNegativesRankingLoss`, batches `NO_DUPLICATES` de 32, lr 2e-5, warmup 10 %, fp16, 3 epochs (570 étapes, 10 min 37 s sur RTX 4060). La meilleure epoch est choisie sur le MRR@10 de validation.

- La perte passe de 0,38 à 0,001. Le score de validation atteint son maximum à l'epoch 2 et reste stable à l'epoch 3 : pas de sur-apprentissage visible.
- **Validation (mêmes mesures que S4) : Top-1 93,3 % → 99,6 %, MRR 0,947 → 0,997, AUC trouvé / piège 0,947 → 0,994, mots-clés 45 % → 94,5 %, proverbes jamais vus 99,3 %.** La marge des vecteurs denses triple (0,166 → 0,504) : les bonnes réponses se détachent nettement.
- **Mais le fine-tuning ne bat pas TF-IDF sur caractères sur la validation** (99,9 %, AUC 0,996, mots-clés 98,9 %). Les deux sont quasi à égalité ; DarijaBERT reste un peu en dessous sur les mots-clés seuls. Sur ces questions, qui citent presque toujours des mots du proverbe, une méthode à base de caractères suffit.
- **Compatibilité :** `sentence-transformers` 5.2.2 appelle `Trainer._nested_gather`, retiré de `transformers` 5.5.0. `s5_finetune.py` ajoute une petite fonction de remplacement quand elle manque (identité sur un seul GPU).
### Évaluation finale sur le test (`s5_evaluate.py` → `results/s5_test.md`, `s5_test_erreurs.md`, `s5_test.png`)

Test : 1 750 questions avec un proverbe du livre (dont 192 sur des proverbes jamais vus, 20 questions libres, 1 vraie question du web, 19 orthographes réelles) et 79 pièges (dont 7 vrais du web). **Le seuil « non trouvé » de chaque méthode et le poids de la combinaison sont choisis sur la validation** (meilleure précision équilibrée = moyenne de « bon proverbe trouvé » et « piège rejeté ») ; le test n'a servi qu'une fois. Poids retenu : 0,4 × TF-IDF + 0,6 × DarijaBERT.

| Méthode | Top-1 | AUC trouvé / piège | Bon proverbe trouvé (avec seuil) | Pièges rejetés | Précision équilibrée |
|---|---|---|---|---|---|
| TF-IDF (caractères 2-4) | 100 % | 0,997 | 93,4 % | 100 % | 96,7 % |
| DarijaBERT fine-tuné | 99,2 % | 0,991 | **96,2 %** | 97,5 % | 96,8 % |
| **Combinaison 0,4 TF-IDF + 0,6 DarijaBERT** | **100 %** | **0,997** | 94,7 % | **100 %** | **97,3 %** |

Par type de question (bon proverbe trouvé avec seuil, TF-IDF / DarijaBERT / combinaison) :
- proverbes vus : 93,3 / **96,9** / 95,4 % ; proverbes **jamais vus : 93,7** / 90,0 / 90,0 % ;
- orthographes réelles du web : 100 / 100 / 100 % ; darija moderne + faute : 94,5 / 96,1 / 95,6 % ;
- **mots-clés seuls : 8,8 / 53,8 / 26,4 %** ; questions libres : 95 / 100 / 100 % ;
- la vraie question du web (« شنو كيعنيو بـ "دهن السير يسير" », proverbe jamais vu) : trouvée par TF-IDF seulement.

**Analyse des erreurs :**
- **Aucune méthode ne donne jamais un mauvais proverbe sur le test.** Toutes les erreurs sur les vraies questions sont des « non trouvé » alors que le bon proverbe était bien en tête, mais avec un score un peu sous le seuil (116 pour TF-IDF, 67 pour DarijaBERT, 91 pour la combinaison). Le système est **prudent** : il préfère dire « je ne sais pas » que se tromper, ce qui est le bon comportement pour un RAG (pas d'invention).
- **Les mots-clés seuls en sont la cause principale.** Une question comme « شنو معنى المثل اللي فيه حمار والسانية » ne partage que deux mots avec le proverbe, donc son score reste bas. DarijaBERT fine-tuné garde des scores plus hauts sur ces questions (53,8 % trouvés contre 8,8 % pour TF-IDF).
- **Pièges :** seul DarijaBERT en accepte 2 (« خوك خوك لا يغرك صاحبك » rattaché à « صاحبك العزيز… » à cause du mot commun « صاحبك »). TF-IDF et la combinaison rejettent les 79.
- **Conclusion S5 :** sur le Top-1 seul, TF-IDF sur caractères suffit (100 %). Le fine-tuning de DarijaBERT apporte surtout des **scores mieux calibrés** (plus de bons proverbes au-dessus du seuil, en particulier pour les mots-clés). La **combinaison** donne le meilleur système complet (97,3 %, 0 piège accepté) : c'est elle à utiliser dans l'application.
- **Règle de l'écart (testée, rejetée) :** répondre aussi quand le premier proverbe dépasse le deuxième d'un certain écart, même sous le seuil (seuil et écart choisis ensemble sur la validation). **Aucun gain** : pour TF-IDF et la combinaison, l'écart choisi (0,40 et 0,38) ne se déclenche jamais ; pour DarijaBERT (écart 0,20), on retrouve un peu plus de bons proverbes (96,2 → 96,9 %, mots-clés 53,8 → 60,4 %) mais on accepte 4 pièges au lieu de 2 (précision équilibrée 96,8 → 95,9 %). Raison : un piège qui partage un mot avec **un seul** proverbe du livre (« خوك خوك لا يغرك صاحبك » / « صاحبك العزيز… ») se détache lui aussi nettement des autres. L'écart ne distingue donc pas une vraie réponse d'un piège bien déguisé.
- **Pistes restantes :** retirer les mots de remplissage des questions (S3, `filler=True`), ce qui remonte les scores des questions par mots-clés ; plus de pièges dans la validation pour régler le seuil plus finement (seulement 56).
- **Reste à faire (S5) :** ~~le générateur~~ (fait, voir 5 quater), puis S6 (application).

## 5 quater. Générateur : SLM avec prompt, sans fine-tuning (S5)

**Choix (25–26/11) :** pas d'encodeur-décodeur (mT5/mT0) ni de fine-tuning du générateur : le retriever renvoie déjà la fiche du livre, le générateur n'a qu'à la reformuler. On compare **Qwen2.5-0.5B-Instruct** et **Qwen2.5-1.5B-Instruct** (Apache 2.0), chacun avec le prompt seul ou avec 1 exemple résolu.

**D3 (`build_d3.py` → `d3/`) :** pour chaque question de D2, la fiche du bon proverbe et une **réponse de référence composée uniquement à partir des champs de la fiche** selon le type de demande. Quand le livre ne donne pas l'information, la référence le dit (« Le livre ne cite pas d'équivalent… »). 1 620 entraînement (non utilisés, pas de fine-tuning), 364 validation, 576 test.

**Conception (`s5_generate.py`) :**
- **Le modèle ne reçoit que du français** : traduction, usage, explication, définitions, équivalents, plus une phrase « L'utilisateur demande : … ».
- **Le code ajoute lui-même** le proverbe en arabe (copié du livre) au début et la source avec la page à la fin. Le modèle ne peut donc ni déformer l'arabe ni se tromper de page. (Premier essai, où le modèle recevait la question en darija et devait recopier le proverbe : le 0.5B répondait en arabe dans 94 % des cas, bouclait et déformait les noms.)
- **Détecteur de type de demande** par règles sur la question normalisée (فوقاش → usage, منين جا → origine, كلمة → mot, بالفرنسية → équivalent…) : 100 % sur la validation, 98,3 % sur le test (les écarts sont surtout des questions libres classées « sens », ce qui est juste).
- **v1** : toute la fiche en français, consigne générale, décodage glouton, `repetition_penalty` 1,1, `no_repeat_ngram_size` 4 ; le « 1 exemple » porte toujours sur un autre proverbe.
- **v2 (26/11, les 5 améliorations combinées + 1 correctif)** :
  1. `repetition_penalty` 1,0 (à 1,1 il pénalisait justement les mots de la fiche que le modèle doit reprendre) ;
  2. **seulement les champs utiles à la demande** (traduction → Traduction ; usage/exemple → Usage + Traduction ; origine → Explication + Traduction ; mot → Définitions ; équivalent → Équivalents + Traduction ; sens → Traduction + Usage + Explication) ;
  3. **si le livre n'a pas l'information demandée** (pas d'équivalent, pas d'histoire…), le code répond lui-même sans appeler le modèle (« Le livre ne cite pas d'équivalent… » + la traduction) ;
  4. **2 exemples résolus du même type de demande** (pris dans D3 train, sur d'autres proverbes) et une **longueur maximale par type** (60 à 170 tokens) ;
  5. **garde-fou** : si la réponse du modèle a moins de 50 % de mots de la fiche, contient de l'arabe ou un nombre absent de la fiche, on affiche la réponse composée à partir de la fiche ;
  6. **correctif** : le `no_repeat_ngram_size` de Hugging Face regarde aussi le prompt, donc il **interdisait au modèle de recopier la fiche** et le forçait à déformer les mots (« littérement », « La Fontane », « Montaign », sans doute aussi « tommer » en v1). Remplacé par la même règle appliquée seulement au texte écrit par le modèle.

**Résultats sur le test (576 questions, `results/s5_generateur_test.md`).** Ce que le modèle écrit lui-même, avant garde-fou :

| Configuration | ROUGE-L | Fidélité à la fiche | Temps / réponse |
|---|---|---|---|
| Qwen2.5-0.5B, v1 prompt seul | 0,222 | 30,2 % | 1,16 s* |
| Qwen2.5-0.5B, v1 1 exemple | 0,241 | 30,1 % | 1,56 s* |
| Qwen2.5-0.5B, v1 1 exemple + correctif 6 seul | 0,359 | 55,9 % | 0,44 s |
| **Qwen2.5-0.5B, v2** | **0,704** | **85,1 %** | **0,23 s** |
| Qwen2.5-1.5B, v1 prompt seul | 0,156 | 11,0 % | 0,62 s |
| Qwen2.5-1.5B, v1 1 exemple | 0,199 | 19,1 % | 0,98 s |
| Qwen2.5-1.5B, v1 1 exemple + correctif 6 seul | 0,242 | 24,6 % | 0,66 s |
| Qwen2.5-1.5B, v2 | 0,603 | 70,5 % | 0,49 s |

(*mesurés pendant que d'autres calculs tournaient. Premier passage de v2 **sans le correctif 6** : 0,301 / 43,1 % pour le 0.5B et 0,320 / 35,3 % pour le 1.5B ; fichiers dans `results/v2_avant_correctif/`. Le correctif est donc l'amélioration la plus importante.)

Réponse finale affichée :

| Configuration | Écrite par le SLM | Info absente (réponse du code) | Remplacée par le garde-fou | ROUGE-L | Fidélité |
|---|---|---|---|---|---|
| **Qwen2.5-0.5B, v2** | **75,0 %** | 21,0 % | **4,0 %** | 0,744 | 83,1 % |
| Qwen2.5-1.5B, v2 | 61,6 % | 21,0 % | 17,4 % | 0,746 | 78,8 % |

Par type de demande (0.5B v2, ROUGE / fidélité) : équivalent 0,92 / 90 %, origine 0,88 / 98 %, exemple 0,78 / 74 %, sens 0,65 / 93 %, générique 0,62 / 87 %, usage 0,59 / 72 %.

- **Le 0.5B v2 est le meilleur** : le plus fidèle, le plus rapide (0,23 s par réponse), et le garde-fou ne le remplace que dans 4 % des cas. Le 1.5B reformule davantage avec ses propres mots (« il exprime que l'effort récompense », « le jugement ou l'expertise d'un chef ») : c'est plus naturel, mais il ajoute des interprétations absentes du livre, d'où 17 % de remplacements.
- **Le plus grand modèle n'est toujours pas le meilleur** pour cette tâche, où il faut reformuler fidèlement un texte fourni plutôt qu'utiliser ses connaissances.
- **Erreurs qui restent** (non détectées par la mesure de fidélité, qui ne regarde que les mots) : quelques **inversions de sens** (« les profiteurs … ne profitent pas du dommage des autres ») et des phrases d'usage inventées à partir des mots de la fiche (« Il est utilisé pour comprendre que… »). Les demandes « usage » et « exemple » restent les plus difficiles.
- **Ablation (part de chaque changement)** : on a relancé la v1 (1 exemple) avec seulement le correctif 6. Calculé sur les mêmes 455 questions où le livre a l'information, la fidélité brute évolue ainsi :

  | Modèle | v1 | + correctif 6 | + améliorations 1 à 5 (= v2) |
  |---|---|---|---|
  | 0.5B | 30,1 % | 55,3 % (+25) | 85,1 % (+30) |
  | 1.5B | 20,1 % | 26,2 % (+6) | 70,5 % (+44) |

  Pour le **0.5B**, le correctif et les améliorations du prompt comptent à peu près autant. Pour le **1.5B**, le correctif aide peu : ses inventions ne viennent pas du bug, mais de ce qu'il ajoute de ses propres connaissances (équivalents inventés, interprétations). Ce sont le **prompt ciblé, les exemples du même type et la longueur limitée** qui le ramènent vers la fiche. Avec le correctif seul, 45 % des réponses du 0.5B et 89 % de celles du 1.5B seraient encore remplacées par le garde-fou.
- **Évaluation manuelle (26/11, `annotation/`, `results/s5_evaluation_claude.md`)** : 60 réponses finales du 0.5B v2 tirées au hasard dans le test (10 par type de demande, graine fixe), annotées à l'aveugle (origine de la réponse cachée) selon 4 critères. **Annotateur : Claude**, pas encore relu par un humain : chiffres à confirmer (la grille vide `grille_annotation_generateur.xlsx` permet une annotation humaine et une comparaison).

  | | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
  |---|---|---|---|---|---|
  | Toutes les réponses affichées (60) | **72 %** [59–81] | 83 % | 18 % | 97 % | 92 % |
  | Écrites par le SLM (45) | 62 % [48–75] | 78 % | 24 % | 96 % | 89 % |
  | Écrites par le code ou le garde-fou (15) | 100 % | 100 % | 0 % | 100 % | 100 % |

  (Entre crochets : intervalle de confiance à 95 %, Wilson ; avec 60 réponses il fait environ ±12 points.) Par type : équivalent 100 %, origine 90 %, sens 80 %, exemple 80 %, usage 60 %, **générique 20 %**.
  - **L'erreur typique** : quand l'usage du livre est une expression courte sans verbe (« Fierté déplacée », « Rêves et chimères », « Décisions hâtives »), le modèle la transforme en phrase « On l'emploie quand… » et invente ou inverse le sens (« quand le rêve devient réalité », « quand on se déplace de manière déplacée »). Quand l'usage commence déjà par « Quand… », il le recopie correctement.
  - **Il recopie parfois les exemples du prompt** : « quand le négligeable devient très précieux » (usage d'un des exemples résolus) apparaît dans 2 réponses sur d'autres proverbes.
  - Il présente aussi parfois l'usage comme une traduction (« se traduit par : « Le risque écarté » »).
  - **Ces erreurs échappent au garde-fou**, car elles réutilisent les mots de la fiche (fidélité élevée). Piste : vérifier que la phrase d'usage de la réponse contient bien les mots de l'usage du livre, sinon afficher la réponse composée.
- **v2.1 : garde-fou ciblé (26/11)**, conçu à partir de ces erreurs. Le texte généré est identique à la v2 ; seule la décision de le garder change. La réponse du modèle est remplacée par la réponse composée si :
  - l'usage du livre n'y est pas repris (moins de 60 % de ses mots) ;
  - la traduction manque pour une demande de sens ;
  - ce qui est présenté comme « traduction » ne vient pas de la traduction ;
  - pour l'origine, l'explication n'est pas reprise (moins de 30 %) ;
  - deux mots de suite sont recopiés des exemples du prompt (hors tournures communes).

  | 0.5B | Écrite par le SLM | Info absente (code) | Garde-fou | ROUGE-L final | Correcte (annotation, 60 réponses) |
  |---|---|---|---|---|---|
  | v2 | 75,0 % | 21,0 % | 4,0 % | 0,744 | 72 % |
  | **v2.1** | 51,4 % | 21,0 % | 27,6 % | 0,854 | **98 % (59/60), estimation optimiste** |

  Sur les 45 réponses du SLM annotées, le nouveau garde-fou bloque 16 des 17 réponses fausses ou partielles et ne rejette qu'une réponse juste (« On l'emploie quand on veut lésiner » : juste mais incomplète). **Le prix** : le SLM n'écrit plus que la moitié des réponses ; les autres sont composées à partir de la fiche, donc moins variées mais justes. **Limite** : le garde-fou a été réglé sur ces mêmes 60 réponses, donc les 98 % sont optimistes. Pour un chiffre honnête, il faut annoter un nouvel échantillon qui n'a pas servi à le concevoir.
- **Mesure honnête de la v2.1 (26/11, `annotation/grille_v2.1_nouvel_echantillon.xlsx`, `results/s5_evaluation_v2.1_nouvel_echantillon.md`)** : 60 **nouvelles** réponses du test (10 par type de demande, graine 7, en excluant les 60 du premier échantillon), donc jamais vues pendant le réglage du garde-fou. Annotateur : Claude, à relire.

  | 0.5B v2.1 | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
  |---|---|---|---|---|---|
  | **Toutes les réponses affichées (60)** | **90 %** [80–95] | **97 %** [89–99] | 7 % | 98 % | 95 % |
  | Écrites par le SLM (31) | 81 % [64–91] | 94 % | 13 % | 97 % | 90 % |
  | Code ou garde-fou (29) | 100 % | 100 % | 0 % | 100 % | 100 % |

  Le chiffre à retenir pour le rapport est donc **90 % de réponses correctes** (et non les 98 % estimés sur l'échantillon de réglage). C'est 18 points de plus que la v2 (72 %), avec un intervalle de confiance qui ne recoupe pas celui de la v2. Les 6 erreurs restantes : un ajout inventé après un usage juste (« ou l'on se déplace dans un autre lieu »), une phrase d'usage vide de sens, un mot changé (« inconscientes » au lieu de « inconsidérées »), et une demande d'équivalent où le modèle ne donne que la traduction alors que la fiche en cite deux. Le garde-fou ne contrôle pas encore ce dernier cas ; l'ajouter maintenant reviendrait à régler sur ce deuxième échantillon.
- **Choix pour l'application :** générateur **Qwen2.5-0.5B v2.1** (prompt ciblé + réponses du code + garde-fou ciblé), le proverbe en arabe et la source étant ajoutés par le code.

## 5 quinquies. Application (S6)

**Lancer :** depuis le dossier du projet, `python -X utf8 -m uvicorn app.server:app --port 8000`, puis ouvrir http://localhost:8000. Les modèles se chargent au démarrage (environ 15 s, GPU).

**Fichiers :**
- `app/pipeline.py` : la classe `DarijaQA`, qui fait le système complet. Il peut aussi se lancer seul : `python -X utf8 app/pipeline.py "question"`.
- `app/server.py` : l'API FastAPI.
- `app/static/index.html` : l'interface web.
- `app/static/calligraphy/` : les 91 images, extraites du zip.

**Ce que fait le système :**
1. **Retriever :** la question est normalisée, puis notée avec 0,4 × TF-IDF caractères + 0,6 × DarijaBERT fine-tuné (`models/darijabert-proverbes-v1`).
2. **Seuil :** si le meilleur score est d'au moins 0,574, le proverbe est accepté. Entre 0,45 et 0,574, on répond « non trouvé » mais on propose jusqu'à 3 proverbes proches (score ≥ 0,40), que l'utilisateur peut choisir. Sur la validation, 98 % des bons proverbes rejetés par le seuil sont quand même premiers, alors que les pièges ont un score médian d'environ 0,30. Sous 0,45, on répond « non trouvé » sans suggestion.
3. **Générateur :** Qwen2.5-0.5B v2.1. Le type de demande est détecté par règles. Si le livre n'a pas l'information, le code répond lui-même ; sinon le SLM écrit la réponse à partir de la fiche ciblée, puis le garde-fou la vérifie.
4. **Ajouts du code :** le proverbe en arabe, sa calligraphie, la source avec la page et la section, et la mention « autre époque » pour les 9 proverbes sensibles.

**API :**
- `POST /api/ask` avec `{"question": "...", "intent": "meaning" | "usage" | "origin" | null, "entry_id": null}` ; `intent` vaut `null` en mode automatique, `entry_id` sert quand l'utilisateur choisit une suggestion.
- `GET /api/proverbes`
- `GET /api/health`

La réponse JSON contient le proverbe, le score, le type de demande, l'origine de la réponse (SLM, code ou garde-fou), la raison du garde-fou et le texte brut du modèle.

**Choix de la demande (27/11) :** le projet annonce d'expliquer le **sens**, l'**usage** et l'**origine** d'un proverbe. L'interface demande donc d'abord « Que voulez-vous savoir ? » avec 3 boutons (Le sens / L'usage / L'origine, « sens » par défaut) et un 4ᵉ « Automatique » (détection par règles dans la question, qui couvre aussi équivalent, mot et exemple). Avec un choix explicite, l'utilisateur peut écrire seulement le proverbe ; le type de demande n'a plus à être deviné, ce qui retire une source d'erreur (le détecteur se trompait sur 1,7 % du test, surtout des questions libres). L'API reçoit `"intent": "meaning" | "usage" | "origin" | null`, et la réponse indique si la demande a été choisie ou détectée.

**Interface :**
- la question en darija (champ de droite à gauche) et 6 exemples cliquables (sens, usage, origine, équivalent, mots-clés, question hors du livre) ;
- une carte de réponse avec la calligraphie, le proverbe, la traduction, l'explication et la source ;
- des étiquettes : type de demande détecté, qui a écrit la réponse, score ;
- la réponse écartée par le garde-fou, consultable (utile pour la démonstration) ;
- les suggestions quand le proverbe n'est pas trouvé ;
- la liste des 91 proverbes.

**Temps de réponse mesurés :** environ 2 s quand le SLM écrit, moins de 0,1 s quand le code répond seul.

**Limites connues :**
- Les questions faites seulement de mots-clés déformés (par exemple « شري وركوب وحليب » pour « اشر واركب واشر واحلب ») tombent sous le seuil ; avec les mots du proverbe, elles passent.
- Le retriever utilisé est la v1, entraînée sans la validation. On pourrait le réentraîner avec `s5_finetune.py --full` pour la version finale, mais le seuil et le poids ont été réglés sur la v1.

## 6. Évaluation prévue (S5)
- **Retriever :** Top-1, Top-5, MRR, et détection du « non trouvé » (précision et rappel selon le seuil).
- **Comparaison :** TF-IDF sur n-grammes de caractères (baseline), Word2Vec/FastText (moyenne des vecteurs de mots, éventuellement pondérée TF-IDF), DarijaBERT sans fine-tuning, DarijaBERT fine-tuné. Option : un LSTM comme baseline RNN.
- **Générateur :** ROUGE par rapport aux explications de référence, plus une évaluation humaine de la **fidélité au livre** (pas d'invention). Comparer : prompt seul, décodeur fine-tuné (LoRA), mT5 / mT0.

---

## 7. Résultats déjà mesurés
- **OCR Tesseract** (photo de la page 10) : arabe ≈ **33 % de CER** même après prétraitement (calligraphie maghrébine : ف a son point en dessous, ق un seul point au-dessus), français ≈ **1 %**. Conclusion : l'arabe se transcrit à la main (ou avec un modèle de vision), le français passe par l'OCR.
- **OCR « FULL TEXT » d'archive.org :** contient **0 caractère arabe**, et le français est bruité par les bordures décoratives. D'où l'utilisation du PDF Word.
- **Translittération arabizi → arabe (DODa) :** sur 1 000 phrases jamais vues, CER 17,0 % (règles) → 7,8 % (dictionnaire + règles) ; précision par mot 36 % → 67 %. Retrieval TF-IDF sur caractères après translittération : Top-1 = **93,7 %** (63 idiomes). Fuite de données détectée et corrigée : 57 des 63 idiomes DODa apparaissent aussi dans les phrases DODa.

---

## 8. Fichiers produits
- `Boudi-w2.pdf` : rapport S2, version RAG ; **à mettre à jour avec les 91 proverbes**
- `book_entries.json` / `book_entries.csv` : les 91 fiches (relues le 25/11)
- `bouquet_proverbes_extrait_47p.pdf` : l'extrait de 47 pages (source du français)
- `images_calligraphie_91.zip` : les 91 images de calligraphie, `calligraphy/BPM-xxx.jpg` (chemin donné par `proverb_ar_image`)
- `build_d2.py` → `d2/` : génération de D2 et des clés d'index (l'ancien `build_questions.py` n'a pas été retrouvé)
- `web/` : données réelles (D5). `queries_*.txt` (requêtes Google), `raw/*_textes.json` (résultats, texte seul), `process_web.py` → `real_*.jsonl`. Ordre de reconstruction : `python src/process_web.py`, puis `python src/build_d2.py`, puis `python src/eval_s3.py`.
- `normalize.py` : normalisation S3 (à importer partout : index, entraînement, application)
- `eval_s3.py` → `results/` : mesure de l'effet de la normalisation (tableaux + figure pour le rapport S3)
- `s4_representations.py` → `results/s4_*` : comparaison des représentations (BoW, TF-IDF, Word2Vec, FastText, DarijaBERT avec `--bert`, modèle fine-tuné avec `--finetuned models/darijabert-proverbes-v1`)
- `s4_tokenisation.py` → `results/s4_tokenisation.md` : découpage de DarijaBERT, brut vs normalisé
- `s5_finetune.py` → `models/darijabert-proverbes-v1` (81 proverbes, expériences) ; `--full` → `models/darijabert-proverbes-v1-full` (91 proverbes, application)
- `s5_evaluate.py` → `results/s5_test*` : évaluation finale sur le test (TF-IDF, DarijaBERT fine-tuné, combinaison ; seuil et poids choisis sur la validation)
- `build_d3.py` → `d3/` : D3 (question + fiche → réponse de référence) ; `s5_generate.py gen|eval` → `results/gen_*`, `results/s5_generateur_test.md` : générateur Qwen2.5 0.5B / 1.5B avec prompt
- `annotation/` : `build_grid.py` / `score_grid.py` (évaluation manuelle du générateur) ; grilles `grille_annotation_generateur_claude.xlsx` (v2) et `grille_v2.1_nouvel_echantillon.xlsx` (v2.1), annotées par Claude ; `grille_annotation_generateur.xlsx` vide, pour une annotation humaine
- `app/` : application S6 (`pipeline.py`, `server.py`, `static/index.html`) ; `.claude/launch.json` pour la lancer depuis Claude Code
- `verification.pdf` : images arabes face aux transcriptions
- Scripts : `build_entries_pdf.py` (fiches depuis le PDF), `build_questions.py` (D2/D3), `translit.py` (arabizi → arabe), `ocr_eval.py`, `explore.py` (statistiques et figures), `colab_darijabert_check.py` (vérifier la tokenisation DarijaBERT sur Colab)

---

## 9. Prochaines étapes
1. ~~Vérifier les transcriptions `ar_check` et relire les fiches~~ : fait le 25/11. Arabe : 91/91 relus sur les images, 2 corrigés. Français : 98 corrections d'OCR, recoupées avec le texte du PDF et l'OCR d'archive.org ; les fiches n° 19 et 79 ont été restructurées.
2. Mettre à jour le rapport S2 avec les vrais chiffres (91 proverbes, environ 3 800 questions).
3. ~~Générer `index_keys.jsonl`, `train_pairs.csv`, `val_pairs.csv`, `test_questions.jsonl`~~ : fait le 25/11 (voir section 4). **Reste à faire :** relire les 20 questions `manual_draft` du test (dans `MANUAL_TEST` de `build_d2.py`) et en écrire quelques-unes soi-même, puis relancer `python src/build_d2.py`.
4. ~~S3 : module de normalisation + mesure de son effet~~ : fait le 25/11 (voir section 5). Reste à rédiger le rapport `Boudi-w3.pdf` à partir de `results/s3_normalisation.md`.
5. ~~S4–S5 : indexation, fine-tuning de DarijaBERT (v1), comparaison des retrievers, puis le générateur~~ : fait (sections 5 bis à 5 quater).
5 bis. ~~S6 : application~~ : fait le 26/11 (section 5 quinquies). Reste : les rapports S2 à S6 et la relecture humaine des deux grilles d'annotation.
6. En parallèle : scanner le reste du livre papier → v2 (fine-tuning depuis DarijaBERT d'origine sur tout).

---

## 10. Concepts expliqués pendant la discussion (rappel rapide)
- **BERT (MLM) :** on masque environ 15 % des tokens (80 % `[MASK]`, 10 % token au hasard, 10 % inchangés) ; le modèle prédit le token parmi tout le vocabulaire (softmax), en lisant le contexte des deux côtés.
- **Word2Vec :**
  - le vocabulaire $V$ = les mots distincts du corpus vus au moins `min_count` fois ;
  - réseau à 3 couches : one-hot ($V$) → $W$ ($V\times d$) → couche cachée linéaire ($d$) → $W'$ ($d\times V$) → softmax ;
  - **CBOW** : moyenne des vecteurs du contexte (le mot central est caché), puis prédiction de ce mot ;
  - **Skip-gram** : prédiction des mots du contexte à partir du mot central (la sortie reste de taille $V$ ; le nombre de termes dans la perte dépend de $m$) ;
  - **fenêtre $m$** : coulisse mot par mot, coupée aux bords de la phrase, réduite au hasard entre 1 et $m$ ;
  - **negative sampling** : sigmoïdes sur le vrai mot + $k$ mots au hasard, au lieu du softmax sur $V$ ;
  - à la fin, on garde $W$ (les vecteurs des mots) ; vecteur d'une phrase = moyenne des vecteurs de ses mots.
- **Perte contrastive :** $J=-\log\frac{e^{s\cdot\text{sim}(q_i,p_i)}}{\sum_j e^{s\cdot\text{sim}(q_i,p_j)}}$ ; c'est une classification « lequel des $N$ proverbes est le bon ? ». Les négatifs empêchent l'effondrement.
- **mT5 :** encodeur-décodeur multilingue (101 langues), pré-entraîné par *span corruption* ; il doit être fine-tuné. Usages typiques : traduction, résumé, QA générative, reformulation.
