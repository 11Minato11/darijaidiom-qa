# S4 : représentations pour retrouver le proverbe (validation, sans fine-tuning)

Validation : 1365 questions (1215 sur des proverbes vus à l'entraînement, 150 jamais vus) et 56 pièges. Index : 284 clés pour 91 fiches. Mêmes textes normalisés (`normalize.py`) pour toutes les représentations ; cosinus ; meilleur score par fiche. Word2Vec et FastText (skip-gram, 100 dimensions, fenêtre 5, 30 epochs) sont entraînés sur 9010 phrases : questions d'entraînement, proverbes du livre et texte du web (D5).

## Résultats globaux

| Représentation | Top-1 (%) | Top-5 (%) | MRR | Marge | AUC trouvé / piège | Top-1 vus (%) | Top-1 jamais vus (%) |
|---|---|---|---|---|---|---|---|
| BoW (mots) | 95.5 | 98.1 | 0.970 | 0.601 | 0.946 | 95.6 | 95.3 |
| TF-IDF (mots) | 99.0 | 99.6 | 0.993 | 0.650 | 0.957 | 99.0 | 98.7 |
| TF-IDF (caractères 2-4) | 99.9 | 100.0 | 1.000 | 0.587 | 0.996 | 99.9 | 100.0 |
| Word2Vec (moyenne) | 89.4 | 94.7 | 0.919 | 0.098 | 0.906 | 91.6 | 71.3 |
| Word2Vec (moyenne pondérée IDF) | 93.9 | 97.6 | 0.955 | 0.134 | 0.950 | 95.0 | 85.3 |
| FastText (moyenne) | 93.0 | 98.3 | 0.953 | 0.118 | 0.925 | 93.4 | 89.3 |
| FastText (moyenne pondérée IDF) | 97.1 | 99.9 | 0.983 | 0.150 | 0.968 | 97.0 | 98.0 |
| DarijaBERT sans fine-tuning | 93.3 | 96.2 | 0.947 | 0.166 | 0.947 | 93.1 | 94.7 |
| DarijaBERT fine-tuné | 99.6 | 99.8 | 0.997 | 0.504 | 0.994 | 99.7 | 99.3 |

La marge (score du bon proverbe moins celui du meilleur mauvais) ne se compare qu'entre représentations du même type : les vecteurs denses (Word2Vec, FastText, DarijaBERT) donnent des cosinus naturellement plus serrés que les vecteurs creux (BoW, TF-IDF).

## Top-1 (%) par variante

| Variante | BoW (mots) | TF-IDF (mots) | TF-IDF (caractères 2-4) | Word2Vec (moyenne) | Word2Vec (moyenne pondérée IDF) | FastText (moyenne) | FastText (moyenne pondérée IDF) | DarijaBERT sans fine-tuning | DarijaBERT fine-tuné |
|---|---|---|---|---|---|---|---|---|---|
| exact | 100.0 | 100.0 | 100.0 | 99.3 | 100.0 | 100.0 | 100.0 | 99.3 | 100.0 |
| partial_start | 100.0 | 100.0 | 100.0 | 88.4 | 97.8 | 91.3 | 98.6 | 91.3 | 100.0 |
| partial_end | 98.5 | 98.5 | 100.0 | 91.0 | 97.0 | 92.5 | 97.8 | 92.5 | 100.0 |
| spelling | 100.0 | 100.0 | 100.0 | 95.7 | 98.6 | 100.0 | 100.0 | 99.3 | 100.0 |
| modern | 97.5 | 97.5 | 100.0 | 92.5 | 93.8 | 97.5 | 98.8 | 93.8 | 100.0 |
| real | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| drop_word | 100.0 | 100.0 | 100.0 | 98.1 | 99.1 | 100.0 | 100.0 | 100.0 | 100.0 |
| swap | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| typo | 100.0 | 100.0 | 100.0 | 94.8 | 98.5 | 99.3 | 100.0 | 96.3 | 100.0 |
| noisy | 100.0 | 100.0 | 100.0 | 98.5 | 100.0 | 100.0 | 100.0 | 98.5 | 100.0 |
| messy | 97.8 | 98.5 | 100.0 | 94.2 | 97.1 | 96.4 | 97.8 | 95.6 | 100.0 |
| keywords | 40.7 | 91.2 | 98.9 | 6.6 | 31.9 | 27.5 | 67.0 | 45.1 | 94.5 |

![Top-1 par représentation](s4_top1_par_representation.png)
