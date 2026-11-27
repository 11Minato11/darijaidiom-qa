# S3 : effet de la normalisation (jeu de validation)

Validation : 1365 questions avec proverbe (modèles K04, R07, R11, R17, R21, T15, T16, T29 ; 12 types de variantes) et 56 questions pièges (`NOT_FOUND`, `NO_PROVERB`). Index : 284 clés.
Retriever de mesure : TF-IDF sur n-grammes de caractères (2 à 4), cosinus, meilleur score par fiche. En cas d'égalité de score, on compte le cas le plus défavorable.

## Résultats globaux

| Configuration | Correspondance exacte (%) | Marge moyenne | Top-1 (%) | Top-5 (%) | MRR | AUC trouvé / piège |
|---|---|---|---|---|---|---|
| Brut (aucune règle) | 51.9 | 0.555 | 99.9 | 100.0 | 1.000 | 0.996 |
| Normalisation complète | 83.0 | 0.587 | 99.9 | 100.0 | 1.000 | 0.996 |
| Complète + mots de remplissage retirés | 83.0 | 0.622 | 99.9 | 100.0 | 1.000 | 0.997 |

*Marge* : score du bon proverbe moins score du meilleur mauvais proverbe (cosinus) ; plus elle est grande, plus la bonne réponse est nette. *Correspondance exacte* : une clé de l'index du bon proverbe apparaît telle quelle dans la question. *AUC* : capacité du meilleur score à séparer les vraies questions des pièges (1 = séparation parfaite) ; c'est ce qui permettra de fixer le seuil « non trouvé ».

## Par variante du proverbe

| Variante | Corresp. brut (%) | Corresp. normalisé (%) | Marge brut | Marge normalisé | Top-1 brut (%) | Top-1 normalisé (%) |
|---|---|---|---|---|---|---|
| exact | 64.4 | 100.0 | 0.648 | 0.667 | 100.0 | 100.0 |
| partial_start | 66.7 | 100.0 | 0.565 | 0.575 | 100.0 | 100.0 |
| partial_end | 47.8 | 76.9 | 0.517 | 0.522 | 100.0 | 100.0 |
| spelling | 63.0 | 97.1 | 0.596 | 0.652 | 100.0 | 100.0 |
| modern | 58.8 | 75.0 | 0.558 | 0.561 | 100.0 | 100.0 |
| real | 48.0 | 60.0 | 0.506 | 0.524 | 100.0 | 100.0 |
| drop_word | 70.8 | 88.7 | 0.594 | 0.591 | 100.0 | 100.0 |
| swap | 60.0 | 100.0 | 0.640 | 0.662 | 100.0 | 100.0 |
| typo | 76.1 | 89.6 | 0.596 | 0.600 | 100.0 | 100.0 |
| noisy | 13.6 | 100.0 | 0.510 | 0.668 | 100.0 | 100.0 |
| messy | 40.9 | 63.5 | 0.531 | 0.560 | 100.0 | 100.0 |
| keywords | 0.0 | 0.0 | 0.295 | 0.326 | 98.9 | 98.9 |

## Apport de chaque règle (ablation : normalisation complète moins une règle)

| Règle retirée | Correspondance (%) | Δ corresp. (points) | Marge | Δ marge |
|---|---|---|---|---|
| ponctuation | 64.6 | -18.4 | 0.575 | -0.012 |
| harakat + tatweel | 76.0 | -7.0 | 0.573 | -0.014 |
| ة → ه | 81.4 | -1.6 | 0.586 | -0.000 |
| ى → ي | 82.3 | -0.7 | 0.584 | -0.002 |
| lettres répétées | 82.3 | -0.7 | 0.584 | -0.002 |
| في → ف | 82.3 | -0.7 | 0.585 | -0.001 |
| أ إ آ → ا | 82.6 | -0.4 | 0.586 | -0.001 |
| ڭ گ → ك | 83.0 | +0.0 | 0.587 | +0.000 |

Un Δ négatif signifie que retirer la règle fait baisser le score : la règle est utile.

## Vocabulaire

Mots distincts (questions train + val, clés de l'index) : 5082 en brut, 2060 après normalisation (-59.5 %).

![Marge par variante](s3_marge_par_variante.png)

## Limite

Le Top-1 reste proche de 100 % (premières erreurs sur les mots-clés seuls) : avec 91 proverbes au vocabulaire très distinctif, deux mots rares suffisent à identifier le bon. La correspondance exacte, la marge et l'AUC « trouvé / piège » sont donc les mesures qui montrent l'effet de la normalisation. La variante `real` (orthographes réelles trouvées sur le web) est la plus difficile : la normalisation n'y suffit pas, c'est au modèle d'apprendre ces formes. En S5, les retrievers se départageront surtout sur la marge, la détection du « non trouvé », les orthographes réelles et les questions libres.
