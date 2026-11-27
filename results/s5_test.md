# S5 : évaluation finale sur le test

Test : 1750 questions avec un proverbe du livre et 79 pièges. Le poids de la combinaison et le seuil « non trouvé » de chaque méthode sont choisis sur la validation (meilleure précision équilibrée : moyenne de « bon proverbe trouvé » et « piège rejeté »). Avec la *règle de l'écart*, le système répond aussi quand le meilleur proverbe dépasse le deuxième d'au moins un certain écart, même sous le seuil ; seuil et écart sont choisis ensemble sur la validation.
Poids retenu : 0.4 pour TF-IDF (validation, précision équilibrée selon le poids : 0.0 → 97.6 %, 0.1 → 97.7 %, 0.2 → 97.9 %, 0.3 → 98.1 %, 0.4 → 98.1 %, 0.5 → 98.0 %, 0.6 → 97.9 %, 0.7 → 97.8 %, 0.8 → 97.7 %, 0.9 → 97.7 %, 1.0 → 97.6 %).

## Résultats globaux (test)

| Méthode | Règle « répondre » | Top-1 | MRR | AUC trouvé / piège | Bon proverbe trouvé | Pièges rejetés | Précision équilibrée |
|---|---|---|---|---|---|---|---|
| TF-IDF (caractères 2-4) | 0.566 | 100.0 % | 1.000 | 0.997 | 93.4 % | 100.0 % | 96.7 % |
| DarijaBERT fine-tuné | 0.563 | 99.2 % | 0.995 | 0.991 | 96.2 % | 97.5 % | 96.8 % |
| Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) | 0.574 | 100.0 % | 1.000 | 0.997 | 94.7 % | 100.0 % | 97.3 % |
| TF-IDF (caractères 2-4) + règle de l'écart | 0.566 ou écart ≥ 0.40 | 100.0 % | 1.000 | 0.997 | 93.4 % | 100.0 % | 96.7 % |
| DarijaBERT fine-tuné + règle de l'écart | 0.563 ou écart ≥ 0.20 | 99.2 % | 0.995 | 0.991 | 96.9 % | 94.9 % | 95.9 % |
| Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) + règle de l'écart | 0.574 ou écart ≥ 0.38 | 100.0 % | 1.000 | 0.997 | 94.7 % | 100.0 % | 97.3 % |

*Bon proverbe trouvé* : le meilleur proverbe est le bon ET son score dépasse le seuil. *Pièges rejetés* : le système répond « non trouvé ».

## Bon proverbe trouvé, par type de question (test, système complet avec seuil)

| Type | TF-IDF (caractères 2-4) | DarijaBERT fine-tuné | Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) | TF-IDF (caractères 2-4) + règle de l'écart | DarijaBERT fine-tuné + règle de l'écart | Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) + règle de l'écart |
|---|---|---|---|---|---|---|
| Questions générées, proverbes vus | 93.3 % (1436/1539) | 96.9 % (1492/1539) | 95.3 % (1466/1539) | 93.3 % (1436/1539) | 97.7 % (1503/1539) | 95.3 % (1466/1539) |
| Questions générées, proverbes jamais vus | 93.7 % (178/190) | 90.0 % (171/190) | 90.0 % (171/190) | 94.2 % (179/190) | 91.1 % (173/190) | 90.0 % (171/190) |
| Orthographes réelles du web (`real`) | 100.0 % (19/19) | 100.0 % (19/19) | 100.0 % (19/19) | 100.0 % (19/19) | 100.0 % (19/19) | 100.0 % (19/19) |
| Mots-clés seuls | 8.8 % (8/91) | 53.8 % (49/91) | 25.3 % (23/91) | 8.8 % (8/91) | 60.4 % (55/91) | 25.3 % (23/91) |
| Darija moderne + faute (`messy`) | 94.5 % (171/181) | 96.1 % (174/181) | 95.0 % (172/181) | 94.5 % (171/181) | 97.8 % (177/181) | 95.0 % (172/181) |
| Questions libres (`manual_draft`) | 95.0 % (19/20) | 100.0 % (20/20) | 100.0 % (20/20) | 95.0 % (19/20) | 100.0 % (20/20) | 100.0 % (20/20) |
| Vraie question du web (`web_real`) | 100.0 % (1/1) | 0.0 % (0/1) | 0.0 % (0/1) | 100.0 % (1/1) | 0.0 % (0/1) | 0.0 % (0/1) |

## Pièges rejetés, par type (test)

| Type | TF-IDF (caractères 2-4) | DarijaBERT fine-tuné | Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) | TF-IDF (caractères 2-4) + règle de l'écart | DarijaBERT fine-tuné + règle de l'écart | Combinaison (0.4 × TF-IDF + 0.6 × DarijaBERT) + règle de l'écart |
|---|---|---|---|---|---|---|
| Proverbes absents du livre (générés) | 100.0 % (60/60) | 96.7 % (58/60) | 100.0 % (60/60) | 100.0 % (60/60) | 93.3 % (56/60) | 100.0 % (60/60) |
| Proverbes absents du livre (vrais, web) | 100.0 % (7/7) | 100.0 % (7/7) | 100.0 % (7/7) | 100.0 % (7/7) | 100.0 % (7/7) | 100.0 % (7/7) |
| Questions sans proverbe | 100.0 % (12/12) | 100.0 % (12/12) | 100.0 % (12/12) | 100.0 % (12/12) | 100.0 % (12/12) | 100.0 % (12/12) |

![Précision équilibrée sur le test](s5_test.png)

Le détail des erreurs est dans `s5_test_erreurs.md`.
