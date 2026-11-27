# S5 : fine-tuning de DarijaBERT (81 proverbes)

Données : 6075 triplets (question, bon proverbe, négatif difficile). Epochs max 3, batch 32, lr 2e-05, warmup 10 %, fp16, batches sans doublon. Meilleure epoch gardée selon le MRR@10 de validation.

| Mesure (validation, toutes clés de l'index) | Avant fine-tuning | Après fine-tuning |
|---|---|---|
| accuracy@1 | 0.933 | 0.996 |
| accuracy@5 | 0.959 | 0.998 |
| mrr@10 | 0.945 | 0.997 |

Modèle sauvegardé : `models\darijabert-proverbes-v1`.
