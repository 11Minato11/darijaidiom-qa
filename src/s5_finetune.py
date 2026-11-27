"""S5 : fine-tuning contrastif de DarijaBERT pour retrouver le proverbe.

Usage : python s5_finetune.py                 (expérience : train_pairs.csv, 81 proverbes)
        python s5_finetune.py --full          (modèle final : train_pairs_full.csv, 91 proverbes)
Sortie : models/darijabert-proverbes-v1 (ou -v1-full), results/s5_finetune.md
Perte MultipleNegativesRankingLoss (question, bon proverbe, négatif difficile) ; batches sans doublon de proverbe.
Textes normalisés avec normalize.py, comme pour l'index. Meilleure epoch choisie sur la validation (MRR@10).
"""
import argparse
import csv
import json
import math
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses, models)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
BASE = "SI2M-Lab/DarijaBERT"
SEED = 2026

# sentence-transformers 5.2 appelle Trainer._nested_gather, retiré de transformers 5.5.
if not hasattr(SentenceTransformerTrainer, "_nested_gather"):
    def _nested_gather(self, tensors):
        return self.accelerator.gather_for_metrics(tensors) if self.args.world_size > 1 else tensors
    SentenceTransformerTrainer._nested_gather = _nested_gather


def load_pairs(name):
    with open(DATA / "d2" / name, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return Dataset.from_dict({
        "anchor": [normaliser(r["question"]) for r in rows],
        "positive": [normaliser(r["proverb_ar"]) for r in rows],
        "negative": [normaliser(r["negative_ar"]) for r in rows],
    })


def val_evaluator():
    keys = [json.loads(l) for l in open(DATA / "d2/index_keys.jsonl", encoding="utf-8")]
    val = [json.loads(l) for l in open(DATA / "d2/val_questions.jsonl", encoding="utf-8")]
    val = [q for q in val if q["source"] == "template"]
    corpus = {k["key_id"]: normaliser(k["text"]) for k in keys}
    by_entry = {}
    for k in keys:
        by_entry.setdefault(k["entry_id"], set()).add(k["key_id"])
    queries = {q["qid"]: normaliser(q["question"]) for q in val}
    relevant = {q["qid"]: by_entry[q["entry_id"]] for q in val}
    return InformationRetrievalEvaluator(queries, corpus, relevant, name="val", mrr_at_k=[10],
                                         accuracy_at_k=[1, 5], precision_recall_at_k=[1], ndcg_at_k=[10],
                                         map_at_k=[10], show_progress_bar=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    out = ROOT / "models" / ("darijabert-proverbes-v1-full" if args.full else "darijabert-proverbes-v1")
    word = models.Transformer(BASE, max_seq_length=64)
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    model = SentenceTransformer(modules=[word, pool])

    train = load_pairs("train_pairs_full.csv" if args.full else "train_pairs.csv")
    evaluator = val_evaluator()
    before = evaluator(model)

    targs = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_steps=int(0.1 * args.epochs * math.ceil(len(train) / args.batch)),
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_mrr@10",
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train,
                                         loss=losses.MultipleNegativesRankingLoss(model), evaluator=evaluator)
    trainer.train()
    after = evaluator(model)
    model.save(str(out))

    keys = ["val_cosine_accuracy@1", "val_cosine_accuracy@5", "val_cosine_mrr@10"]
    lines = [f"# S5 : fine-tuning de DarijaBERT ({'91' if args.full else '81'} proverbes)", "",
             f"Données : {len(train)} triplets (question, bon proverbe, négatif difficile). Epochs max {args.epochs}, "
             f"batch {args.batch}, lr {args.lr}, warmup 10 %, fp16, batches sans doublon. Meilleure epoch gardée "
             "selon le MRR@10 de validation.", "",
             "| Mesure (validation, toutes clés de l'index) | Avant fine-tuning | Après fine-tuning |", "|---|---|---|"]
    lines += [f"| {k.replace('val_cosine_', '')} | {before[k]:.3f} | {after[k]:.3f} |" for k in keys]
    lines += ["", f"Modèle sauvegardé : `{out.relative_to(ROOT)}`.", ""]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / ("s5_finetune_full.md" if args.full else "s5_finetune.md")).write_text(
        "\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
