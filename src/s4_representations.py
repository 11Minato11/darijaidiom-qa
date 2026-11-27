"""S4 : comparaison des représentations pour retrouver le proverbe (jeu de validation, sans fine-tuning).

Usage : python s4_representations.py            (BoW, TF-IDF mots, TF-IDF caractères, Word2Vec, FastText)
        python s4_representations.py --bert     (ajoute DarijaBERT sans fine-tuning, modèle SI2M-Lab/DarijaBERT)
        python s4_representations.py --bert --finetuned models/darijabert-proverbes-v1   (ajoute le modèle S5)
Sorties : results/s4_representations.md, results/s4_top1_par_representation.png
Toutes les représentations voient les mêmes textes normalisés (normalize.py) ; recherche = cosinus, meilleur score par fiche.
Word2Vec et FastText sont entraînés uniquement sur l'entraînement (train_pairs.csv), les proverbes du livre et le texte du web.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gensim.models import FastText, Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize as l2

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
OUT = ROOT / "results"
SEED = 2026
VARIANTS = ["exact", "partial_start", "partial_end", "spelling", "modern", "real", "drop_word", "swap",
            "typo", "noisy", "messy", "keywords"]


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


keys = load_jsonl(DATA / "d2/index_keys.jsonl")
val = load_jsonl(DATA / "d2/val_questions.jsonl")
pos = [q for q in val if q["source"] == "template"]
traps = [q for q in val if q["entry_id"] in ("NOT_FOUND", "NO_PROVERB")]
entries = sorted({k["entry_id"] for k in keys})
eidx = {e: i for i, e in enumerate(entries)}
key_entry = np.array([eidx[k["entry_id"]] for k in keys])
gold = np.array([eidx[q["entry_id"]] for q in pos])
variant = np.array([q["variant"] for q in pos])
seen = np.array([bool(q["seen_in_train"]) for q in pos])

key_txt = [normaliser(k["text"]) for k in keys]
pos_txt = [normaliser(q["question"]) for q in pos]
trap_txt = [normaliser(q["question"]) for q in traps]


def training_corpus():
    with open(DATA / "d2/train_pairs.csv", encoding="utf-8-sig") as f:
        texts = [r["question"] for r in csv.DictReader(f)]
    texts += [e["proverb_ar"] for e in json.loads((DATA / "book_entries.json").read_text(encoding="utf-8"))]
    for name in ("proverbes_textes.json", "questions_textes.json"):
        path = DATA / "web/raw" / name
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8"))["items"]:
                texts += [r["title"] + " " + r["description"] for r in item["results"]]
    return [normaliser(t).split() for t in texts if t.strip()]


def sparse_encoder(vectorizer):
    vectorizer.fit(key_txt)
    return lambda texts: l2(vectorizer.transform(texts)).toarray()


_GENSIM = {}


def gensim_encoder(model_cls, corpus, weighted=False):
    """Moyenne des vecteurs de mots ; weighted=True : moyenne pondérée par l'IDF (calculé sur le corpus)."""
    if model_cls not in _GENSIM:
        _GENSIM[model_cls] = model_cls(corpus, vector_size=100, window=5, min_count=1, sg=1, epochs=30, seed=SEED,
                                       workers=1, **({"min_n": 2, "max_n": 5} if model_cls is FastText else {}))
    model = _GENSIM[model_cls]
    dim = model.wv.vector_size
    idf = {}
    if weighted:
        tv = TfidfVectorizer(analyzer="word", token_pattern=r"\S+").fit(" ".join(s) for s in corpus)
        idf = dict(zip(tv.get_feature_names_out(), tv.idf_))
    max_idf = max(idf.values(), default=1.0)

    def encode(texts):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            words = [w for w in t.split() if model_cls is FastText or w in model.wv]
            if words:
                wts = np.array([idf.get(w, max_idf) if weighted else 1.0 for w in words])
                out[i] = np.average([model.wv[w] for w in words], axis=0, weights=wts)
        return l2(out)
    return encode


def bert_encoder(name="SI2M-Lab/DarijaBERT"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    @torch.no_grad()
    def encode(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            batch = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            h = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return l2(np.vstack(out))
    return encode


def finetuned_encoder(path):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(path))
    return lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def evaluate(encode):
    t0 = time.time()
    K, Q, T = encode(key_txt), encode(pos_txt), encode(trap_txt)
    secs = time.time() - t0

    def by_entry(S):
        return np.stack([S[:, key_entry == j].max(1) for j in range(len(entries))], axis=1)

    E, E_trap = by_entry(Q @ K.T), by_entry(T @ K.T)
    g = E[np.arange(len(pos)), gold]
    rank = (E >= g[:, None]).sum(1)
    others = E.copy()
    others[np.arange(len(pos)), gold] = -np.inf
    res = {"top1": (rank == 1).mean(), "top5": (rank <= 5).mean(), "mrr": (1 / rank).mean(),
           "margin": (g - others.max(1)).mean(),
           "auc": roc_auc_score([1] * len(pos) + [0] * len(traps), np.r_[E.max(1), E_trap.max(1)]),
           "top1_seen": (rank[seen] == 1).mean(), "top1_unseen": (rank[~seen] == 1).mean(), "secs": secs}
    for v in VARIANTS:
        res[f"top1_{v}"] = (rank[variant == v] == 1).mean()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", action="store_true")
    ap.add_argument("--finetuned", help="dossier d'un DarijaBERT fine-tuné (ex. models/darijabert-proverbes-v1)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    corpus = training_corpus()
    reps = [
        ("BoW (mots)", lambda: sparse_encoder(CountVectorizer(analyzer="word", token_pattern=r"\S+"))),
        ("TF-IDF (mots)", lambda: sparse_encoder(TfidfVectorizer(analyzer="word", token_pattern=r"\S+",
                                                                 sublinear_tf=True))),
        ("TF-IDF (caractères 2-4)", lambda: sparse_encoder(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                                                           sublinear_tf=True))),
        ("Word2Vec (moyenne)", lambda: gensim_encoder(Word2Vec, corpus)),
        ("Word2Vec (moyenne pondérée IDF)", lambda: gensim_encoder(Word2Vec, corpus, weighted=True)),
        ("FastText (moyenne)", lambda: gensim_encoder(FastText, corpus)),
        ("FastText (moyenne pondérée IDF)", lambda: gensim_encoder(FastText, corpus, weighted=True)),
    ]
    if args.bert:
        reps.append(("DarijaBERT sans fine-tuning", bert_encoder))
    if args.finetuned:
        reps.append(("DarijaBERT fine-tuné", lambda: finetuned_encoder(ROOT / args.finetuned)))

    results = {}
    for name, make in reps:
        results[name] = evaluate(make())
        r = results[name]
        print(f"{name:28s} top1={100 * r['top1']:.1f} mrr={r['mrr']:.3f} marge={r['margin']:.3f} auc={r['auc']:.3f}")

    write_report(results, len(corpus))
    plot(results)


def pct(x):
    return f"{100 * x:.1f}"


def write_report(results, n_corpus):
    lines = [
        "# S4 : représentations pour retrouver le proverbe (validation, sans fine-tuning)",
        "",
        f"Validation : {len(pos)} questions ({seen.sum()} sur des proverbes vus à l'entraînement, "
        f"{(~seen).sum()} jamais vus) et {len(traps)} pièges. Index : {len(keys)} clés pour {len(entries)} fiches. "
        "Mêmes textes normalisés (`normalize.py`) pour toutes les représentations ; cosinus ; meilleur score par "
        f"fiche. Word2Vec et FastText (skip-gram, 100 dimensions, fenêtre 5, 30 epochs) sont entraînés sur "
        f"{n_corpus} phrases : questions d'entraînement, proverbes du livre et texte du web (D5).",
        "",
        "## Résultats globaux",
        "",
        "| Représentation | Top-1 (%) | Top-5 (%) | MRR | Marge | AUC trouvé / piège | Top-1 vus (%) | Top-1 jamais vus (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {pct(r['top1'])} | {pct(r['top5'])} | {r['mrr']:.3f} | {r['margin']:.3f} | "
                     f"{r['auc']:.3f} | {pct(r['top1_seen'])} | {pct(r['top1_unseen'])} |")
    lines += ["", "La marge (score du bon proverbe moins celui du meilleur mauvais) ne se compare qu'entre "
              "représentations du même type : les vecteurs denses (Word2Vec, FastText, DarijaBERT) donnent des "
              "cosinus naturellement plus serrés que les vecteurs creux (BoW, TF-IDF).",
              "", "## Top-1 (%) par variante", "",
              "| Variante | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for v in VARIANTS:
        lines.append(f"| {v} | " + " | ".join(pct(r[f'top1_{v}']) for r in results.values()) + " |")
    lines += ["", "![Top-1 par représentation](s4_top1_par_representation.png)", ""]
    (OUT / "s4_representations.md").write_text("\n".join(lines), encoding="utf-8")


def plot(results):
    surface, ink, ink2, grid, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    names = list(results)
    vals = [100 * results[n]["top1"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.2), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.6, color=blue, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.8, yi, f"{v:.1f} %", va="center", fontsize=8, color=ink2)
    ax.set_yticks(y, names, fontsize=9, color=ink)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Top-1 sur la validation (%)", fontsize=9, color=ink2)
    ax.tick_params(axis="x", colors=ink2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(ink2)
    ax.set_title("Retrouver le bon proverbe : Top-1 par représentation (sans fine-tuning)",
                 fontsize=10, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "s4_top1_par_representation.png", facecolor=surface)


if __name__ == "__main__":
    main()
