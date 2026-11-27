"""S3 : effet de la normalisation sur la correspondance question <-> proverbe (jeu de validation).

Usage : python eval_s3.py   (écrit results/s3_normalisation.md et results/s3_marge_par_variante.png)
Retriever de mesure : TF-IDF sur n-grammes de caractères (2-4), meilleur score par fiche.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from normalize import DEFAULT_RULES, normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
OUT = ROOT / "results"
VARIANTS = ["exact", "partial_start", "partial_end", "spelling", "modern", "real", "drop_word", "swap",
            "typo", "noisy", "messy", "keywords"]
RULE_LABELS = {
    "harakat": "harakat + tatweel", "alef": "أ إ آ → ا", "ta_marbuta": "ة → ه",
    "alef_maqsura": "ى → ي", "gaf": "ڭ گ → ك", "punct": "ponctuation",
    "repeats": "lettres répétées", "fi": "في → ف",
}


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


keys = load_jsonl(DATA / "d2/index_keys.jsonl")
val = load_jsonl(DATA / "d2/val_questions.jsonl")
pos = [q for q in val if q["source"] == "template"]
traps = [q for q in val if q["source"] != "template"]
entries = sorted({k["entry_id"] for k in keys})
eidx = {e: i for i, e in enumerate(entries)}
key_entry = np.array([eidx[k["entry_id"]] for k in keys])
gold = np.array([eidx[q["entry_id"]] for q in pos])
variant = np.array([q["variant"] for q in pos])


def evaluate(rules, filler=False):
    key_txt = [normaliser(k["text"], rules) for k in keys]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(key_txt)
    K = vec.transform(key_txt)

    def entry_scores(qs):
        q_txt = [normaliser(q["question"], rules, filler) for q in qs]
        S = (vec.transform(q_txt) @ K.T).toarray()
        E = np.stack([S[:, key_entry == j].max(1) for j in range(len(entries))], axis=1)
        return E, q_txt

    E, q_txt = entry_scores(pos)
    gold_score = E[np.arange(len(pos)), gold]
    rank = (E >= gold_score[:, None]).sum(1)
    others = E.copy()
    others[np.arange(len(pos)), gold] = -1
    margin = gold_score - others.max(1)
    E_trap, _ = entry_scores(traps)
    auc = roc_auc_score([1] * len(pos) + [0] * len(traps), np.r_[E.max(1), E_trap.max(1)])

    keys_by_entry = {}
    for k, t in zip(keys, key_txt):
        keys_by_entry.setdefault(eidx[k["entry_id"]], []).append(f" {t} ")
    match = np.array([any(k in f" {t} " for k in keys_by_entry[g]) for t, g in zip(q_txt, gold)])

    res = {"match": match.mean(), "top1": (rank == 1).mean(), "top5": (rank <= 5).mean(),
           "mrr": (1 / rank).mean(), "auc": auc, "margin": margin.mean()}
    for v in VARIANTS:
        m = variant == v
        res[f"top1_{v}"] = (rank[m] == 1).mean()
        res[f"margin_{v}"] = margin[m].mean()
        res[f"match_{v}"] = match[m].mean()
    return res


def vocab_size(rules):
    texts = [q["question"] for q in val] + [k["text"] for k in keys]
    with open(DATA / "d2/train_pairs.csv", encoding="utf-8-sig") as f:
        texts += [r["question"] for r in csv.DictReader(f)]
    return len({w for t in texts for w in normaliser(t, rules).split()})


def pct(x):
    return f"{100 * x:.1f}"


def main():
    OUT.mkdir(exist_ok=True)
    configs = [("Brut (aucune règle)", (), False), ("Normalisation complète", DEFAULT_RULES, False),
               ("Complète + mots de remplissage retirés", DEFAULT_RULES, True)]
    results = {name: evaluate(r, f) for name, r, f in configs}
    brut, full = results["Brut (aucune règle)"], results["Normalisation complète"]
    ablation = {r: evaluate(tuple(x for x in DEFAULT_RULES if x != r)) for r in DEFAULT_RULES}

    lines = [
        "# S3 : effet de la normalisation (jeu de validation)",
        "",
        f"Validation : {len(pos)} questions avec proverbe (modèles {', '.join(sorted({q['template_id'] for q in pos}))} ; "
        f"{len(VARIANTS)} types de variantes) "
        f"et {len(traps)} questions pièges (`NOT_FOUND`, `NO_PROVERB`). Index : {len(keys)} clés.",
        "Retriever de mesure : TF-IDF sur n-grammes de caractères (2 à 4), cosinus, meilleur score par fiche. "
        "En cas d'égalité de score, on compte le cas le plus défavorable.",
        "",
        "## Résultats globaux",
        "",
        "| Configuration | Correspondance exacte (%) | Marge moyenne | Top-1 (%) | Top-5 (%) | MRR | AUC trouvé / piège |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {pct(r['match'])} | {r['margin']:.3f} | {pct(r['top1'])} | {pct(r['top5'])} | "
                     f"{r['mrr']:.3f} | {r['auc']:.3f} |")
    lines += [
        "",
        "*Marge* : score du bon proverbe moins score du meilleur mauvais proverbe (cosinus) ; plus elle est grande, "
        "plus la bonne réponse est nette. "
        "*Correspondance exacte* : une clé de l'index du bon proverbe apparaît telle quelle dans la question. "
        "*AUC* : capacité du meilleur score à séparer les vraies questions des pièges (1 = séparation parfaite) ; "
        "c'est ce qui permettra de fixer le seuil « non trouvé ».",
        "",
        "## Par variante du proverbe",
        "",
        "| Variante | Corresp. brut (%) | Corresp. normalisé (%) | Marge brut | Marge normalisé | Top-1 brut (%) | Top-1 normalisé (%) |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS:
        lines.append(f"| {v} | {pct(brut[f'match_{v}'])} | {pct(full[f'match_{v}'])} | "
                     f"{brut[f'margin_{v}']:.3f} | {full[f'margin_{v}']:.3f} | "
                     f"{pct(brut[f'top1_{v}'])} | {pct(full[f'top1_{v}'])} |")
    lines += [
        "",
        "## Apport de chaque règle (ablation : normalisation complète moins une règle)",
        "",
        "| Règle retirée | Correspondance (%) | Δ corresp. (points) | Marge | Δ marge |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(DEFAULT_RULES, key=lambda r: ablation[r]["match"] - full["match"]):
        a = ablation[r]
        lines.append(f"| {RULE_LABELS[r]} | {pct(a['match'])} | {100 * (a['match'] - full['match']):+.1f} | "
                     f"{a['margin']:.3f} | {a['margin'] - full['margin']:+.3f} |")
    v_raw, v_norm = vocab_size(()), vocab_size(DEFAULT_RULES)
    lines += [
        "",
        "Un Δ négatif signifie que retirer la règle fait baisser le score : la règle est utile.",
        "",
        "## Vocabulaire",
        "",
        f"Mots distincts (questions train + val, clés de l'index) : {v_raw} en brut, {v_norm} après normalisation "
        f"({100 * (v_norm - v_raw) / v_raw:+.1f} %).",
        "",
        "![Marge par variante](s3_marge_par_variante.png)",
        "",
        "## Limite",
        "",
        "Le Top-1 reste proche de 100 % (premières erreurs sur les mots-clés seuls) : avec 91 proverbes au "
        "vocabulaire très distinctif, deux mots rares suffisent à identifier le bon. La correspondance exacte, la "
        "marge et l'AUC « trouvé / piège » sont donc les mesures qui montrent l'effet de la normalisation. La "
        "variante `real` (orthographes réelles trouvées sur le web) est la plus difficile : la normalisation n'y "
        "suffit pas, c'est au modèle d'apprendre ces formes. En S5, les retrievers se départageront surtout sur la "
        "marge, la détection du « non trouvé », les orthographes réelles et les questions libres.",
    ]
    (OUT / "s3_normalisation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot(brut, full)


def plot(brut, full):
    blue, orange = "#2a78d6", "#eb6834"
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    x = np.arange(len(VARIANTS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    for off, res, color, label in ((-w / 2 - 0.01, brut, orange, "Brut"),
                                   (w / 2 + 0.01, full, blue, "Normalisé")):
        vals = [res[f"margin_{v}"] for v in VARIANTS]
        bars = ax.bar(x + off, vals, width=w, color=color, label=label, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.008, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7, color=ink2)
    ax.set_xticks(x, VARIANTS, color=ink, fontsize=8, rotation=25, ha="right")
    ax.set_ylim(0, max(max(brut[f"margin_{v}"], full[f"margin_{v}"]) for v in VARIANTS) * 1.18)
    ax.set_ylabel("Marge moyenne (cosinus)", color=ink2, fontsize=9)
    ax.tick_params(axis="y", colors=ink2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.set_title("Marge bon proverbe − meilleur mauvais proverbe, par variante (validation, TF-IDF)",
                 fontsize=10, color=ink, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper right", ncols=2,
              bbox_to_anchor=(1, 1.02))
    fig.tight_layout()
    fig.savefig(OUT / "s3_marge_par_variante.png", facecolor=surface)


if __name__ == "__main__":
    main()
