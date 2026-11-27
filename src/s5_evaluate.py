"""S5 : évaluation finale sur le test (TF-IDF caractères, DarijaBERT fine-tuné, combinaison des deux).

Usage : python s5_evaluate.py [--model models/darijabert-proverbes-v1]
Sorties : results/s5_test.md, results/s5_test_erreurs.md, results/s5_test.png
Tout ce qui se règle (poids de la combinaison, seuil « non trouvé ») est choisi sur la VALIDATION ; le test ne sert
qu'une fois, pour le score final.
Système complet : on prend la fiche au meilleur score ; si ce score est sous le seuil, on répond « non trouvé ».
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize as l2

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
TRAPS = ("not_found", "not_found_web", "no_proverb")


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


keys = load_jsonl(DATA / "d2/index_keys.jsonl")
entries = sorted({k["entry_id"] for k in keys})
eidx = {e: i for i, e in enumerate(entries)}
key_entry = np.array([eidx[k["entry_id"]] for k in keys])
key_txt = [normaliser(k["text"]) for k in keys]


def by_entry(S):
    return np.stack([S[:, key_entry == j].max(1) for j in range(len(entries))], axis=1)


def tfidf_scorer():
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(key_txt)
    K = l2(vec.transform(key_txt))
    return lambda texts: by_entry((l2(vec.transform(texts)) @ K.T).toarray())


def bert_scorer(path):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(path))
    enc = lambda t: model.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    K = enc(key_txt)
    return lambda texts: by_entry(enc(texts) @ K.T)


class Split:
    def __init__(self, name):
        self.qs = load_jsonl(DATA / f"d2/{name}_questions.jsonl")
        self.txt = [normaliser(q["question"]) for q in self.qs]
        self.is_pos = np.array([q["entry_id"].startswith("BPM") for q in self.qs])
        self.gold = np.array([eidx.get(q["entry_id"], -1) for q in self.qs])


def best_and_gap(S):
    top2 = np.sort(S, axis=1)[:, -2:]
    return top2[:, 1], top2[:, 1] - top2[:, 0]


def accepted(S, rule):
    """rule = (seuil, écart) : on répond si score ≥ seuil, OU si écart avec le 2e proverbe ≥ écart (None = règle off)."""
    best, gap = best_and_gap(S)
    thr, min_gap = rule
    return (best >= thr) | (gap >= min_gap) if min_gap is not None else best >= thr


def metrics(S, split, rule):
    pred = S.argmax(1)
    best = S.max(1)
    pos = split.is_pos
    g = S[np.arange(len(S)), np.maximum(split.gold, 0)]
    rank = (S >= g[:, None]).sum(1)
    acc = accepted(S, rule)
    found_ok = (pred == split.gold) & acc
    rejected = ~acc
    return {
        "top1": (rank[pos] == 1).mean(), "mrr": (1 / rank[pos]).mean(),
        "auc": roc_auc_score(pos.astype(int), best),
        "found_ok": found_ok[pos].mean(), "reject": rejected[~pos].mean(),
        "balanced": (found_ok[pos].mean() + rejected[~pos].mean()) / 2,
        "pred": pred, "best": best, "rank": rank, "found_ok_vec": found_ok, "rejected_vec": rejected,
    }


def best_rule(S, split, use_gap):
    """Choisit le seuil (et l'écart si use_gap) qui maximise la précision équilibrée sur ce jeu."""
    best, gap = best_and_gap(S)
    pos, correct = split.is_pos, S.argmax(1) == split.gold
    thrs = np.unique(np.round(best, 3))
    gaps = np.round(np.arange(0.02, 0.62, 0.02), 2) if use_gap else [None]
    top, choice = -1.0, None
    for g_min in gaps:
        extra = gap >= g_min if g_min is not None else np.zeros(len(best), bool)
        for t in thrs:
            acc = (best >= t) | extra
            bal = ((correct & acc)[pos].mean() + (~acc)[~pos].mean()) / 2
            if bal > top + 1e-12:
                top, choice = bal, (float(t), None if g_min is None else float(g_min))
    return choice


def rule_str(rule):
    thr, g = rule
    return f"{thr:.3f}" if g is None else f"{thr:.3f} ou écart ≥ {g:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/darijabert-proverbes-v1")
    args = ap.parse_args()

    val, test = Split("val"), Split("test")
    tf, bert = tfidf_scorer(), bert_scorer(ROOT / args.model)
    S = {"val": {"tfidf": tf(val.txt), "bert": bert(val.txt)},
         "test": {"tfidf": tf(test.txt), "bert": bert(test.txt)}}

    alphas = np.round(np.arange(0, 1.01, 0.1), 1)
    def combo(split_scores, a):
        return a * split_scores["tfidf"] + (1 - a) * split_scores["bert"]
    val_bal = []
    for a in alphas:
        Sv = combo(S["val"], a)
        val_bal.append(metrics(Sv, val, best_rule(Sv, val, False))["balanced"])
    alpha = float(alphas[int(np.argmax(val_bal))])

    base = {
        "TF-IDF (caractères 2-4)": (S["val"]["tfidf"], S["test"]["tfidf"]),
        "DarijaBERT fine-tuné": (S["val"]["bert"], S["test"]["bert"]),
        f"Combinaison ({alpha:.1f} × TF-IDF + {1 - alpha:.1f} × DarijaBERT)":
            (combo(S["val"], alpha), combo(S["test"], alpha)),
    }

    results = {}
    for use_gap in (False, True):
        for name, (Sv, St) in base.items():
            label = name + (" + règle de l'écart" if use_gap else "")
            rule = best_rule(Sv, val, use_gap)
            results[label] = (rule, metrics(Sv, val, rule), metrics(St, test, rule))
            r = results[label][2]
            print(f"{label:70s} règle={rule_str(rule)} test: trouvé={100 * r['found_ok']:.1f} "
                  f"rejet={100 * r['reject']:.1f} équilibré={100 * r['balanced']:.1f}")

    write_report(results, test, alpha, alphas, val_bal)
    write_errors(results, test)
    plot(results)


def subset_rate(vec, mask):
    return f"{100 * vec[mask].mean():.1f} % ({int(vec[mask].sum())}/{int(mask.sum())})" if mask.any() else "—"


def write_report(results, test, alpha, alphas, val_bal):
    qs = test.qs
    src = np.array([q["source"] for q in qs])
    var = np.array([q.get("variant", "") for q in qs])
    seen = np.array([q.get("seen_in_train") is True for q in qs])
    pos = test.is_pos
    groups = [
        ("Questions générées, proverbes vus", pos & (src == "template") & seen),
        ("Questions générées, proverbes jamais vus", pos & (src == "template") & ~seen),
        ("Orthographes réelles du web (`real`)", pos & (var == "real")),
        ("Mots-clés seuls", pos & (var == "keywords")),
        ("Darija moderne + faute (`messy`)", pos & (var == "messy")),
        ("Questions libres (`manual_draft`)", pos & (src == "manual_draft")),
        ("Vraie question du web (`web_real`)", pos & (src == "web_real")),
    ]
    trap_groups = [
        ("Proverbes absents du livre (générés)", src == "not_found"),
        ("Proverbes absents du livre (vrais, web)", src == "not_found_web"),
        ("Questions sans proverbe", src == "no_proverb"),
    ]
    names = list(results)
    lines = [
        "# S5 : évaluation finale sur le test", "",
        f"Test : {int(pos.sum())} questions avec un proverbe du livre et {int((~pos).sum())} pièges. "
        "Le poids de la combinaison et le seuil « non trouvé » de chaque méthode sont choisis sur la validation "
        "(meilleure précision équilibrée : moyenne de « bon proverbe trouvé » et « piège rejeté »). "
        "Avec la *règle de l'écart*, le système répond aussi quand le meilleur proverbe dépasse le deuxième d'au "
        "moins un certain écart, même sous le seuil ; seuil et écart sont choisis ensemble sur la validation.",
        f"Poids retenu : {alpha:.1f} pour TF-IDF (validation, précision équilibrée selon le poids : "
        + ", ".join(f"{a:.1f} → {100 * b:.1f} %" for a, b in zip(alphas, val_bal)) + ").", "",
        "## Résultats globaux (test)", "",
        "| Méthode | Règle « répondre » | Top-1 | MRR | AUC trouvé / piège | Bon proverbe trouvé | Pièges rejetés | Précision équilibrée |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, (rule, _, r) in results.items():
        lines.append(f"| {name} | {rule_str(rule)} | {100 * r['top1']:.1f} % | {r['mrr']:.3f} | {r['auc']:.3f} | "
                     f"{100 * r['found_ok']:.1f} % | {100 * r['reject']:.1f} % | {100 * r['balanced']:.1f} % |")
    lines += ["", "*Bon proverbe trouvé* : le meilleur proverbe est le bon ET son score dépasse le seuil. "
              "*Pièges rejetés* : le système répond « non trouvé ».", "",
              "## Bon proverbe trouvé, par type de question (test, système complet avec seuil)", "",
              "| Type | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, mask in groups:
        lines.append(f"| {label} | " + " | ".join(subset_rate(results[n][2]["found_ok_vec"], mask) for n in names) + " |")
    lines += ["", "## Pièges rejetés, par type (test)", "",
              "| Type | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, mask in trap_groups:
        lines.append(f"| {label} | " + " | ".join(subset_rate(results[n][2]["rejected_vec"], mask) for n in names) + " |")
    lines += ["", "![Précision équilibrée sur le test](s5_test.png)", "",
              "Le détail des erreurs est dans `s5_test_erreurs.md`.", ""]
    (ROOT / "results/s5_test.md").write_text("\n".join(lines), encoding="utf-8")


def write_errors(results, test):
    lines = ["# S5 : erreurs sur le test", ""]
    for name, (rule, _, r) in results.items():
        lines += [f"## {name} (règle {rule_str(rule)})", "", "| Question | Attendu | Réponse | Score | Source |",
                  "|---|---|---|---|---|"]
        n = 0
        for i, q in enumerate(test.qs):
            ok = r["found_ok_vec"][i] if test.is_pos[i] else r["rejected_vec"][i]
            if ok:
                continue
            n += 1
            answer = "non trouvé" if r["rejected_vec"][i] else entries[r["pred"][i]]
            lines.append(f"| {q['question']} | {q['entry_id']} | {answer} | {r['best'][i]:.3f} | "
                         f"{q['source']} {q.get('variant', '')} |")
        lines += ["", f"{n} erreurs.", ""]
    (ROOT / "results/s5_test_erreurs.md").write_text("\n".join(lines), encoding="utf-8")


def plot(results):
    surface, ink, ink2, grid, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    names = list(results)
    vals = [100 * results[n][2]["balanced"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1.3), dpi=200, facecolor=surface)
    ax.set_facecolor(surface)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.55, color=blue, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.6, yi, f"{v:.1f} %", va="center", fontsize=8, color=ink2)
    ax.set_yticks(y, names, fontsize=8, color=ink)
    lo = max(0, min(vals) - 10)
    ax.set_xlim(lo, 102)
    ax.set_xlabel("Précision équilibrée sur le test (%) : bon proverbe trouvé / piège rejeté", fontsize=8, color=ink2)
    ax.tick_params(axis="x", colors=ink2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(ink2)
    ax.set_title("Système complet sur le test (seuil « non trouvé » choisi sur la validation)",
                 fontsize=10, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "results/s5_test.png", facecolor=surface)


if __name__ == "__main__":
    main()
