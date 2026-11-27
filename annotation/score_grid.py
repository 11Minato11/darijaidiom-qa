"""Calcule les résultats de l'évaluation humaine à partir de la grille annotée.

Usage : python -X utf8 annotation/score_grid.py [--grid annotation/grille_annotation_generateur.xlsx]
Écrit results/s5_evaluation_<suffixe de la grille>.md (grille_annotation_generateur_claude.xlsx ->
s5_evaluation_claude.md ; la grille sans suffixe -> s5_evaluation_humaine.md). L'annotateur est lu dans la ligne
« Annotateur » de la feuille Consignes s'il y en a une. Contenu : part de réponses correctes (stricte : « Oui » ; souple : « Oui » ou
« Partielle ») avec un intervalle de confiance à 95 % (Wilson), part de réponses qui inventent, qui répondent à
la demande, qualité du français, puis le détail par type de demande et par origine de la réponse (écrite par le
SLM, par le code quand le livre n'a pas l'information, ou remplacée par le garde-fou).
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "results" / "gen_qwen0.5_v2_test.jsonl"
MODE_FR = {"slm": "écrite par le SLM", "missing": "info absente : réponse du code",
           "fallback": "remplacée par le garde-fou"}
INTENT_FR = {"meaning": "sens", "usage": "usage", "example": "exemple", "origin": "origine", "word": "mot",
             "equivalent": "équivalent", "translate": "traduction", "generic": "générique"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(k, n):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f} % ({k}/{n}) [{100 * lo:.0f}–{100 * hi:.0f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(ROOT / "annotation" / "grille_annotation_generateur.xlsx"))
    ap.add_argument("--gen", default=GEN.name, help="fichier de réponses annotées, dans results/")
    ap.add_argument("--title", default="Qwen2.5-0.5B, prompt v2", help="configuration évaluée (titre du rapport)")
    args = ap.parse_args()
    wb = load_workbook(args.grid, read_only=True)
    ws = wb["Annotation"]
    annotator = next((r[1] for r in wb["Consignes"].iter_rows(values_only=True) if r[0] == "Annotateur"), None)
    suffix = Path(args.grid).stem.replace("grille_annotation_generateur", "").replace("grille_", "").strip("_") or "humaine"
    rows = list(ws.iter_rows(values_only=True))
    head = list(rows[0])
    col = {h: head.index(h) for h in head}
    modes = {g["qid"]: g["mode"] for g in map(json.loads, open(ROOT / "results" / args.gen, encoding="utf-8"))}
    intents = {json.loads(l)["qid"]: json.loads(l)["intent"] for l in open(ROOT / "data" / "d3" / "test.jsonl", encoding="utf-8")}

    ann, empty = [], []
    for r in rows[1:]:
        if r[col["qid"]] is None:
            continue
        vals = {k: (r[col[k]] or "").strip() for k in
                ("Correcte ?", "Invente quelque chose ?", "Répond à la demande ?", "Qualité du français")}
        if not all(vals.values()):
            empty.append(r[col["N°"]])
            continue
        ann.append(vals | {"qid": r[col["qid"]], "mode": modes[r[col["qid"]]], "intent": intents[r[col["qid"]]],
                           "comment": r[col["Commentaire"]]})
    if not ann:
        sys.exit("Aucune ligne complètement annotée.")
    n = len(ann)

    def block(items):
        m = len(items)
        c = Counter(a["Correcte ?"] for a in items)
        return [pct(c["Oui"], m), pct(c["Oui"] + c["Partielle"], m),
                pct(sum(a["Invente quelque chose ?"] == "Oui" for a in items), m),
                pct(sum(a["Répond à la demande ?"] == "Oui" for a in items), m),
                pct(sum(a["Qualité du français"] == "Correct" for a in items), m)]

    cols = "| Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |"
    sep = "|---|---|---|---|---|---|"
    lines = [f"# S5 : évaluation manuelle du générateur ({args.title})", "",
             f"**Annotateur :** {(annotator or 'humain').rstrip('.')}.", "",
             f"{n} réponses annotées à la main (tirées au hasard dans le test, 10 par type de demande ; "
             "annotation à l'aveugle : l'origine de la réponse n'était pas visible). Entre crochets : intervalle "
             "de confiance à 95 % (Wilson).", ""]
    if empty:
        lines += [f"*Lignes ignorées car incomplètes : {', '.join(map(str, empty))}.*", ""]
    lines += ["## Résultat global", "", "| " + cols[2:], sep[4:], "| " + " | ".join(block(ann)) + " |", ""]
    for title, key, names in (("Par origine de la réponse", "mode", MODE_FR),
                              ("Par type de demande", "intent", INTENT_FR)):
        groups = defaultdict(list)
        for a in ann:
            groups[a[key]].append(a)
        lines += [f"## {title}", "", "| Groupe " + cols, sep]
        for g in sorted(groups):
            lines.append(f"| {names.get(g, g)} | " + " | ".join(block(groups[g])) + " |")
        lines.append("")
    comments = [a for a in ann if a["comment"]]
    if comments:
        lines += ["## Commentaires", ""] + [f"- {a['qid']} ({INTENT_FR[a['intent']]}, {MODE_FR[a['mode']]}, "
                                            f"{a['Correcte ?']}) : {a['comment']}" for a in comments]
    out = ROOT / "results" / f"s5_evaluation_{suffix}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
