"""Prépare la grille d'évaluation humaine du générateur (Qwen2.5-0.5B v2).

Usage : python -X utf8 annotation/build_grid.py [--n-per-intent 10] [--force]
        python -X utf8 annotation/build_grid.py --gen gen_qwen0.5_v2.1_test.jsonl --seed 7             --exclude annotation/grille_annotation_generateur.xlsx --out grille_v2.1_nouvel_echantillon.xlsx
Tire 10 réponses par type de demande dans results/gen_qwen0.5_v2_test.jsonl (60 au total), au hasard avec une
graine fixe, et écrit annotation/grille_annotation_generateur.xlsx. L'origine de la réponse (écrite par le SLM,
par le code ou par le garde-fou) n'est PAS dans la grille, pour que l'annotation soit faite à l'aveugle :
score_grid.py la retrouve ensuite avec l'identifiant de la question.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from s5_generate import INTENT_FR, french_context, load  # noqa: E402

from openpyxl import Workbook, load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

SEED = 2026
OUT = ROOT / "annotation" / "grille_annotation_generateur.xlsx"
GEN = ROOT / "results" / "gen_qwen0.5_v2_test.jsonl"

# (titre de colonne, valeurs permises, largeur)
CRITERIA = [
    ("Correcte ?", ["Oui", "Partielle", "Non"], 12),
    ("Invente quelque chose ?", ["Non", "Oui"], 14),
    ("Répond à la demande ?", ["Oui", "Non"], 14),
    ("Qualité du français", ["Correct", "Fautes mineures", "Incompréhensible"], 18),
]

GUIDE = [
    ("Objectif", "Mesurer à la main la qualité des réponses du générateur retenu (Qwen2.5-0.5B, prompt v2). "
                 "60 réponses tirées au hasard dans le test, 10 par type de demande."),
    ("Comment faire", "Pour chaque ligne : lire la question, ce que l'utilisateur demande et la fiche du livre, puis "
                      "la réponse affichée. Remplir les 4 colonnes jaunes avec la liste déroulante. Juger "
                      "uniquement par rapport à la fiche du livre, pas par rapport à vos propres connaissances."),
    ("Correcte ?", "Oui : dit ce que dit la fiche, sans erreur de sens. Partielle : juste mais avec une petite "
                   "erreur, une information importante manquante ou une phrase maladroite qui déforme un peu le "
                   "sens. Non : faux sens, sens inversé (ex. « ne profitent pas » au lieu de « profitent »), "
                   "hors sujet ou mauvais proverbe."),
    ("Invente quelque chose ?", "Oui si la réponse contient une information absente de la fiche : un équivalent, "
                                "une date, un lieu, une histoire, une interprétation qui n'est pas dans le livre. "
                                "Une reformulation fidèle n'est pas une invention."),
    ("Répond à la demande ?", "Oui si la réponse traite ce que l'utilisateur demande (colonne « Ce que "
                              "l'utilisateur demande »). Si le livre n'a pas l'information et que la réponse le dit, "
                              "c'est Oui."),
    ("Qualité du français", "Correct ; Fautes mineures (orthographe, accord, mot déformé mais compréhensible) ; "
                            "Incompréhensible."),
    ("Ne pas modifier", "Les colonnes « N° » et « qid » servent à relier l'annotation aux résultats. Ne pas trier "
                        "les lignes en supprimant ces colonnes."),
    ("Ensuite", "Enregistrer le fichier puis lancer : python -X utf8 annotation/score_grid.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-intent", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="écraser une grille existante (annotations perdues)")
    ap.add_argument("--gen", default=GEN.name, help="fichier de réponses dans results/")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--exclude", nargs="*", default=[], help="grilles dont les questions sont exclues du tirage")
    ap.add_argument("--out", default=OUT.name, help="nom du fichier écrit dans annotation/")
    args = ap.parse_args()
    out = ROOT / "annotation" / args.out
    excluded = set()
    for grid in args.exclude:
        rows = load_workbook(grid, read_only=True)["Annotation"].iter_rows(min_row=2, values_only=True)
        excluded |= {r[1] for r in rows if r[1]}
    if out.exists() and not args.force:
        sys.exit(f"{out.name} existe déjà (peut-être déjà annotée). Ajouter --force pour l'écraser.")

    data = {ex["qid"]: ex for ex in load("test")}
    gens = [g for g in map(json.loads, open(ROOT / "results" / args.gen, encoding="utf-8")) if g["qid"] not in excluded]
    by_intent = defaultdict(list)
    for g in gens:
        by_intent[data[g["qid"]]["intent"]].append(g)
    rng = random.Random(args.seed)
    picked = []
    for intent in sorted(by_intent):
        picked += rng.sample(by_intent[intent], min(args.n_per_intent, len(by_intent[intent])))
    rng.shuffle(picked)  # mélange les types pour ne pas annoter par blocs

    wb = Workbook()
    ws = wb.active
    ws.title = "Annotation"
    head = ["N°", "qid", "Question (darija)", "Ce que l'utilisateur demande", "Fiche du livre (français)",
            "Réponse affichée"] + [c[0] for c in CRITERIA] + ["Commentaire"]
    widths = [5, 9, 34, 26, 60, 60] + [c[2] for c in CRITERIA] + [30]
    ws.append(head)
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    grey = PatternFill("solid", fgColor="D9D9D9")
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = w
        ws.cell(1, col).font = bold
        ws.cell(1, col).fill = grey
        ws.cell(1, col).alignment = Alignment(wrap_text=True, vertical="center")
    for i, g in enumerate(picked, 1):
        ex = data[g["qid"]]
        ws.append([i, g["qid"], ex["question"], INTENT_FR[ex["intent"]], french_context(ex["context"]),
                   g["answer"]] + [None] * (len(CRITERIA) + 1))
        for col in range(1, len(head) + 1):
            ws.cell(i + 1, col).alignment = wrap
        ws.cell(i + 1, 3).alignment = Alignment(wrap_text=True, vertical="top", horizontal="right",
                                                readingOrder=2)
        for k in range(len(CRITERIA)):
            ws.cell(i + 1, 7 + k).fill = yellow
    last = len(picked) + 1
    for k, (_, values, _) in enumerate(CRITERIA):
        letter = ws.cell(1, 7 + k).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Valeur invalide",
                            error="Choisir une valeur dans la liste.")
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{last}")
    ws.freeze_panes = "C2"

    guide = wb.create_sheet("Consignes", 0)
    guide.column_dimensions["A"].width = 24
    guide.column_dimensions["B"].width = 110
    for title, text in GUIDE:
        guide.append([title, text])
    for row in guide.iter_rows():
        row[0].font = bold
        for c in row:
            c.alignment = wrap
    wb.active = 1
    out.parent.mkdir(exist_ok=True)
    wb.save(out)
    counts = defaultdict(int)
    for g in picked:
        counts[g["mode"]] += 1
    print(f"{len(picked)} réponses -> {out.relative_to(ROOT)} (origine, cachée dans la grille : {dict(counts)})")


if __name__ == "__main__":
    main()
