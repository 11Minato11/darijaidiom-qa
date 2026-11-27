"""Construit D3 : (question + fiche du livre) -> réponse de référence en français, pour le générateur (SLM).

Usage : python src/build_d3.py   (écrit dans data/d3/)
Les réponses de référence sont composées UNIQUEMENT à partir des champs de la fiche (traduction, usage,
explication, définitions, équivalents, page), selon le type de demande (champ `intent` de D2). Quand le livre
ne donne pas l'information, la référence le dit au lieu de l'inventer. Les questions viennent de D2 ; les
proverbes mis de côté (d2/heldout_proverbs.json) ne sont pas dans l'entraînement.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
OUT = DATA / "d3"
SEED = 2026
BOOK = "« Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili)"
CLAUSE = re.compile(r"^(quand|pour|devant|lorsque|si|lorsqu)\b", re.I)

SYSTEM = ("Tu es un assistant qui explique des proverbes marocains en français. Réponds uniquement à partir de "
          "la fiche du livre fournie, sans rien inventer. Si la fiche ne contient pas l'information demandée, "
          "dis-le. Termine par la source avec la page.")


def first_sentences(text, n=2):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


def usage_phrase(usage):
    u = usage.strip().rstrip(".")
    if CLAUSE.match(u):
        return f"On l'emploie {u[0].lower() + u[1:]}."
    return f"Le livre résume son usage ainsi : « {u} »."


def context_block(e):
    lines = [f"Proverbe : {e['proverb_ar']}", f"Traduction : {e['translation_fr']}"]
    if e["usage_fr"]:
        lines.append(f"Usage : {e['usage_fr']}")
    if e["explanation_fr"]:
        lines.append(f"Explication : {e['explanation_fr']}")
    if e["glosses"]:
        lines.append("Définitions : " + " ; ".join(e["glosses"]))
    if e["equivalents"]:
        lines.append("Équivalents : " + " ; ".join(e["equivalents"]))
    lines.append(f"Section : {e['section']}")
    lines.append(f"Page : {e['page']}")
    if "sensitive_review" in e["flags"]:
        lines.append("Note : proverbe qui reflète des stéréotypes d'une autre époque.")
    return "\n".join(lines)


def reference(e, intent, rng):
    p, tr, us, ex = e["proverb_ar"], e["translation_fr"].rstrip("."), e["usage_fr"], e["explanation_fr"]
    intro = rng.choice([f"Le proverbe « {p} » se traduit par : « {tr} ».",
                        f"« {p} » signifie littéralement : « {tr} »."])
    out = []
    if intent == "translate":
        out.append(rng.choice([f"Le livre traduit « {p} » ainsi : « {tr} ».",
                               f"Traduction proposée par le livre : « {tr} »."]))
        if us:
            out.append(usage_phrase(us))
    elif intent == "usage" or intent == "example":
        if us:
            out.append(intro)
            if intent == "example":
                u = us.strip().rstrip(".")
                out.append(f"Par exemple, on peut le dire {u[0].lower() + u[1:]}." if CLAUSE.match(u)
                           else f"On peut le citer pour évoquer l'idée suivante : « {u} ».")
            else:
                out.append(usage_phrase(us))
        else:
            out.append("Le livre ne précise pas dans quelle situation on l'emploie.")
            out.append(intro)
            if ex:
                out.append(first_sentences(ex, 1))
    elif intent == "origin":
        if ex:
            out.append(rng.choice(["D'après le livre : ", "Le livre l'explique ainsi : "]) + ex)
        else:
            out.append("Le livre ne raconte pas l'histoire ou l'origine de ce proverbe.")
            out.append(intro)
            if us:
                out.append(usage_phrase(us))
    elif intent == "word":
        if e["glosses"]:
            out.append("Le livre explique les mots du proverbe : " + " ; ".join(g.rstrip(".") for g in e["glosses"]) + ".")
            out.append(intro)
        else:
            out.append("Le livre ne donne pas de définition de ce mot.")
            out.append(intro)
    elif intent == "equivalent":
        if e["equivalents"]:
            out.append(intro)
            out.append("Le livre cite ces équivalents : " + " ; ".join(q.rstrip(".") for q in e["equivalents"]) + ".")
        else:
            out.append("Le livre ne cite pas d'équivalent dans d'autres langues.")
            out.append(intro)
            if us:
                out.append(usage_phrase(us))
    else:  # meaning, generic, free
        out.append(intro)
        if us:
            out.append(usage_phrase(us))
        if ex:
            out.append(first_sentences(ex, 2))
        if e["glosses"] and intent == "generic":
            out.append("Définitions : " + " ; ".join(g.rstrip(".") for g in e["glosses"]) + ".")
    if "sensitive_review" in e["flags"]:
        out.append("Ce proverbe reflète des représentations d'une autre époque ; le livre le présente comme "
                   "un témoignage culturel.")
    out.append(f"(Source : {BOOK}, p. {e['page']}.)")
    return " ".join(out)


def main():
    entries = {e["entry_id"]: e for e in json.loads((DATA / "book_entries.json").read_text(encoding="utf-8"))}
    heldout = {h["entry_id"] for h in json.loads((DATA / "d2/heldout_proverbs.json").read_text(encoding="utf-8"))}
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)

    import csv
    with open(DATA / "d2/train_pairs_full.csv", encoding="utf-8-sig") as f:
        d2 = {"train": [dict(r, split="train") for r in csv.DictReader(f)]}
    for split in ("val", "test"):
        d2[split] = [json.loads(l) for l in open(DATA / f"d2/{split}_questions.jsonl", encoding="utf-8")]

    per_intent = {"train": 3, "val": 1, "test": 1}
    stats = {}
    for split, rows in d2.items():
        groups = defaultdict(list)
        for r in rows:
            if r["entry_id"] in entries and not (split == "train" and r["entry_id"] in heldout):
                intent = r.get("intent") or "generic"
                if intent in ("free", "other"):
                    intent = "generic"
                groups[(r["entry_id"], intent)].append(r)
        out = []
        for (eid, intent), qs in sorted(groups.items()):
            rng.shuffle(qs)
            keep = qs if any(q.get("source") in ("manual_draft", "web_real") for q in qs) else qs[:per_intent[split]]
            for q in keep:
                e = entries[eid]
                out.append({"qid": q["qid"], "split": split, "entry_id": eid, "intent": intent,
                            "question": q["question"], "context": context_block(e),
                            "reference": reference(e, intent, rng), "source": q.get("source", "template"),
                            "seen_in_train": eid not in heldout})
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = (len(out), Counter(r["intent"] for r in out))
    (OUT / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    for split, (n, c) in stats.items():
        print(split, n, dict(sorted(c.items())))


if __name__ == "__main__":
    main()
