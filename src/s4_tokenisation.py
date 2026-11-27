"""S4 : comment DarijaBERT découpe la darija (texte brut vs normalisé).

Usage : python s4_tokenisation.py   -> results/s4_tokenisation.md
Mesures : tokens par mot (fragmentation) et part de [UNK], sur les proverbes du livre, les orthographes réelles
du web et les questions de validation.
"""
import json
from pathlib import Path

from transformers import AutoTokenizer

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
tok = AutoTokenizer.from_pretrained("SI2M-Lab/DarijaBERT")


def stats(texts):
    n_words = n_tok = n_unk = 0
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        n_words += len(t.split())
        n_tok += len(ids)
        n_unk += sum(i == tok.unk_token_id for i in ids)
    return n_tok / max(n_words, 1), n_unk / max(n_tok, 1)


def main():
    proverbs = [e["proverb_ar"] for e in json.loads((DATA / "book_entries.json").read_text(encoding="utf-8"))]
    web = [json.loads(l)["text"] for l in open(DATA / "web/real_spellings.jsonl", encoding="utf-8")]
    val = [json.loads(l)["question"] for l in open(DATA / "d2/val_questions.jsonl", encoding="utf-8")]
    sets = [("Proverbes du livre", proverbs), ("Orthographes réelles (web)", web), ("Questions de validation", val)]

    lines = ["# S4 : tokenisation de DarijaBERT (SI2M-Lab/DarijaBERT)", "",
             f"Vocabulaire : {tok.vocab_size} tokens WordPiece.", "",
             "| Textes | Tokens par mot (brut) | Tokens par mot (normalisé) | [UNK] brut | [UNK] normalisé |",
             "|---|---|---|---|---|"]
    for name, texts in sets:
        fr, ur = stats(texts)
        fn, un = stats([normaliser(t) for t in texts])
        lines.append(f"| {name} ({len(texts)}) | {fr:.2f} | {fn:.2f} | {100 * ur:.2f} % | {100 * un:.2f} % |")
    lines += ["", "## Exemples de découpage (texte normalisé)", ""]
    for t in proverbs[:6]:
        lines.append(f"- {normaliser(t)} → {' '.join(tok.tokenize(normaliser(t)))}")
    (ROOT / "results/s4_tokenisation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
