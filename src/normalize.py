"""Normalisation de la darija en écriture arabe (S3).

À appliquer de la même façon aux questions et aux clés de l'index.
Si les règles changent, il faut reconstruire l'index.
"""
import re

HARAKAT = re.compile("[ً-ْٰـ]")
PUNCT = re.compile(r"[!-/:-@\[-`{-~،؛؟«»…“”‘’]")
REPEATS = re.compile(r"(.)\1{2,}")
FI = re.compile(r"(^|\s)في\s+")
SPACES = re.compile(r"\s+")

RULES = {
    "harakat": lambda t: HARAKAT.sub("", t),
    "alef": lambda t: re.sub("[أإآٱ]", "ا", t),
    "ta_marbuta": lambda t: t.replace("ة", "ه"),
    "alef_maqsura": lambda t: t.replace("ى", "ي"),
    "gaf": lambda t: re.sub("[ڭگ]", "ك", t),
    "punct": lambda t: PUNCT.sub(" ", t),
    "repeats": lambda t: REPEATS.sub(r"\1", t),
    "fi": lambda t: FI.sub(r"\1ف", t),
}
DEFAULT_RULES = tuple(RULES)

# Mots des modèles d'entraînement (T01–T10, T12–T14, T21–T24, T26–T27, K01–K03, R..) absents des proverbes,
# de leurs formes modernes et de leurs orthographes réelles trouvées sur le web.
FILLER_WORDS = frozenset({
    "اجي", "اصل", "الحكايه", "السلام", "المثل", "المغربي", "المقصود", "امتي", "ب", "بالفرنسيه", "بغيت",
    "بهاد", "ترجم", "تفهم", "تيقول", "جا", "حد", "ديما", "سمعت", "شرح", "عافاك", "عطيني", "عليكم", "عيب",
    "فاش", "فالمثل", "فوقاش", "كتعني", "كتقول", "كلمه", "كنستعمل", "كنقولو", "كيتقال", "كيعني", "كيقصدو",
    "كيقول", "كيهضر", "لصاحبي", "للفرنسيه", "مثال", "مثل", "مزيان", "معني", "مغربي", "منين", "نسولك",
    "نعرف", "نقدر", "نقول", "ها", "هاد", "هو", "واحد", "واش", "يقول",
})


def normaliser(text, rules=DEFAULT_RULES, filler=False):
    for name in rules:
        text = RULES[name](text)
    text = SPACES.sub(" ", text).strip()
    if filler:
        text = " ".join(w for w in text.split() if w.lower() not in FILLER_WORDS)
    return text
