"""Construit D2 (questions en darija -> entry_id) et les clés d'index à partir de book_entries.json.

Usage : python src/build_d2.py   (écrit dans data/d2/)
Les textes sont gardés bruts : la normalisation (S3) s'applique au moment de l'encodage.
"""
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
OUT = DATA / "d2"
SEED = 2026
PER_TEMPLATE = 2

# Modèles où le proverbe est cité ({p}). Séparés par jeu : un modèle n'apparaît que dans un seul jeu.
TEMPLATES = [
    ("T01", "train", "meaning", "شنو كيعني {p}؟"),
    ("T02", "train", "meaning", "آش معنى المثل {p}؟"),
    ("T03", "train", "generic", "بغيت نسولك على هاد المثل: {p}"),
    ("T04", "train", "meaning", "عافاك شرح ليا {p}"),
    ("T05", "train", "usage", "فوقاش كنقولو {p}؟"),
    ("T06", "train", "origin", "منين جا المثل {p}؟"),
    ("T07", "train", "meaning", "سمعت شي حد كيقول {p}، شنو بغا يقول؟"),
    ("T08", "train", "usage", "إمتى كيتقال {p}؟"),
    ("T09", "train", "generic", "{p}، شنو المقصود بهاد الكلام؟"),
    ("T10", "train", "generic", "{p}؟"),
    ("T12", "train", "usage", "فاش كنستعمل {p}؟"),
    ("T13", "train", "meaning", "مي ديما كتقول {p}، شنو كتعني؟"),
    ("T14", "train", "origin", "شنو هي الحكاية ديال المثل {p}؟"),
    ("T21", "train", "word", "شنو معنى كلمة {w} فالمثل {p}؟"),
    ("T22", "train", "equivalent", "واش كاين شي مثل بالفرنسية كيعني بحال {p}؟"),
    ("T23", "train", "translate", "ترجم ليا {p} للفرنسية"),
    ("T24", "train", "example", "عطيني مثال فاش نقدر نقول {p}"),
    ("T26", "train", "generic", "السلام عليكم، عافاك بغيت نعرف شنو كيقصدو ب«{p}»"),
    ("T27", "train", "usage", "واش مزيان نقول {p} لصاحبي ولا عيب؟"),
    ("T15", "val", "meaning", "واش تقدر تفسر ليا المثل ديال {p}؟"),
    ("T16", "val", "origin", "شنو هي القصة ديال {p}؟"),
    ("T29", "val", "word", "شنو كتعني {w} فهاد المثل: {p}؟"),
    ("T18", "test", "meaning", "كنت كنهضر مع جدتي وقالت ليا {p}، آش بغات تقول؟"),
    ("T19", "test", "usage", "فاش كيستعملو الناس {p}؟"),
    ("T20", "test", "meaning", "شنو هو المعنى الحقيقي ديال {p}؟"),
    ("T31", "test", "equivalent", "شنو هو المثل الفرنسي اللي كيقابل {p}؟"),
    ("T32", "test", "example", "كيفاش نستعمل {p} فجملة؟"),
]

# Real phrasings found on the web (Google results via Apify, web/real_templates.jsonl), selected by hand.
# Number = number of occurrences online. A real phrasing appears in only one set.
REAL_TEMPLATES = [
    ("R01", "train", "origin", "شنو أصل المثل {p}"),                        # 58
    ("R02", "train", "meaning", "شنو معنى المثل المغربي: {p}"),              # 41
    ("R04", "train", "meaning", "شرح المثل {p}"),                             # 30
    ("R05", "train", "meaning", "أش كيقول المثل {p}"),                        # 22
    ("R06", "train", "meaning", "شنو هو معنى المثل المغربي: {p}"),           # 17
    ("R08", "train", "origin", "منين جا المثل المغربي «{p}»"),               # 14
    ("R09", "train", "generic", "واحد المثل مغربي كيقول: {p}"),              # 9
    ("R12", "train", "meaning", "شرح المثل المغربي: {p}"),                    # 8
    ("R13", "train", "meaning", "شنو كيقصدو: {p}"),                           # 4
    ("R14", "train", "meaning", "أجى تفهم شنو كيعني المثل: {p}"),             # 4
    ("R16", "train", "generic", "كاين مثل مغربي كيقول: {p}"),                # 2
    ("R18", "train", "meaning", "ها شنو كيعني المثل {p}"),                    # 2
    ("R19", "train", "meaning", "اش كيقول المثل {p}"),                        # 2
    ("R22", "train", "meaning", "شنو معنى «{p}»"),                            # 1
    ("R23", "train", "meaning", "اش تيقول المثل {p}"),                        # 1
    ("R24", "train", "meaning", "شرح معنى المثل المغربي «{p}»"),             # 1
    ("R26", "train", "meaning", "شرح مثل مغربي قديم: {p}"),                   # 1
    ("R07", "val", "meaning", "اشنو معنى المثل: {p}"),                        # 16
    ("R11", "val", "meaning", "شنو كيقول المثل {p}"),                         # 9
    ("R17", "val", "origin", "شنو هي قصة المثل المغربي: {p}"),               # 2
    ("R21", "val", "meaning", "واش عارف شنو كيعني المثل: {p}"),               # 1
    ("R10", "test", "meaning", "اش كايقول المثل {p}"),                        # 9
    ("R15", "test", "meaning", "معنى المثل المغربي : «{p}»"),                # 4
    ("R20", "test", "meaning", "شنو كيقصدو بـ «{p}»"),                        # 1
    ("R25", "test", "origin", "واش عمركم تساءلتو منين جا المثل المغربي: {p}"),  # 1
]

# Real Moroccan questions found online about proverbs ABSENT from the book: real NOT_FOUND traps.
REAL_NOT_FOUND = [
    "واحد المثل مغربي كيقول : محزم بخطية وكيقول الزلط منين جاني",
    "منين جا المثل المغربي \"ماقدو فيل زادوه فيلة\"",
    "شرح المثل المغربي المشهور شدو بوشعيب وطلقو العجل هههههه",
    "شرح المثل المغربي: كون أزماني حرش وها وجهي بوس وطرش",
    "منين جا المثل المغربي \"حلوف كرموس\"",
    "واش عمركم تساءلتو منين جا المثل المغربي: \"نهار اللول كيموت المش\"",
    "شنو هي قصة المثل المغربي : \" سيري يالدجاجة حتى لتازة\"",
    "اشنو معنى المثل :يحسب وغا التل زبيب",
    "شنو هو معنى المثل المغربي: قال ليه: بشحال القوس أمول القوس",
    "أجى تفهم شنو كيعني المثل: \"لي بغا الاما يتعاما\"",
    "شنو معنى المثل المغربي: اللي سبقك بليلة سبقك بحيلة",
    "شرح مثل مغربي شعبي: معنى \"كايعطي الله الفول غير لي ماعندو ضراس\"",
    "شرح مثل مغربي شائع «العمى كي يولي يشوف يرمي لعصا»",
    "معنى المثل المغربي : \"زيزون كتعرفو غير يماه\"",
    "شرح المثل المغربي طلقوا العجل وشدو بوشعيب بكري فالعروبية",
]

# Real questions found online about one of OUR proverbs (test only).
REAL_QUESTIONS = [
    ("BPM-026", "أجيو نشوفو المغاربة شنو كيعنيو بـ \"دهن السير يسير\""),
]

# Proverbes mis de côté : aucune question d'entraînement (train_pairs.csv), mais présents dans l'index,
# la validation et le test, pour mesurer si le modèle retrouve un proverbe jamais vu.
N_HELDOUT = 10

# Modèles où l'utilisateur ne se souvient que de quelques mots ({k}).
KEYWORD_TEMPLATES = [
    ("K01", "train", "meaning", "شنو معنى المثل اللي فيه {k}؟"),
    ("K02", "train", "meaning", "كاين واحد المثل كيهضر على {k}، شنو كيعني؟"),
    ("K03", "train", "generic", "عافاك المثل ديال {k}، شنو المقصود بيه؟"),
    ("K04", "val", "generic", "واش كتعرف شي مثل فيه {k}؟"),
    ("K05", "test", "generic", "نسيت المثل كامل، غير عاقل فيه على {k}، شنو هو؟"),
]

# Darija moderne : formes que les utilisateurs écrivent aujourd'hui (table faite à la main sur les 429 mots des proverbes).
MODERN_PHRASES = [
    ("في حال", "بحال"), ("ما كاين", "ماكاينش"), ("لا تفرح", "ماتفرحش"), ("لا تجاوره", "ماتجاورهش"),
    ("لا تدوي", "ماتهضرش"), ("لا تسرج", "ماتسرجش"), ("ما يكون", "مايكونش"), ("ما عمل", "ما دار"),
    ("كل الرمان", "كول الرمان"), ("خلي لي", "خليلي"),
]
MODERN_WORDS = {
    "إذا": "إلا", "وإذا": "وإلا", "لوكان": "كون", "لوكانت": "كون كانت", "اللي": "لي", "آش": "شنو",
    "اشر": "شري", "واشر": "وشري", "ادهن": "دهن", "شف": "شوف", "اعرف": "عرف", "قل": "قول", "امي": "مي",
    "اخاها": "خوها", "امراته": "مراتو", "راسه": "راسو", "بابه": "بابو", "ماعنده": "ماعندو",
    "شيخه": "شيخو", "منه": "منو", "حده": "حدو", "فرده": "فردو", "وقره": "وقرو", "بقره": "بقرو",
    "قبابه": "قبابو", "يكيله": "يكيلو", "ياكله": "ياكلو", "ردته": "ردتو", "بنته": "بنتو", "كله": "كلو",
    "طيبته": "طيبتو", "قمقومه": "قمقومو", "به": "بيه", "باله": "بالو", "الإيمام": "الامام",
    "ازبرني": "زبرني", "واحلب": "وحلب", "واركب": "وركب", "واخرج": "وخرج", "واجي": "وجي", "هذا": "هادا",
    "اعطى": "عطا", "نقري": "نقرا", "احب": "بغا", "وخى": "واخا", "اكثر": "كثر", "أو": "ولا", "بع": "بيع",
    "ماتشوف": "ماكتشوفش",
}

KEYWORD_STOP = {
    "في", "اللي", "إذا", "ما", "لا", "من", "ولا", "حال", "بلا", "غير", "شي", "لوكان", "على", "كل", "هي",
    "لي", "لنا", "يا", "كيف", "حتى", "مع", "بن", "را", "كن", "به", "فيه", "لها", "عند", "هذا", "أو", "ام",
    "بين", "وفي", "وإذا", "منه", "عليه", "عليك", "علينا", "الله", "سيدي", "للا",
}

# Petits mots sur lesquels quelqu'un qui cite le début d'un proverbe ne s'arrête pas.
TRAILING_STOP = {
    "في", "اللي", "إذا", "وإذا", "ما", "لا", "من", "ولا", "بلا", "غير", "لوكان", "على", "كل", "هي",
    "لي", "يا", "حتى", "مع", "بن", "أو", "كن", "را", "حال", "وفي", "بين", "عند",
}

NOT_FOUND_PROVERBS = [
    "اللي فرط يكرط", "دير الخير ونساه", "اللي بغا العسل يصبر لقريص النحل", "الجار قبل الدار",
    "كل شاة كتعلق من كراعها", "القرد في عين مو غزال", "الطمع طاعون", "ما حاس بالمزود غير اللي مضروب بيه",
    "يد وحدة ما كتصفقش", "اللي عضو الحنش كيخاف من الحبل", "المال السايب كيعلم السرقة",
    "اللي بلاتو فيدو كيداوي", "خوك خوك لا يغرك صاحبك", "الدنيا دوارة", "كثرة الهم كتضحك",
    "اللي ما عندو فلوس كلامو مسوس", "الزين ما يحتاج تزواق", "قلبي على ولدي وقلب ولدي على الحجر",
    "باب الحمام ما يتسد", "اللي تلف يشد الأرض", "شوف الحمار وزيد لقدام", "حتى زين ما خطاتو لولا",
    "سبع صنايع والرزق ضايع", "اللي خلا شي يلقاه",
]

NO_PROVERB_QUESTIONS = [
    "عطيني شي مثل مغربي على الصبر", "شنو هو أحسن مثل مغربي؟", "كيداير الجو اليوم فالرباط؟",
    "شكون اللي كتب كتاب باقة من الأمثال المغربية؟", "بغيت شي مثل على الصحاب", "علاش المغاربة كيحبو الأمثال؟",
    "شحال من مثل كاين فهاد الكتاب؟", "واش عندك شي مثل على الفلوس؟", "عاونني نكتب رسالة لصاحبي",
    "شنو الفرق بين المثل والحكمة؟", "قول ليا شي مثل على الماكلة", "واش الأمثال الشعبية باقية كتستعمل اليوم؟",
    "شنو هي عاصمة المغرب؟", "بغيت نتعلم الدارجة، منين نبدا؟", "عطيني مثل كيهضر على البحر",
    "شنو كيعني الصبر مفتاح الفرج فالقرآن؟", "كيفاش نقول شكرا بالدارجة؟", "واش كاين شي مثل على الجيران؟",
    "حكي ليا شي حكاية ديال جحا", "شنو هي الأكلة المشهورة فمراكش؟", "واش هاد الكتاب كاين بالعربية ولا بالفرنسية؟",
    "شكون هوما المؤلفين ديال هاد الأمثال؟", "عطيني مثل على الكذب", "شنو معنى كلمة زطاط؟",
]

# Questions libres pour le test (brouillon à relire et compléter à la main).
MANUAL_TEST = [
    ("BPM-002", "جدتي ديما كتقول قديم وغشيم بحال حمار السانية، علاش؟"),
    ("BPM-026", "شنو كيقصدو ب ادهن السير يسير"),
    ("BPM-023", "واش صحيح اللي ما عندو شيخ الشيطان شيخو؟"),
    ("BPM-062", "سمعت واحد المثل على الرمان: إلا جعت كول الرمان، شنو معناه؟"),
    ("BPM-079", "فين كيتقال عين مول الشي كتسمن"),
    ("BPM-067", "شرح ليا المثل اللي كيقول الحرث حرب والجنان جنون"),
    ("BPM-027", "اش معنى رخيص الفار بتهريس الخابية"),
    ("BPM-086", "علاش كيقولو الضحك حدو الساعة"),
    ("BPM-055", "كاين شي مثل كيقول الليل قصير؟ شنو معناه"),
    ("BPM-010", "مي ديما كتعاود ليا عرس بلا نقافات عاتق بلا سوالف"),
    ("BPM-085", "اشنو هو المثل ديال كذب الخوخ وصدق المشماش"),
    ("BPM-091", "واش تقدر تشرح ليا اشري وركب اشري وحلب"),
    ("BPM-028", "شنو كتعني زعطوط فالمثل ديال فلوس اللبن"),
    ("BPM-018", "مثل فاسي: زين فاس فماها وهواها، شنو كيعني؟"),
    ("BPM-007", "بغيت نفهم هاد المثل: لوكان الحمام يبيض"),
    ("BPM-076", "صاحبك العزيز لا تجاورو بمعيز، علاش؟"),
    ("BPM-005", "شكون هوما الزطاط فالمثل ديال القافلة اللي نجات؟"),
    ("BPM-073", "المثل اللي فيه خاوي بن خاوي اللي كيشري ويداوي"),
    ("BPM-078", "واش عام الخير والسلطان الصغير مثل ولا غير كلام؟"),
    ("BPM-070", "شنو معنى خماس النفخة يربط فردو"),
]

PUNCT = re.compile(r"[،؛:!؟.,;?]")
CONFUSABLE = {"س": "ص", "ص": "س", "ت": "ط", "ط": "ت", "د": "ذ", "ذ": "د", "ز": "ذ", "ض": "د",
              "ك": "ق", "ق": "ك", "ح": "ه", "ه": "ح", "ة": "ه", "ي": "ى", "ع": "ا", "ظ": "ض"}


def clean(text):
    return re.sub(r"\s+", " ", PUNCT.sub(" ", text)).strip()


def head(words):
    k = max(2, round(0.6 * len(words)))
    n = min(k, len(words) - 1)
    while words[n - 1] in TRAILING_STOP:
        if n > 2:
            n -= 1
        elif n < len(words) - 1:
            n += 1
        else:
            break
    return words[:n]


def tail(words):
    k = max(2, round(0.6 * len(words)))
    return words[-min(k, len(words) - 1):]


def modern_rules(proverb):
    text = clean(proverb)
    rules = [(a, b) for a, b in MODERN_PHRASES if re.search(rf"(?<!\S){a}(?!\S)", text)]
    rules += [(a, b) for a, b in MODERN_WORDS.items() if a in text.split()]
    return rules


def apply_modern(text, rules):
    for a, b in rules:
        text = re.sub(rf"(?<!\S){a}(?!\S)", b, text)
    return text


def spelling(words, rng):
    rules = [
        lambda w: re.sub(r"ة$", "ه", w),
        lambda w: w.replace("ى", "ي"),
        lambda w: re.sub("[أإآ]", "ا", w),
        lambda w: "لي" if w == "اللي" else w,
        lambda w: "ف" if w == "في" else w,
    ]
    applicable = [r for r in rules if [r(w) for w in words] != words]
    rng.shuffle(applicable)
    out = list(words)
    for rule in applicable[:rng.randint(1, 3)]:
        out = [rule(w) for w in out]
    tokens = []
    for w in out:
        if tokens and tokens[-1] == "ف":
            tokens[-1] = "ف" + w
        else:
            tokens.append(w)
    if tokens != words:
        return " ".join(tokens)
    fallbacks = []
    for i, w in enumerate(words):
        if w.endswith("ي") and len(w) > 2:
            fallbacks.append((i, w[:-1] + "ى"))
        if w.startswith("و") and len(w) > 2:
            fallbacks.append((i, "و " + w[1:]))
        if w.startswith("ما") and len(w) > 4:
            fallbacks.append((i, "ما " + w[2:]))
    if not fallbacks:
        return " ".join(words)
    i, new = rng.choice(fallbacks)
    return " ".join(new if j == i else w for j, w in enumerate(words))


def typo(text, rng):
    words = text.split()
    cands = [i for i, w in enumerate(words) if len(w) >= 3] or list(range(len(words)))
    i = rng.choice(cands)
    w = words[i]
    j = rng.randrange(len(w))
    op = rng.choice(["delete", "double", "swap", "confuse", "confuse"])
    if op == "confuse" and w[j] in CONFUSABLE:
        w = w[:j] + CONFUSABLE[w[j]] + w[j + 1:]
    elif op == "swap" and j < len(w) - 1:
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    elif op == "double":
        w = w[:j + 1] + w[j] + w[j + 1:]
    else:
        w = w[:j] + w[j + 1:]
    words[i] = w
    return " ".join(words)


def noisy(text, rng):
    words = text.split()
    out = []
    for w in words:
        out.append("".join(c + (rng.choice("َُِّْ") if rng.random() < 0.1 else "")
                           for c in w))
    i = max(range(len(out)), key=lambda k: len(words[k]))
    out[i] = out[i][:len(out[i]) // 2] + "ـ" + out[i][len(out[i]) // 2:]
    k = rng.randrange(len(out))
    for letter in "اويه":
        if letter in out[k][1:]:
            out[k] = out[k][0] + out[k][1:].replace(letter, letter * 3, 1)
            break
    return " ".join(out)


def keywords(entry, df):
    words = clean(entry["proverb_ar"]).split()
    cands = [w for w in dict.fromkeys(words) if w not in KEYWORD_STOP and len(normaliser(w)) >= 3]
    cands.sort(key=lambda w: (df[normaliser(w)], -len(w)))
    return cands


def make_keyword_text(cands, order, rng):
    picked = sorted(rng.sample(cands[:4], min(2, len(cands))), key=order.index)
    picked = [w[1:] if w.startswith("وال") else w for w in picked]
    return picked[0] if len(picked) == 1 else f"{picked[0]} و{picked[1]}"


def available_variants(proverb):
    words = clean(proverb).split()
    halves = [clean(h) for h in re.split("[،؛]", proverb) if clean(h)]
    out = ["exact", "partial_end", "spelling", "typo", "noisy", "messy"]
    if head(words)[-1] not in TRAILING_STOP:
        out.append("partial_start")
    if modern_rules(proverb):
        out.append("modern")
    if len(words) >= 5:
        out.append("drop_word")
    if len(halves) >= 2:
        out.append("swap")
    return out


def make_variant(vtype, proverb, rng):
    words = clean(proverb).split()
    if vtype == "exact":
        return proverb.rstrip(".!؟ ")
    if vtype == "partial_start":
        return " ".join(head(words))
    if vtype == "partial_end":
        return " ".join(tail(words))
    if vtype == "spelling":
        return spelling(words, rng)
    if vtype == "typo":
        return typo(" ".join(words), rng)
    if vtype == "noisy":
        return noisy(" ".join(words), rng)
    if vtype == "modern":
        rules = modern_rules(proverb)
        return apply_modern(" ".join(words), rng.sample(rules, rng.randint(1, len(rules))))
    if vtype == "drop_word":
        i = rng.randrange(1, len(words) - 1)
        return " ".join(words[:i] + words[i + 1:])
    if vtype == "swap":
        halves = [clean(h) for h in re.split("[،؛]", proverb) if clean(h)]
        return "، ".join(halves[1:] + halves[:1])
    if vtype == "messy":
        rules = modern_rules(proverb)
        base = apply_modern(" ".join(words), rules) if rules else spelling(words, rng)
        return typo(base, rng)
    raise ValueError(vtype)


def load_real_spellings(entries):
    """Real spellings (web/real_spellings.jsonl) different from the book, each assigned to a single set.

    Spellings cut off mid-word by Google are dropped (last word = start of a word of the proverb).
    """
    path = DATA / "web" / "real_spellings.jsonl"
    out = {"train": {}, "val": {}, "test": {}}
    if not path.exists():
        return out
    words = {e["entry_id"]: set(normaliser(e["proverb_ar"]).split()) for e in entries}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["same_as_book"]:
            continue
        last = normaliser(r["text"]).split()[-1]
        if len(last) < 4 and any(w.startswith(last) and w != last for w in words[r["entry_id"]]):
            continue
        split = ("train", "train", "val", "test")[int(hashlib.md5(r["text"].encode()).hexdigest(), 16) % 4]
        out[split].setdefault(r["entry_id"], []).append(r["text"])
    return out


def index_keys(entries):
    rows = []
    for e in entries:
        p = e["proverb_ar"]
        keys = [("exact", clean(p)), ("partial", " ".join(head(clean(p).split())))]
        keys += [("half", clean(h)) for h in re.split("[،؛]", p) if clean(h)] if re.search("[،؛]", p) else []
        seen = set()
        for typ, text in keys:
            if text not in seen:
                seen.add(text)
                rows.append({"key_id": f"K{len(rows) + 1:04d}", "entry_id": e["entry_id"], "type": typ, "text": text})
    return rows


def add_hard_negatives(questions, entries, rng, excluded):
    """Pour chaque question, un des 3 proverbes les plus proches du bon (TF-IDF caractères entre proverbes).

    Les proverbes mis de côté ne servent jamais de négatifs, pour que le modèle ne voie jamais leur texte.
    """
    prov = [normaliser(e["proverb_ar"]) for e in entries]
    P = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(prov)
    S = (P @ P.T).toarray()
    np.fill_diagonal(S, -1)
    ids = [e["entry_id"] for e in entries]
    S[:, [i for i, eid in enumerate(ids) if eid in excluded]] = -1
    nearest = {ids[i]: [int(j) for j in np.argsort(-S[i])[:3]] for i in range(len(ids))}
    for q in questions:
        if q["entry_id"].startswith("BPM"):
            j = rng.choice(nearest[q["entry_id"]])
            q["negative_id"], q["negative_ar"] = ids[j], entries[j]["proverb_ar"]


def main():
    entries = json.loads((DATA / "book_entries.json").read_text(encoding="utf-8"))
    by_id = {e["entry_id"]: e for e in entries}
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    df = Counter(w for e in entries for w in set(normaliser(e["proverb_ar"]).split()))

    hrng = random.Random(f"{SEED}-heldout")
    heldout = set()
    for section in dict.fromkeys(e["section"] for e in entries):
        ids = [e["entry_id"] for e in entries if e["section"] == section]
        heldout |= set(hrng.sample(ids, round(N_HELDOUT * len(ids) / len(entries))))

    questions, seen = [], set()
    real_spell = load_real_spellings(entries)

    def add(split, entry_id, question, proverb, template_id, intent, variant, source):
        if question in seen:
            return False
        seen.add(question)
        questions.append({"qid": f"Q{len(questions) + 1:05d}", "split": split, "entry_id": entry_id,
                          "question": question, "proverb_ar": proverb, "template_id": template_id,
                          "intent": intent, "variant": variant, "source": source,
                          "seen_in_train": entry_id not in heldout if entry_id.startswith("BPM") else ""})
        return True

    for e in entries:
        p, eid = e["proverb_ar"], e["entry_id"]
        erng = random.Random(f"{SEED}-{eid}")
        base_pool = available_variants(p)
        cands, order = keywords(e, df), clean(p).split()
        for split in ("train", "val", "test"):
            reals = real_spell[split].get(eid, [])
            pool = base_pool + (["real"] if reals else [])
            erng.shuffle(pool)
            slots = [t for t in TEMPLATES + REAL_TEMPLATES if t[1] == split for _ in range(PER_TEMPLATE)]
            for k, (tid, _, intent, tpl) in enumerate(slots):
                for attempt in range(len(pool)):
                    vtype = pool[(k + attempt) % len(pool)]
                    word = erng.choice(cands[:2])
                    word = word[1:] if word.startswith("وال") else word
                    text = erng.choice(reals) if vtype == "real" else make_variant(vtype, p, erng)
                    q = tpl.format(p=text, w=word)
                    if add(split, eid, q, p, tid, intent, vtype, "template"):
                        break
            for tid, _, intent, tpl in (t for t in KEYWORD_TEMPLATES if t[1] == split):
                for _ in range(5):
                    if add(split, eid, tpl.format(k=make_keyword_text(cands, order, erng)), p, tid, intent,
                           "keywords", "template"):
                        break

    nf = list(NOT_FOUND_PROVERBS)
    rng.shuffle(nf)
    for split, prov_list in (("val", nf[:len(nf) // 2]), ("test", nf[len(nf) // 2:])):
        for p in prov_list:
            for tid, _, intent, tpl in (t for t in TEMPLATES if t[1] == split):
                vtype = rng.choice(["exact", "spelling", "typo", "partial_start"])
                word = max(clean(p).split(), key=len)
                add(split, "NOT_FOUND", tpl.format(p=make_variant(vtype, p, rng), w=word), "", tid, intent,
                    vtype, "not_found")

    npq = list(NO_PROVERB_QUESTIONS)
    rng.shuffle(npq)
    for split, qs in (("val", npq[:len(npq) // 2]), ("test", npq[len(npq) // 2:])):
        for q in qs:
            add(split, "NO_PROVERB", q, "", "", "other", "", "no_proverb")

    for k, q in enumerate(REAL_NOT_FOUND):
        add(("val", "test")[k % 2], "NOT_FOUND", q, "", "", "other", "", "not_found_web")

    for eid, q in MANUAL_TEST:
        add("test", eid, q, by_id[eid]["proverb_ar"], "", "free", "", "manual_draft")
    for eid, q in REAL_QUESTIONS:
        add("test", eid, q, by_id[eid]["proverb_ar"], "", "meaning", "", "web_real")

    add_hard_negatives(questions, entries, rng, heldout)

    keys = index_keys(entries)
    with open(OUT / "index_keys.jsonl", "w", encoding="utf-8") as f:
        for r in keys:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "heldout_proverbs.json").write_text(json.dumps(
        [{"entry_id": i, "section": by_id[i]["section"], "proverb_ar": by_id[i]["proverb_ar"]} for i in sorted(heldout)],
        ensure_ascii=False, indent=1), encoding="utf-8")

    pair_cols = ["qid", "question", "proverb_ar", "negative_ar", "entry_id", "negative_id",
                 "template_id", "intent", "variant", "seen_in_train"]
    pair_files = {
        "train_pairs.csv": lambda q: q["split"] == "train" and q["seen_in_train"],
        "train_pairs_full.csv": lambda q: q["split"] == "train",
        "val_pairs.csv": lambda q: q["split"] == "val",
    }
    for name, keep in pair_files.items():
        with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=pair_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(q for q in questions if q["source"] == "template" and keep(q))
    for split in ("val", "test"):
        with open(OUT / f"{split}_questions.jsonl", "w", encoding="utf-8") as f:
            for q in questions:
                if q["split"] == split:
                    f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print("clés d'index :", len(keys), dict(Counter(k["type"] for k in keys)))
    for (split, source), n in sorted(Counter((q["split"], q["source"]) for q in questions).items()):
        print(f"{split:5s} {source:12s} {n}")
    print("total :", len(questions))
    for split in ("train", "val", "test"):
        c = Counter(q["variant"] for q in questions if q["split"] == split and q["source"] == "template")
        print(split, dict(sorted(c.items())))
    print("proverbes mis de côté :", sorted(heldout))
    for split in ("train", "val", "test"):
        c = Counter(q["seen_in_train"] for q in questions if q["split"] == split and q["entry_id"].startswith("BPM"))
        print(f"{split:5s} vus : {c[True]}  jamais vus : {c[False]}")


if __name__ == "__main__":
    main()
