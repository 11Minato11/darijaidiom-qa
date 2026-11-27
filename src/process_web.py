"""Extracts real data from the Google results (Apify) for D2.

Usage : python src/process_web.py
Inputs : web/raw/proverbes_textes.json, web/raw/questions_textes.json (text + domain only), book_entries.json
Outputs (web/) :
  real_spellings.jsonl      real spellings of our proverbs        {entry_id, text, score, same_as_book, source}
  real_questions_ours.jsonl real questions about one of our proverbs {entry_id, question, score, source}
  real_templates.jsonl      real question phrasings ({p} = proverb) {template, count, sources}
  real_not_found.jsonl      real questions about proverbs absent from the book {question, source}
Only the text is kept: no names, no handles, no links (only the site's domain).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
from normalize import normaliser  # noqa: E402

WEB = DATA / "web"
TOKEN_RULES = ("harakat", "alef", "ta_marbuta", "alef_maqsura", "gaf", "punct", "repeats")

STRONG_MA = {
    "كيعني", "كتعني", "كيقصدو", "كنقولو", "كيقولو", "كيقول", "كتقول", "كيتقال", "ديال", "ديالو", "ديالها",
    "ديالهم", "بزاف", "دابا", "علاش", "كيفاش", "فوقاش", "واش", "عافاك", "المغاربه", "المغرب", "مغربي",
    "المغربي", "المغربيه", "مغربيه", "الدارجه", "الداريجه", "بغيت", "بغا", "حيت", "بلي", "والو", "مزيان",
    "اشنو", "شنو", "كاين", "كاينه", "شكون", "كنعرف", "كتعرف", "كتعرفو", "كيبغي", "نتا", "حنا", "هادشي",
}
FOREIGN = {
    "شلون", "منو", "ليش", "هوايه", "اكو", "ماكو", "شكو", "يمعود", "شنهو", "وش", "ايش", "عشان", "ازاي",
    "العراق", "العراقي", "عراقي", "العراقيه", "بغداد", "البصره", "الموصل", "الكويت", "الكويتي", "السعوديه",
    "الخليج", "خليجي", "مصر", "المصري", "مصري", "السودان", "السوداني", "سوداني", "اليمن", "اليمني",
    "الجزائر", "الجزائري", "جزائري", "تونس", "التونسي", "تونسي", "ليبيا", "الليبي", "سوريا", "السوري",
    "الشام", "لبنان", "اللبناني", "فلسطين", "الفلسطيني", "الاردن", "الاردني", "عمان", "قطر", "البحرين",
    "الامارات", "اماراتي", "حضرموت", "صنعاء",
}
QWORD = re.compile(r"(?<!\S)(شنو|اشنو|آش|اش|أش|واش|شكون|فوقاش|منين|علاش|كيفاش|اشمن|معنى|كيعني|كتعني|"
                   r"كيقصدو|كيقصد|المقصود|شرح|اصل|أصل|يعرف|كتعرفو|كتعرف)(?!\S)")
SPLIT = re.compile(r"(?:\s[-–|·•]\s|[.!؟?\n]|\s\d{1,3}\s*[-–.)]\s*|^\d{1,3}\s*[-–.)]\s*)")
ELLIPSIS = re.compile(r"\.\.\.|…")
HANDLE = re.compile(r"@\S+|https?://\S+|www\.\S+|#\S+")
READMORE = re.compile(r"\.{0,3}\s*(Read more|المزيد|عرض المزيد|اقرأ المزيد)\s*$")
EMOJI = re.compile("[\U0001F000-\U0001FFFF☀-➿⬀-⯿️‍‪-‮⁦-⁩]")
UI_NOISE = re.compile(r"تم إنشاء|\d+\s*j'aime,?|Vidéo TikTok de \S+|\d+ likes?")
KEY = re.compile(r"مثل|المثل|معنى|معني|كيعني|كتعني|كيقصدو|شرح|أصل|اصل|كيقول|كايقول|قصة|قصه")
LATIN = re.compile(r"[A-Za-z]")


def norm_tokens(text):
    return normaliser(text, TOKEN_RULES).split()


def clean_text(text):
    text = READMORE.sub("", HANDLE.sub(" ", text or ""))
    text = UI_NOISE.sub(" ", EMOJI.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def domain(url):
    try:
        host = urlparse(url).netloc
    except ValueError:
        return "google"
    return re.sub(r"^(www\.|m\.|web\.)", "", host) or "google"


def segments(text):
    """(segment, truncated) : truncated = the segment touches a « … » added by Google (sentence cut off)."""
    out = []
    parts = ELLIPSIS.split(text)
    for k, part in enumerate(parts):
        segs = [s.strip(" -–:،,\"'«»+") for s in SPLIT.split(part)]
        segs = [s for s in segs if s and len(s) > 3]
        for j, s in enumerate(segs):
            cut = (j == 0 and k > 0) or (j == len(segs) - 1 and k < len(parts) - 1)
            out.append((s, cut))
    return out


def is_moroccan(tokens):
    toks = set(tokens)
    return bool(toks & STRONG_MA) and not (toks & FOREIGN)


def load_records():
    """(text, source, kind) for each title, description, related search and 'people also ask' question."""
    recs = []
    for fname in ("proverbes_textes.json", "questions_textes.json"):
        for item in json.loads((WEB / "raw" / fname).read_text(encoding="utf-8"))["items"]:
            for r in item["results"]:
                for field in ("title", "description"):
                    t = clean_text(r[field])
                    if t:
                        recs.append((t, r["domain"], fname))
            recs += [(clean_text(t), "google_related", fname) for t in item["related"]]
            recs += [(clean_text(t), "google_paa", fname) for t in item["paa"]]
    return recs


class ProverbMatcher:
    def __init__(self, entries):
        self.entries = entries
        self.toks = [norm_tokens(e["proverb_ar"]) for e in entries]
        self.strs = [" ".join(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        self.rare = [{w for w in t if df[w] <= 2 and len(w) >= 3} for t in self.toks]

    def best(self, seg_tokens, raw_tokens):
        """Best (score, i, raw span) between the segment and a proverb; window of n-2..n+2 words."""
        best = (0.0, None, "")
        segset = set(seg_tokens)
        for i, pt in enumerate(self.toks):
            if len(segset & set(pt)) < min(2, len(pt)) and not (segset & self.rare[i]):
                continue
            n = len(pt)
            for size in range(max(2, n - 2), n + 3):
                for start in range(0, max(1, len(seg_tokens) - size + 1)):
                    window = seg_tokens[start:start + size]
                    if not window:
                        continue
                    s = SequenceMatcher(None, " ".join(window), self.strs[i], autojunk=False).ratio()
                    if s > best[0]:
                        best = (s, i, " ".join(raw_tokens[start:start + size]))
        return best


def raw_tokens_of(seg):
    raw = re.sub(r"[!-/:-@\[-`{-~،؛؟«»…“”‘’]", " ", seg).split()
    norm = [normaliser(t, TOKEN_RULES) for t in raw]
    keep = [(r, n) for r, n in zip(raw, norm) if n]
    return [r for r, _ in keep], [n for _, n in keep]


def extract_template(seg):
    """Replaces the cited proverb with {p} when it is clearly delimited (colon, quotation marks, after المثل)."""
    seg = re.sub(r"\s*[(+].*$", "", seg).strip()
    m = re.search(r"[«\"“](.+?)[»\"”]", seg)
    if m and len(m.group(1).split()) >= 2:
        return seg[:m.start()].strip() + " «{p}»", m.group(1)
    m = re.search(r"^(.{3,60}?)\s*:\s*(.+)$", seg)
    if m and len(m.group(2).split()) >= 2:
        return m.group(1).strip() + ": {p}", m.group(2)
    m = re.search(r"^(.{0,40}?(?:المثل|مثل|القوله|هاد المثل))\s+(.+)$", seg)
    if m and len(m.group(2).split()) >= 2:
        return m.group(1).strip() + " {p}", m.group(2)
    return None, None


def main():
    entries = json.loads((DATA / "book_entries.json").read_text(encoding="utf-8"))
    matcher = ProverbMatcher(entries)
    recs = load_records()

    spellings, ours, templates, notfound = {}, {}, defaultdict(lambda: [0, set()]), {}
    n_segs = n_ma = 0
    for text, src, fname in recs:
        for seg, cut in segments(text):
            raw, norm = raw_tokens_of(seg)
            if len(norm) < 2:
                continue
            n_segs += 1
            score, i, span = matcher.best(norm, raw)
            if i is not None and score >= 0.8:
                e = entries[i]
                key = (e["entry_id"], normaliser(span))
                if key not in spellings:
                    spellings[key] = {"entry_id": e["entry_id"], "text": span, "score": round(score, 3),
                                      "same_as_book": normaliser(span) == normaliser(e["proverb_ar"]),
                                      "source": src}
            moroccan = is_moroccan(norm)
            n_ma += moroccan
            if cut or not (moroccan and QWORD.search(normaliser(seg, TOKEN_RULES)) and KEY.search(seg)):
                continue
            if i is not None and score >= 0.75:
                if len(norm) <= len(matcher.toks[i]) + 10:
                    ours.setdefault(normaliser(seg), {"entry_id": entries[i]["entry_id"], "question": seg,
                                                      "score": round(score, 3), "source": src})
                continue
            tpl, cited = extract_template(seg)
            if not tpl or LATIN.search(tpl.replace("{p}", "")) or not KEY.search(tpl.replace("{p}", "")):
                continue
            if not 2 <= len(tpl.replace("{p}", "").split()) <= 10:
                continue
            rec = templates[tpl]
            rec[0] += 1
            rec[1].add(src)
            cited_norm = normaliser(cited)
            if len(cited_norm.split()) >= 3 and (i is None or score < 0.5) and not LATIN.search(cited):
                notfound.setdefault(cited_norm, {"question": seg, "source": src})

    def dump(name, rows):
        with open(WEB / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump("real_spellings.jsonl", sorted(spellings.values(), key=lambda r: (r["entry_id"], -r["score"])))
    dump("real_questions_ours.jsonl", sorted(ours.values(), key=lambda r: r["entry_id"]))
    dump("real_templates.jsonl", [{"template": t, "count": c, "sources": sorted(s)}
                                  for t, (c, s) in sorted(templates.items(), key=lambda kv: -kv[1][0])])
    dump("real_not_found.jsonl", list(notfound.values()))

    covered = {r["entry_id"] for r in spellings.values()}
    print(f"records: {len(recs)} | segments: {n_segs} | Moroccan darija: {n_ma}")
    print(f"real spellings: {len(spellings)} ({sum(not r['same_as_book'] for r in spellings.values())} "
          f"different from the book), proverbs covered: {len(covered)}/91")
    print(f"real questions about our proverbs: {len(ours)} | real phrasings: {len(templates)} | "
          f"real questions not found: {len(notfound)}")


if __name__ == "__main__":
    main()
