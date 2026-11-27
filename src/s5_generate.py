"""S5 : générateur = petit modèle de langage (SLM) avec un prompt, SANS fine-tuning.

Le retriever a déjà trouvé la fiche du livre. Le SLM ne reçoit QUE la partie française de la fiche et le type de
demande (détecté par règles dans la question en darija) ; il écrit seulement l'explication en français.
Le code ajoute lui-même le proverbe en arabe (copié du livre) et la source avec la page : le modèle ne peut pas
les déformer.

Usage :
  python s5_generate.py gen --model qwen0.5 --shots 1 [--split test] [--limit N]  -> results/gen_<model>_<k>shot_<split>.jsonl
  python s5_generate.py gen --model qwen1.5 --shots 0
  python s5_generate.py eval [--split test]                                     -> results/s5_generateur_<split>.md
--shots 0 : prompt seul ; --shots 1 : un exemple résolu (sur un autre proverbe) avant la demande.
Modèles : Qwen2.5-0.5B-Instruct et Qwen2.5-1.5B-Instruct (Hugging Face, Apache 2.0). Décodage glouton (déterministe).
"""
import argparse
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from normalize import normaliser

ROOT = Path(__file__).resolve().parent.parent   # racine du dépôt
DATA = ROOT / "data"
MODELS = {"qwen0.5": "Qwen/Qwen2.5-0.5B-Instruct", "qwen1.5": "Qwen/Qwen2.5-1.5B-Instruct"}
BOOK = "« Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili)"
ARABIC = re.compile(r"[؀-ۿ]")

SYSTEM = ("Tu es un assistant qui explique des proverbes marocains en français à partir d'une fiche de livre. "
          "Utilise uniquement les informations de la fiche, sans rien inventer. Si la fiche ne contient pas "
          "l'information demandée, dis-le clairement. Écris uniquement en français. Ne recopie pas le proverbe en "
          "arabe et ne cite pas la page : ils sont ajoutés automatiquement.")

INTENT_FR = {
    "meaning": "le sens du proverbe",
    "usage": "dans quelle situation on emploie ce proverbe",
    "example": "un exemple de situation où l'on peut dire ce proverbe",
    "origin": "l'histoire ou l'origine du proverbe",
    "word": "le sens d'un mot du proverbe",
    "equivalent": "un équivalent de ce proverbe dans une autre langue",
    "translate": "la traduction du proverbe en français",
    "generic": "une explication générale du proverbe",
}

# Détecteur de type de demande (règles sur la question normalisée), dans l'ordre de priorité.
INTENT_RULES = [
    ("equivalent", r"(الفرنسي|بالفرنسيه).*(كيقابل|بحال|كيعني)|(مثل|المثل) بالفرنسيه|كيقابل"),
    ("translate", r"ترجم|للفرنسيه"),
    ("word", r"كلمه|كتعني \S+ (فهاد|فالمثل)|معني كلمه"),
    ("example", r"مثال|فجمله"),
    ("usage", r"فوقاش|(^| )فاش|امتي|كيتقال|كنستعمل|كيستعملو|مزيان نقول|(^| )عيب( |$)"),
    ("origin", r"منين جا|اصل|قصه|القصه|الحكايه|حكايه"),
    ("meaning", r"معني|كيعني|كتعني|كيقصدو|المقصود|شرح|تفسر|كيقول|كايقول|تيقول|بغا يقول|بغات تقول|explique"),
]


def detect_intent(question):
    q = normaliser(question)
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, q):
            return intent
    return "generic"


def load(split):
    return [json.loads(l) for l in open(DATA / f"d3/{split}.jsonl", encoding="utf-8")]


def french_context(context):
    """La fiche sans le proverbe arabe, la section et la page (ajoutés par le code)."""
    keep = [l for l in context.split("\n") if not l.startswith(("Proverbe :", "Section :", "Page :"))]
    return "\n".join(keep)


def reference_body(reference):
    """La partie française de la référence : sans les citations en arabe ni la source."""
    text = re.sub(r"\(Source :.*\)\s*$", "", reference)
    quote = r"«\s*[^»]*[؀-ۿ][^»]*»"
    text = re.sub(r"Le proverbe " + quote, "Ce proverbe", text)
    text = re.sub(r"Le livre traduit " + quote, "Le livre traduit ce proverbe", text)
    text = re.sub(r"^" + quote, "Ce proverbe", text.strip())
    text = re.sub(quote, "ce proverbe", text)
    text = re.sub(r"([.!?]\s+)ce proverbe", r"\1Ce proverbe", text)
    return re.sub(r"\s+", " ", text).strip()


def user_turn(ex, intent):
    return (f"L'utilisateur demande : {INTENT_FR[intent]}.\n\nFiche du livre :\n{french_context(ex['context'])}\n\n"
            "Écris la réponse en français, en 2 à 4 phrases, uniquement avec les informations de la fiche.")


SHOTS = list({ex["entry_id"]: ex for ex in reversed(load("train")) if ex["intent"] == "meaning"
               and "Usage :" in ex["context"] and "Explication :" in ex["context"]}.values())[-2:]


def messages(ex, intent, shots):
    """shots = 0 : prompt seul ; shots = 1 : un exemple résolu, toujours sur un AUTRE proverbe."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for shot in [s for s in SHOTS if s["entry_id"] != ex["entry_id"]][:shots]:
        msgs += [{"role": "user", "content": user_turn(shot, shot["intent"])},
                 {"role": "assistant", "content": reference_body(shot["reference"])}]
    return msgs + [{"role": "user", "content": user_turn(ex, intent)}]


def final_answer(ex, generated):
    proverb = re.search(r"Proverbe : (.+)", ex["context"]).group(1)
    page = re.search(r"Page : (\d+)", ex["context"]).group(1)
    return f"« {proverb} »\n{generated}\n(Source : {BOOK}, p. {page}.)"


# ---------- version 2 : fiche ciblée, info absente gérée par le code, exemples du même type, garde-fou ----------
FIELDS = {  # champs donnés au modèle selon la demande ; le premier est indispensable (sauf meaning/generic)
    "translate": ["Traduction"],
    "usage": ["Usage", "Traduction"],
    "example": ["Usage", "Traduction"],
    "origin": ["Explication", "Traduction"],
    "word": ["Définitions", "Traduction"],
    "equivalent": ["Équivalents", "Traduction"],
    "meaning": ["Traduction", "Usage", "Explication"],
    "generic": ["Traduction", "Usage", "Explication", "Définitions", "Équivalents"],
}
MISSING = {
    "usage": "Le livre ne précise pas dans quelle situation on emploie ce proverbe.",
    "example": "Le livre ne précise pas dans quelle situation on emploie ce proverbe.",
    "origin": "Le livre ne raconte pas l'histoire ou l'origine de ce proverbe.",
    "word": "Le livre ne donne pas de définition des mots de ce proverbe.",
    "equivalent": "Le livre ne cite pas d'équivalent dans d'autres langues.",
}
MAX_TOKENS = {"translate": 60, "usage": 90, "example": 90, "word": 90, "equivalent": 110,
              "meaning": 150, "origin": 170, "generic": 170}
FAITH_MIN = 0.5


def fields(context):
    out = {}
    for line in context.split("\n"):
        key, _, value = line.partition(" : ")
        out[key] = value
    return out


def user_turn_v2(ex, intent):
    f = fields(ex["context"])
    lines = [f"{k} : {f[k]}" for k in FIELDS[intent] if k in f]
    if "Note" in f:
        lines.append(f"Note : {f['Note']}")
    size = "1 phrase" if intent == "translate" else "1 à 3 phrases"
    return (f"L'utilisateur demande : {INTENT_FR[intent]}.\n\nFiche du livre :\n" + "\n".join(lines)
            + f"\n\nÉcris la réponse en français, en {size}, en reprenant les informations de la fiche sans en "
              "ajouter aucune.")


_POOL = {}


def shot_pool(intent):
    """Exemples résolus du même type de demande (entraînement D3), un par proverbe, avec le champ indispensable."""
    if intent not in _POOL:
        need = None if intent in ("meaning", "generic") else FIELDS[intent][0]
        pool = {}
        for ex in load("train"):
            if ex["intent"] == intent and (need is None or f"{need} :" in ex["context"]):
                pool.setdefault(ex["entry_id"], ex)
        _POOL[intent] = list(pool.values())
    return _POOL[intent]


def shots_for(ex, intent, k=2):
    return [s for s in shot_pool(intent) if s["entry_id"] != ex["entry_id"]][:k]


def messages_v2(ex, intent, k=2):
    msgs = [{"role": "system", "content": SYSTEM}]
    for shot in shots_for(ex, intent, k):
        msgs += [{"role": "user", "content": user_turn_v2(shot, intent)},
                 {"role": "assistant", "content": reference_body(shot["reference"])}]
    return msgs + [{"role": "user", "content": user_turn_v2(ex, intent)}]


def missing_info(ex, intent):
    need = None if intent in ("meaning", "generic", "translate") else FIELDS[intent][0]
    return need is not None and need not in fields(ex["context"])


def missing_answer(ex, intent):
    tr = fields(ex["context"])["Traduction"].rstrip(".")
    return f"{MISSING[intent]} Ce proverbe se traduit par : « {tr} »."


USAGE_MIN, TRANSL_MIN, ORIGIN_MIN, QUOTE_MIN = 0.6, 0.6, 0.3, 0.8


def _stems(text):
    return {w.rstrip("sx") for w in content_words(text)}


def coverage(field_text, text):
    """Part des mots de contenu du champ de la fiche qu'on retrouve dans la réponse (pluriels confondus)."""
    need = _stems(field_text)
    return (len(need & _stems(text)) / len(need)) if need else 1.0


def _bigrams(text):
    cw = [w.rstrip("sx") for w in content_words(text)]
    return set(zip(cw, cw[1:]))


_BOILER = []


def boilerplate():
    """Paires de mots des tournures communes à toutes les références (« cite ces équivalents »…) : présentes dans
    les références d'au moins 5 proverbes différents de l'entraînement, elles ne signalent pas une copie."""
    if not _BOILER:
        seen = defaultdict(set)
        for ex in load("train"):
            for bg in _bigrams(reference_body(ex["reference"])):
                seen[bg].add(ex["entry_id"])
        _BOILER.append({bg for bg, ids in seen.items() if len(ids) >= 5})
    return _BOILER[0]


def needs_fallback(text, ex, intent=None):
    """Renvoie la raison du remplacement par la réponse composée, ou None si la réponse du modèle est gardée.

    v2 : fidélité, arabe, nombre inconnu. v2.1 (après l'évaluation manuelle) ajoute des contrôles ciblés sur les
    erreurs observées, qui réutilisent les mots de la fiche et échappaient donc à la fidélité."""
    if not text:
        return "vide"
    if ARABIC.search(text):
        return "arabe"
    if foreign_numbers(text, ex) > 0:
        return "nombre"
    if faithfulness(text, ex) < FAITH_MIN:
        return "fidélité"
    if intent is None:
        return None
    f = fields(ex["context"])
    # 1. L'usage du livre doit être repris (sinon le modèle l'a transformé, inversé ou remplacé).
    if intent in ("usage", "example", "meaning", "generic") and f.get("Usage") and coverage(f["Usage"], text) < USAGE_MIN:
        return "usage"
    # 2. La traduction doit être présente pour les demandes de sens.
    if intent in ("translate", "meaning", "generic") and coverage(f["Traduction"], text) < TRANSL_MIN:
        return "traduction"
    # 3. Ce qui est présenté comme la traduction doit venir de la traduction (pas de l'usage).
    for sent in re.split(r"(?<=[.!?»\"])\s+(?=[A-ZÀ-Ý])", text):
        if re.search(r"tradui|littéralement", sent, re.I):
            cw = [w.rstrip("sx") for w in content_words(sent)]
            tr = _stems(f["Traduction"])
            if cw and sum(w in tr for w in cw) / len(cw) < QUOTE_MIN:
                return "fausse traduction"
            break
    # 4. Pour l'origine, l'explication du livre doit être reprise.
    if intent == "origin" and f.get("Explication") and coverage(f["Explication"], text) < ORIGIN_MIN:
        return "origine"
    # 5. Pas de morceau recopié des exemples résolus du prompt (deux mots de contenu de suite absents de la fiche).
    fiche = _bigrams(french_context(ex["context"])) | boilerplate()
    for shot in shots_for(ex, intent):
        if (_bigrams(text) & _bigrams(reference_body(shot["reference"]))) - fiche:
            return "copie d'un exemple"
    return None


def gen_only_no_repeat(n, start):
    """Interdit de répéter un n-gramme déjà écrit PAR LE MODÈLE. Le `no_repeat_ngram_size` de Hugging Face
    regarde aussi le prompt : il empêche alors de recopier la fiche et force le modèle à déformer les mots."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class GenOnlyNoRepeat(LogitsProcessor):
        def __call__(self, input_ids, scores):
            gen = input_ids[:, start:]
            if gen.shape[1] < n:
                return scores
            for b, seq in enumerate(gen.tolist()):
                prefix = tuple(seq[-(n - 1):])
                banned = [seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix]
                if banned:
                    scores[b, banned] = -float("inf")
            return scores

    return LogitsProcessorList([GenOnlyNoRepeat()])


def generate_v2(args, tok, model, data, f):
    import torch
    intents = {ex["qid"]: detect_intent(ex["question"]) for ex in data}
    records = {}
    todo = defaultdict(list)
    for ex in data:
        it = intents[ex["qid"]]
        if missing_info(ex, it):
            text = missing_answer(ex, it)
            records[ex["qid"]] = {"mode": "missing", "generated": "", "final": text}
        else:
            todo[it].append(ex)
    done = 0
    for it, exs in todo.items():
        for i in range(0, len(exs), args.batch):
            batch = exs[i:i + args.batch]
            prompts = [tok.apply_chat_template(messages_v2(ex, it), add_generation_prompt=True, tokenize=False)
                       for ex in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_TOKENS[it], do_sample=False,
                                     repetition_penalty=1.0,
                                     logits_processor=gen_only_no_repeat(4, enc["input_ids"].shape[1]),
                                     pad_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for ex, t in zip(batch, texts):
                t = t.strip()
                reason = needs_fallback(t, ex, it if args.prompt == "v2.1" else None)
                if reason:
                    records[ex["qid"]] = {"mode": "fallback", "reason": reason, "generated": t,
                                          "final": reference_body(ex["reference"])}
                else:
                    records[ex["qid"]] = {"mode": "slm", "generated": t, "final": t}
            done += len(batch)
            print(f"{done}/{sum(len(v) for v in todo.values())} ({it})", flush=True)
    for ex in data:
        r = records[ex["qid"]]
        f.write(json.dumps({"qid": ex["qid"], "intent_detected": intents[ex["qid"]], **r,
                            "answer": final_answer(ex, r["final"])}, ensure_ascii=False) + "\n")


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
    data = load(args.split)[: args.limit or None]
    tag = f"{args.model}_{args.prompt}" if args.prompt != "v1" else f"{args.model}_{args.shots}shot"
    if args.prompt == "v1" and args.fix:
        tag += "_fix"
    out_path = ROOT / "results" / f"gen_{tag}_{args.split}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        if args.prompt != "v1":
            generate_v2(args, tok, model, data, f)
        for i in range(0, len(data) if args.prompt == "v1" else 0, args.batch):
            batch = data[i:i + args.batch]
            intents = [detect_intent(ex["question"]) for ex in batch]
            prompts = [tok.apply_chat_template(messages(ex, it, args.shots), add_generation_prompt=True,
                                               tokenize=False) for ex, it in zip(batch, intents)]
            enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     repetition_penalty=1.1,
                                     **({"logits_processor": gen_only_no_repeat(4, enc["input_ids"].shape[1])}
                                        if args.fix else {"no_repeat_ngram_size": 4}),
                                     pad_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for ex, it, t in zip(batch, intents, texts):
                f.write(json.dumps({"qid": ex["qid"], "intent_detected": it, "generated": t.strip(),
                                    "answer": final_answer(ex, t.strip())}, ensure_ascii=False) + "\n")
            print(f"{min(i + args.batch, len(data))}/{len(data)}", flush=True)
    secs = time.time() - t0
    (ROOT / "results" / f"gen_{tag}_{args.split}.time").write_text(f"{secs / len(data):.3f}", encoding="utf-8")
    print(f"{len(data)} réponses en {secs:.0f} s ({secs / len(data):.2f} s par réponse) -> {out_path.name}")


# ---------- évaluation ----------
FR_STOP = set("""avec dans pour mais plus tout tous toute toutes cette cela celle celui ceux elle elles leur leurs
nous vous sont sera être avoir fait faire comme aussi très bien sans sous entre vers chez donc alors ainsi encore
même mêmes quand lorsque dont quoi quel quelle quels quelles autre autres peut peuvent doit doivent selon cependant
proverbe proverbes livre fiche page source signifie signifier signifiant traduit traduction réponse question
explique explication indique littéralement littéral exemple utilise utiliser emploie employer emploi usage sens
veut dire mots marocain marocains information informations demande demandée contient""".split())


def words(text):
    return re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", text.lower()))


def content_words(text):
    return [w for w in words(text) if len(w) >= 4 and w not in FR_STOP]


def rouge_l(pred, ref):
    a, b = words(pred), words(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    p, r = lcs / len(a), lcs / len(b)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def faithfulness(generated, ex):
    cw = content_words(generated)
    allowed = set(words(french_context(ex["context"])))
    return (sum(w in allowed for w in cw) / len(cw)) if cw else 1.0


def foreign_numbers(generated, ex):
    return len(set(re.findall(r"\d+", generated)) - set(re.findall(r"\d+", ex["context"])))


def is_french(text):
    letters = [c for c in text if c.isalpha()]
    latin = sum("a" <= c.lower() <= "z" or c in "éèêëàâîïôöùûüçœ" for c in letters)
    return bool(letters) and latin / len(letters) >= 0.9


def evaluate(args):
    data = {ex["qid"]: ex for ex in load(args.split)}
    configs = []
    for model in MODELS:
        short = MODELS[model].split("/")[1]
        configs += [(f"{model}_0shot", f"{short}, v1 prompt seul"), (f"{model}_1shot", f"{short}, v1 1 exemple"),
                    (f"{model}_1shot_fix", f"{short}, v1 1 exemple + correctif"),
                    (f"{model}_v2", f"{short}, v2 (5 améliorations)"),
                    (f"{model}_v2.1", f"{short}, v2.1 (+ garde-fou ciblé)")]
    rows, per_intent, examples, labels = {}, {}, {}, {}
    for tag, label in configs:
        path = ROOT / "results" / f"gen_{tag}_{args.split}.jsonl"
        if not path.exists():
            continue
        labels[tag] = label
        gens = [json.loads(l) for l in open(path, encoding="utf-8")]
        m = defaultdict(list)
        by_int = defaultdict(lambda: defaultdict(list))
        for g in gens:
            ex = data[g["qid"]]
            ref = reference_body(ex["reference"])
            mode = g.get("mode", "slm")
            final = g.get("final", g["generated"])
            m["mode_" + mode].append(1)
            vals = {"rouge": rouge_l(final, ref), "faith": faithfulness(final, ex),
                    "arabic": bool(ARABIC.search(final)), "len": len(words(final))}
            if mode in ("slm", "fallback"):
                raw = g["generated"]
                vals |= {"raw_rouge": rouge_l(raw, ref), "raw_faith": faithfulness(raw, ex),
                         "raw_nums": foreign_numbers(raw, ex) > 0}
            for k, v in vals.items():
                m[k].append(v)
                by_int[ex["intent"]][k].append(v)
        t = ROOT / "results" / f"gen_{tag}_{args.split}.time"
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        rows[tag] = {k: mean(v) for k, v in m.items() if not k.startswith("mode_")} | {
            "n": len(gens), "secs": float(t.read_text()) if t.exists() else float("nan"),
            **{mode: len(m["mode_" + mode]) / len(gens) for mode in ("slm", "missing", "fallback")}}
        per_intent[tag] = {i: {k: mean(v) for k, v in d.items()} for i, d in by_int.items()}
        examples[tag] = {g["qid"]: g["answer"] for g in gens}
    intent_ok = Counter()
    for ex in data.values():
        intent_ok[ex["intent"]] += detect_intent(ex["question"]) == ex["intent"]
    n_int = Counter(ex["intent"] for ex in data.values())

    names = list(rows)
    pct = lambda x: f"{100 * x:.1f} %"
    lines = [
        "# S5 : générateur, SLM avec prompt (sans fine-tuning)", "",
        f"Jeu : `d3/{args.split}.jsonl`. Le SLM reçoit seulement la partie française de la fiche du bon proverbe et le "
        "type de demande (détecté par règles dans la question) ; il écrit l'explication en français. Le proverbe en "
        "arabe et la source avec la page sont ajoutés par le code. On compare à la partie française de la référence.",
        "",
        "- **v1** : toute la fiche, consigne générale, `repetition_penalty` 1,1 ; *1 exemple* = un exemple résolu "
        "(sens) sur un autre proverbe.",
        "- **v2** : (1) `repetition_penalty` 1,0 ; (2) seulement les champs utiles à la demande ; (3) si le livre n'a "
        "pas l'information demandée, le code répond sans appeler le modèle ; (4) 2 exemples résolus du même type de "
        "demande et une longueur maximale par type ; (5) garde-fou : si la réponse du modèle a moins de "
        f"{int(100 * FAITH_MIN)} % de mots de la fiche, contient de l'arabe ou un nombre absent de la fiche, on "
        "affiche la réponse composée à partir de la fiche.",
        "- **v2.1** : même texte généré que la v2, garde-fou ciblé sur les erreurs vues à l'évaluation manuelle : "
        "l'usage du livre doit être repris (60 % de ses mots), la traduction aussi pour les demandes de sens, ce qui "
        "est présenté comme traduction doit venir de la traduction, l'origine doit reprendre l'explication, et rien "
        "ne doit être recopié des exemples du prompt.",
        "- Décodage glouton. v1 : `no_repeat_ngram_size` 4 de Hugging Face, qui regarde aussi le prompt et "
        "empêche donc de recopier la fiche (mots déformés : « littérement », « La Fontane »). v2 : même règle mais "
        "seulement sur le texte écrit par le modèle.", "",
        "## Ce que le modèle écrit lui-même (avant garde-fou)", "",
        "| Configuration | ROUGE-L | Fidélité à la fiche | Avec un nombre absent de la fiche | Temps / réponse |",
        "|---|---|---|---|---|",
    ]
    for n in names:
        r = rows[n]
        lines.append(f"| {labels[n]} | {r['raw_rouge']:.3f} | {pct(r['raw_faith'])} | {pct(r['raw_nums'])} | "
                     f"{r['secs']:.2f} s |")
    lines += ["", "## Réponse finale affichée à l'utilisateur", "",
              "| Configuration | Écrite par le SLM | Info absente (réponse du code) | Remplacée par le garde-fou | "
              "ROUGE-L | Fidélité | Arabe dans le texte français | Longueur |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = rows[n]
        lines.append(f"| {labels[n]} | {pct(r['slm'])} | {pct(r['missing'])} | {pct(r['fallback'])} | "
                     f"{r['rouge']:.3f} | {pct(r['faith'])} | {pct(r['arabic'])} | {r['len']:.0f} mots |")
    lines += ["", "La réponse de secours du garde-fou est composée à partir de la fiche (comme la référence) : elle "
              "gonfle le ROUGE de la réponse finale. Pour comparer les modèles, il faut regarder le premier tableau.",
              "", "*Fidélité* : part des mots de contenu (4 lettres ou plus, hors mots outils) présents dans la fiche.",
              "", "## Détecteur de type de demande (règles)", "",
              f"Précision globale : {100 * sum(intent_ok.values()) / len(data):.1f} % "
              f"({sum(intent_ok.values())}/{len(data)}).", "", "| Demande | Bien détectée |", "|---|---|"]
    lines += [f"| {i} | {100 * intent_ok[i] / n_int[i]:.0f} % ({intent_ok[i]}/{n_int[i]}) |" for i in sorted(n_int)]
    lines += ["", "## Par type de demande : ce que le modèle écrit (ROUGE-L / fidélité)", "",
              "| Demande | " + " | ".join(labels[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for intent in sorted({i for n in names for i in per_intent[n]}):
        cells = []
        for n in names:
            d = per_intent[n].get(intent, {})
            cells.append(f"{d['raw_rouge']:.3f} / {100 * d['raw_faith']:.0f} %" if "raw_rouge" in d else "code seul")
        lines.append(f"| {intent} | " + " | ".join(cells) + " |")
    lines += ["", "## Exemples (réponse finale complète)", ""]
    picked, seen_int = [], set()
    for qid, ex in data.items():
        if names and all(qid in examples[n] for n in names) and ex["intent"] not in seen_int:
            seen_int.add(ex["intent"])
            picked.append(ex)
    for ex in picked[:6]:
        lines += [f"### {ex['intent']} — {ex['question']}", "", f"**Référence :** {ex['reference']}", ""]
        lines += [f"**{labels[n]} :** {examples[n][ex['qid']]}\n" for n in names]
    (ROOT / "results" / f"s5_generateur_{args.split}.md").write_text("\n".join(lines), encoding="utf-8")
    start = lines.index("## Ce que le modèle écrit lui-même (avant garde-fou)")
    print("\n".join(lines[start:start + 4 + len(names)] + [""] + lines[start + 6 + len(names):start + 10 + 2 * len(names)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "eval"])
    ap.add_argument("--model", choices=list(MODELS), default="qwen0.5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shots", type=int, choices=[0, 1], default=1)
    ap.add_argument("--prompt", choices=["v1", "v2", "v2.1"], default="v1",
                    help="v2 : fiche ciblée, info absente gérée par le code, 2 exemples du même type, garde-fou")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--fix", action="store_true",
                    help="v1 seulement : interdiction des n-grammes répétés limitée au texte généré (ablation)")
    args = ap.parse_args()
    generate(args) if args.cmd == "gen" else evaluate(args)


if __name__ == "__main__":
    main()
