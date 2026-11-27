"""S6 : le système complet DarijaIdiom-QA (retriever + générateur), utilisé par l'application web.

1. Retriever : combinaison 0,4 × TF-IDF caractères + 0,6 × DarijaBERT fine-tuné (choisie en S5 sur la validation,
   97,3 % de précision équilibrée sur le test). Sous le seuil 0,574, le système répond « non trouvé » ; entre 0,45 et
   le seuil, il propose les proverbes les plus proches pour que l'utilisateur choisisse (sur la validation, 98 % des
   bons proverbes rejetés par le seuil sont quand même premiers ; les pièges sont en général sous 0,45).
2. Générateur : Qwen2.5-0.5B-Instruct avec le prompt v2.1 (fiche ciblée selon la demande, réponse du code quand le
   livre n'a pas l'information, 2 exemples résolus, garde-fou ciblé). 90 % de réponses correctes à l'évaluation
   manuelle. Le proverbe en arabe et la source avec la page sont ajoutés par le code.
"""
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_d3 import context_block, reference  # noqa: E402
from normalize import normaliser  # noqa: E402
import s5_generate as gen  # noqa: E402

ALPHA, THRESHOLD = 0.4, 0.574          # choisis sur la validation (results/s5_test.md)
SUGGEST_MIN, SUGGEST_FLOOR, N_SUGGEST = 0.45, 0.40, 3
RETRIEVER = ROOT / "models" / "darijabert-proverbes-v1"
GENERATOR = gen.MODELS["qwen0.5"]
SENSITIVE = ("Ce proverbe reflète des représentations d'une autre époque ; le livre le présente comme un "
             "témoignage culturel.")
CHOICES = {"meaning": "le sens", "usage": "l'usage", "origin": "l'origine"}   # les 3 demandes proposées à l'utilisateur
MODE_FR = {"slm": "rédigée par le modèle (Qwen2.5-0.5B) à partir de la fiche",
           "fallback": "composée à partir de la fiche (le garde-fou a écarté la réponse du modèle)",
           "missing": "composée à partir de la fiche (le livre n'a pas cette information)"}


class DarijaQA:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import s5_evaluate as ev

        t0 = time.time()
        self.torch, self.device = torch, device
        self.entries = {e["entry_id"]: e for e in json.loads((ROOT / "data" / "book_entries.json").read_text(encoding="utf-8"))}
        self.ids = ev.entries                      # ordre des colonnes des scores
        self.tfidf = ev.tfidf_scorer()
        self.bert = ev.bert_scorer(RETRIEVER)
        self.tok = AutoTokenizer.from_pretrained(GENERATOR, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(GENERATOR, dtype=torch.float16).to(device).eval()
        for intent in gen.FIELDS:                  # prépare les exemples résolus une fois pour toutes
            gen.shot_pool(intent)
        gen.boilerplate()
        self.load_secs = time.time() - t0

    # ---------- retriever ----------
    def retrieve(self, question):
        q = normaliser(question)
        scores = ALPHA * self.tfidf([q])[0] + (1 - ALPHA) * self.bert([q])[0]
        order = scores.argsort()[::-1]
        return [(self.ids[i], float(scores[i])) for i in order]

    # ---------- générateur ----------
    def _generate(self, ex, intent):
        prompt = self.tok.apply_chat_template(gen.messages_v2(ex, intent), add_generation_prompt=True, tokenize=False)
        enc = self.tok([prompt], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=gen.MAX_TOKENS[intent], do_sample=False,
                                      repetition_penalty=1.0,
                                      logits_processor=gen.gen_only_no_repeat(4, enc["input_ids"].shape[1]),
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def explain(self, question, entry_id, intent=None):
        """intent : choisi par l'utilisateur (sens / usage / origine) ; sinon détecté par règles dans la question."""
        e = self.entries[entry_id]
        chosen = intent is not None
        intent = intent or gen.detect_intent(question)
        ex = {"entry_id": entry_id, "question": question, "context": context_block(e),
              "reference": reference(e, intent, random.Random(entry_id + intent))}
        raw, reason = "", None
        if gen.missing_info(ex, intent):
            mode, text = "missing", gen.missing_answer(ex, intent)
        else:
            raw = self._generate(ex, intent)
            reason = gen.needs_fallback(raw, ex, intent)
            mode, text = ("fallback", gen.reference_body(ex["reference"])) if reason else ("slm", raw)
        if "sensitive_review" in e["flags"] and "autre époque" not in text:
            text = f"{text} {SENSITIVE}"
        return {"intent": intent, "intent_fr": gen.INTENT_FR[intent], "intent_chosen": chosen, "mode": mode, "mode_fr": MODE_FR[mode],
                "fallback_reason": reason, "model_output": raw, "answer_fr": text}

    def card(self, entry_id, score=None):
        e = self.entries[entry_id]
        return {"entry_id": entry_id, "proverb_ar": e["proverb_ar"], "translation_fr": e["translation_fr"],
                "page": e["page"], "section": e["section"], "image": "/" + e["proverb_ar_image"],
                "score": None if score is None else round(score, 3)}

    def ask(self, question, entry_id=None, intent=None):
        """entry_id : proverbe choisi par l'utilisateur parmi les suggestions (on saute alors le seuil).
        intent : « meaning », « usage » ou « origin » si l'utilisateur a choisi ce qu'il veut savoir."""
        if intent is not None and intent not in CHOICES:
            raise ValueError(f"demande inconnue : {intent}")
        t0 = time.time()
        question = question.strip()
        if entry_id is None:
            ranked = self.retrieve(question)
            best_id, best = ranked[0]
            if best < THRESHOLD:
                sugg = [self.card(i, s) for i, s in ranked[:N_SUGGEST] if s >= SUGGEST_FLOOR] if best >= SUGGEST_MIN else []
                return {"status": "not_found", "question": question, "best_score": round(best, 3),
                        "threshold": THRESHOLD, "suggestions": sugg, "secs": round(time.time() - t0, 2)}
            score = best
        else:
            score = None
        t1 = time.time()
        out = {"status": "found", "question": question, "proverb": self.card(entry_id or best_id, score),
               "threshold": THRESHOLD, "chosen_by_user": entry_id is not None,
               **self.explain(question, entry_id or best_id, intent)}
        out["source"] = f"{gen.BOOK}, p. {out['proverb']['page']}"
        out["secs"] = round(time.time() - t0, 2)
        out["secs_generation"] = round(time.time() - t1, 2)
        return out


if __name__ == "__main__":
    qa = DarijaQA()
    print(f"chargé en {qa.load_secs:.0f} s")
    for q in sys.argv[1:] or ["شنو معنى المثل ديال الحمام إلى كان يبيض كون بيض قبابو؟", "شحال الساعة دابا؟"]:
        print(json.dumps(qa.ask(q), ensure_ascii=False, indent=1))
