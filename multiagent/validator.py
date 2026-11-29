"""
Validator agent: δύο έλεγχοι, όπως στο σχήμα.

  check_intent  μετά το BERT: εξυπηρετεί κάποιος από τους υποψήφιους
                προορισμούς αυτό που ζητά ο πολίτης; Αν όχι, ο Welcome
                αναδιατυπώνει (case 1) ή ρωτά τον πολίτη (case 2).
  check_final   πριν φύγει η απάντηση: απαντά το κείμενο στο αίτημα;

Ο Validator κρίνει πάντα με τις λέξεις του πολίτη, ποτέ με την
αναδιατύπωση του Welcome: έτσι μια αναδιατύπωση που άλλαξε το νόημα κόβεται.
Αν το μοντέλο δεν απαντήσει, ισχύει ό,τι θα έκανε το σημερινό bot.

Με mode: choose ο Validator δεν κρίνει μόνο την πρώτη υπηρεσία του
BERT: διαλέγει ανάμεσα στις 5 πρώτες, και όταν το BERT είναι σίγουρο
(reports/multiagent.md, 4η μέτρηση).

«Αβέβαιη» απάντηση (29/11): το judge δίνει όλη την κρίση (Verdict). Μια
απάντηση είναι ευθεία ή «αβέβαιη», με άλλες επιλογές για κουμπιά (others). Ο
κανόνας είναι το validator.unsure:

  strict      αβέβαιη όταν ο Validator δεν εγκρίνει την 1η επιλογή του BERT,
              ή την εγκρίνει με πιθανότητα κάτω από unsure_below (κανόνας της 22/11)
  trust_bert  όπως το strict, αλλά όταν το BERT είναι σίγουρο και ο Validator
              συμφωνεί, η απάντηση μένει ευθεία όποια κι αν είναι η πιθανότητα
  off         πάντα ευθεία

Ο κανόνας δεν αλλάζει ποια υπηρεσία εγκρίνεται. Το check_intent δίνει ό,τι και
πριν (προορισμός, ίχνος), οπότε το pipeline δεν αλλάζει όσο δεν καλεί το judge.

Ο agent είναι η κλάση Validator· ρυθμίσεις στο configs/validator/default.yaml.
Οι ερωτήσεις του (prompts) δεν είναι στον κώδικα: έρχονται από το
configs/validator/prompts/ και συμπληρώνονται την ώρα της κλήσης. Ο FixedValidator
δίνει απάντηση που ορίζουμε εμείς (configs/validator/off.yaml, fixed.yaml).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import connector as C
import greeklish

from multiagent import llm
from multiagent.classifier import same_place
from multiagent.config import Settings, choice, plain, prompts_of
from multiagent.state import Candidate, Classification, Step

UNSURE_RULES = ("strict", "trust_bert", "off")


@dataclass
class Verdict:
    """Η κρίση του Validator για ένα αίτημα (judge)."""
    chosen: Candidate | None        # ο προορισμός που εγκρίθηκε, ή None («καμία»)
    step: Step                      # η γραμμή του ίχνους
    prob: float | None = None       # η πιθανότητα της απάντησης του decision model
    pick: str = ""                  # τι ενέκρινε το μοντέλο, πριν από τους κανόνες switch_min και
    #                                 none_fallback: first (την 1η του BERT) · other · none · "" (δεν απάντησε)
    unsure: str = ""                # γιατί η απάντηση είναι «αβέβαιη»· κενό: ευθεία, ή καμία απάντηση
    others: list = field(default_factory=list)      # με «αβέβαιη» απάντηση: άλλες επιλογές (unsure_order)
    # Όλη η απάντηση του decision model (9η μέτρηση):
    scores: list = field(default_factory=list)      # [(Candidate, πιθανότητα)] κάθε επιλογής, με τη σειρά του BERT
    p_none: float | None = None     # η πιθανότητα του «καμία» (όταν οι επιλογές είναι πολλές)
    confidence: float | None = None  # το confidence που δίνει το decision model για την απάντησή του

# Η μορφή της απάντησης όταν ο Validator είναι LLM (κομμάτι του κώδικα, όχι του prompt)
SCHEMA_INTENT = {"type": "object", "required": ["choice", "evidence"], "properties": {
    "choice": {"type": "integer"}, "evidence": {"type": "string"}}}


def _stems(text: str) -> set:
    text = greeklish.to_greek(text) or text      # «metadimotefsi» = «μεταδημότευση»
    return {w[:5] for w in re.findall(r"\w+", C.normalize(text)) if len(w) >= 4}


def _line(c: Candidate, clean: bool = False) -> str:
    """Η περιγραφή μιας επιλογής για τον Validator. Με clean: χωρίς τυποποιημένες φράσεις,
    και για τα τμήματα τα θέματα που εξυπηρετούν (classifier._clean, _dept_topics)."""
    text = c.topic if clean else c.description
    return f"{c.title}: {text}" if text else c.title


SCHEMA_FINAL = {"type": "object", "required": ["answers", "reason"], "properties": {
    "answers": {"type": "boolean"}, "reason": {"type": "string"}}}


class Validator:
    """Ο Validator agent: διαλέγει την υπηρεσία μετά το BERT και ελέγχει την απάντηση πριν φύγει."""

    def __init__(self, *, model: llm.OllamaModel, final_model: llm.OllamaModel | None = None,
                 mode: str = "choose", text: str = "plain", hint: bool = False, threshold: float = 0.5,
                 final: bool = True, lang: str = "en", prompts: dict | None = None,
                 switch_min: float | None = None, none_fallback: bool = False,
                 unsure: str = "strict", unsure_below: float = 0.9, unsure_options: int = 2,
                 unsure_order: str = "bert"):
        choice("validator.mode", mode, ("fits", "choose"))
        choice("validator.text", text, ("plain", "clean"))
        choice("validator.lang", lang, ("el", "en"))
        unsure = "off" if unsure is False or unsure is None else unsure     # στο YAML το off γίνεται false
        choice("validator.unsure", unsure, UNSURE_RULES)
        choice("validator.unsure_order", unsure_order, ("bert", "validator"))
        if final and final_model is None:
            raise ValueError("validator.final_model: χρειάζεται μοντέλο όταν final: true")
        self.model, self.final_model = model, final_model
        self.mode, self.text, self.hint = mode, text, bool(hint)
        self.threshold, self.final_on, self.lang = float(threshold), bool(final), lang
        # Δύο κανόνες για σίγουρο BERT (ανενεργοί στην προεπιλογή· 8η μέτρηση):
        self.switch_min = None if switch_min is None else float(switch_min)
        self.none_fallback = bool(none_fallback)
        # «Αβέβαιη» απάντηση (judge)
        self.unsure, self.unsure_below, self.unsure_options = unsure, float(unsure_below), int(unsure_options)
        self.unsure_order = unsure_order
        self.prompts = plain(prompts) if prompts is not None else prompts_of("validator")
        if lang not in self.prompts or "llm" not in self.prompts:
            raise ValueError(f"validator.prompts: χρειάζονται τα «{lang}» και «llm»")

    @classmethod
    def from_settings(cls, s: Settings) -> Validator:
        """Από τις παλιές ρυθμίσεις (config.py, μεταβλητές MA_*)."""
        return cls(model=llm.OllamaModel(name=s.model("validator"), url=s.url("validator"), timeout=s.timeout),
                   final_model=llm.OllamaModel(name=s.model("final"), url=s.url("final"), timeout=s.timeout),
                   mode=s.validator_mode, text=s.validator_text, hint=s.validator_hint,
                   threshold=s.threshold, final=s.final, lang=s.decision_lang, prompts=prompts_of("validator"))

    def params(self) -> dict:
        return {"model": self.model.params(),
                "final_model": self.final_model.params() if self.final_model else None,
                "mode": self.mode, "text": self.text, "hint": self.hint, "threshold": self.threshold,
                "final": self.final_on, "lang": self.lang, "prompts": self.prompts,
                "switch_min": self.switch_min, "none_fallback": self.none_fallback,
                "unsure": self.unsure, "unsure_below": self.unsure_below, "unsure_options": self.unsure_options,
                "unsure_order": self.unsure_order}

    def pool(self, cls: Classification) -> list:
        """Οι υποψήφιοι που κρίνει: του bot (fits), ή οι 5 πρώτες του BERT (choose).
        Μια ρητή ερώτηση για τμήμα («τηλέφωνο της πολεοδομίας») μένει πάντα όπως είναι."""
        explicit = bool(cls.candidates) and cls.candidates[0].kind == "dept"
        if self.mode == "choose" and cls.top and not explicit:
            return cls.top
        return cls.candidates

    def check_intent(self, message: str, cls: Classification) -> tuple:
        """(ο προορισμός που εγκρίθηκε ή None, γραμμή ίχνους). Όλη η κρίση: judge."""
        v = self.judge(message, cls)
        return v.chosen, v.step

    def judge(self, message: str, cls: Classification) -> Verdict:
        """Ποιος προορισμός εγκρίνεται, και αν η απάντηση είναι ευθεία ή «αβέβαιη» (unsure)."""
        model, cands = self.model, self.pool(cls)
        if not cands:
            return Verdict(None, Step("validator", "intent", "κανένας υποψήφιος προορισμός"))
        prob = None                 # η πιθανότητα της απάντησης του decision model
        scores, p_none, conf = [], None, None       # όλη η απάντησή του
        try:
            if model.decision:
                p, clean = self.prompts[self.lang], self.text == "clean"
                if len(cands) == 1:
                    state = {"citizen_message": message, "service": cands[0].title,
                             "description": cands[0].topic if clean else cands[0].description}
                    q = {"fits": {"type": "noul", "instructions": p["fit"]["question"],
                                  "criteria": dict(p["fit"]["criteria"])}}
                    ans, secs = model.decide(state, q)
                    p = float(ans["fits"]["noul"])
                    chosen = cands[0] if p >= self.threshold else None
                    note = f"«{cands[0].title}» ταιριάζει με πιθανότητα {p:.2f}"
                    prob, scores, conf = p, [(cands[0], p)], ans["fits"].get("confidence")
                else:
                    keys = "abcdefgh"[:len(cands)]
                    criteria = {k: _line(c, clean) for k, c in zip(keys, cands)}
                    criteria["none"] = p["pick"]["none_strict" if clean else "none"]
                    instructions = p["pick"]["question"]
                    if self.hint:
                        instructions += p["pick"]["hint"].format(conf=f"{cls.confidence:.2f}")
                    q = {"pick": {"type": "choice", "instructions": instructions, "criteria": criteria}}
                    ans, secs = model.decide(message, q)
                    key, probs = ans["pick"]["choice"], ans["pick"]["probabilities"]
                    p = float(probs.get(key, 0.0))
                    chosen = cands[keys.index(key)] if key in keys and p >= self.threshold else None
                    note = (f"διάλεξε «{cands[keys.index(key)].title}» ({p:.2f})" if key in keys
                            else f"καμία από τις {len(cands)} ({p:.2f})")
                    prob = p
                    scores = [(c, float(probs.get(k, 0.0))) for k, c in zip(keys, cands)]
                    p_none, conf = float(probs.get("none", 0.0)), ans["pick"].get("confidence")
            else:
                user = (f"Μήνυμα: {message}\nΥπηρεσίες:\n"
                        + "\n".join(f"{i}. {_line(c, self.text == 'clean')}" for i, c in enumerate(cands, 1)))
                out, secs = model.chat_json(self.prompts["llm"]["intent"], user, SCHEMA_INTENT)
                n, ev = out.get("choice"), str(out.get("evidence", ""))
                # Οι λέξεις που επικαλείται πρέπει να υπάρχουν στο μήνυμα του πολίτη.
                quoted = bool(_stems(ev)) and _stems(ev) <= _stems(message)
                chosen = cands[n - 1] if isinstance(n, int) and 1 <= n <= len(cands) and quoted else None
                note = (f"διάλεξε «{chosen.title}» («{ev}»)" if chosen
                        else f"απάντησε {n} («{ev}»){'' if quoted else ', οι λέξεις δεν είναι του πολίτη'}")
        except (llm.ModelError, KeyError, TypeError, ValueError) as exc:
            # Όπως το σημερινό bot, με ευθεία απάντηση: ο Validator δεν έκρινε.
            chosen = cls.candidates[0] if cls.confident and cls.candidates else None
            return Verdict(chosen, Step("validator", "intent", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0,
                                        model.name))
        pick = "none" if chosen is None else ("first" if same_place(chosen, cands[0]) else "other")
        chosen, note = self._rules(cls, chosen, prob, note)
        v = Verdict(chosen, Step("validator", "intent", note, secs, model.name), prob, pick, scores=scores,
                    p_none=p_none, confidence=None if conf is None else float(conf))
        v.unsure = self.unsure_of(v, cls)
        if v.unsure:
            v.others = self.alternatives(cls, chosen, v.scores)
            v.step.detail += f" · αβέβαιη: {v.unsure}"
        return v

    def unsure_of(self, v: Verdict, cls: Classification, rule: str | None = None) -> str:
        """Γιατί η απάντηση είναι «αβέβαιη» (κενό: ευθεία, ή καμία απάντηση). rule: άλλος κανόνας από
        το validator.unsure, για σύγκριση πάνω στις ίδιες απαντήσεις του μοντέλου (multiagent.tune).
        Μια ρητή ερώτηση για τμήμα μένει πάντα ευθεία."""
        rule = self.unsure if rule is None else rule
        explicit = bool(cls.candidates) and cls.candidates[0].kind == "dept"
        if v.chosen is None or not v.pick or rule == "off" or explicit:
            return ""
        if v.pick == "none":                            # none_fallback: το μοντέλο είπε «καμία»
            return "ο Validator δεν ενέκρινε καμία, μένει η 1η του BERT"
        if v.pick == "other":                           # και όταν το switch_min κράτησε την 1η του BERT
            return "διαφωνεί με την 1η του BERT"
        if v.prob is not None and v.prob < self.unsure_below and (rule == "strict" or not cls.confident):
            return f"πιθανότητα {v.prob:.2f}, κάτω από {self.unsure_below:.2f}"
        return ""

    def alternatives(self, cls: Classification, chosen: Candidate, scores: list | None = None,
                     order: str | None = None, n: int | None = None) -> list:
        """Οι άλλες επιλογές για μια «αβέβαιη» απάντηση, χωρίς αυτή που δόθηκε (το πολύ unsure_options, ή n).
        order (αλλιώς unsure_order): bert, με τη σειρά του BERT· validator, πρώτα όσες έχουν μεγαλύτερη
        πιθανότητα στο scores του Validator (στις ισοπαλίες, και χωρίς scores, μένει η σειρά του BERT)."""
        rest = [c for c in (cls.top or self.pool(cls)) if not same_place(c, chosen)]
        if (order or self.unsure_order) == "validator" and scores:
            def p_of(c: Candidate) -> float:
                return next((p for d, p in scores if same_place(c, d)), -1.0)
            rest.sort(key=p_of, reverse=True)
        return rest[:self.unsure_options if n is None else n]

    def _rules(self, cls: Classification, chosen, prob: float | None, note: str) -> tuple:
        """Όταν το BERT είναι σίγουρο: switch_min, από την πρώτη του φεύγει μόνο με τόση
        πιθανότητα· none_fallback, στο «καμία» μένει η πρώτη του."""
        first = cls.candidates[0] if cls.confident and cls.candidates else None
        if first is None:
            return chosen, note
        if (chosen is not None and self.switch_min is not None and prob is not None
                and not same_place(chosen, first) and prob < self.switch_min):
            return first, note + f" → μένει η 1η του BERT (κάτω από {self.switch_min:.2f})"
        if chosen is None and self.none_fallback:
            return first, note + " → μένει η 1η του BERT (σίγουρο BERT, «καμία»)"
        return chosen, note

    def check_final(self, message: str, reply: str) -> tuple:
        """(True αν η απάντηση καλύπτει το αίτημα, γραμμή ίχνους)."""
        model, reply = self.final_model, reply[:1500]
        try:
            if model.decision:
                p = self.prompts[self.lang]
                q = {"answers": {"type": "noul", "instructions": p["answers"]["question"],
                                 "criteria": dict(p["answers"]["criteria"])}}
                ans, secs = model.decide({"citizen_message": message, "reply": reply}, q)
                p = float(ans["answers"]["noul"])
                ok, note = p >= self.threshold, f"απαντά στο αίτημα με πιθανότητα {p:.2f}"
            else:
                out, secs = model.chat_json(self.prompts["llm"]["final"], f"Αίτημα: {message}\n\nΑπάντηση:\n{reply}", SCHEMA_FINAL)
                ok = bool(out.get("answers"))
                note = ("απαντά στο αίτημα" if ok else "δεν απαντά στο αίτημα") + f": {out.get('reason', '')}"[:120]
        except (llm.ModelError, KeyError, TypeError, ValueError) as exc:
            return True, Step("validator", "final", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0, model.name)
        return ok, Step("validator", "final", note, secs, model.name)


class FixedValidator(Validator):
    """Validator χωρίς μοντέλο, με απάντηση που ορίζουμε εμείς, για να δούμε τι κάνει το
    υπόλοιπο pipeline. Δεν χρησιμοποιεί τα model και final_model που του δίνονται.

        bert   εγκρίνει τη σίγουρη απάντηση του BERT, όπως το σημερινό bot· αλλιώς καμία
        first  εγκρίνει πάντα την πρώτη υποψήφια υπηρεσία
        none   δεν εγκρίνει ποτέ: το pipeline αναδιατυπώνει (case 1) ή ρωτά τον πολίτη (case 2)

    unsure: true κάνει κάθε απάντηση που εγκρίνει «αβέβαιη», με τις άλλες επιλογές του BERT (judge).
    """

    def __init__(self, *, pick: str = "bert", mode: str = "fits", final: bool = False,
                 final_ok: bool = True, unsure: bool = False, model=None, final_model=None):
        choice("validator.pick", pick, ("bert", "first", "none"))
        choice("validator.mode", mode, ("fits", "choose"))
        self.model = self.final_model = None
        self.mode, self.text, self.hint, self.threshold, self.lang = mode, "plain", False, 0.5, "en"
        self.final_on, self.final_ok, self.pick, self.prompts = bool(final), bool(final_ok), pick, {}
        self.always_unsure, self.unsure, self.unsure_below, self.unsure_options = bool(unsure), "off", 0.9, 2
        self.unsure_order = "bert"

    def params(self) -> dict:
        return {"pick": self.pick, "mode": self.mode, "final": self.final_on, "final_ok": self.final_ok,
                "unsure": self.always_unsure}

    def judge(self, message: str, cls: Classification) -> Verdict:
        cands = self.pool(cls)
        if self.pick == "bert":
            chosen = cls.candidates[0] if cls.confident and cls.candidates else None
        else:
            chosen = cands[0] if self.pick == "first" and cands else None
        note = f"δοσμένη απάντηση ({self.pick}): " + (f"«{chosen.title}»" if chosen else "καμία")
        v = Verdict(chosen, Step("validator", "fixed", note))
        if chosen is not None and self.always_unsure:
            v.unsure, v.others = "δοσμένη απάντηση (unsure)", self.alternatives(cls, chosen)
            v.step.detail += " · αβέβαιη"
        return v

    def check_final(self, message: str, reply: str) -> tuple:
        return self.final_ok, Step("validator", "fixed", f"τελικός έλεγχος: δοσμένη απάντηση {self.final_ok}")


# Ο παλιός τρόπος (μεταβλητές MA_*): οι ίδιες μέθοδοι, με ρυθμίσεις από το config.py.
def pool(cls: Classification, settings: Settings) -> list:
    return Validator.from_settings(settings).pool(cls)


def check_intent(message: str, cls: Classification, settings: Settings) -> tuple:
    return Validator.from_settings(settings).check_intent(message, cls)


def check_final(message: str, reply: str, settings: Settings) -> tuple:
    return Validator.from_settings(settings).check_final(message, reply)
