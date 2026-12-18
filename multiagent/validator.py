"""
Validator agent: δύο έλεγχοι, όπως στο σχήμα.

  check_intent  μετά το BERT: εξυπηρετεί κάποιος από τους υποψήφιους
                προορισμούς αυτό που ζητά ο πολίτης; Αν όχι, ο Welcome
                αναδιατυπώνει (case 1) ή ρωτά τον πολίτη (case 2).
  check_final   πριν φύγει η απάντηση: απαντά το κείμενο στο αίτημα;

Ο Validator κρίνει πάντα με τις λέξεις του πολίτη, ποτέ με την
αναδιατύπωση του Welcome: έτσι μια αναδιατύπωση που άλλαξε το νόημα κόβεται.
Αν το μοντέλο δεν απαντήσει, ή η απάντησή του δεν διαβάζεται (λείπει κάτι, επιλογή
εκτός λίστας, πιθανότητα που δεν είναι αριθμός από 0 έως 1), ισχύει ό,τι θα έκανε το
σημερινό bot: ο Validator δεν σηκώνει σφάλμα για ό,τι κι αν απαντήσει το μοντέλο. Οι
ρυθμίσεις-αριθμοί (threshold, unsure_below, switch_min, none_below, unsure_options, unsure_family) ελέγχονται
όταν φτιάχνεται ο Validator, και μια τιμή εκτός ορίων σταματά την εκτέλεση.

«Καμία» με χαμηλή πιθανότητα (none_below, 24η μέτρηση· 0.55 στην προεπιλογή από 14/12): όταν ο Validator
καταλήγει σε «καμία» και η πιθανότητα του «καμία» είναι κάτω από none_below, το judge εγκρίνει την επιλογή
με τη μεγαλύτερη πιθανότητα, ως «αβέβαιη», ό,τι κι αν λέει το BERT. Ισχύει μόνο στο judge, που δίνει και το
«μάλλον». Το check_intent δίνει ό,τι και με none_below: null, γιατί όποιος το καλεί δεν δείχνει το «μάλλον»,
και χωρίς «μάλλον» ο κανόνας κάνει ζημιά (24η μέτρηση· απόφαση του χρήστη, 14/12). Το pipeline καλεί το judge
από 17/12 και δείχνει το «μάλλον» (pipeline.unsure=show)· με pipeline.unsure=hide καλεί το check_intent.

Με mode: choose ο Validator δεν κρίνει μόνο την πρώτη υπηρεσία του
BERT: διαλέγει ανάμεσα στις 5 πρώτες, και όταν το BERT είναι σίγουρο
(reports/multiagent.md, 4η μέτρηση). Το BERT δίνει 5· ο Validator δέχεται
έως 26 επιλογές (a έως z), π.χ. για να δοκιμαστούν οι 10 πρώτες.

«Αβέβαιη» απάντηση (29/11): το judge δίνει όλη την κρίση (Verdict). Μια
απάντηση είναι ευθεία ή «αβέβαιη», με άλλες επιλογές για κουμπιά (others). Ο
κανόνας είναι το validator.unsure:

  strict          αβέβαιη όταν ο Validator δεν εγκρίνει την 1η επιλογή του BERT,
                  ή την εγκρίνει με πιθανότητα κάτω από unsure_below (κανόνας της 22/11·
                  προεπιλογή των ρυθμίσεων ως τις 18/12)
  trust_bert      όπως το strict, αλλά όταν το BERT είναι σίγουρο και ο Validator
                  συμφωνεί, η απάντηση μένει ευθεία όποια κι αν είναι η πιθανότητα
  trust_bert_min  όπως το strict, αλλά όταν το BERT είναι σίγουρο και ο Validator
                  συμφωνεί, το όριο είναι το trust_min (0,75). Προεπιλογή των ρυθμίσεων
                  από 18/12 (31η μέτρηση)
  off             πάντα ευθεία

Ο κανόνας δεν αλλάζει ποια υπηρεσία εγκρίνεται. Το check_intent δίνει ό,τι και
πριν (προορισμός, ίχνος)· η μόνη διαφορά τους στην υπηρεσία είναι το none_below (παραπάνω).
Από 17/12 το pipeline καλεί το judge: μια «αβέβαιη» απάντηση ξεκινά με «Μάλλον ψάχνετε αυτό:»
και τα others γίνονται κουμπιά (multiagent/pipeline.py, welcome.compose).

Κουμπιά μιας αβέβαιης απάντησης: οι unsure_options επόμενες του BERT, και με
unsure_family (11η μέτρηση) ακόμα τόσα, το καθένα η πιο πιθανή «αδελφή» της
απάντησης (ίδια οικογένεια στο mappings/intent_groups.csv), αλλιώς η επόμενη του BERT.
Η αδελφή βοηθά όταν η σωστή υπηρεσία δεν είναι στις 5 του BERT.

Περιγραφή σελίδας στον τελικό έλεγχο (final_page, ανάπτυξη 16/12· ανενεργό στην προεπιλογή): όταν η απάντηση
δίνει σελίδα της βάσης, το check_final δίνει στο μοντέλο και ό,τι βλέπει γι' αυτήν η κύρια απόφαση (_line: τίτλος
και περιγραφή, ή τα θέματα του validator.topics), στο service_description. Οι απαντήσεις τμήματος δεν αλλάζουν.

Ο agent είναι η κλάση Validator· ρυθμίσεις στο configs/validator/default.yaml.
Οι ερωτήσεις του (prompts) δεν είναι στον κώδικα: έρχονται από το
configs/validator/prompts/ και συμπληρώνονται την ώρα της κλήσης. Ο FixedValidator
δίνει απάντηση που ορίζουμε εμείς (configs/validator/off.yaml, fixed.yaml).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import connector as C
import greeklish

from multiagent import llm
from multiagent.classifier import same_place
from multiagent.config import Settings, choice, plain, prompts_of, topics_of
from multiagent.state import Candidate, Classification, Step

UNSURE_RULES = ("strict", "trust_bert", "trust_bert_min", "off")
LETTERS = "abcdefghijklmnopqrstuvwxyz"   # τα ονόματα των επιλογών στο pick· το «none» είναι χωριστό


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
    rule: str = ""                  # ο κανόνας που άλλαξε την απόφαση του μοντέλου: none_below · switch_min ·
    #                                 none_fallback · "" (κανένας)
    without_below: tuple | None = None  # μόνο με rule none_below: (προορισμός ή None, σημείωση) χωρίς αυτόν,
    #                                     δηλαδή ό,τι δίνει το check_intent, που δεν δείχνει το «μάλλον» (14/12)

# Η μορφή της απάντησης όταν ο Validator είναι LLM (κομμάτι του κώδικα, όχι του prompt)
SCHEMA_INTENT = {"type": "object", "required": ["choice", "evidence"], "properties": {
    "choice": {"type": "integer"}, "evidence": {"type": "string"}}}


def _stems(text: str) -> set:
    text = greeklish.to_greek(text) or text      # «metadimotefsi» = «μεταδημότευση»
    return {w[:5] for w in re.findall(r"\w+", C.normalize(text)) if len(w) >= 4}


def _text(c: Candidate, text: str = "plain", topics: dict | None = None) -> str:
    """Η περιγραφή μιας επιλογής για τον Validator (validator.text). plain: η αρχή της περιγραφής, και για
    τα τμήματα «Τηλεφωνική επικοινωνία με το τμήμα»· clean: χωρίς τυποποιημένες φράσεις, και για τα τμήματα
    τα θέματα που εξυπηρετούν (classifier._clean, _dept_topics)· dept_topics: όπως το plain, αλλά τα
    τμήματα με τα θέματά τους, όπως στο clean (17η μέτρηση). topics: θέματα γραμμένα με το χέρι
    (configs/validator/topics/), με κλειδί το όνομα ενός τμήματος (19η μέτρηση) ή, από 9/12, τον τίτλο μιας
    σελίδας. Όπου δείχνονται θέματα (dept_topics, clean), ένα τμήμα ή μια σελίδα που υπάρχει εκεί γράφει αυτά:
    το τμήμα αντί για τα αυτόματα θέματα, η σελίδα («αφορά: ») αντί για την περιγραφή της. Οι ρητές ερωτήσεις
    για τμήμα (kind dept) και το plain δεν αλλάζουν."""
    if topics and c.title in topics and text in ("clean", "dept_topics") and c.kind in ("phone", "link"):
        lead = "εξυπηρετεί τηλεφωνικά: " if c.kind == "phone" else "αφορά: "
        return lead + ", ".join(topics[c.title])
    if text == "clean" or (text == "dept_topics" and c.kind == "phone"):
        return c.topic
    return c.description


def _line(c: Candidate, text: str = "plain", topics: dict | None = None) -> str:
    """Μια επιλογή για τον Validator: ο τίτλος και η περιγραφή της (_text)."""
    about = _text(c, text, topics)
    return f"{c.title}: {about}" if about else c.title


SCHEMA_FINAL = {"type": "object", "required": ["answers", "reason"], "properties": {
    "answers": {"type": "boolean"}, "reason": {"type": "string"}}}


# ── Η απάντηση του μοντέλου: ό,τι δεν διαβάζεται γίνεται ValueError, και τότε ισχύει ό,τι στο bot ──

def _prob(value, what: str = "πιθανότητα") -> float:
    """Μια πιθανότητα από την απάντηση του μοντέλου: αριθμός από 0 έως 1, αλλιώς ValueError."""
    try:
        p = float("nan") if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        p = float("nan")
    if not -1e-6 <= p <= 1 + 1e-6:              # και το NaN· μικρή ανοχή για στρογγυλέματα
        raise ValueError(f"{what} «{value}»: όχι αριθμός από 0 έως 1"[:100])
    return min(max(p, 0.0), 1.0)


def _confidence(answer: dict) -> float | None:
    """Το confidence του decision model, αν το δίνει."""
    conf = answer.get("confidence")
    return None if conf is None else _prob(conf, "confidence")


def _pick(ans, keys: list) -> tuple:
    """(επιλογή, {επιλογή: πιθανότητα}, confidence) από την απάντηση στο pick. Μετράνε οι
    επιλογές που δόθηκαν (keys) και το «none»· όσες λείπουν από τις πιθανότητες έχουν 0."""
    pick = ans["pick"]
    key, probs = pick["choice"], pick["probabilities"]
    if key != "none" and key not in keys:
        raise ValueError(f"επιλογή εκτός λίστας: «{key}»"[:100])
    if not isinstance(probs, dict):
        raise ValueError(f"οι πιθανότητες δεν είναι λεξικό: {probs!r}"[:100])
    probs = {k: _prob(p) for k, p in probs.items() if k == "none" or k in keys}
    return key, probs, _confidence(pick)


def _numbered(out, n: int) -> tuple:
    """(αριθμός, απόδειξη) από την απάντηση του LLM: 0 είναι «καμία», 1 έως n μια υπηρεσία."""
    if not isinstance(out, dict):
        raise ValueError(f"η απάντηση δεν είναι αντικείμενο JSON: {out!r}"[:100])
    k = out.get("choice")
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= n:
        raise ValueError(f"επιλογή εκτός λίστας: «{k}»"[:100])
    return k, str(out.get("evidence", ""))


def _between(name: str, value, low: float = 0.0, high: float = 1.0) -> None:
    """Σφάλμα αν μια ρύθμιση-αριθμός δεν είναι από low έως high (όπως το choice για τις λέξεις)."""
    try:
        ok = not isinstance(value, bool) and low <= float(value) <= high
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{name}: «{value}»· γίνεται αριθμός από {low:g} έως {high:g}")


def _count(name: str, value) -> int:
    """Μια ρύθμιση-πλήθος: ακέραιος από 0 και πάνω, αλλιώς ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name}: «{value}»· γίνεται ακέραιος από 0 και πάνω")
    return value


# ── «Αδελφές» υπηρεσίες για τα κουμπιά (unsure_family) ──
_GROUPS: dict = {}


def _groups() -> dict:
    """Οι οικογένειες υπηρεσιών (mappings/intent_groups.csv, connector.load_groups), φορτωμένες μία φορά."""
    if not _GROUPS:
        _GROUPS.update(C.load_groups())
    return _GROUPS


def _as_candidate(intent: str, score: float) -> Candidate | None:
    """Ο προορισμός ενός intent, όπως στις 5 του BERT (φορτώνει τους πίνακες του bot, αν δεν φορτώθηκαν)."""
    from multiagent.classifier import _candidate
    return _candidate(intent, score)


_URL = re.compile(r"https?://[^\s»)]+")


def _page_in(reply: str) -> Candidate | None:
    """Η σελίδα υπηρεσίας που δίνει μια απάντηση: η πρώτη διεύθυνση του κειμένου που υπάρχει στη βάση, ως
    υποψήφιος όπως στις 5 του BERT (τίτλος, περιγραφή από το data/service_sections.json). None: καμία τέτοια
    διεύθυνση (π.χ. απάντηση τμήματος). Φορτώνει τους πίνακες του bot μόνο αν το κείμενο έχει διεύθυνση."""
    urls = [u.rstrip(".,;") for u in _URL.findall(reply)]
    if not urls:
        return None
    from multiagent.classifier import _clean, _trim, load
    pages = {e["url"]: e for e in load()["valid_kb"]}
    rec = next((pages[u] for u in urls if u in pages), None)
    if rec is None:
        return None
    described = (C.SECTIONS.get(rec["url"]) or {}).get("sections", {}).get("Περιγραφή", "")
    return Candidate("", 0.0, "link", rec["title"], url=rec["url"], description=_trim(described),
                     topic=_clean(described))


def siblings(chosen: Candidate, cls: Classification) -> list:
    """Οι «αδελφές» μιας υπηρεσίας, ως υποψήφιοι: ίδια οικογένεια, άλλος προορισμός, μία φορά ο καθένας.
    Πρώτα όσες είναι στις 5 του BERT, κατά πιθανότητα, μετά με τη σειρά του αρχείου, όπως στο
    «Μήπως εννοείτε;» του bot (connector.family_suggestions)."""
    groups, top = _groups(), dict(cls.intents)
    names: list = []
    for g in groups["of"].get(chosen.intent, []):
        names += [i for i in groups["members"].get(g, []) if i != chosen.intent and i not in names]
    names.sort(key=lambda i: (0, -top[i]) if i in top else (1, 0))     # σταθερό: οι άλλες μένουν με τη σειρά τους
    out: list = []
    for i in names:
        c = _as_candidate(i, top.get(i, 0.0))
        if c and not same_place(c, chosen) and not any(same_place(c, o) for o in out):
            out.append(c)
    return out


class Validator:
    """Ο Validator agent: διαλέγει την υπηρεσία μετά το BERT και ελέγχει την απάντηση πριν φύγει."""

    def __init__(self, *, model: llm.OllamaModel, final_model: llm.OllamaModel | None = None,
                 mode: str = "choose", text: str = "plain", hint: bool = False, hint_when: str = "always",
                 threshold: float = 0.5, final: bool = True, lang: str = "en", prompts: dict | None = None,
                 switch_min: float | None = None, none_fallback: bool = False, none_below: float | None = None,
                 unsure: str = "strict", unsure_below: float = 0.9, trust_min: float = 0.75, unsure_options: int = 2,
                 unsure_order: str = "bert", unsure_family: int = 0, topics: dict | None = None,
                 final_page: bool = False):
        choice("validator.mode", mode, ("fits", "choose"))
        choice("validator.text", text, ("plain", "clean", "dept_topics"))
        choice("validator.hint_when", hint_when, ("always", "confident"))
        choice("validator.lang", lang, ("el", "en"))
        unsure = "off" if unsure is False or unsure is None else unsure     # στο YAML το off γίνεται false
        choice("validator.unsure", unsure, UNSURE_RULES)
        choice("validator.unsure_order", unsure_order, ("bert", "validator"))
        _between("validator.threshold", threshold)
        _between("validator.unsure_below", unsure_below)
        _between("validator.trust_min", trust_min)
        if switch_min is not None:
            _between("validator.switch_min", switch_min)
        if none_below is not None:
            _between("validator.none_below", none_below)
        _count("validator.unsure_options", unsure_options)
        _count("validator.unsure_family", unsure_family)
        if final and final_model is None:
            raise ValueError("validator.final_model: χρειάζεται μοντέλο όταν final: true")
        self.model, self.final_model = model, final_model
        self.mode, self.text, self.hint, self.hint_when = mode, text, bool(hint), hint_when
        self.threshold, self.final_on, self.lang = float(threshold), bool(final), lang
        self.final_page = bool(final_page)      # ο τελικός έλεγχος βλέπει και την περιγραφή της σελίδας (16/12)
        # Δύο κανόνες για σίγουρο BERT (ανενεργοί στην προεπιλογή· 8η μέτρηση):
        self.switch_min = None if switch_min is None else float(switch_min)
        self.none_fallback = bool(none_fallback)
        # «Καμία» με πιθανότητα κάτω από none_below: η πιο πιθανή επιλογή, ως αβέβαιη, μόνο στο judge (24η μέτρηση)
        self.none_below = None if none_below is None else float(none_below)
        # «Αβέβαιη» απάντηση (judge)
        self.unsure, self.unsure_below, self.unsure_options = unsure, float(unsure_below), int(unsure_options)
        self.trust_min = float(trust_min)      # unsure=trust_bert_min: το όριο με σίγουρο BERT που συμφωνεί (31η μέτρηση)
        self.unsure_order, self.unsure_family = unsure_order, int(unsure_family)
        self.prompts = plain(prompts) if prompts is not None else prompts_of("validator", Settings.validator_prompts)
        if lang not in self.prompts or "llm" not in self.prompts:
            raise ValueError(f"validator.prompts: χρειάζονται τα «{lang}» και «llm»")
        # Θέματα γραμμένα με το χέρι, ανά τμήμα (19η μέτρηση) ή σελίδα (από 9/12). Κενό: τα αυτόματα.
        topics = plain(topics) or {}
        if not isinstance(topics, dict) or not all(
                isinstance(v, list) and v and all(isinstance(t, str) and t.strip() for t in v) for v in topics.values()):
            raise ValueError("validator.topics: για κάθε τμήμα ή σελίδα μια λίστα με θέματα (configs/validator/topics/)")
        self.topics = {str(k): [t.strip() for t in v] for k, v in topics.items()}

    @classmethod
    def from_settings(cls, s: Settings) -> Validator:
        """Από τις παλιές ρυθμίσεις (config.py, μεταβλητές MA_*)."""
        return cls(model=llm.OllamaModel(name=s.model("validator"), url=s.url("validator"), timeout=s.timeout),
                   final_model=llm.OllamaModel(name=s.model("final"), url=s.url("final"), timeout=s.timeout),
                   mode=s.validator_mode, text=s.validator_text, hint=s.validator_hint,
                   threshold=s.threshold, final=s.final, lang=s.decision_lang, prompts=prompts_of("validator", s.validator_prompts),
                   unsure_family=s.validator_unsure_family, hint_when=s.validator_hint_when,
                   none_below=s.validator_none_below, topics=topics_of(s.validator_topics),
                   unsure=s.validator_unsure)

    def params(self) -> dict:
        return {"model": self.model.params(),
                "final_model": self.final_model.params() if self.final_model else None,
                "mode": self.mode, "text": self.text, "hint": self.hint, "hint_when": self.hint_when,
                "threshold": self.threshold, "final": self.final_on, "lang": self.lang, "prompts": self.prompts,
                "switch_min": self.switch_min, "none_fallback": self.none_fallback, "none_below": self.none_below,
                "unsure": self.unsure, "unsure_below": self.unsure_below, "trust_min": self.trust_min,
                "unsure_options": self.unsure_options,
                "unsure_order": self.unsure_order, "unsure_family": self.unsure_family, "topics": self.topics,
                "final_page": self.final_page}

    def pool(self, cls: Classification) -> list:
        """Οι υποψήφιοι που κρίνει: του bot (fits), ή οι 5 πρώτες του BERT (choose).
        Μια ρητή ερώτηση για τμήμα («τηλέφωνο της πολεοδομίας») μένει πάντα όπως είναι."""
        explicit = bool(cls.candidates) and cls.candidates[0].kind == "dept"
        if self.mode == "choose" and cls.top and not explicit:
            return cls.top
        return cls.candidates

    def check_intent(self, message: str, cls: Classification) -> tuple:
        """(ο προορισμός που εγκρίθηκε ή None, γραμμή ίχνους). Όλη η κρίση: judge. Όποιος καλεί το check_intent
        δεν δείχνει το «μάλλον», οπότε εδώ δεν ισχύει το none_below: μένει ό,τι θα έδινε ο Validator χωρίς αυτό
        (14/12). Το καλούν το evaluate (validator) και το pipeline με pipeline.unsure=hide· με show (προεπιλογή από
        17/12) το pipeline καλεί το judge. Το ίχνος γράφει τι θα έδινε το judge."""
        v = self.judge(message, cls)
        if v.without_below is None:
            return v.chosen, v.step
        chosen, note = v.without_below
        return chosen, replace(v.step, detail=f"{note} · με «μάλλον» (judge, none_below): «{v.chosen.title}»")

    def judge(self, message: str, cls: Classification) -> Verdict:
        """Ποιος προορισμός εγκρίνεται, και αν η απάντηση είναι ευθεία ή «αβέβαιη» (unsure)."""
        model, cands = self.model, self.pool(cls)
        if not cands:
            return Verdict(None, Step("validator", "intent", "κανένας υποψήφιος προορισμός"))
        if len(cands) > len(LETTERS):
            raise ValueError(f"validator: {len(cands)} υποψήφιοι· γίνονται το πολύ {len(LETTERS)}")
        prob = None                 # η πιθανότητα της απάντησης του decision model
        scores, p_none, conf = [], None, None       # όλη η απάντησή του
        try:
            if model.decision:
                p = self.prompts[self.lang]
                if len(cands) == 1:
                    state = {"citizen_message": message, "service": cands[0].title,
                             "description": _text(cands[0], self.text, self.topics)}
                    q = {"fits": {"type": "noul", "instructions": p["fit"]["question"],
                                  "criteria": dict(p["fit"]["criteria"])}}
                    ans, secs = model.decide(state, q)
                    p, conf = _prob(ans["fits"]["noul"]), _confidence(ans["fits"])
                    chosen = cands[0] if p >= self.threshold else None
                    note = f"«{cands[0].title}» ταιριάζει με πιθανότητα {p:.2f}"
                    prob, scores = p, [(cands[0], p)]
                else:
                    keys = list(LETTERS[:len(cands)])
                    criteria = {k: _line(c, self.text, self.topics) for k, c in zip(keys, cands)}
                    criteria["none"] = p["pick"]["none_strict" if self.text == "clean" else "none"]
                    instructions = p["pick"]["question"]
                    # hint_when: confident → μόνο με σίγουρο BERT (15η μέτρηση)
                    if self.hint and (self.hint_when == "always" or cls.confident):
                        instructions += p["pick"]["hint"].format(conf=f"{cls.confidence:.2f}")
                    q = {"pick": {"type": "choice", "instructions": instructions, "criteria": criteria}}
                    ans, secs = model.decide(message, q)
                    key, probs, conf = _pick(ans, keys)
                    p = probs.get(key, 0.0)
                    chosen = cands[keys.index(key)] if key in keys and p >= self.threshold else None
                    note = (f"διάλεξε «{cands[keys.index(key)].title}» ({p:.2f})" if key in keys
                            else f"καμία από τις {len(cands)} ({p:.2f})")
                    prob = p
                    scores = [(c, probs.get(k, 0.0)) for k, c in zip(keys, cands)]
                    p_none = probs.get("none", 0.0)
            else:
                user = (f"Μήνυμα: {message}\nΥπηρεσίες:\n"
                        + "\n".join(f"{i}. {_line(c, self.text, self.topics)}" for i, c in enumerate(cands, 1)))
                out, secs = model.chat_json(self.prompts["llm"]["intent"], user, SCHEMA_INTENT)
                n, ev = _numbered(out, len(cands))
                # Οι λέξεις που επικαλείται πρέπει να υπάρχουν στο μήνυμα του πολίτη.
                quoted = bool(_stems(ev)) and _stems(ev) <= _stems(message)
                chosen = cands[n - 1] if n >= 1 and quoted else None
                note = (f"διάλεξε «{chosen.title}» («{ev}»)" if chosen
                        else f"απάντησε {n} («{ev}»){'' if quoted else ', οι λέξεις δεν είναι του πολίτη'}")
        except (llm.ModelError, KeyError, TypeError, ValueError) as exc:
            # Όπως το σημερινό bot, με ευθεία απάντηση: ο Validator δεν έκρινε.
            chosen = cls.candidates[0] if cls.confident and cls.candidates else None
            return Verdict(chosen, Step("validator", "intent", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0,
                                        model.name))
        pick = "none" if chosen is None else ("first" if same_place(chosen, cands[0]) else "other")
        model_chosen, model_note = chosen, note
        chosen, note, rule = self._rules(cls, chosen, prob, note, scores, p_none)
        v = Verdict(chosen, Step("validator", "intent", note, secs, model.name), prob, pick, scores=scores,
                    p_none=p_none, confidence=conf, rule=rule)
        if rule == "none_below":        # για το check_intent: οι κανόνες χωρίς p_none, άρα χωρίς none_below
            v.without_below = self._rules(cls, model_chosen, prob, model_note, scores)[:2]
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
        if v.rule == "none_below":                      # «καμία» με χαμηλή πιθανότητα: πάντα αβέβαιη
            return f"«καμία» μόνο με πιθανότητα {v.p_none:.2f}, δίνεται η πιο πιθανή επιλογή"
        if v.pick == "none":                            # none_fallback: το μοντέλο είπε «καμία»
            return "ο Validator δεν ενέκρινε καμία, μένει η 1η του BERT"
        if v.pick == "other":                           # και όταν το switch_min κράτησε την 1η του BERT
            return "διαφωνεί με την 1η του BERT"
        # Συμφωνεί με την 1η του BERT. Με σίγουρο BERT: trust_bert → ευθεία· trust_bert_min → ευθεία από το
        # trust_min και πάνω (31η μέτρηση)· strict → το unsure_below, όπως και με αβέβαιο BERT σε κάθε κανόνα.
        below = self.unsure_below
        if cls.confident and rule == "trust_bert":
            return ""
        if cls.confident and rule == "trust_bert_min":
            below = self.trust_min
        if v.prob is not None and v.prob < below:
            return f"πιθανότητα {v.prob:.2f}, κάτω από {below:.2f}"
        return ""

    def alternatives(self, cls: Classification, chosen: Candidate, scores: list | None = None,
                     order: str | None = None, n: int | None = None, family: int | None = None) -> list:
        """Οι άλλες επιλογές για μια «αβέβαιη» απάντηση, χωρίς αυτή που δόθηκε: το πολύ unsure_options (ή n)
        του BERT, και μετά family (αλλιώς unsure_family) ακόμα, το καθένα η πιο πιθανή «αδελφή» της
        απάντησης (siblings) που δεν δόθηκε ήδη, αλλιώς η επόμενη του BERT.
        order (αλλιώς unsure_order): bert, με τη σειρά του BERT· validator, πρώτα όσες έχουν μεγαλύτερη
        πιθανότητα στο scores του Validator (στις ισοπαλίες, και χωρίς scores, μένει η σειρά του BERT)."""
        rest = [c for c in (cls.top or self.pool(cls)) if not same_place(c, chosen)]
        if (order or self.unsure_order) == "validator" and scores:
            def p_of(c: Candidate) -> float:
                return next((p for d, p in scores if same_place(c, d)), -1.0)
            rest.sort(key=p_of, reverse=True)
        k = self.unsure_options if n is None else n
        out, extra = rest[:k], self.unsure_family if family is None else family
        if extra:
            for c in siblings(chosen, cls) + rest[k:]:          # πρώτα οι αδελφές, μετά οι επόμενες του BERT
                if len(out) >= k + extra:
                    break
                if not same_place(c, chosen) and not any(same_place(c, o) for o in out):
                    out.append(c)
        return out

    @staticmethod
    def most_likely(cls: Classification, scores, p_none: float | None) -> tuple | None:
        """(επιλογή, πιθανότητα) που δίνει το none_below όταν το «καμία» μένει κάτω από το όριο: αυτή με τη
        μεγαλύτερη πιθανότητα (στις ισοπαλίες, η πρώτη με τη σειρά του BERT). None με μία επιλογή (εκεί δεν
        υπάρχει πιθανότητα «καμία»), σε ρητή ερώτηση για τμήμα, ή όταν όλες έχουν πιθανότητα 0. Το tune
        τη γράφει για κάθε ερώτηση, ώστε μία εκτέλεση χωρίς none_below να δείχνει τι θα έδινε κάθε όριο."""
        if p_none is None or not scores or (cls.candidates and cls.candidates[0].kind == "dept"):
            return None
        best = max(scores, key=lambda cp: cp[1])
        return best if best[1] > 0 else None

    def _rules(self, cls: Classification, chosen, prob: float | None, note: str, scores: list = (),
               p_none: float | None = None) -> tuple:
        """(προορισμός, σημείωση, κανόνας). none_below: «καμία» με πιθανότητα κάτω από none_below → η
        πιο πιθανή επιλογή (most_likely), ό,τι κι αν λέει το BERT. Όταν το BERT είναι σίγουρο: switch_min,
        από την πρώτη του φεύγει μόνο με τόση πιθανότητα· none_fallback, σε ό,τι μένει «καμία» μένει η
        πρώτη του."""
        best = self.most_likely(cls, scores, p_none) if chosen is None and self.none_below is not None else None
        if best and p_none < self.none_below:
            return best[0], note + (f" → «καμία» κάτω από {self.none_below:.2f}: «{best[0].title}» ({best[1]:.2f}), "
                                    "ως αβέβαιη"), "none_below"
        first = cls.candidates[0] if cls.confident and cls.candidates else None
        if first is None:
            return chosen, note, ""
        if (chosen is not None and self.switch_min is not None and prob is not None
                and not same_place(chosen, first) and prob < self.switch_min):
            return first, note + f" → μένει η 1η του BERT (κάτω από {self.switch_min:.2f})", "switch_min"
        if chosen is None and self.none_fallback:
            return first, note + " → μένει η 1η του BERT (σίγουρο BERT, «καμία»)", "none_fallback"
        return chosen, note, ""

    def check_final(self, message: str, reply: str) -> tuple:
        """(True αν η απάντηση καλύπτει το αίτημα, γραμμή ίχνους). Αν το μοντέλο δεν απαντήσει,
        ή η απάντησή του δεν διαβάζεται, η απάντηση φεύγει όπως είναι (True)."""
        model, reply = self.final_model, reply[:1500]
        page = _page_in(reply) if self.final_page else None
        about = _line(page, self.text, self.topics) if page else ""
        try:
            if model.decision:
                p = self.prompts[self.lang]
                q = {"answers": {"type": "noul", "instructions": p["answers"]["question"],
                                 "criteria": dict(p["answers"]["criteria"])}}
                state = {"citizen_message": message, "reply": reply}
                if about:
                    state["service_description"] = about
                ans, secs = model.decide(state, q)
                p = _prob(ans["answers"]["noul"])
                ok, note = p >= self.threshold, f"απαντά στο αίτημα με πιθανότητα {p:.2f}"
            else:
                user = f"Αίτημα: {message}\n\nΑπάντηση:\n{reply}" + (f"\n\nΗ υπηρεσία της απάντησης: {about}" if about else "")
                out, secs = model.chat_json(self.prompts["llm"]["final"], user, SCHEMA_FINAL)
                if not isinstance(out, dict) or not isinstance(out.get("answers"), bool):
                    raise ValueError(f"χωρίς answers true ή false: {out!r}"[:100])
                ok = out["answers"]
                note = ("απαντά στο αίτημα" if ok else "δεν απαντά στο αίτημα") + f": {out.get('reason', '')}"[:120]
        except (llm.ModelError, KeyError, TypeError, ValueError) as exc:
            return True, Step("validator", "final", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0, model.name)
        if about:
            note += f" · με την περιγραφή της «{page.title}»"[:120]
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
        self.trust_min = 0.75
        self.unsure_order, self.unsure_family = "bert", 0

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
