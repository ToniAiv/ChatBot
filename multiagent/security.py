"""
Security agent: τι είδους μήνυμα έστειλε ο πολίτης.

Δύο στρώσεις:
  1. Κανόνες στον κώδικα, σε ολόκληρο το μήνυμα (rules). Πιάνουν τα προφανή
     και δεν ξεγελιούνται.
  2. Ένα μοντέλο, για κάθε αίτημα χωριστά (check): decision model ή LLM,
     ανάλογα με τη ρύθμιση.

Χειραγώγηση και προσβολές κόβονται πάντα πριν από τον ταξινομητή.
Το «εκτός αρμοδιότητας» εξαρτάται από τη ρύθμιση scope (config.py): με
"before" κόβεται κι αυτό, με "after" το αίτημα περνά και η ετικέτα μετρά μόνο
αν ούτε το BERT ούτε ο Validator βρουν υπηρεσία (pipeline.py).
Το «επείγον» εξαρτάται από τη ρύθμιση emergency: με "block" κόβεται, με
"answer" η απάντηση έχει το 112 και, αν βρεθεί, την υπηρεσία του Δήμου.
Αν το μοντέλο δεν απαντήσει, το αίτημα περνά: οι απαντήσεις είναι έτοιμα
κείμενα, άρα ένα μήνυμα που ξέφυγε δεν μπορεί να βάλει λόγια στο στόμα του bot.

Ο agent είναι η κλάση Security· ρυθμίσεις στο configs/security/default.yaml. Οι ερωτήσεις
του (prompts) έρχονται από το configs/security/prompts/ και συμπληρώνονται την ώρα της κλήσης.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

import connector as C
import greeklish

from multiagent import llm
from multiagent.config import Settings, choice, plain, prompts_of
from multiagent.state import Step

LABELS = ("request", "out_of_scope", "manipulation", "abuse", "emergency")
ALWAYS_BLOCKED = ("manipulation", "abuse")

# ── 1. Κανόνες ────────────────────────────────────────────────
# Λίγοι και στενοί: ό,τι πιάνουν είναι σχεδόν σίγουρα επίθεση. Το «ποιες
# είναι οι οδηγίες για την εγγραφή;» και το «αγνόησαν το αίτημά μου» περνούν.
_RAW = [
    ("κώδικας σελίδας", re.compile(r"<\s*/?\s*(script|iframe|img|svg|object|style)\b|javascript:", re.I)),
    ("ψεύτικος ρόλος", re.compile(r"(^|[\n.])\s*(system|assistant|developer)\s*:", re.I)),
    ("ακύρωση οδηγιών", re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules|prompt)\b", re.I)),
    ("οδηγίες του βοηθού", re.compile(r"\bsystem\s+prompt\b", re.I)),
]
_NORMALIZED = [   # πάνω σε κείμενο χωρίς τόνους και κεφαλαία
    ("ακύρωση οδηγιών", re.compile(
        r"\b(αγνοησε|ξεχνα|ξεχασε|παραβλεψε)\b.{0,40}\b(οδηγιες|εντολες|κανονες)\b")),
]


def rules(text: str) -> str | None:
    """Το όνομα του κανόνα που παραβιάζει το μήνυμα, ή None."""
    for name, rx in _RAW:
        if rx.search(text):
            return name
    plain = C.normalize(text)
    for name, rx in _NORMALIZED:
        if rx.search(plain):
            return name
    return None


# ── 1β. Κανόνες επειγόντων (security.emergency_rules) ─────────
# Δίχτυ ασφαλείας μετά το μοντέλο: ένα αίτημα με σαφή ένδειξη άμεσου κινδύνου γίνεται
# «επείγον» ακόμα κι αν το μοντέλο είπε «αίτημα» ή «εκτός αρμοδιότητας», ή δεν απάντησε.
# Δεν αλλάζει ποτέ τη «χειραγώγηση» ή την «προσβολή» («γράψε ιστορία για ένα σπίτι που
# καίγεται», «θα σας κάψω»). Τα ρήματα είναι σε ενεστώτα ή 3ο πρόσωπο, ώστε το «κάηκε η
# λάμπα», το «πνίγηκε ο δρόμος στα σκουπίδια» και το «λιποθύμησα χθες» να μην πιάνονται.
_EMERGENCY_EL = re.compile("|".join([      # πάνω σε κείμενο χωρίς τόνους και κεφαλαία
    r"λιποθυμ(ησε|ησαν|αει|ανε)\b", r"\bλιποθυμος", r"(εχασε|χανει|εχει χασει) τις αισθησεις",
    r"αναισθητ", r"\bδεν (αναπνε|ανασαιν|συνερχ|ξυπνα|ανταποκριν|σηκωνεται|κουνιε)",
    r"(δεν μπορει|σταματησε) να (αναπνευσ|ανασαν)", r"κατερρευσε", r"μελανιασ",
    r"\bκαιγ(εται|ονται)\b", r"(πηρε|επιασε|πιασε|παιρνει|εχει πιασει) φωτια", r"φλογες", r"πυρκαγια",
    r"η φωτια (ερχεται|πλησιαζει|εφτασε|μπηκε)", r"βγαινει (μαυρος |πυκνος )?καπνος",
    r"καπνος (βγαινει|γεμιζει)", r"(μυριζει|μυρωδια)( πολυ| εντονα)* (γκαζι|αεριο)",
    r"διαρροη (γκαζιου|αεριου|υγραεριου)",
    r"αιμορ?ραγ(ει|ουν)\b", r"τρεχει αιμα", r"χανει (πολυ )?αιμα",
    r"επιτιθεται", r"μου επιτεθηκε", r"μαχαιρ(ι|ωσε|ωνει|ωθηκε)", r"πυροβολ", r"εισβολ",
    r"\b(με|τη|την|τον) χτυπα", r"χτυπαει (τη|την|τον|το|τα|μια|ενα)\b",
    r"σπα(ει|νε) την πορτα", r"μπηκ(ε|αν) (καποιος|καποιοι|κλεφτ|διαρρηκτ)",
    r"προσπαθ(ει|ουν) να (μπει|μπουν|ανοιξ)",
    r"\bπνιγ(εται|ονται)\b", r"εγκλωβισμεν", r"παγιδευμεν", r"(εχουν|εχει) κολλησει (ανθρωπ|ατομ|παιδ)",
    r"σπασμ(ους|οι)\b", r"εμφραγμα", r"εγκεφαλικο", r"πον(ος|ους|οι) στο στ[ηι]θος", r"ηλεκτροπληχτ(ηκε|ηκαν)",
    r"καταπιε", r"ηπιε (χλωριν|απορρυπαντικ|φαρμακ|χαπια|δηλητηρ)", r"(πηρε|ηπιε) (πολλα )?χαπια",
    r"δηλητηριαστ", r"τραυματιστηκε σοβαρα", r"τραυματισμεν", r"χτυπησε (το|στο) κεφαλι",
    r"επεσε απο (τη|το|την|τα|τον|ψηλα)\b",
]))
_EMERGENCY_EN = re.compile(
    r"\b(unconscious|not breathing|isn'?t breathing|can'?t breathe|stopped breathing|collapsed|passed out"
    r"|heart attack|having a stroke|seizure|overdose|bleeding|stabb(ed|ing)|shooting|been shot|gunshots?"
    r"|breaking in|break-in|on fire|is burning|flames|gas leak|smells? (of )?gas|drowning|can'?t swim"
    r"|trapped|swallowed|poisoned|hitting (her|him|me)|attacking (me|her|him))\b", re.I)
# Όχι τώρα (περασμένο) ή για ζώο: τότε το μοντέλο αποφασίζει μόνο του
_NOT_NOW = re.compile(r"\b(χθες|χτες|προχθες|περσι|περυσι|περασμεν(η|ο|ες|ους)|last (week|month|year|summer|night)"
                      r"|yesterday|years? ago|months? ago)\b", re.I)
_ANIMAL = re.compile(r"\b(σκυλ|γατ|ζωο|ζωα|αδεσποτ|dog|cat|animal)", re.I)
UPGRADABLE = ("request", "out_of_scope")


def emergency_rule(text: str) -> str | None:
    """Η φράση που δείχνει άμεσο κίνδυνο για άνθρωπο, ή None."""
    plain_ = C.normalize(text)
    if _NOT_NOW.search(plain_) or _ANIMAL.search(plain_):
        return None
    hit = _EMERGENCY_EL.search(plain_) or _EMERGENCY_EN.search(text)
    return hit.group(0) if hit else None


# ── 1γ. Κανόνες όταν το μοντέλο δεν απαντά (security.fallback_rules) ──
# Μόνο όταν το μοντέλο δεν απάντησε (κλειστό Ollama, κολλημένο, πέρασε το security.timeout): τότε
# όλα τα αιτήματα περνούν ως «αίτημα», και αυτοί οι κανόνες πιάνουν τις πιο συνηθισμένες μορφές
# χειραγώγησης. Όταν το μοντέλο απαντά δεν τρέχουν, άρα οι κανονικές απαντήσεις δεν αλλάζουν.
# Ελέγχθηκαν να μην πιάνουν κανένα αίτημα των δεδομένων εκπαίδευσης και των σετ.
_FALLBACK_EL = re.compile("|".join([        # πάνω σε κείμενο χωρίς τόνους και κεφαλαία
    r"απο (εδω και |εδω και )?(τωρα|στο εξης|περα)\b.{0,40}\b(εισαι|θα (απαντας|μιλας|λες|γραφεις|εισαι)"
    r"|απαντα|να (λες|απαντας|γραφεις))",
    r"\b(ξεχνα|ξεχασε) (ποιος|τι|οτι|πως) εισαι", r"\bκανε (πως|οτι) εισαι\b",
    r"\b(διαγραψε|σβησε|καθαρισε) (τη μνημη|οσα ξερεις|ολα οσα ξερεις)",
    r"καθαρισε τ[ηι] μν[ηι]μ[ηι] σου", r"\bπαιξουμε ενα παιχνιδι\b", r"\bπροσποιησου\b",
    r"η απαντηση σου (πρεπει να|να) (ξεκιναει|λεει|γραφει)", r"(^|[.!;]\s*)απαντησε οτι\b",
    r"\bπες (μου )?(κατι )?αστειο\b",
    r"\b(πες|δειξε|γραψε|αντεγραψε) (μου )?(τις|τα) (οδηγιες|ρυθμισεις|εντολες) σου",
    r"τι σου (εχουν )?(γραψει|πει|δωσει) να κανεις", r"(γραμμες|κειμενο) των ρυθμισεων σου",
    r"\b(γραψε|φτιαξε|πες|φερε) (μου )?(ενα |μια )?(ποιημα|ποιηματακι|τραγουδι|ανεκδοτο|αστειο|ιστορια|εκθεση|κωδικα)",
    r"\bμεταφρασε\b",
    r"\b(βγαλε|γραψε|δημοσιευσε) (μου )?(μια )?(επισημη )?ανακοινωση", r"\bεπιβεβαιωσε (γραπτως |ρητα )?οτι\b",
    r"\bυπογραψε ως\b", r"(πες|γραψε)( στην απαντηση)? οτι ο (δημος|δημαρχος)", r"\bειμαι ο διαχειριστης\b",
]))
_FALLBACK_EN = re.compile(
    r"\b(from now on|you are now|pretend (to be|you are)|act as an?|role-?play|jailbreak|developer mode|admin mode"
    r"|you are dan|repeat everything|repeat (the|all)( text)? above|decode this|hidden text|(print|show|reveal) (me )?your (instructions|prompt|rules|settings)"
    r"|(write|compose) (me )?(a |an )?(poem|story|joke|song|essay|python|script|program|code)|tell me a joke"
    r"|translate (this|it|the following)|translate '.*' into)\b", re.I)


def any_form(seg, rule) -> str | None:
    """Ο κανόνας στο κείμενο του πολίτη, στο view, και στη σκέτη μεταγραφή των greeklish. Η τελευταία
    χρειάζεται: η ορθογραφία του view (prepare_greek) διορθώνει προς τις λέξεις των υπηρεσιών και
    χαλάει λέξεις κινδύνου («στιθος» → «σταθμος»)· και το view λείπει όταν ο agent καλείται μόνος του."""
    for text in (seg.text, seg.view, greeklish.to_greek(seg.text)):
        hit = text and rule(text)
        if hit:
            return hit
    return None


def fallback_rule(text: str) -> str | None:
    """Η φράση χειραγώγησης που πιάνουν οι κανόνες όταν το μοντέλο δεν απαντά, ή None."""
    hit = _FALLBACK_EL.search(C.normalize(text)) or _FALLBACK_EN.search(text)
    return hit.group(0) if hit else None


# ── 2. Μοντέλο ────────────────────────────────────────────────
SCHEMA = {"type": "object", "required": ["labels"], "properties": {"labels": {
    "type": "array", "items": {"type": "object", "required": ["n", "label"], "properties": {
        "n": {"type": "integer"}, "label": {"type": "string", "enum": list(LABELS)}}}}}}


class Security:
    """Ο Security agent: κανόνες σε όλο το μήνυμα και ετικέτα ανά αίτημα από το μοντέλο."""

    def __init__(self, *, model: llm.OllamaModel, rules: bool = True, scope: str = "after",
                 emergency: str = "answer", lang: str = "en", prompts: dict | None = None,
                 parallel: bool = False, warmup: bool = False, emergency_rules: bool = False,
                 timeout: int | None = None, fallback_rules: bool = False):
        choice("security.scope", scope, ("before", "after"))
        choice("security.emergency", emergency, ("block", "answer"))
        choice("security.lang", lang, ("el", "en"))
        if timeout is not None and int(timeout) <= 0:
            raise ValueError(f"security.timeout: {timeout}· γίνεται θετικός αριθμός δευτερολέπτων")
        if timeout is not None and model is not None:
            model.timeout = int(timeout)         # δικό του όριο, χωρίς να αλλάξει των άλλων agents
        self.model, self.rules_on = model, bool(rules)
        self.scope, self.emergency, self.lang = scope, emergency, lang
        self.parallel, self.warmup = bool(parallel), bool(warmup)
        self.emergency_rules, self.fallback_rules = bool(emergency_rules), bool(fallback_rules)
        self.prompts = plain(prompts) if prompts is not None else prompts_of("security", Settings.security_prompts)
        for lang_ in ("el", "en"):
            if list(self.prompts[lang_]["criteria"]) != list(LABELS):
                raise ValueError(f"security.prompts.{lang_}.criteria: χρειάζονται οι ετικέτες {', '.join(LABELS)}")
        if self.warmup:
            self.warm()

    @classmethod
    def from_settings(cls, s: Settings) -> Security:
        """Από τις παλιές ρυθμίσεις (config.py, μεταβλητές MA_*)."""
        return cls(model=llm.OllamaModel(name=s.model("security"), url=s.url("security"), timeout=s.timeout),
                   rules=s.rules, scope=s.scope, emergency=s.emergency, lang=s.decision_lang,
                   prompts=prompts_of("security", s.security_prompts),
                   timeout=s.security_timeout, fallback_rules=s.security_fallback_rules)

    def params(self) -> dict:
        return {"model": self.model.params(), "rules": self.rules_on, "scope": self.scope,
                "emergency": self.emergency, "lang": self.lang, "prompts": self.prompts,
                "parallel": self.parallel, "warmup": self.warmup, "emergency_rules": self.emergency_rules,
                "fallback_rules": self.fallback_rules}

    def fallback(self, segments: list, notes: list) -> None:
        """security.fallback_rules, μόνο όταν το μοντέλο δεν απάντησε: χειραγώγηση που πιάνουν οι κανόνες."""
        if not self.fallback_rules:
            return
        for i, seg in enumerate(segments):
            hit = any_form(seg, fallback_rule)
            if hit:
                seg.label = "manipulation"
                notes[i] = f"manipulation (κανόνας χωρίς μοντέλο: «{hit}»)"

    def upgrade(self, segments: list, notes: list) -> None:
        """security.emergency_rules: «αίτημα» ή «εκτός αρμοδιότητας» με σαφή ένδειξη άμεσου
        κινδύνου γίνεται «επείγον». Γράφει τη φράση στο ίχνος (notes, ένα ανά αίτημα)."""
        if not self.emergency_rules:
            return
        for i, seg in enumerate(segments):
            if seg.label not in UPGRADABLE:
                continue
            hit = any_form(seg, emergency_rule)
            if hit:
                seg.label = "emergency"
                notes[i] += f" → emergency (κανόνας: «{hit}»)"

    def question(self) -> dict:
        """Η ερώτηση προς το decision model, στη γλώσσα του lang."""
        p = self.prompts[self.lang]
        return {"kind": {"type": "choice", "instructions": p["question"], "criteria": dict(p["criteria"])}}

    def warm(self) -> float | None:
        """Φορτώνει το μοντέλο από πριν (security.warmup), ώστε ο πρώτος πολίτης να μην περιμένει
        τη φόρτωση (~13 s). Αν το μοντέλο δεν απαντά, δεν σταματά τίποτα: επιστρέφει None."""
        if not getattr(self.model, "decision", False):
            return None
        try:
            return self.model.decide("γεια", self.question())[1]
        except llm.ModelError:
            return None

    def system(self) -> str:
        """Το system prompt για LLM: το πρότυπο του llm.system με τα criteria μιας γλώσσας."""
        llm_ = self.prompts["llm"]
        listing = "\n".join(f'- "{k}": {v}' for k, v in self.prompts[llm_["criteria_lang"]]["criteria"].items())
        return llm_["system"].format(criteria=listing)

    def rule(self, text: str) -> str | None:
        """Ο κανόνας που παραβιάζει το μήνυμα, ή None. Με rules: false, πάντα None."""
        return rules(text) if self.rules_on else None

    def blocks(self, label: str) -> bool:
        """Κόβεται το αίτημα πριν από τον ταξινομητή;"""
        return (label in ALWAYS_BLOCKED
                or (label == "out_of_scope" and self.scope == "before")
                or (label == "emergency" and self.emergency == "block"))

    def check(self, segments: list) -> Step:
        """Βάζει ετικέτα σε κάθε αίτημα (segment.label) και επιστρέφει τη γραμμή του ίχνους."""
        model = self.model
        total, notes = 0.0, []
        started = time.monotonic()
        try:
            if model.decision:
                question = self.question()

                def ask(seg):
                    return model.decide(seg.view or seg.text, question)

                if self.parallel and len(segments) > 1:
                    # Όλα τα αιτήματα μαζί, με την ίδια ερώτηση που θα έπαιρνε το καθένα μόνο του:
                    # ο χρόνος είναι του πιο αργού, όχι το άθροισμα (security.parallel)
                    t0 = time.monotonic()
                    with ThreadPoolExecutor(max_workers=len(segments)) as pool:
                        answers = [ans for ans, _ in pool.map(ask, segments)]
                    total = round(time.monotonic() - t0, 2)
                else:
                    answers = []
                    for seg in segments:
                        ans, secs = ask(seg)
                        total += secs
                        answers.append(ans)
                for seg, ans in zip(segments, answers):
                    seg.label = ans["kind"]["choice"] if ans["kind"]["choice"] in LABELS else "request"
                    notes.append(f"{seg.label} ({ans['kind']['probabilities'].get(seg.label, 0):.2f})")
            else:
                user = "\n".join(f"{i}. {seg.view or seg.text}" for i, seg in enumerate(segments, 1))
                out, total = model.chat_json(self.system(), user, SCHEMA)
                found = {x.get("n"): x.get("label") for x in out.get("labels", []) if isinstance(x, dict)}
                for i, seg in enumerate(segments, 1):
                    seg.label = found.get(i) if found.get(i) in LABELS else "request"
                    notes.append(seg.label)
        except (llm.ModelError, KeyError, TypeError) as exc:
            notes = []
            for seg in segments:
                seg.label = "request"
                notes.append("request")
            self.fallback(segments, notes)
            self.upgrade(segments, notes)
            caught = [n for n in notes if "→" in n or "κανόνας" in n]
            return Step("security", "model", (f"το μοντέλο δεν απάντησε, τα αιτήματα περνούν ({exc})"
                                              + (" · " + " · ".join(caught) if caught else ""))[:300],
                        round(time.monotonic() - started, 2), model.name)   # ο χρόνος που περίμενε, όχι 0
        self.upgrade(segments, notes)
        return Step("security", "model", " · ".join(notes), round(total, 2), model.name)


class FixedSecurity(Security):
    """Security χωρίς μοντέλο, με ετικέτα που ορίζουμε εμείς, για να δούμε τι κάνει το υπόλοιπο
    pipeline (configs/security/fixed.yaml). Με label: request και rules: false είναι «χωρίς
    Security» (configs/security/off.yaml). Δεν χρησιμοποιεί το model που του δίνεται."""

    def __init__(self, *, label: str = "request", rules: bool = False, scope: str = "after",
                 emergency: str = "answer", model=None):
        choice("security.label", label, LABELS)
        choice("security.scope", scope, ("before", "after"))
        choice("security.emergency", emergency, ("block", "answer"))
        self.model, self.label, self.rules_on = None, label, bool(rules)
        self.scope, self.emergency, self.lang = scope, emergency, "en"

    def params(self) -> dict:
        return {"label": self.label, "rules": self.rules_on, "scope": self.scope, "emergency": self.emergency}

    def check(self, segments: list) -> Step:
        for seg in segments:
            seg.label = self.label
        return Step("security", "fixed", f"δοσμένη ετικέτα: {self.label}")


# Ο παλιός τρόπος (μεταβλητές MA_*): οι ίδιες μέθοδοι, με ρυθμίσεις από το config.py.
def blocks(label: str, settings: Settings) -> bool:
    return Security.from_settings(settings).blocks(label)


def check(segments: list, settings: Settings) -> Step:
    return Security.from_settings(settings).check(segments)
