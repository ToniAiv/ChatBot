"""
Ο παλιός τρόπος ρύθμισης, με μεταβλητές περιβάλλοντος (multiagent.cli).

Ο κύριος τρόπος είναι πια τα configs/ (Hydra): κάθε agent είναι μια κλάση
που φτιάχνεται από το δικό της αρχείο .yaml (multiagent/README.md). Εδώ μένουν
οι μεταβλητές MA_*: το Settings που φτιάχνουν δίνει στις ίδιες κλάσεις τις
ίδιες τιμές (from_settings), άρα και την ίδια συμπεριφορά.

Ο κώδικας των agents δεν ξέρει πού τρέχει το μοντέλο. Κάθε ρόλος παίρνει από
εδώ ένα όνομα μοντέλου και μια διεύθυνση Ollama, οπότε το ίδιο pipeline
τρέχει στο laptop ή σε άλλον server χωρίς αλλαγή στον κώδικα.

    MA_PROFILE=qwen4b                 έτοιμη ρύθμιση (PROFILES)
    MA_MODEL_SECURITY=nimble          άλλο μοντέλο για έναν ρόλο
    MA_URL_SECURITY=http://host:11434 άλλος server για έναν ρόλο
    MA_OLLAMA_URL=http://host:11434   άλλος server για όλους
    MA_RULES=0  MA_SPLIT=0  MA_REFORM=0              κλείνουν ένα βήμα
    MA_FINAL=1                        ανοίγει τον τελικό έλεγχο του Validator (κλειστός από 20/12· Settings.final)
    MA_SCOPE=before | after           πότε μετρά το «εκτός αρμοδιότητας» του Security (Settings.scope)
    MA_DECISION_LANG=el | en          γλώσσα των ερωτήσεων προς decision model
    MA_EMERGENCY=block | answer       «επείγον»: μόνο το 112, ή το 112 και η απάντηση του Δήμου
    MA_SPLIT_LANGS=el | all           χωρισμός σε αιτήματα μόνο στα ελληνικά, ή και σε αγγλικά/greeklish
    MA_VALIDATOR_MODE=fits | choose   ο Validator κρίνει τους υποψήφιους του bot, ή διαλέγει στις 5 πρώτες του BERT
    MA_GREEKLISH=raw | greek          Security και Validator βλέπουν τα greeklish όπως γράφτηκαν, ή σε ελληνικά
    MA_PIPELINE_UNSURE=show | hide    το «μάλλον» του Validator στην απάντηση, ή όπως ως τις 16/12
                                      (Settings.pipeline_unsure)
    MA_VALIDATOR_UNSURE=trust_bert_min | strict | trust_bert | off   πότε η απάντηση του Validator δίνεται με
                                      «μάλλον» (trust_bert_min: προεπιλογή από 18/12· strict: ως τις 18/12)
                                      (Settings.validator_unsure)
    MA_VALIDATOR_TEXT=plain | clean | dept_topics   περιγραφές των υπηρεσιών για τον Validator (Settings.validator_text)
    MA_VALIDATOR_TOPICS=written | written_pol | written_deyah_tap | written_pages | written_tap | auto   θέματα
                                      γραμμένα με το χέρι (written_pol: και της Πολεοδομίας· written_deyah_tap: και
                                      της ΔΕΥΑΗ και δύο σελίδων· written_pages: και τριών σελίδων· written_tap: και
                                      ΤΑΠ και μεταδημότευσης αγάμου, προεπιλογή από 18/12), ή μόνο τα αυτόματα
                                      (Settings.validator_topics)
    MA_VALIDATOR_PROMPTS=final_outcome | default   ερώτηση του τελικού ελέγχου: θα πάρει ο πολίτης αυτό ακριβώς
                                      που ζητά, ή απαντά το κείμενο στο αίτημα (ως τις 16/12)
                                      (Settings.validator_prompts)
    MA_VALIDATOR_HINT=0 | 1           ο Validator μαθαίνει την πρώτη επιλογή του BERT και τη βεβαιότητά της
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

OLLAMA_URL = os.environ.get("MA_OLLAMA_URL", "http://localhost:11434").rstrip("/")

# Οι πέντε κλήσεις μοντέλου του σχήματος:
#   split      Welcome: χωρισμός του μηνύματος σε αιτήματα
#   security   Security: εκτός αρμοδιότητας, χειραγώγηση, προσβολές, επείγον
#   validator  Validator μετά το BERT: ταιριάζει η υπηρεσία στο αίτημα;
#   reform     Welcome, case 1: αναδιατύπωση του αιτήματος
#   final      Validator πριν τον πολίτη: απαντά η απάντηση στο αίτημα;
ROLES = ("split", "security", "validator", "reform", "final")

PROFILES = {
    # Κρίσεις σε decision model, κείμενο στο μικρό Qwen.
    "tev1": {"split": "qwen3:4b", "security": "tev1:4b", "validator": "tev1:4b",
             "reform": "qwen3:4b", "final": "tev1:4b"},
    "qwen4b": dict.fromkeys(ROLES, "qwen3:4b"),
    "qwen14b": dict.fromkeys(ROLES, "qwen3:14b"),
}

# Μοντέλα που απαντούν σε ερωτήσεις με πιθανότητα (/v1/systemone) και δεν
# γράφουν κείμενο. Όλα τα άλλα καλούνται ως LLM με έξοδο JSON (/api/chat).
DECISION_FAMILIES = ("tev1", "nimble", "clef")


def is_decision_model(model: str) -> bool:
    return model.split("/")[-1].split(":")[0].startswith(DECISION_FAMILIES)


def prompts_of(agent: str, name: str = "default") -> dict:
    """Οι ερωτήσεις (prompts) ενός agent από το configs/<agent>/prompts/<name>.yaml, για τον
    παλιό τρόπο χωρίς Hydra. Μια εκδοχή που γράφει μόνο ό,τι αλλάζει («defaults: [default, _self_]»)
    συγχωνεύεται πάνω στη βάση της, όπως στο Hydra."""
    import yaml

    from multiagent import ROOT
    data = yaml.safe_load((ROOT / "configs" / agent / "prompts" / f"{name}.yaml").read_text(encoding="utf-8"))
    bases = [b for b in (data.pop("defaults", None) or []) if isinstance(b, str) and b != "_self_"]
    out: dict = {}
    for base in bases:
        out = _merge(out, prompts_of(agent, base))
    return _merge(out, data)


def _merge(base: dict, over: dict) -> dict:
    """Το over πάνω στο base, σε κάθε βάθος· η σειρά των κλειδιών του base μένει ίδια."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def topics_of(name: str) -> dict:
    """Τα θέματα τμημάτων του configs/validator/topics/<name>.yaml, για τον παλιό τρόπο χωρίς Hydra
    (auto: κανένα, μένουν τα αυτόματα)."""
    import yaml

    from multiagent import ROOT
    return yaml.safe_load((ROOT / "configs" / "validator" / "topics" / f"{name}.yaml").read_text(encoding="utf-8")) or {}


def plain(value):
    """Ένα config του Hydra (DictConfig) ως απλό dict, για να σταλεί σε μοντέλο ως JSON."""
    from omegaconf import DictConfig, ListConfig, OmegaConf
    return OmegaConf.to_container(value, resolve=True) if isinstance(value, (DictConfig, ListConfig)) else value


def choice(name: str, value, allowed: tuple) -> None:
    """Σφάλμα με τις επιτρεπτές τιμές, αν μια ρύθμιση έχει άλλη."""
    if value not in allowed:
        raise ValueError(f"{name}: «{value}»· γίνεται {' ή '.join(map(str, allowed))}")


def _flag(name: str, default: bool = True) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() not in ("0", "false", "off", "no")


@dataclass
class Settings:
    profile: str = "tev1"
    models: dict = field(default_factory=dict)
    urls: dict = field(default_factory=dict)
    rules: bool = True          # Security: κανόνες στον κώδικα πριν από το μοντέλο
    split: bool = True          # Welcome: χωρισμός σε αιτήματα
    reform: bool = True         # case 1 του σχήματος
    final: bool = False         # τελικός Validator· κλειστός από 20/12, με απόφαση του χρήστη (32η μέτρηση)
    # «Εκτός αρμοδιότητας» από τον Security:
    #   before  κόβει το αίτημα πριν από το BERT, όπως στο σχήμα της 10/11
    #   after   το αίτημα περνά στο BERT· η ετικέτα μετρά μόνο αν ούτε το BERT ούτε
    #           ο Validator βρουν υπηρεσία
    # Προεπιλογή after με αγγλικές ερωτήσεις: η καλύτερη ρύθμιση στα δύο holdout,
    # 59 σωστές στις 93 έναντι 27 με before (reports/multiagent.md, 2η μέτρηση).
    scope: str = "after"
    decision_lang: str = "en"   # γλώσσα των ερωτήσεων προς decision model
    # «Επείγον» από τον Security:
    #   block   μόνο το κείμενο για το 112, χωρίς ταξινόμηση
    #   answer  το κείμενο για το 112 και, αν BERT και Validator βρουν υπηρεσία, η απάντησή της
    # Ο έλεγχος «μήπως έχει δύο αιτήματα» πριν από το μοντέλο του χωρισμού:
    #   el   μόνο ελληνικές λέξεις (και, επίσης…)· τα αγγλικά και τα greeklish δεν χωρίζονται
    #   all  και αγγλικές λέξεις και greeklish (and, also, kai, episis…)
    # Προεπιλογές answer και all από τους κανόνες της 3ης μέτρησης (holdout3): ίδιο
    # σκορ με block / el, 2 σύνθετα μισά σωστά επιπλέον (reports/multiagent.md).
    emergency: str = "answer"
    split_langs: str = "all"
    # Ο Validator μετά το BERT:
    #   fits    κρίνει τους υποψήφιους του bot: τη σίγουρη απάντηση («ταιριάζει;») ή τις
    #           επιλογές που θα έδειχνε το bot
    #   choose  διαλέγει πάντα ανάμεσα στις 5 πρώτες υπηρεσίες του BERT (ή «καμία»)
    # Προεπιλογή choose από τον κανόνα της 4ης μέτρησης (holdout4): 35 σωστές έναντι 31,
    # 6 σίγουρα λάθη έναντι 7 (reports/multiagent.md).
    validator_mode: str = "choose"
    # Τι βλέπουν Security, Validator και κανόνες σε μήνυμα γραμμένο σε greeklish:
    #   raw    το μήνυμα όπως το έγραψε ο πολίτης
    #   greek  μεταγραμμένο σε ελληνικά, όπως το βλέπει το BERT (ο χωρισμός κρατά πάντα
    #          τις λέξεις του πολίτη)
    # Προεπιλογή greek από τον κανόνα της 5ης μέτρησης (holdout5): στα greeklish 15 σωστές
    # έναντι 8, και καμία ετικέτα «χειραγώγηση» σε αίτημα (reports/multiagent.md).
    greeklish: str = "greek"
    # Το «μάλλον» του Validator στην απάντηση (pipeline.unsure):
    #   show  από 17/12: το pipeline καλεί το judge· μια «αβέβαιη» απάντηση ξεκινά με «Μάλλον ψάχνετε αυτό:» και
    #         οι άλλες επιλογές της γίνονται κουμπιά. Το validator_none_below ισχύει μόνο έτσι
    #   hide  όπως ως τις 16/12 (check_intent): χωρίς «μάλλον» και χωρίς none_below
    pipeline_unsure: str = "show"
    # Τι βλέπει ο Validator για κάθε υπηρεσία:
    #   plain  τίτλος και οι πρώτοι 220 χαρακτήρες της «Περιγραφής» της σελίδας· για τα
    #          τμήματα «Τηλεφωνική επικοινωνία με το τμήμα»· «καμία» και όταν το μήνυμα δεν αρκεί
    #          (προεπιλογή ως τις 4/12)
    #   clean  περιγραφή χωρίς τυποποιημένες φράσεις· για τα τμήματα τα θέματα που
    #          εξυπηρετούν· «καμία» μόνο όταν όλες αφορούν σαφώς άλλο θέμα
    #   dept_topics  όπως το plain, αλλά τα τμήματα με τα θέματα που εξυπηρετούν. Προεπιλογή από 4/12:
    #          στις 392 σωστές επιλογές 263 αντί για 238 και κόστος 0,186 αντί για 0,253,
    #          ίδια στις 150 και στο remove (17η μέτρηση)
    validator_text: str = "dept_topics"
    # Θέματα τμημάτων και σελίδων από το configs/validator/topics/<όνομα>.yaml, όπου ο Validator δείχνει θέματα:
    #   written_tap  το written_pages και επιπλέον η σελίδα «ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας», το «Τμήμα ΤΑΠ»
    #            και η «Μεταδημότευση αγάμου». Προεπιλογή από 18/12: στις 55 νέες ερωτήσεις τους σωστές 48 αντί
    #            για 31 (18 / 1), κανένα «κλέψιμο» στις 39 ελέγχου και εκτός, χωρίς ευθεία λάθος (30ή μέτρηση)
    #   written_pages  το written_pol και επιπλέον τρεις σελίδες: «Δήλωση Βλάβης ΔΕΥΑΗ», «Ηλεκτρονική Εξόφληση
    #            Λογαριασμού ΔΕΥΑΗ» και «Καταγγελία δολιοφθορών». Προεπιλογή από 10/12 ως 18/12: στις 44 νέες ερωτήσεις
    #            τους σωστές 36 αντί για 23 (13 / 0), ίδια απάντηση στις 31 ελέγχου και εκτός, χωρίς ευθεία λάθος
    #            (22η μέτρηση)
    #   written_deyah_tap  το written_pol και επιπλέον η ΔΕΥΑΗ, η σελίδα του ΤΑΠ και η «Δήλωση Βλάβης ΔΕΥΑΗ».
    #            Δεν έγινε προεπιλογή: στις 32 νέες ερωτήσεις τους σωστές 23 αντί για 20 (4 / 1, μόνο στη Βλάβη),
    #            και μία ευθεία λάθος επιλογή της σελίδας ΤΑΠ (21η μέτρηση)
    #   written_pol  το written και επιπλέον η Πολεοδομία. Προεπιλογή από 8/12 ως τις 10/12: στις 30 νέες ερωτήσεις της
    #            Πολεοδομίας σωστές 24 αντί για 17, μία αβέβαιη επιλογή της σε 34 ερωτήσεις άλλων υπηρεσιών,
    #            και ίδια απάντηση όπου δεν είναι υποψήφια (20ή μέτρηση)
    #   written  γραμμένα με το χέρι για το Ληξιαρχείο, το Δημοτολόγιο και το Μητρώο Αρρένων. Προεπιλογή από 6/12
    #            ως τις 8/12: στις 30 νέες ερωτήσεις τους σωστές 21 αντί για 14 (19η μέτρηση)
    #   auto     μόνο τα αυτόματα, από τα intents κάθε τμήματος (ως τις 6/12)
    validator_topics: str = "written_tap"
    # Prompts του Validator από το configs/validator/prompts/<όνομα>.yaml:
    #   final_outcome  προεπιλογή από 16/12: ο τελικός έλεγχος ρωτά «αν ο πολίτης ακολουθήσει την απάντηση, θα
    #              πάρει αυτό ακριβώς που ζητά;». «Όχι» σε 223 από τις 551 λάθος απαντήσεις αντί για 135, και σε 46
    #              από τις 551 σωστές αντί για 43 (27η μέτρηση). Οι άλλες ερωτήσεις ίδιες με το default
    #   default    ως τις 16/12
    validator_prompts: str = "final_outcome"
    # Prompts του Security από το configs/security/prompts/<όνομα>.yaml:
    #   claude_v2  προεπιλογή από 9/12: σωστές ετικέτες 132/138 αντί 126/138 (security, claude_edge_dev,
    #              claude_edge_test), ίδιες τελικές απαντήσεις σε όλη τη ροή (16/22 και στις δύο)
    #   default    ως τις 9/12
    security_prompts: str = "claude_v2"
    # Δικό του χρονικό όριο για τον Security (δευτερόλεπτα ανά αίτημα), όπως το security.timeout του yaml:
    # ~2× το πιο αργό κανονικό (17,7 s με αλλαγή μοντέλου σε GPU 8 GB, μέτρηση 14/12)
    security_timeout: int = 40
    # Κανόνες χειραγώγησης μόνο όταν το μοντέλο του Security δεν απαντά (security.fallback_rules)
    security_fallback_rules: bool = True
    # Ο Validator μαθαίνει ποια επιλογή θεωρεί πρώτη η αναζήτηση (BERT) και με τι βεβαιότητα.
    # Προεπιλογή από 27/11: σε 150 νέες ερωτήσεις 106 σωστές έναντι 94, ίδια λάθη (8η μέτρηση).
    validator_hint: bool = True
    # Το hint μόνο όταν το BERT είναι σίγουρο (confident· always: σε κάθε ερώτηση). Προεπιλογή από 2/12:
    # ίδιες σωστές στις 150, και «καμία» σε 86 αντί για 72 από τις 115 όταν λείπει η σωστή (15η μέτρηση).
    validator_hint_when: str = "confident"
    # Κουμπιά της «αβέβαιης» απάντησης: τόσα ακόμα, το καθένα η πιο πιθανή «αδελφή» της απάντησης,
    # αλλιώς η επόμενη του BERT. Προεπιλογή από 1/12: η σωστή στα κουμπιά σε 29 αντί για 25 από τις
    # 41 αβέβαιες λάθος, και σε 23 από τις 43 όταν λείπει από τις 5 του BERT (11η μέτρηση).
    validator_unsure_family: int = 1
    # Πότε η απάντηση του Validator δίνεται με «μάλλον» (validator.unsure). trust_bert_min, προεπιλογή από 18/12 με
    # απόφαση του χρήστη: με σίγουρο BERT που συμφωνεί, ευθεία από πιθανότητα 0,75 αντί για 0,9· 32 περιττά
    # «μάλλον» λιγότερα στις 283 νέες ερωτήσεις, με 1 νέα ευθεία λάθος (31η μέτρηση). strict: ως τις 18/12.
    validator_unsure: str = "trust_bert_min"
    # «Καμία» με πιθανότητα κάτω από αυτή: η πιο πιθανή επιλογή, ως «αβέβαιη», μόνο στο judge· το check_intent
    # (pipeline) δεν αλλάζει. Προεπιλογή από 14/12 με απόφαση του χρήστη (24η μέτρηση· None: ανενεργό).
    validator_none_below: float | None = 0.55
    threshold: float = 0.5      # πιθανότητα πάνω από την οποία ο Validator εγκρίνει
    timeout: int = 120          # δευτερόλεπτα ανά κλήση μοντέλου

    def model(self, role: str) -> str:
        return self.models[role]

    def url(self, role: str) -> str:
        return self.urls.get(role, OLLAMA_URL)


def load(profile: str | None = None, **overrides) -> Settings:
    profile = profile or os.environ.get("MA_PROFILE", "tev1")
    if profile not in PROFILES:
        raise ValueError(f"Άγνωστη ρύθμιση «{profile}». Υπάρχουν: {', '.join(PROFILES)}")
    models, urls = dict(PROFILES[profile]), {}
    for role in ROLES:
        if os.environ.get(f"MA_MODEL_{role.upper()}"):
            models[role] = os.environ[f"MA_MODEL_{role.upper()}"]
        if os.environ.get(f"MA_URL_{role.upper()}"):
            urls[role] = os.environ[f"MA_URL_{role.upper()}"].rstrip("/")
    s = Settings(profile=profile, models=models, urls=urls, rules=_flag("MA_RULES"),
                 split=_flag("MA_SPLIT"), reform=_flag("MA_REFORM"), final=_flag("MA_FINAL", default=False))
    for name, key in (("MA_SCOPE", "scope"), ("MA_DECISION_LANG", "decision_lang"),
                      ("MA_EMERGENCY", "emergency"), ("MA_SPLIT_LANGS", "split_langs"),
                      ("MA_VALIDATOR_MODE", "validator_mode"), ("MA_GREEKLISH", "greeklish"),
                      ("MA_PIPELINE_UNSURE", "pipeline_unsure"), ("MA_VALIDATOR_TEXT", "validator_text"),
                      ("MA_VALIDATOR_TOPICS", "validator_topics"), ("MA_VALIDATOR_UNSURE", "validator_unsure"),
                      ("MA_SECURITY_PROMPTS", "security_prompts"), ("MA_VALIDATOR_PROMPTS", "validator_prompts")):
        if os.environ.get(name):
            setattr(s, key, os.environ[name].strip().lower())
    if os.environ.get("MA_VALIDATOR_HINT"):
        s.validator_hint = _flag("MA_VALIDATOR_HINT")
    for k, v in overrides.items():
        if k == "models":                       # αλλάζει μόνο τους ρόλους που δίνονται
            s.models.update(v)
        else:
            setattr(s, k, v)
    for name, key, allowed in (("MA_SCOPE", "scope", ("before", "after")),
                               ("MA_DECISION_LANG", "decision_lang", ("el", "en")),
                               ("MA_EMERGENCY", "emergency", ("block", "answer")),
                               ("MA_SPLIT_LANGS", "split_langs", ("el", "all")),
                               ("MA_VALIDATOR_MODE", "validator_mode", ("fits", "choose")),
                               ("MA_GREEKLISH", "greeklish", ("raw", "greek")),
                               ("MA_PIPELINE_UNSURE", "pipeline_unsure", ("show", "hide")),
                               ("MA_VALIDATOR_TEXT", "validator_text", ("plain", "clean", "dept_topics")),
                               ("MA_VALIDATOR_TOPICS", "validator_topics",
                                ("written", "written_pol", "written_deyah_tap", "written_pages", "written_tap", "auto")),
                               ("MA_VALIDATOR_UNSURE", "validator_unsure",
                                ("trust_bert_min", "strict", "trust_bert", "off")),
                               ("MA_SECURITY_PROMPTS", "security_prompts", ("default", "claude_v2")),
                               ("MA_VALIDATOR_PROMPTS", "validator_prompts", ("default", "final_outcome"))):
        if getattr(s, key) not in allowed:
            raise ValueError(f"{name}: «{getattr(s, key)}»· γίνεται {' ή '.join(allowed)}")
    return s
