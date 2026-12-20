"""
Έλεγχοι του Validator (multiagent/validator.py) χωρίς Ollama: οι κανόνες για σίγουρο BERT, το «καμία» με χαμηλή
πιθανότητα (none_below), το hint, το κείμενο
των επιλογών και τα θέματα τμημάτων και σελίδων, η «αβέβαιη» απάντηση και το 3ο κουμπί, απαντήσεις που δεν διαβάζονται,
τα όρια των ρυθμίσεων, ο τελικός έλεγχος και ο Validator με LLM. Το μοντέλο είναι «δοσμένο» (ScriptedModel,
ScriptedLLM στο tests/support.py) ή αποτυγχάνει. Οι υπόλοιποι έλεγχοι του multi-agent είναι στο
tests/test_multiagent.py.

    venv/bin/python -m unittest discover -s tests -v          # όλοι οι έλεγχοι
    venv/bin/python tests/test_validator.py -v                # μόνο του Validator
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/: για το support, που βάζει και τη ρίζα

from support import CLEAR, EL, NO_OLLAMA, ROOT, ScriptedLLM, ScriptedModel, bert, run   # noqa: E402
from multiagent import build, config, llm, validator                                    # noqa: E402
from multiagent.state import Candidate, Classification                                  # noqa: E402


class ValidatorRules(unittest.TestCase):
    """Οι δύο κανόνες για σίγουρο BERT: switch_min και none_fallback (8η μέτρηση)."""
    PICK_B = {"pick": {"choice": "b", "probabilities": {"b": 0.6}}}
    NONE = {"pick": {"choice": "none", "probabilities": {"none": 0.9}}}
    bert = staticmethod(bert)

    @staticmethod
    def pick(answer: dict, cls: Classification, **rules):
        chosen, _step = validator.Validator(model=ScriptedModel(answer), final=False, **rules).check_intent("x", cls)
        return chosen.title if chosen else None

    def test_leaving_a_sure_bert_needs_enough_probability(self):
        self.assertEqual(self.pick(self.PICK_B, self.bert()), "Υπηρεσία b")
        self.assertEqual(self.pick(self.PICK_B, self.bert(), switch_min=0.8), "Υπηρεσία a")
        sure_b = {"pick": {"choice": "b", "probabilities": {"b": 0.85}}}
        self.assertEqual(self.pick(sure_b, self.bert(), switch_min=0.8), "Υπηρεσία b")

    def test_none_falls_back_to_a_sure_bert(self):
        self.assertIsNone(self.pick(self.NONE, self.bert()))
        self.assertEqual(self.pick(self.NONE, self.bert(), none_fallback=True), "Υπηρεσία a")

    def test_rules_do_nothing_when_bert_is_unsure(self):
        self.assertIsNone(self.pick(self.NONE, self.bert(False), none_fallback=True))
        self.assertEqual(self.pick(self.PICK_B, self.bert(False), switch_min=0.8), "Υπηρεσία b")


class ValidatorNoneBelow(unittest.TestCase):
    """validator.none_below (24η μέτρηση· 0.55 στην προεπιλογή από 14/12): «καμία» με πιθανότητα κάτω από το όριο →
    η επιλογή με τη μεγαλύτερη πιθανότητα, πάντα ως αβέβαιη, ό,τι κι αν λέει το BERT. Μόνο στο judge: το
    check_intent δίνει ό,τι και χωρίς none_below. Το pipeline, από 17/12, μόνο με «μάλλον» (test_multiagent, Unsure)."""
    SPLIT = {"pick": {"choice": "none", "probabilities": {"none": 0.55, "a": 0.15, "b": 0.3}}}
    SURE_NONE = {"pick": {"choice": "none", "probabilities": {"none": 0.7, "b": 0.3}}}
    LOW_PICK = {"pick": {"choice": "c", "probabilities": {"c": 0.47, "a": 0.39, "none": 0.14}}}   # κάτω από το 0,5
    bert = staticmethod(bert)

    @staticmethod
    def judge(answer: dict, cls: Classification, **settings):
        return validator.Validator(model=ScriptedModel(answer), final=False, **settings).judge("x", cls)

    def test_default_is_055_and_null_turns_it_off(self):
        for answer in (self.SPLIT, self.LOW_PICK):
            with self.subTest(answer=answer):
                v = self.judge(answer, self.bert())             # χωρίς none_below στον κατασκευαστή
                self.assertEqual((v.chosen, v.rule, v.unsure), (None, "", ""))
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA).validator.none_below, 0.55)      # προεπιλογή από 14/12
        self.assertEqual(validator.Validator.from_settings(config.load()).none_below, 0.55)   # και ο παλιός τρόπος
        self.assertIsNone(build.pipeline(overrides=NO_OLLAMA + ["validator.none_below=null"]).validator.none_below)
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA + ["validator.none_below=0.6"]).validator.none_below, 0.6)

    def test_check_intent_gives_what_it_gives_without_none_below(self):
        """Το check_intent (pipeline.unsure=hide, evaluate) δεν αλλάζει με το none_below, και μαζί με τους άλλους κανόνες."""
        def pick(answer, sure, **rules):
            agent = validator.Validator(model=ScriptedModel(answer), final=False, **rules)
            chosen, _step = agent.check_intent("x", self.bert(sure))
            return chosen.title if chosen else None
        for answer in (self.SPLIT, self.SURE_NONE, self.LOW_PICK, ValidatorRules.PICK_B, ValidatorRules.NONE):
            for sure in (True, False):
                for rules in ({}, {"none_fallback": True}, {"switch_min": 0.8}):
                    with self.subTest(answer=answer, sure_bert=sure, rules=rules):
                        self.assertEqual(pick(answer, sure, none_below=0.6, **rules), pick(answer, sure, **rules))
        agent = validator.Validator(model=ScriptedModel(self.SPLIT), final=False, none_below=0.6, none_fallback=True)
        self.assertEqual(agent.check_intent("x", self.bert())[0].title, "Υπηρεσία a")     # το none_fallback, όπως πριν
        self.assertEqual(agent.judge("x", self.bert()).chosen.title, "Υπηρεσία b")        # το judge: το none_below

    def test_low_none_gives_the_most_likely_option_as_unsure(self):
        for sure in (True, False):                          # και με σίγουρο BERT, αντίθετα με το none_fallback
            with self.subTest(sure_bert=sure):
                v = self.judge(self.SPLIT, self.bert(sure), none_below=0.6)
                self.assertEqual((v.chosen.title, v.pick, v.rule, v.p_none), ("Υπηρεσία b", "none", "none_below", 0.55))
                self.assertIn("0.55", v.unsure)
                self.assertEqual([c.title for c in v.others], ["Υπηρεσία a", "Υπηρεσία c"])
        chosen, step = validator.Validator(model=ScriptedModel(self.SPLIT), final=False,
                                           none_below=0.6).check_intent("x", self.bert())
        self.assertIsNone(chosen)                            # το pipeline δεν δείχνει «μάλλον»: μένει «καμία»
        self.assertIn("με «μάλλον» (judge, none_below): «Υπηρεσία b»", step.detail)

    def test_a_sure_none_stays_none(self):
        self.assertEqual((lambda v: (v.chosen, v.rule))(self.judge(self.SURE_NONE, self.bert(), none_below=0.6)),
                         (None, ""))
        self.assertIsNone(self.judge(self.SPLIT, self.bert(), none_below=0.55).chosen)    # ίσο με το όριο: μένει

    def test_a_pick_below_the_threshold_counts_as_none(self):
        v = self.judge(self.LOW_PICK, self.bert(), none_below=0.6)
        self.assertEqual((v.chosen.title, v.prob, v.rule), ("Υπηρεσία c", 0.47, "none_below"))
        self.assertTrue(v.unsure)

    def test_always_unsure_except_off(self):
        agree = {"pick": {"choice": "none", "probabilities": {"none": 0.45, "a": 0.4, "b": 0.15}}}
        self.assertTrue(self.judge(agree, self.bert(), none_below=0.6, unsure="trust_bert").unsure)   # όχι ευθεία
        v = self.judge(agree, self.bert(), none_below=0.6, unsure="off")
        self.assertEqual((v.chosen.title, v.unsure), ("Υπηρεσία a", ""))

    def test_ties_follow_bert_and_zero_probabilities_give_nothing(self):
        tie = {"pick": {"choice": "none", "probabilities": {"none": 0.4, "b": 0.3, "c": 0.3}}}
        self.assertEqual(self.judge(tie, self.bert(), none_below=0.6).chosen.title, "Υπηρεσία b")
        empty = {"pick": {"choice": "none", "probabilities": {"none": 0.5}}}           # οι άλλες λείπουν: 0
        self.assertIsNone(self.judge(empty, self.bert(), none_below=0.6).chosen)

    def test_runs_before_none_fallback(self):
        v = self.judge(self.SPLIT, self.bert(), none_below=0.6, none_fallback=True)
        self.assertEqual((v.chosen.title, v.rule), ("Υπηρεσία b", "none_below"))
        v = self.judge(self.SURE_NONE, self.bert(), none_below=0.6, none_fallback=True)    # 0,7: για το none_fallback
        self.assertEqual((v.chosen.title, v.rule), ("Υπηρεσία a", "none_fallback"))

    def test_not_with_one_option_or_an_explicit_department(self):
        a, b = bert().top[:2]
        one = Classification("κείμενο", "el", confidence=0.5, confident=False, candidates=[a], top=[a])
        self.assertIsNone(self.judge({"fits": {"noul": 0.4}}, one, none_below=0.9).chosen)
        dept = Candidate("i", 1.0, "dept", "Τμήμα")
        explicit = Classification("κείμενο", "el", confidence=1.0, confident=True, candidates=[dept, a], top=[a, b])
        split = {"pick": {"choice": "none", "probabilities": {"none": 0.55, "a": 0.4, "b": 0.05}}}
        v = self.judge(split, explicit, none_below=0.6)
        self.assertIsNone(v.chosen)
        self.assertIsNone(validator.Validator.most_likely(explicit, v.scores, v.p_none))   # ούτε στο tune
        v = self.judge(split, self.bert())
        self.assertEqual(validator.Validator.most_likely(self.bert(), v.scores, v.p_none)[1], 0.4)

    def test_tune_row_shows_the_most_likely_option_and_the_rule(self):
        from multiagent import evaluate, tune
        q = evaluate.questions("validator/_template")[0]               # ex1: βεβαίωση κατοικίας
        rows = {}
        for key, value in (("off", "null"), ("on", "0.6")):
            pipe = build.pipeline(overrides=NO_OLLAMA + [f"validator.none_below={value}"])
            pipe.validator.model = ScriptedModel(self.SPLIT)
            rows[key] = tune._validator(evaluate, pipe, q)
        off, on = rows["off"], rows["on"]
        self.assertTrue(off["outcome"].startswith("καμία"))
        self.assertEqual((off["rule"], off["chosen"], off["top_prob"]), ("", "", 0.3))
        self.assertIsInstance(off["top_right"], bool)
        self.assertIsInstance(off["top_family_ok"], bool)
        self.assertEqual((on["rule"], on["chosen"], on["top"], on["unsure_strict"]),
                         ("none_below", off["top"], off["top"], True))
        self.assertEqual(on["outcome"], "σωστή επιλογή" if on["top_right"] else "λάθος επιλογή")
        self.assertIn("rule", tune.FIELDS["validator"])


class ValidatorHint(unittest.TestCase):
    """validator.hint_when (15η μέτρηση): confident (προεπιλογή από 2/12), το hint μόνο όταν το BERT είναι
    σίγουρο· always, σε κάθε ερώτηση. Με αβέβαιο BERT η ερώτηση προς το μοντέλο είναι ίδια με την ερώτηση
    χωρίς hint."""
    PICK_A = {"pick": {"choice": "a", "probabilities": {"a": 0.95}}}
    bert = staticmethod(bert)

    def instructions(self, cls: Classification, **settings) -> str:
        model = ScriptedModel(self.PICK_A)
        validator.Validator(model=model, final=False, **settings).judge("x", cls)
        return model.seen["pick"]["instructions"]

    def test_confident_gives_the_hint_only_to_a_sure_bert(self):
        sure, unsure = self.bert(), self.bert(False)
        bare = self.instructions(sure, hint=False)
        always = {c.confident: self.instructions(c, hint=True) for c in (sure, unsure)}
        self.assertNotEqual(always[True], bare)
        self.assertTrue(always[True].startswith(bare) and "0.90" in always[True])
        self.assertTrue(always[False].startswith(bare) and "0.50" in always[False])
        self.assertEqual(self.instructions(sure, hint=True, hint_when="confident"), always[True])
        self.assertEqual(self.instructions(unsure, hint=True, hint_when="confident"), bare)
        self.assertEqual(self.instructions(sure, hint=False, hint_when="confident"), bare)

    def test_settings(self):
        self.assertEqual(validator.Validator(model=ScriptedModel({}), final=False).hint_when, "always")
        with self.assertRaises(ValueError):
            validator.Validator(model=ScriptedModel({}), final=False, hint_when="sometimes")
        agent = build.pipeline(overrides=NO_OLLAMA).validator          # προεπιλογή από 2/12
        self.assertEqual((agent.hint, agent.hint_when), (True, "confident"))
        self.assertEqual(agent.params()["hint_when"], "confident")
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA + ["validator.hint_when=always"]).validator.hint_when,
                         "always")
        for name in ("tev1-en-choose-gr-hint", "tev1-en-clean-hint"):    # μετρήθηκαν με hint σε κάθε ερώτηση
            with self.subTest(experiment=name):
                self.assertEqual(build.pipeline(name, overrides=NO_OLLAMA).validator.hint_when, "always")


class ValidatorText(unittest.TestCase):
    """validator.text=dept_topics (17η μέτρηση· προεπιλογή από 4/12): όπως το plain, αλλά τα τμήματα με τηλέφωνο
    γράφουν τα θέματα που εξυπηρετούν, όπως στο clean. Οι σελίδες υπηρεσιών (εκτός από όσες έχουν γραμμένα θέματα
    στο validator/topics) και το «καμία» μένουν όπως στο plain."""
    PAGE = Candidate("i1", 0.9, "link", "Υπηρεσία", url="https://x/1", description="Η αρχή της περιγραφής.",
                     topic="καθαρή περιγραφή")
    DEPT = Candidate("i2", 0.05, "phone", "Πολεοδομία", description="Τηλεφωνική επικοινωνία με το τμήμα «Πολεοδομία».",
                     topic="εξυπηρετεί τηλεφωνικά: παλαιοτητα 1955, θεωρηση γραμμων")

    def asked(self, text: str, top: list, topics: dict | None = None) -> ScriptedModel:
        model = ScriptedModel({"pick": {"choice": "a", "probabilities": {"a": 0.95}},
                               "fits": {"noul": 0.95}})
        cls = Classification("κείμενο", "el", confidence=0.9, confident=True, candidates=top[:1], top=top)
        validator.Validator(model=model, final=False, text=text, topics=topics).judge("x", cls)
        return model

    def test_dept_topics_changes_only_the_departments(self):
        plain, clean, topics = (self.asked(t, [self.PAGE, self.DEPT]).seen["pick"]["criteria"]
                                for t in ("plain", "clean", "dept_topics"))
        self.assertEqual(plain["b"], "Πολεοδομία: Τηλεφωνική επικοινωνία με το τμήμα «Πολεοδομία».")
        self.assertEqual(topics["b"], "Πολεοδομία: εξυπηρετεί τηλεφωνικά: παλαιοτητα 1955, θεωρηση γραμμων")
        self.assertEqual(topics["b"], clean["b"])
        self.assertEqual(topics["a"], "Υπηρεσία: Η αρχή της περιγραφής.")
        self.assertEqual((topics["a"], topics["none"]), (plain["a"], plain["none"]))
        self.assertNotEqual(clean["none"], plain["none"])              # το clean έχει αυστηρό «καμία»
        for text, about in (("plain", self.DEPT.description), ("dept_topics", self.DEPT.topic)):
            with self.subTest(fits=text):                               # μία μόνο επιλογή
                self.assertEqual(self.asked(text, [self.DEPT]).state["description"], about)

    def test_settings(self):
        with self.assertRaises(ValueError):
            validator.Validator(model=ScriptedModel({}), final=False, text="topics")
        self.assertEqual(validator.Validator(model=ScriptedModel({}), final=False).text, "plain")
        agent = build.pipeline(overrides=NO_OLLAMA).validator          # προεπιλογή από 4/12
        self.assertEqual((agent.text, agent.params()["text"]), ("dept_topics", "dept_topics"))
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA + ["validator.text=plain"]).validator.text, "plain")
        for name, text in (("tev1-en-choose-gr-hint", "plain"), ("tev1-en-clean-hint", "clean")):   # όπως μετρήθηκαν
            with self.subTest(experiment=name):
                self.assertEqual(build.pipeline(name, overrides=NO_OLLAMA).validator.text, text)

    def test_written_topics_change_only_the_listed_departments(self):
        """validator/topics=written (19η μέτρηση): ένα τμήμα της λίστας γράφει τα θέματά της όπου δείχνονται θέματα
        (dept_topics, clean). Τα άλλα τμήματα, οι σελίδες, το «καμία» και το plain μένουν ίδια."""
        registry = Candidate("i3", 0.04, "phone", "Ληξιαρχείο",
                             description="Τηλεφωνική επικοινωνία με το τμήμα «Ληξιαρχείο».",
                             topic="εξυπηρετεί τηλεφωνικά: ληξιαρχειο")
        written = {"Ληξιαρχείο": ["ραντεβού", "παλιά βιβλία"]}
        top = [self.PAGE, self.DEPT, registry]
        for text in ("dept_topics", "clean"):
            with self.subTest(text=text):
                auto = self.asked(text, top).seen["pick"]["criteria"]
                mine = self.asked(text, top, written).seen["pick"]["criteria"]
                self.assertEqual(auto["c"], "Ληξιαρχείο: εξυπηρετεί τηλεφωνικά: ληξιαρχειο")
                self.assertEqual(mine["c"], "Ληξιαρχείο: εξυπηρετεί τηλεφωνικά: ραντεβού, παλιά βιβλία")
                self.assertEqual({k: v for k, v in mine.items() if k != "c"}, {k: v for k, v in auto.items() if k != "c"})
        plain = self.asked("plain", top, written).seen["pick"]["criteria"]
        self.assertEqual(plain["c"], "Ληξιαρχείο: Τηλεφωνική επικοινωνία με το τμήμα «Ληξιαρχείο».")
        self.assertEqual(self.asked("dept_topics", [registry], written).state["description"],     # μία μόνο επιλογή
                         "εξυπηρετεί τηλεφωνικά: ραντεβού, παλιά βιβλία")

    def test_topics_settings(self):
        import csv
        agent = build.pipeline(overrides=NO_OLLAMA).validator          # written_tap, προεπιλογή από 18/12
        self.assertEqual(agent.topics, config.topics_of("written_tap"))
        pol = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pol"]).validator.topics   # τα τμήματα
        with open(ROOT / "mappings" / "departments.csv", encoding="utf-8") as f:
            names = {r["name"] for r in csv.DictReader(f)}
        self.assertEqual(set(pol), {"Ληξιαρχείο", "Δημοτολόγιο", "Μητρώο Αρρένων", "Πολεοδομία"})
        self.assertLessEqual(set(pol), names)                          # ίδια ονόματα με το departments.csv
        self.assertTrue(all(len(v) == 6 for v in pol.values()))
        self.assertEqual(agent.params()["topics"], agent.topics)
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA + ["validator/topics=auto"]).validator.topics, {})
        for name in ("tev1-en-clean", "tev1-en-clean-hint"):           # μετρήθηκαν με τα αυτόματα θέματα
            with self.subTest(experiment=name):
                self.assertEqual(build.pipeline(name, overrides=NO_OLLAMA).validator.topics, {})
        self.assertEqual(config.load().validator_topics, "written_tap")  # ο παλιός τρόπος, με την ίδια προεπιλογή
        self.assertEqual(validator.Validator.from_settings(config.load()).topics, agent.topics)
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "auto"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, {})
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "some"}), self.assertRaises(ValueError):
            config.load()
        for bad in ({"Ληξιαρχείο": "ραντεβού"}, {"Ληξιαρχείο": []}, {"Ληξιαρχείο": [" "]}):
            with self.subTest(topics=bad), self.assertRaises(ValueError):
                validator.Validator(model=ScriptedModel({}), final=False, topics=bad)

    def test_written_pol_adds_only_poleodomia(self):
        """validator/topics=written_pol (προεπιλογή από 8/12 ως 10/12· 20ή μέτρηση): τα θέματα του written για τα 3
        τμήματα αυτούσια, και επιπλέον 6 της Πολεοδομίας. Έτσι η επιστροφή στο written αλλάζει μόνο την Πολεοδομία."""
        import csv
        pol = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pol"]).validator.topics
        written = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written"]).validator.topics   # η επιστροφή
        self.assertNotIn("Πολεοδομία", written)
        self.assertEqual({k: v for k, v in pol.items() if k != "Πολεοδομία"}, written)
        self.assertEqual(len(pol["Πολεοδομία"]), 6)
        with open(ROOT / "mappings" / "departments.csv", encoding="utf-8") as f:
            self.assertLessEqual(set(pol), {r["name"] for r in csv.DictReader(f)})   # ίδια ονόματα με το departments.csv
        self.assertEqual(config.topics_of("written_pol"), pol)        # ο παλιός τρόπος διαβάζει το ίδιο αρχείο
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "written_pol"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, pol)
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "written"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, written)

    def test_page_topics_replace_the_description(self):
        """Θέματα για σελίδα (από 9/12· validator/topics=written_deyah_tap): όπου δείχνονται θέματα (dept_topics,
        clean), μια σελίδα της λίστας γράφει «αφορά: » και τα θέματα αντί για την περιγραφή της. Οι άλλες
        επιλογές, το «καμία», το plain και οι ρητές ερωτήσεις για τμήμα (kind dept) μένουν ίδια."""
        listed = {"Υπηρεσία": ["πρώτο θέμα", "δεύτερο θέμα"]}
        other = Candidate("i4", 0.03, "link", "Άλλη υπηρεσία", url="https://x/2", description="Άλλη περιγραφή.",
                          topic="άλλη καθαρή περιγραφή")
        top = [self.PAGE, self.DEPT, other]
        for text in ("dept_topics", "clean"):
            with self.subTest(text=text):
                before = self.asked(text, top).seen["pick"]["criteria"]
                after = self.asked(text, top, listed).seen["pick"]["criteria"]
                self.assertEqual(after["a"], "Υπηρεσία: αφορά: πρώτο θέμα, δεύτερο θέμα")
                self.assertEqual({k: v for k, v in after.items() if k != "a"}, {k: v for k, v in before.items() if k != "a"})
        self.assertEqual(self.asked("plain", top, listed).seen["pick"]["criteria"],
                         self.asked("plain", top).seen["pick"]["criteria"])
        self.assertEqual(self.asked("dept_topics", [self.PAGE], listed).state["description"],     # μία μόνο επιλογή
                         "αφορά: πρώτο θέμα, δεύτερο θέμα")
        contact = Candidate("i5", 0.9, "dept", "Υπηρεσία", description="Στοιχεία επικοινωνίας του τμήματος «Υπηρεσία».",
                            topic="στοιχεία επικοινωνίας του τμήματος «Υπηρεσία»")
        for text in ("plain", "clean", "dept_topics"):
            with self.subTest(dept=text):
                self.assertEqual(validator._text(contact, text, listed), validator._text(contact, text))

    def test_topics_keys_are_departments_or_pages(self):
        """Κάθε κλειδί κάθε αρχείου του configs/validator/topics/ είναι όνομα τμήματος (mappings/departments.csv)
        ή τίτλος σελίδας (data/heraklion_eservices.json, απ' όπου παίρνουν τον τίτλο τους οι επιλογές), όχι και τα
        δύο. Αλλιώς τα θέματα δεν φτάνουν ποτέ σε μια επιλογή."""
        import csv
        import json

        import connector
        import yaml
        with open(ROOT / "mappings" / "departments.csv", encoding="utf-8") as f:
            names = {r["name"] for r in csv.DictReader(f)}
        pages = {r["title"] for r in json.loads(connector.JSON_PATH.read_text(encoding="utf-8"))} - connector.EXCLUDED_TITLES
        files = sorted((ROOT / "configs" / "validator" / "topics").glob("*.yaml"))
        self.assertGreaterEqual(len(files), 4)
        for path in files:
            with self.subTest(file=path.name):
                keys = set(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
                self.assertLessEqual(keys, names | pages)
                self.assertFalse(keys & names & pages)

    def test_written_deyah_tap_adds_only_three_options(self):
        """validator/topics=written_deyah_tap (21η μέτρηση, δεν έγινε προεπιλογή): τα θέματα του written_pol αυτούσια,
        και επιπλέον της ΔΕΥΑΗ (τηλέφωνο), της σελίδας του ΤΑΠ και της «Δήλωσης Βλάβης ΔΕΥΑΗ». Έτσι μια σύγκριση με
        το written_pol αλλάζει μόνο αυτές τις 3 επιλογές. Το Τμήμα ΤΑΠ μένει με τα αυτόματα."""
        pol = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pol"]).validator.topics
        dt = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_deyah_tap"]).validator.topics
        added = {"ΔΕΥΑΗ — Δημοτική Επιχείρηση Ύδρευσης Αποχέτευσης": 6, "ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας": 6,
                 "Δήλωση Βλάβης ΔΕΥΑΗ": 3}
        self.assertEqual(set(dt) - set(pol), set(added))
        self.assertEqual({k: v for k, v in dt.items() if k in pol}, pol)
        self.assertEqual({k: len(dt[k]) for k in added}, added)
        self.assertNotIn("Τμήμα ΤΑΠ", dt)
        self.assertEqual(config.topics_of("written_deyah_tap"), dt)    # ο παλιός τρόπος διαβάζει το ίδιο αρχείο
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "written_deyah_tap"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, dt)

    def test_written_pages_adds_only_three_pages(self):
        """validator/topics=written_pages (προεπιλογή 10/12 ως 18/12· 22η μέτρηση): τα θέματα του written_pol αυτούσια,
        και επιπλέον τριών σελίδων. Έτσι η επιστροφή στο written_pol αλλάζει μόνο αυτές τις 3 σελίδες. Της «Δήλωσης
        Βλάβης ΔΕΥΑΗ» ίδια με το written_deyah_tap (21η μέτρηση· ο χρήστης αποφάσισε να κρατηθούν). Η ΔΕΥΑΗ (τηλέφωνο)
        μένει με τα αυτόματα θέματα."""
        pol = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pol"]).validator.topics  # η επιστροφή
        pages = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pages"]).validator.topics
        added = {"Δήλωση Βλάβης ΔΕΥΑΗ": 3, "Ηλεκτρονική Εξόφληση Λογαριασμού ΔΕΥΑΗ": 2, "Καταγγελία δολιοφθορών": 2}
        self.assertEqual(set(pages) - set(pol), set(added))
        self.assertEqual({k: v for k, v in pages.items() if k in pol}, pol)
        self.assertEqual({k: len(pages[k]) for k in added}, added)
        self.assertEqual(pages["Δήλωση Βλάβης ΔΕΥΑΗ"], config.topics_of("written_deyah_tap")["Δήλωση Βλάβης ΔΕΥΑΗ"])
        self.assertNotIn("ΔΕΥΑΗ — Δημοτική Επιχείρηση Ύδρευσης Αποχέτευσης", pages)
        self.assertEqual(config.topics_of("written_pages"), pages)    # ο παλιός τρόπος διαβάζει το ίδιο αρχείο
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "written_pages"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, pages)

    def test_written_tap_adds_only_three_options(self):
        """validator/topics=written_tap (προεπιλογή από 18/12· 30ή μέτρηση· ανάπτυξη 17/12): τα θέματα του written_pages
        αυτούσια, και επιπλέον της σελίδας ΤΑΠ, του Τμήματος ΤΑΠ και της «Μεταδημότευσης αγάμου». Έτσι η επιστροφή στο
        written_pages αλλάζει μόνο αυτές τις 3 επιλογές. Οι άλλες σελίδες μεταδημότευσης μένουν με την περιγραφή τους."""
        pages = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_pages"]).validator.topics  # η επιστροφή
        tap = build.pipeline(overrides=NO_OLLAMA + ["validator/topics=written_tap"]).validator.topics
        self.assertEqual(build.pipeline(overrides=NO_OLLAMA).validator.topics, tap)  # η προεπιλογή
        added = {"ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας": 6, "Τμήμα ΤΑΠ": 2, "Μεταδημότευση αγάμου": 2}
        self.assertEqual(set(tap) - set(pages), set(added))
        self.assertEqual({k: v for k, v in tap.items() if k in pages}, pages)
        self.assertEqual({k: len(tap[k]) for k in added}, added)
        self.assertFalse([k for k in tap if k.startswith("Μεταδημότευση") and k != "Μεταδημότευση αγάμου"])
        self.assertEqual(config.topics_of("written_tap"), tap)        # ο παλιός τρόπος διαβάζει το ίδιο αρχείο
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_TOPICS": "written_tap"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).topics, tap)


class ValidatorUnsure(unittest.TestCase):
    """«Αβέβαιη» απάντηση (judge, validator.unsure: strict · trust_bert · trust_bert_min · off). Το check_intent δεν αλλάζει·
    το pipeline καλεί το judge από 17/12 (pipeline.unsure=show)."""
    bert = staticmethod(bert)

    @staticmethod
    def answer(key: str, p: float) -> dict:
        return {"pick": {"choice": key, "probabilities": {key: p}}}

    @staticmethod
    def judge(answer: dict, cls: Classification, **settings):
        return validator.Validator(model=ScriptedModel(answer), final=False, **settings).judge("x", cls)

    def test_low_probability_with_a_sure_bert_depends_on_the_rule(self):
        self.assertEqual(self.judge(self.answer("a", 0.7), self.bert()).unsure,          # strict, της κλάσης
                         "πιθανότητα 0.70, κάτω από 0.90")
        self.assertEqual(self.judge(self.answer("a", 0.7), self.bert(), unsure="trust_bert").unsure, "")
        self.assertEqual(self.judge(self.answer("a", 0.95), self.bert()).unsure, "")

    def test_trust_bert_min_lowers_the_limit_only_for_a_sure_bert_that_agrees(self):
        rule = {"unsure": "trust_bert_min"}                                     # trust_min: 0.75
        self.assertEqual(self.judge(self.answer("a", 0.8), self.bert(), **rule).unsure, "")
        self.assertEqual(self.judge(self.answer("a", 0.7), self.bert(), **rule).unsure,
                         "πιθανότητα 0.70, κάτω από 0.75")
        self.assertEqual(self.judge(self.answer("a", 0.8), self.bert(False), **rule).unsure,
                         "πιθανότητα 0.80, κάτω από 0.90")
        self.assertEqual(self.judge(self.answer("c", 0.95), self.bert(), **rule).unsure,
                         "διαφωνεί με την 1η του BERT")
        self.assertEqual(self.judge(self.answer("a", 0.7), self.bert(), trust_min=0.6, **rule).unsure, "")
        agent = build.pipeline(overrides=["validator.unsure=trust_bert_min"]).validator
        self.assertEqual((agent.unsure, agent.unsure_below, agent.trust_min), ("trust_bert_min", 0.9, 0.75))

    def test_trust_bert_min_is_the_default_since_m31(self):
        """Προεπιλογή των ρυθμίσεων από 18/12, με απόφαση του χρήστη (31η μέτρηση), και στον παλιό τρόπο
        (MA_VALIDATOR_UNSURE). Η κλάση κρατά το strict, όπως και οι άλλες ρυθμίσεις της την αρχική τους τιμή."""
        agent = build.pipeline().validator
        self.assertEqual((agent.unsure, agent.trust_min), ("trust_bert_min", 0.75))
        self.assertEqual(config.load().validator_unsure, "trust_bert_min")
        self.assertEqual(validator.Validator.from_settings(config.load()).unsure, "trust_bert_min")
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_UNSURE": "strict"}):          # η επιστροφή
            self.assertEqual(validator.Validator.from_settings(config.load()).unsure, "strict")
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_UNSURE": "some"}), self.assertRaises(ValueError):
            config.load()
        self.assertEqual(build.pipeline(overrides=["validator.unsure=strict"]).validator.unsure, "strict")

    def test_low_probability_with_an_unsure_bert_is_unsure_in_every_rule(self):
        for rule in ("strict", "trust_bert", "trust_bert_min"):
            with self.subTest(rule=rule):
                self.assertTrue(self.judge(self.answer("a", 0.7), self.bert(False), unsure=rule).unsure)

    def test_disagreeing_with_bert_is_unsure_and_bert_first_is_among_the_others(self):
        v = self.judge(self.answer("c", 0.95), self.bert(), unsure="trust_bert")
        self.assertEqual((v.chosen.title, v.pick, v.unsure), ("Υπηρεσία c", "other", "διαφωνεί με την 1η του BERT"))
        self.assertEqual([c.title for c in v.others], ["Υπηρεσία a", "Υπηρεσία b"])
        self.assertEqual(len(self.judge(self.answer("c", 0.95), self.bert(), unsure_options=1).others), 1)

    def test_straight_answer_has_no_others(self):
        v = self.judge(self.answer("a", 0.95), self.bert())
        self.assertEqual((v.chosen.title, v.pick, v.prob, v.unsure, v.others), ("Υπηρεσία a", "first", 0.95, "", []))

    def test_none_is_no_answer(self):
        v = self.judge(ValidatorRules.NONE, self.bert())
        self.assertEqual((v.chosen, v.pick, v.unsure, v.others), (None, "none", "", []))

    def test_rules_that_keep_bert_first_leave_the_answer_unsure(self):
        v = self.judge(ValidatorRules.PICK_B, self.bert(), switch_min=0.8)
        self.assertEqual((v.chosen.title, v.pick, v.unsure), ("Υπηρεσία a", "other", "διαφωνεί με την 1η του BERT"))
        v = self.judge(ValidatorRules.NONE, self.bert(), none_fallback=True)
        self.assertEqual((v.chosen.title, v.pick), ("Υπηρεσία a", "none"))
        self.assertTrue(v.unsure)

    def test_off_is_always_straight(self):
        for off in ("off", False, None):                    # στο YAML το off διαβάζεται ως false
            with self.subTest(unsure=off):
                self.assertEqual(self.judge(self.answer("c", 0.6), self.bert(), unsure=off).unsure, "")
        self.assertEqual(build.pipeline(overrides=["validator.unsure=off"]).validator.unsure, "off")
        with self.assertRaises(ValueError):
            self.judge(self.answer("a", 0.7), self.bert(), unsure="sometimes")

    def test_failing_model_gives_a_straight_answer_like_the_bot(self):
        agent = validator.Validator(model=llm.FailingModel(), final=False)
        v = agent.judge("x", self.bert())
        self.assertEqual((v.chosen.title, v.pick, v.unsure), ("Υπηρεσία a", "", ""))

    def test_explicit_department_question_stays_straight(self):
        dept = Candidate("i", 1.0, "dept", "Τμήμα")
        cls = Classification("κείμενο", "el", confidence=1.0, confident=True, candidates=[dept], top=[dept])
        v = self.judge({"fits": {"noul": 0.6}}, cls)
        self.assertEqual((v.chosen.title, v.prob, v.unsure), ("Τμήμα", 0.6, ""))

    def test_check_intent_gives_what_it_gave_before(self):
        agent = validator.Validator(model=ScriptedModel(self.answer("a", 0.7)), final=False)
        chosen, step = agent.check_intent("x", self.bert())
        self.assertEqual(chosen.title, "Υπηρεσία a")
        self.assertIn("αβέβαιη: πιθανότητα 0.70", step.detail)

    def test_fixed_validator_can_be_unsure(self):
        agent = build.pipeline(overrides=["validator=fixed", "validator.pick=first", "validator.unsure=true"]).validator
        v = agent.judge("x", self.bert())
        self.assertEqual(v.chosen.title, "Υπηρεσία a")
        self.assertTrue(v.unsure)
        self.assertEqual([c.title for c in v.others], ["Υπηρεσία b", "Υπηρεσία c"])

    def test_the_pipeline_reply_changes_only_with_show(self):
        """Από 17/12 το pipeline δείχνει το «μάλλον» (pipeline.unsure=show· tests/test_multiagent.py, Unsure).
        Με pipeline.unsure=hide η απάντηση μένει όπως ως τις 16/12."""
        same = (CLEAR, "security=off", "validator=fixed", "validator.pick=first")
        hide = (*same, "pipeline.unsure=hide")
        self.assertEqual(run(*hide).text, run(*hide, "validator.unsure=true").text)
        self.assertNotEqual(run(*same).text, run(*same, "validator.unsure=true").text)

    # Όλη η απάντηση του decision model (9η μέτρηση)
    WHOLE = {"pick": {"choice": "a", "probabilities": {"a": 0.6, "b": 0.05, "c": 0.3, "none": 0.05},
                      "confidence": 0.4}}

    def test_the_whole_model_answer_is_kept(self):
        v = self.judge(self.WHOLE, self.bert())
        self.assertEqual([(c.title, p) for c, p in v.scores], [("Υπηρεσία a", 0.6), ("Υπηρεσία b", 0.05),
                                                                ("Υπηρεσία c", 0.3)])
        self.assertEqual((v.p_none, v.confidence), (0.05, 0.4))

    def test_others_can_follow_the_validator(self):
        bert_order = self.judge(self.WHOLE, self.bert())
        self.assertEqual([c.title for c in bert_order.others], ["Υπηρεσία b", "Υπηρεσία c"])
        own_order = self.judge(self.WHOLE, self.bert(), unsure_order="validator")
        self.assertEqual([c.title for c in own_order.others], ["Υπηρεσία c", "Υπηρεσία b"])
        with self.assertRaises(ValueError):
            self.judge(self.WHOLE, self.bert(), unsure_order="random")


class ValidatorAnswers(unittest.TestCase):
    """Απάντηση του μοντέλου που δεν διαβάζεται: ο Validator κάνει ό,τι το bot και δεν σηκώνει σφάλμα."""
    bert = staticmethod(bert)
    judge = staticmethod(ValidatorUnsure.judge)
    UNREADABLE = {
        "πιθανότητες σε λίστα": {"pick": {"choice": "a", "probabilities": [0.9]}},
        "confidence που δεν είναι αριθμός": {"pick": {"choice": "a", "probabilities": {"a": 0.9},
                                                      "confidence": "high"}},
        "επιλογή εκτός λίστας": {"pick": {"choice": "A", "probabilities": {"A": 0.95}}},
        "πιθανότητα πάνω από 1": {"pick": {"choice": "a", "probabilities": {"a": 1.7}}},
        "πιθανότητα που λείπει": {"pick": {"choice": "a", "probabilities": {"a": None}}},
        "χωρίς πιθανότητες": {"pick": {"choice": "a"}},
        "απάντηση σε λίστα": [1, 2],
    }

    def test_unreadable_answer_is_like_the_bot(self):
        for name, answer in self.UNREADABLE.items():
            with self.subTest(name):
                v = self.judge(answer, self.bert())                 # σίγουρο BERT: η 1η του, ευθεία
                self.assertEqual((v.chosen.title, v.pick, v.unsure), ("Υπηρεσία a", "", ""))
                self.assertIn("το μοντέλο δεν απάντησε", v.step.detail)
                self.assertIsNone(self.judge(answer, self.bert(False)).chosen)     # αβέβαιο BERT: καμία

    def test_unreadable_answer_about_one_service(self):
        dept = Candidate("i", 1.0, "dept", "Τμήμα")
        cls = Classification("κείμενο", "el", confidence=1.0, confident=True, candidates=[dept], top=[dept])
        for answer in ({"fits": {"noul": 0.8, "confidence": "high"}}, {"fits": {"noul": "ναι"}}, {"fits": {}}):
            with self.subTest(answer=answer):
                v = self.judge(answer, cls)
                self.assertEqual((v.chosen.title, v.pick), ("Τμήμα", ""))

    def test_a_readable_answer_is_read_as_before(self):
        v = self.judge({"pick": {"choice": "b", "probabilities": {"b": 0.8, "zz": "?"}, "confidence": 0.5}},
                       self.bert())                              # ό,τι δεν είναι επιλογή αγνοείται
        self.assertEqual((v.chosen.title, v.pick, v.prob, v.confidence), ("Υπηρεσία b", "other", 0.8, 0.5))

    def test_any_number_of_candidates(self):
        def bert(n: int) -> Classification:
            top = [Candidate(f"i{k}", 0.9, "link", f"Υπηρεσία {k}", url=f"https://x/{k}") for k in range(1, n + 1)]
            return Classification("κείμενο", "el", confidence=0.5, confident=False, candidates=top[:3], top=top)
        model = ScriptedModel({"pick": {"choice": "j", "probabilities": {"j": 0.8}}})
        v = validator.Validator(model=model, final=False).judge("x", bert(10))         # π.χ. οι 10 πρώτες
        self.assertEqual(list(model.seen["pick"]["criteria"]), list("abcdefghij") + ["none"])
        self.assertEqual((v.chosen.title, len(v.scores)), ("Υπηρεσία 10", 10))
        with self.assertRaises(ValueError):
            validator.Validator(model=model, final=False).judge("x", bert(27))


class ValidatorSettings(unittest.TestCase):
    """Μια ρύθμιση-αριθμός εκτός ορίων σταματά την εκτέλεση, όπως και μια λέξη που δεν υπάρχει."""

    def test_numbers_out_of_range_stop(self):
        for bad in ({"threshold": 1.2}, {"threshold": "high"}, {"unsure_below": 1.5}, {"switch_min": -0.1},
                    {"trust_min": 1.2}, {"trust_min": -0.1},
                    {"none_below": 1.2}, {"none_below": -0.1}, {"unsure_options": -1}, {"unsure_options": 1.5}):
            with self.subTest(**bad), self.assertRaises(ValueError):
                validator.Validator(model=ScriptedModel({}), final=False, **bad)
        with self.assertRaises(Exception):
            build.pipeline(overrides=["validator.threshold=1.2"])

    def test_the_edges_are_allowed(self):
        agent = validator.Validator(model=ScriptedModel({}), final=False, threshold=0, unsure_below=1,
                                    switch_min=1, unsure_options=0, trust_min=0)
        self.assertEqual((agent.threshold, agent.unsure_below, agent.switch_min, agent.unsure_options, agent.trust_min),
                         (0.0, 1.0, 1.0, 0, 0.0))


class ValidatorFamily(unittest.TestCase):
    """3ο κουμπί στην «αβέβαιη» απάντηση (validator.unsure_family, 11η μέτρηση): η πιο πιθανή «αδελφή» της
    απάντησης, αλλιώς η επόμενη του BERT. Οικογένειες και προορισμοί δοσμένοι, χωρίς τους πίνακες του bot."""
    # Οικογένεια g: a, x, d, b (με αυτή τη σειρά στο αρχείο)· οικογένεια h: c, y, x. Το e δεν έχει οικογένεια.
    GROUPS = {"of": {"ia": ["g"], "ix": ["g", "h"], "id": ["g"], "ib": ["g"], "ic": ["h"], "iy": ["h"]},
              "members": {"g": ["ia", "ix", "id", "ib"], "h": ["ic", "iy", "ix"]}}

    @staticmethod
    def cand(name: str, url: str = "") -> Candidate:
        return Candidate(f"i{name}", 0.0, "link", f"Υπηρεσία {name}", url=url or f"https://x/{name}")

    def cls(self) -> Classification:
        top = [self.cand(n) for n in "abcde"]           # οι 5 του BERT, με πιθανότητες 0.4 έως 0.05
        return Classification("κείμενο", "el", intents=[(c.intent, p) for c, p in zip(top, (.4, .2, .15, .1, .05))],
                              confidence=0.5, confident=False, candidates=top[:3], top=top)

    def setUp(self):
        for p in (mock.patch.object(validator, "_groups", return_value=self.GROUPS),
                  mock.patch.object(validator, "_as_candidate", side_effect=lambda i, s: self.cand(i[1:]))):
            p.start()
            self.addCleanup(p.stop)

    def buttons(self, chosen: str, **settings) -> list:
        agent = validator.Validator(model=ScriptedModel({}), final=False, **settings)
        cls = self.cls()
        return [c.title[-1] for c in agent.alternatives(cls, next(c for c in cls.top if c.title.endswith(chosen)))]

    def test_off_by_default(self):
        self.assertEqual(self.buttons("a"), ["b", "c"])

    def test_siblings_in_the_top5_come_first_by_probability(self):
        # αδελφές του a: b (0.2) και d (0.1) στις 5 του BERT, μετά η x του αρχείου· το b είναι ήδη κουμπί
        self.assertEqual(self.buttons("a", unsure_family=1), ["b", "c", "d"])

    def test_then_the_order_of_the_file(self):
        # αδελφές του c: y και x, καμία στις 5 του BERT
        self.assertEqual(self.buttons("c", unsure_family=1), ["a", "b", "y"])
        self.assertEqual(self.buttons("c", unsure_family=2), ["a", "b", "y", "x"])

    def test_siblings_already_shown_are_skipped(self):
        # αδελφές του d: a, b (ήδη κουμπιά) και x
        self.assertEqual(self.buttons("d", unsure_family=1), ["a", "b", "x"])

    def test_without_a_sibling_the_next_of_bert(self):
        self.assertEqual(self.buttons("e", unsure_family=1), ["a", "b", "c"])

    def test_never_the_same_place_as_the_answer(self):
        same = lambda i, s: self.cand(i[1:], url="https://x/c" if i == "iy" else "")    # η y δείχνει στη σελίδα του c
        with mock.patch.object(validator, "_as_candidate", side_effect=same):
            self.assertEqual(self.buttons("c", unsure_family=1), ["a", "b", "x"])

    def test_only_an_unsure_answer_gets_buttons(self):
        cls = self.cls()
        unsure = {"pick": {"choice": "c", "probabilities": {"c": 0.95}}}      # διαφωνεί με την 1η του BERT
        v = validator.Validator(model=ScriptedModel(unsure), final=False, unsure_family=1).judge("x", cls)
        self.assertEqual([c.title[-1] for c in v.others], ["a", "b", "y"])
        straight = {"pick": {"choice": "a", "probabilities": {"a": 0.97}}}
        self.assertEqual(validator.Validator(model=ScriptedModel(straight), final=False,
                                             unsure_family=1).judge("x", cls).others, [])

    def test_the_setting_is_checked(self):
        for bad in (-1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validator.Validator(model=ScriptedModel({}), final=False, unsure_family=bad)
        self.assertEqual(build.pipeline(overrides=["validator.unsure_family=1"]).validator.unsure_family, 1)


class ValidatorFinal(unittest.TestCase):
    """Ο τελικός έλεγχος (check_final): απαντά το κείμενο στο αίτημα;"""

    @staticmethod
    def check(answer):
        agent = validator.Validator(model=llm.FailingModel(), final_model=ScriptedModel(answer))
        return agent.check_final("x", "απάντηση")

    def test_yes_and_no(self):
        self.assertTrue(self.check({"answers": {"noul": 0.9}})[0])
        ok, step = self.check({"answers": {"noul": 0.2}})
        self.assertFalse(ok)
        self.assertIn("0.20", step.detail)

    def test_unreadable_answer_lets_the_reply_go(self):
        for answer in ({"answers": {}}, {"answers": {"noul": 1.7}}, {"answers": {"noul": "όχι"}}, [0]):
            with self.subTest(answer=answer):
                ok, step = self.check(answer)
                self.assertTrue(ok)
                self.assertIn("το μοντέλο δεν απάντησε", step.detail)

    def test_a_no_adds_a_note_to_the_reply(self):
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off", "validator.final=true"])
        pipe.validator.final_model = ScriptedModel({"answers": {"noul": 0.1}})
        r = pipe.run(CLEAR)
        self.assertEqual((r.segments[0].status, r.segments[0].final_ok), ("answered", False))
        self.assertIn(EL["final_note"], r.text)
        pipe.validator.final_model = ScriptedModel({"answers": {"noul": 0.9}})
        self.assertNotIn(EL["final_note"], pipe.run(CLEAR).text)

    def test_off_by_default_since_m32(self):
        """Κλειστός στις ρυθμίσεις από 20/12, με απόφαση του χρήστη (32η μέτρηση), και στον παλιό τρόπο
        (MA_FINAL). Η κλάση κρατά το final=True, όπως και οι άλλες ρυθμίσεις της την αρχική τους τιμή.
        Τα πειράματα (configs/experiment/) κρατούν τον έλεγχο ανοιχτό, όπως μετρήθηκαν."""
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off"])
        self.assertFalse(pipe.validator.final_on)
        pipe.validator.final_model = ScriptedModel({"answers": {"noul": 0.1}})          # θα έλεγε «όχι»
        r = pipe.run(CLEAR)
        self.assertEqual((r.segments[0].status, r.segments[0].final_ok), ("answered", None))
        self.assertNotIn(EL["final_note"], r.text)
        self.assertNotIn("validator.final", [f"{s.agent}.{s.action}" for s in r.trace])
        self.assertTrue(build.pipeline(overrides=["validator.final=true"]).validator.final_on)   # η επιστροφή
        for name in sorted(p.stem for p in (ROOT / "configs" / "experiment").glob("*.yaml")):
            with self.subTest(experiment=name):
                self.assertTrue(build.pipeline(name).validator.final_on)
        self.assertFalse(config.load().final)
        self.assertFalse(validator.Validator.from_settings(config.load()).final_on)
        with mock.patch.dict("os.environ", {"MA_FINAL": "1"}):                             # η επιστροφή
            self.assertTrue(validator.Validator.from_settings(config.load()).final_on)
        with mock.patch.dict("os.environ", {"MA_FINAL": "0"}):
            self.assertFalse(config.load().final)
        self.assertTrue(validator.Validator(model=ScriptedModel({}), final_model=ScriptedModel({})).final_on)

    def test_tune_shows_the_reply_kept_in_the_set(self):
        """Σετ με στήλη reply (από 15/12): ο έλεγχος βλέπει αυτό το κείμενο, χωρίς τους πίνακες του bot."""
        from multiagent import evaluate, tune
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off"])
        pipe.validator.final_model = model = ScriptedModel({"answers": {"noul": 0.1}})
        q = {"id": "t_no", "text": CLEAR, "type": "service", "expect": "no", "service": "οποιαδήποτε",
             "reply": "Κείμενο από το σετ"}
        with mock.patch.object(pipe.classifier, "answer", side_effect=AssertionError("χωρίς τους πίνακες")):
            row = tune._final(evaluate, pipe, q)
        self.assertEqual(model.state, {"citizen_message": CLEAR, "reply": "Κείμενο από το σετ"})
        self.assertEqual((row["got"], row["right"], row["outcome"]), ("no", True, "σωστό"))

    def test_tune_without_a_reply_builds_it_from_the_tables(self):
        """Σετ χωρίς στήλη reply (π.χ. της 26ης μέτρησης): το κείμενο το φτιάχνουν οι πίνακες του bot."""
        from multiagent import classifier as K
        from multiagent import evaluate, tune
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off"])
        pipe.validator.final_model = model = ScriptedModel({"answers": {"noul": 0.2}})
        q = {"id": "t_yes", "text": CLEAR, "type": "service", "expect": "yes", "service": "βεβαιωση_κατοικιας"}
        row = tune._final(evaluate, pipe, q)
        reply = pipe.classifier.answer(K._candidate("βεβαιωση_κατοικιας", 1.0), pipe.classifier.classify(CLEAR))
        self.assertEqual(model.state["reply"], reply[:1500])
        self.assertEqual((row["got"], row["right"], row["outcome"]), ("no", False, "«όχι» σε σωστή απάντηση"))

    def test_prompt_variants_change_only_the_final_question(self):
        """Οι εκδοχές validator/prompts=final_* (15–16/12) αλλάζουν μόνο την ερώτηση του τελικού ελέγχου."""
        base = build.pipeline(overrides=NO_OLLAMA + ["validator/prompts=default"]).validator.prompts
        for name in ("final_exact", "final_steps", "final_outcome", "final_dept", "final_exact_dept",
                     "final_report", "final_report_q", "final_page_q"):
            with self.subTest(name=name):
                p = build.pipeline(overrides=NO_OLLAMA + [f"validator/prompts={name}"]).validator.prompts
                for lang in ("en", "el"):
                    self.assertNotEqual(p[lang]["answers"], base[lang]["answers"])
                    self.assertEqual(set(p[lang]["answers"]["criteria"]), {"true", "false"})
                    self.assertEqual({k: v for k, v in p[lang].items() if k != "answers"},
                                     {k: v for k, v in base[lang].items() if k != "answers"})
                self.assertEqual(p["llm"], base["llm"])

    DEYAH = ("Η αρμόδια υπηρεσία του Δήμου είναι:\n«Δήλωση Βλάβης ΔΕΥΑΗ»\n\n"
             "https://eservices.heraklion.gr/e-services/deyah/deyah-blabi.html")
    ROAD = ("Η αρμόδια υπηρεσία του Δήμου είναι:\n«Αίτηση για βλάβη στο οδόστρωμα»\n\n"
            "https://eservices.heraklion.gr/e-services/technical-services/aitisi-gia-blabi-sto-odostroma.html")
    DEPT = "Το αίτημα αυτό δεν γίνεται ηλεκτρονικά.\n\nΑρμόδιο: Ληξιαρχείο\nhttps://www.heraklion.gr/citizen/contacts/thlefwna-yphresiwn.html"

    def test_final_page_gives_the_page_description(self):
        """validator.final_page=true (16/12): σε απάντηση με σελίδα της βάσης, ο τελικός έλεγχος βλέπει ό,τι
        και η κύρια απόφαση: τα θέματα του validator.topics (Δήλωση Βλάβης ΔΕΥΑΗ), αλλιώς την περιγραφή."""
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off", "validator.final_page=true"])
        pipe.validator.final_model = model = ScriptedModel({"answers": {"noul": 0.9}})
        ok, step = pipe.validator.check_final("βούλωσε το φρεάτιο στη γειτονιά", self.DEYAH)
        self.assertTrue(ok)
        self.assertEqual(set(model.state), {"citizen_message", "reply", "service_description"})
        self.assertTrue(model.state["service_description"].startswith("Δήλωση Βλάβης ΔΕΥΑΗ: αφορά: "))
        self.assertIn("βουλωμένα φρεάτια", model.state["service_description"])
        self.assertIn("με την περιγραφή της «Δήλωση Βλάβης ΔΕΥΑΗ»", step.detail)
        pipe.validator.check_final("λακκούβα στον δρόμο", self.ROAD)
        self.assertRegex(model.state["service_description"], r"^Αίτηση για βλάβη στο οδόστρωμα: .*οδόστρωμα")
        for reply in (self.DEPT, "Απάντηση χωρίς διεύθυνση"):      # τμήμα, ή διεύθυνση εκτός βάσης: όπως πριν
            with self.subTest(reply=reply[:20]):
                ok, step = pipe.validator.check_final("x", reply)
                self.assertEqual(model.state, {"citizen_message": "x", "reply": reply})
                self.assertNotIn("περιγραφή", step.detail)

    def test_final_page_is_off_by_default(self):
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off"])
        self.assertFalse(pipe.validator.final_page)
        self.assertFalse(pipe.validator.params()["final_page"])
        pipe.validator.final_model = model = ScriptedModel({"answers": {"noul": 0.9}})
        pipe.validator.check_final("x", self.DEYAH)
        self.assertEqual(model.state, {"citizen_message": "x", "reply": self.DEYAH})
        with mock.patch.object(validator, "_page_in", side_effect=AssertionError("χωρίς αναζήτηση σελίδας")):
            pipe.validator.check_final("x", self.DEYAH)

    def test_final_page_reaches_the_llm_path(self):
        pipe = build.pipeline(overrides=NO_OLLAMA + ["security=off", "validator.final_page=true"])
        pipe.validator.final_model = ScriptedLLM({"answers": False, "reason": "άλλο θέμα"})
        with mock.patch.object(ScriptedLLM, "chat_json", autospec=True,
                               return_value=({"answers": False, "reason": "άλλο θέμα"}, 0.0)) as chat:
            ok, _step = pipe.validator.check_final("x", self.DEYAH)
        self.assertFalse(ok)
        self.assertIn("Η υπηρεσία της απάντησης: Δήλωση Βλάβης ΔΕΥΑΗ: αφορά: ", chat.call_args.args[2])

    def test_final_outcome_is_the_default(self):
        """Από 16/12 (27η μέτρηση) ο τελικός έλεγχος ρωτά με το final_outcome, και με τον παλιό τρόπο (MA_*).
        Οι μετρήσεις του configs/experiment/ μένουν με την ερώτηση που μετρήθηκαν: validator/prompts=default."""
        def prompts(*over):
            return build.pipeline(overrides=NO_OLLAMA + list(over)).validator.prompts
        new, old = prompts(), prompts("validator/prompts=default")
        self.assertEqual(new, prompts("validator/prompts=final_outcome"))
        self.assertIn("will they get exactly what they ask for", new["en"]["answers"]["question"])
        self.assertIn("answer what the citizen asks", old["en"]["answers"]["question"])
        self.assertEqual(config.load().validator_prompts, "final_outcome")
        self.assertEqual(validator.Validator.from_settings(config.load()).prompts, new)
        self.assertEqual(validator.Validator(model=ScriptedModel({}), final=False).prompts, new)
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_PROMPTS": "default"}):
            self.assertEqual(validator.Validator.from_settings(config.load()).prompts, old)
        with mock.patch.dict("os.environ", {"MA_VALIDATOR_PROMPTS": "v99"}), self.assertRaises(ValueError):
            config.load()
        for name in build.experiments():
            with self.subTest(experiment=name):
                self.assertEqual(build.pipeline(name, overrides=NO_OLLAMA).validator.prompts, old)

    def test_final_sets_have_one_row_per_id(self):
        """Τα σετ του τελικού ελέγχου: μοναδικά id, «<of>_yes» και «<of>_no». Το tune κρατά μία γραμμή ανά id,
        και με διπλά id η 27η μέτρηση είχε τρέξει μόνο 646 από τις 1.102 γραμμές."""
        import csv
        files = sorted((ROOT / "multiagent" / "sets" / "final").glob("*.csv"))
        self.assertGreaterEqual(len(files), 4)
        for path in files:
            with self.subTest(set=path.stem), open(path, encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len({r["id"] for r in rows}), len(rows))
                self.assertTrue(all(r["id"] == f"{r['of']}_{r['expect']}" for r in rows))


class ValidatorLLM(unittest.TestCase):
    """Ο Validator με LLM αντί για decision model (π.χ. experiment=qwen4b): αριθμός επιλογής
    και απόδειξη με τις λέξεις του πολίτη."""
    bert = staticmethod(bert)

    def judge(self, answer, confident: bool = True):
        return validator.Validator(model=ScriptedLLM(answer), final=False).judge(CLEAR, self.bert(confident))

    def test_a_choice_with_the_citizens_words(self):
        v = self.judge({"choice": 2, "evidence": "βεβαίωση κατοικίας"})
        self.assertEqual((v.chosen.title, v.pick, v.unsure), ("Υπηρεσία b", "other", "διαφωνεί με την 1η του BERT"))

    def test_words_that_are_not_the_citizens_are_rejected(self):
        v = self.judge({"choice": 1, "evidence": "άδεια οικοδομής"})
        self.assertEqual((v.chosen, v.pick), (None, "none"))
        self.assertIn("οι λέξεις δεν είναι του πολίτη", v.step.detail)

    def test_zero_is_none(self):
        self.assertEqual(self.judge({"choice": 0, "evidence": ""}).pick, "none")

    def test_unreadable_answer_is_like_the_bot(self):
        for answer in ([2], {"choice": 7, "evidence": "βεβαίωση"}, {"choice": "2", "evidence": "βεβαίωση"},
                       {"evidence": "βεβαίωση"}):
            with self.subTest(answer=answer):
                v = self.judge(answer)
                self.assertEqual((v.chosen.title, v.pick), ("Υπηρεσία a", ""))
        v = validator.Validator(model=llm.FailingModel(decision=False), final=False).judge(CLEAR, self.bert())
        self.assertEqual((v.chosen.title, v.pick), ("Υπηρεσία a", ""))

    def test_final_check(self):
        agent = validator.Validator(model=llm.FailingModel(decision=False),
                                    final_model=ScriptedLLM({"answers": False, "reason": "άλλο θέμα"}))
        ok, step = agent.check_final(CLEAR, "απάντηση")
        self.assertFalse(ok)
        self.assertIn("δεν απαντά στο αίτημα: άλλο θέμα", step.detail)
        for answer in (["όχι"], {"answers": "false", "reason": ""}):
            with self.subTest(answer=answer):
                agent.final_model = ScriptedLLM(answer)
                self.assertTrue(agent.check_final(CLEAR, "απάντηση")[0])


if __name__ == "__main__":
    unittest.main()
