"""
Έλεγχοι του Reform agent (multiagent/reform.py, case 1) χωρίς Ollama. Το μοντέλο είναι «δοσμένο»
(ScriptedLLM στο tests/support.py) ή αποτυγχάνει. Ως τις 7/12 η αναδιατύπωση ήταν μέρος του Welcome.

    venv/bin/python -m unittest discover -s tests -v          # όλοι οι έλεγχοι
    venv/bin/python tests/test_reform.py -v                   # μόνο του Reform
"""
from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/: για το support, που βάζει και τη ρίζα

from support import NO_OLLAMA, ScriptedLLM                   # noqa: E402
from multiagent import build, llm, reform, tune                       # noqa: E402


class ReformAgent(unittest.TestCase):
    """Ο Reform είναι δικός του agent, με δικές του ρυθμίσεις και δικό του μοντέλο."""

    def test_reform_is_its_own_agent(self):
        p = build.pipeline()
        self.assertIsInstance(p.reform, reform.Reform)
        self.assertTrue(p.reform.enabled)
        self.assertFalse(hasattr(p.welcome, "reform"))
        self.assertEqual(p.reform.model.name, "qwen3:4b")

    def test_reform_can_be_turned_off(self):
        p = build.pipeline(overrides=["reform=off"])
        self.assertFalse(p.reform.enabled)
        self.assertNotIn("reform=", p.describe())
        with mock.patch.object(p.reform, "rewrite", side_effect=AssertionError("δεν πρέπει να κληθεί")):
            p.run("κάτι εντελώς ασαφές χωρίς νόημα")

    def test_reform_model_comes_from_its_own_config(self):
        p = build.pipeline(overrides=["model@reform.model=qwen3_14b"])
        self.assertEqual(p.reform.model.name, "qwen3:14b")
        self.assertEqual(p.welcome.split_model.name, "qwen3:4b")


class Rewrite(unittest.TestCase):
    """Ποιες διατυπώσεις γίνονται δεκτές: οι ίδιοι έλεγχοι με τον παλιό Welcome.reform."""

    def test_accepts_a_greek_sentence(self):
        agent = reform.Reform(model=ScriptedLLM({"rewritten": "Θέλω πιστοποιητικό γέννησης."}))
        new, step = agent.rewrite("thelw pistopoiitiko gennisis")
        self.assertEqual(new, "Θέλω πιστοποιητικό γέννησης.")
        self.assertEqual((step.agent, step.action), ("reform", "rewrite"))

    def test_rejects_what_the_old_welcome_rejected(self):
        for answer, why in ((" θέλω  βεβαίωση  κατοικίας ", "ίδιο με το αίτημα"), ("certificate please", "όχι ελληνικά"),
                            ("τηλέφωνο 2813409000", "αριθμός"), ("βεβαίωση", "1 λέξεις")):
            with self.subTest(answer=answer):
                agent = reform.Reform(model=ScriptedLLM({"rewritten": answer}))
                new, step = agent.rewrite("θέλω βεβαίωση κατοικίας")
                self.assertIsNone(new)
                self.assertIn(f"απορρίφθηκε ({why})", step.detail)

    def test_broken_json_is_a_rejection_not_a_failure(self):
        class BrokenJSON(ScriptedLLM):
            def chat_json(self, *args, **kwargs):
                try:
                    json.loads('{"rewritten": "κομμένο')
                except ValueError as cause:
                    raise llm.ModelError(f"scripted: {cause}") from cause
        new, step = reform.Reform(model=BrokenJSON({})).rewrite("κάτι ασαφές")
        self.assertIsNone(new)
        self.assertIn("απορρίφθηκε (χαλασμένο JSON)", step.detail)
        self.assertNotIn("το μοντέλο δεν απάντησε", step.detail)

    def test_a_failing_model_gives_no_rewrite(self):
        new, step = build.pipeline(overrides=NO_OLLAMA).reform.rewrite("κάτι ασαφές")
        self.assertIsNone(new)
        self.assertIn("το μοντέλο δεν απάντησε", step.detail)


class Measurement(unittest.TestCase):
    """multiagent.tune για τον Reform: εκτός από το outcome, αν η σωστή είναι η 1η του BERT πριν και μετά."""

    E = types.SimpleNamespace(targets_of=lambda q: ["σωστή"])

    @staticmethod
    def bert(top, sure=False):
        """Ένα «δοσμένο» αποτέλεσμα του BERT με αυτή τη σειρά υπηρεσιών."""
        return types.SimpleNamespace(confident=sure, error=None, top=top, candidates=top[:1] if sure else top,
                                     intents=[(top[0], 0.9 if sure else 0.4)], confidence=0.9 if sure else 0.4)

    def row(self, before, after, rewrite="Θέλω πιστοποιητικό γέννησης."):
        pipe = build.pipeline(overrides=NO_OLLAMA)
        pipe.reform = reform.Reform(model=ScriptedLLM({"rewritten": rewrite}))
        answers = iter([before, after])
        with mock.patch.object(pipe.classifier, "classify", side_effect=lambda text: next(answers)), \
             mock.patch.object(tune, "_hit", side_effect=lambda E, pipe, c, cls, targets: c == "σωστή"):
            return tune._reform(self.E, pipe, {"id": "x", "text": "thelw pistopoiitiko"})

    def test_unsure_but_the_right_one_is_now_first(self):
        r = self.row(self.bert(["λάθος", "σωστή"]), self.bert(["σωστή", "λάθος"]))
        self.assertEqual(r["outcome"], "το BERT έμεινε αβέβαιο")
        self.assertEqual((r["first_right_before"], r["first_right_after"]), (False, True))

    def test_helped_is_still_counted_as_before(self):
        r = self.row(self.bert(["λάθος"]), self.bert(["σωστή"], sure=True))
        self.assertEqual((r["outcome"], r["first_right_after"]), ("βοήθησε", True))

    def test_a_rejected_rewrite_leaves_after_empty(self):
        r = self.row(self.bert(["σωστή"]), None, rewrite="certificate please")
        self.assertEqual(r["outcome"], "απορρίφθηκε")
        self.assertEqual((r["first_right_before"], r["first_right_after"]), (True, ""))

    def test_summary_counts_the_first_choice(self):
        def r(outcome, before, after):
            return {"outcome": outcome, "seconds": 0, "first_right_before": before, "first_right_after": after}
        rows = [r("το BERT έμεινε αβέβαιο", "False", "True"),     # η σωστή ανέβηκε πρώτη
                r("το BERT έμεινε αβέβαιο", "True", "False"),     # η σωστή χάθηκε από την πρώτη θέση
                r("βοήθησε", "False", "True"),
                r("απορρίφθηκε", "True", "")]                     # μένει το αρχικό: μετρά το πριν
        lines = dict(tune.summary("reform", rows))
        self.assertEqual(lines["  … αλλά η σωστή είναι πρώτη"], "1/4")
        self.assertEqual(lines["η σωστή πρώτη: χωρίς → με τον Reform"], "2 → 3")

    def test_old_rows_without_the_columns_give_no_new_lines(self):
        lines = dict(tune.summary("reform", [{"outcome": "βοήθησε", "seconds": 0}]))
        self.assertNotIn("η σωστή πρώτη: χωρίς → με τον Reform", lines)
        self.assertEqual(lines["βοήθησε (το BERT βρήκε τη σωστή)"], "1/1")


if __name__ == "__main__":
    unittest.main()
