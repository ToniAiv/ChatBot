"""
Έλεγχοι του Reform agent (multiagent/reform.py, case 1) χωρίς Ollama. Το μοντέλο είναι «δοσμένο»
(ScriptedLLM στο tests/support.py) ή αποτυγχάνει. Ως τις 7/12 η αναδιατύπωση ήταν μέρος του Welcome.

    venv/bin/python -m unittest discover -s tests -v          # όλοι οι έλεγχοι
    venv/bin/python tests/test_reform.py -v                   # μόνο του Reform
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/: για το support, που βάζει και τη ρίζα

from support import NO_OLLAMA, ScriptedLLM                   # noqa: E402
from multiagent import build, llm, reform, reform_examples, tune                       # noqa: E402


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
                            ("τηλέφωνο 2813409000", "αριθμός"), ("βεβαίωση", "1 λέξεις"),
                            ("Παρακαλώ ελέγξτε την οδό [διεύθυνση] για στάθμευση", "κενό φόρμας")):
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


class FakeSource:
    """Παραδείγματα χωρίς Ollama: δίνει πάντα τα ίδια, ή αποτυγχάνει."""

    def __init__(self, sentences=None, fail=False):
        self.sentences, self.fail, self.calls = sentences or [], fail, 0

    def nearest(self, text, k):
        self.calls += 1
        if self.fail:
            raise llm.ModelError("bge-m3: Read timed out")
        return [(s, 0.9) for s in self.sentences[:k]]


class SeenLLM(ScriptedLLM):
    """Κρατά το system prompt που του δόθηκε."""

    def chat_json(self, system, user, schema, num_predict=400):
        self.system = system
        return super().chat_json(system, user, schema, num_predict)


class TrainingExamples(unittest.TestCase):
    """reform.examples: οι πιο κοντινές προτάσεις εκπαίδευσης του BERT μπαίνουν στο system prompt (v4)."""

    SENT = ["Χρειάζομαι άδεια τοποθέτησης ικριωμάτων για τη βαφή της πρόσοψης.",
            "Θέλω άδεια για ικριώματα στο πεζοδρόμιο.", "Θέλω πιστοποιητικό γέννησης."]

    def agent(self, examples, source=None, prompts=None):
        m = SeenLLM({"rewritten": "Χρειάζομαι άδεια τοποθέτησης ικριωμάτων για να βάψω την πρόσοψη."})
        return reform.Reform(model=m, examples=examples, source=source, prompts=prompts), m

    def test_without_examples_nothing_changes(self):
        src = FakeSource(self.SENT)
        agent, m = self.agent(0, src)
        new, _step = agent.rewrite("θέλω να βάλω σκαλωσιές")
        self.assertEqual(m.system, agent.prompts["system"])
        self.assertEqual((src.calls, agent.last_examples), (0, []))
        self.assertTrue(new)

    def test_the_nearest_sentences_go_into_the_system_prompt(self):
        agent, m = self.agent(2, FakeSource(self.SENT))
        new, step = agent.rewrite("θέλω να βάλω σκαλωσιές")
        self.assertIn("- " + self.SENT[0], m.system)
        self.assertIn("- " + self.SENT[1], m.system)
        self.assertNotIn(self.SENT[2], m.system)                # μόνο όσα ζητήθηκαν
        self.assertTrue(m.system.startswith(agent.prompts["system"]))
        self.assertEqual(agent.last_examples, self.SENT[:2])
        self.assertEqual(step.detail, new)

    def test_greeklish_is_searched_in_greek(self):
        src = FakeSource(self.SENT)
        seen = []
        src.nearest = lambda text, k: seen.append(text) or [(s, 0.9) for s in self.SENT[:k]]
        agent, _m = self.agent(1, src)
        agent.rewrite("thelw na valw skalwsies gia na vapsw tin prosopsi")
        self.assertTrue(seen and all("α" <= c <= "ω" or not c.isalpha() for c in seen[0]), seen)
        agent.rewrite("I need scaffolding to paint the facade")          # αγγλικά: όπως είναι
        self.assertEqual(seen[1], "I need scaffolding to paint the facade")

    def test_failing_embeddings_rewrite_without_examples(self):
        agent, m = self.agent(5, FakeSource(fail=True))
        new, step = agent.rewrite("θέλω να βάλω σκαλωσιές")
        self.assertTrue(new)
        self.assertEqual(m.system, agent.prompts["system"])
        self.assertIn("χωρίς παραδείγματα", step.detail)
        self.assertNotIn("το μοντέλο δεν απάντησε", step.detail)   # η μέτρηση δεν σταματά

    def test_the_prompt_can_give_its_own_template(self):
        prompts = {"system": "Ξαναγράψε.", "examples": "Δες:\n{examples}"}
        agent, m = self.agent(1, FakeSource(self.SENT), prompts)
        agent.rewrite("θέλω να βάλω σκαλωσιές")
        self.assertEqual(m.system, "Ξαναγράψε.\n\nΔες:\n- " + self.SENT[0])
        with self.assertRaises(ValueError):
            reform.Reform(model=m, prompts={"system": "x", "examples": "χωρίς θέση"})
        with self.assertRaises(ValueError):
            reform.Reform(model=m, examples=-1)

    def test_v4_with_examples_from_the_command_line(self):
        p = build.pipeline(overrides=["reform/prompts=v4", "reform.examples=5"])
        self.assertEqual((p.reform.examples, p.reform.embed_model), (5, "bge-m3"))
        self.assertIn("{examples}", p.reform.prompts["examples"])
        self.assertIsInstance(p.reform.source, reform_examples.Examples)   # χωρίς κλήση στο Ollama ακόμα
        self.assertEqual(build.pipeline().reform.examples, 0)              # προεπιλογή: όπως πριν

    def test_the_measurement_keeps_the_examples(self):
        m = Measurement()
        pipe = build.pipeline(overrides=NO_OLLAMA)
        pipe.reform = reform.Reform(model=ScriptedLLM({"rewritten": "Θέλω άδεια για ικριώματα."}), examples=2,
                                    source=FakeSource(self.SENT))
        answers = iter([m.bert(["λάθος"]), m.bert(["σωστή"], sure=True)])
        with mock.patch.object(pipe.classifier, "classify", side_effect=lambda text: next(answers)), \
             mock.patch.object(tune, "_hit", side_effect=lambda E, pipe, c, cls, targets: c == "σωστή"):
            row = tune._reform(m.E, pipe, {"id": "x", "text": "skalwsies"})
        self.assertEqual(row["examples"], " | ".join(self.SENT[:2]))
        self.assertIn("examples", tune.FIELDS["reform"])


class NearestSentences(unittest.TestCase):
    """multiagent/reform_examples.py: συνημίτονο και cache, με «δοσμένα» embeddings."""

    VEC = {"σκαλωσιές": [1, 0, 0], "ικριώματα για βάψιμο": [0.9, 0.1, 0], "πιστοποιητικό γέννησης": [0, 1, 0],
           "λάμπα που δεν ανάβει": [0, 0, 1]}

    def examples(self, folder):
        ex = reform_examples.Examples(cache=folder, sentences=["ικριώματα για βάψιμο", "πιστοποιητικό γέννησης",
                                                               "λάμπα που δεν ανάβει"])
        ex.calls = []

        def embed(texts, timeout=None, batch=128):
            ex.calls.append(list(texts))
            m = reform_examples.np.asarray([self.VEC[t] for t in texts], dtype=reform_examples.np.float32)
            return m / reform_examples.np.linalg.norm(m, axis=1, keepdims=True)
        ex.embed = embed
        return ex

    def test_the_closest_in_meaning_comes_first(self):
        with tempfile.TemporaryDirectory() as d:
            got = self.examples(d).nearest("σκαλωσιές", 2)
        self.assertEqual([s for s, _ in got], ["ικριώματα για βάψιμο", "πιστοποιητικό γέννησης"])
        self.assertGreater(got[0][1], got[1][1])

    def test_the_sentences_are_embedded_once(self):
        with tempfile.TemporaryDirectory() as d:
            first = self.examples(d)
            first.nearest("σκαλωσιές", 1)
            again = self.examples(d)                          # νέα διεργασία: διαβάζει το cache
            again.nearest("σκαλωσιές", 1)
        self.assertEqual(len(first.calls), 2)                 # προτάσεις + μήνυμα
        self.assertEqual(again.calls, [["σκαλωσιές"]])        # μόνο το μήνυμα

    def test_the_real_dataset_is_read(self):
        ex = reform_examples.Examples()
        self.assertGreater(len(ex.sentences), 20000)
        self.assertEqual(len(ex.sentences), len(set(ex.sentences)))


if __name__ == "__main__":
    unittest.main()
