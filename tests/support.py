"""
Κοινά βοηθητικά των ελέγχων (tests/test_multiagent.py, tests/test_validator.py, tests/test_reform.py), όλα χωρίς Ollama: η ρίζα
του repo στο sys.path, οι ρυθμίσεις που κάνουν κάθε μοντέλο να αποτυγχάνει, ένα αποτέλεσμα του BERT με τρεις
υποψήφιες και «δοσμένα» μοντέλα που δίνουν πάντα την ίδια απάντηση. Δεν έχει δικούς του ελέγχους
(το unittest τρέχει μόνο τα test_*.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multiagent import build, llm, welcome                  # noqa: E402
from multiagent.state import Candidate, Classification      # noqa: E402

# Χωρίς Ollama: κάθε μοντέλο αποτυγχάνει, εκτός αν το κομμάτι του είναι «δοσμένο»
NO_OLLAMA = ["model@welcome.split_model=fail", "model@reform.model=fail",
             "model@security.model=fail", "model@validator.model=fail", "model@validator.final_model=fail"]
CLEAR = "θέλω βεβαίωση μόνιμης κατοικίας"          # το BERT είναι σίγουρο (0,97)
EL = welcome.TEXT["el"]


def run(text: str, *overrides: str):
    return build.pipeline(overrides=NO_OLLAMA + list(overrides)).run(text)


def bert(confident: bool = True) -> Classification:
    """Ένα αποτέλεσμα του BERT με τρεις υποψήφιες υπηρεσίες (a, b, c· 1η η a), σίγουρο ή αβέβαιο."""
    a, b, c = (Candidate(f"i{n}", 0.9, "link", f"Υπηρεσία {n}", url=f"https://x/{n}") for n in "abc")
    return Classification("κείμενο", "el", confidence=0.9 if confident else 0.5, confident=confident,
                          candidates=[a], top=[a, b, c])


class ScriptedModel(llm.OllamaModel):
    """Decision model χωρίς Ollama: δίνει πάντα την ίδια απάντηση (και κρατά την ερώτηση στο seen,
    και ό,τι τη συνοδεύει στο state)."""

    def __init__(self, answer):
        self.name, self.url, self.timeout, self.answer, self.seen, self.state = "scripted", "", 0, answer, None, None

    @property
    def decision(self) -> bool:
        return True

    def decide(self, state, questions: dict) -> tuple:
        self.seen, self.state = questions, state
        return self.answer, 0.0


class ScriptedLLM(llm.OllamaModel):
    """LLM χωρίς Ollama (ο δρόμος chat_json, π.χ. experiment=qwen4b): δίνει πάντα την ίδια απάντηση."""

    def __init__(self, answer):
        self.name, self.url, self.timeout, self.answer = "scripted-llm", "", 0, answer

    @property
    def decision(self) -> bool:
        return False

    def chat_json(self, system: str, user: str, schema: dict, num_predict: int = 400) -> tuple:
        return self.answer, 0.0
