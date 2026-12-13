"""
Reform agent: case 1 του σχήματος. Ξαναγράφει ένα αίτημα που ούτε το BERT ούτε ο
Validator αναγνώρισαν, ώστε το BERT να ξανατρέξει στη νέα διατύπωση.

    πολίτης → Welcome → Security → BERT → Validator ── όχι ──→ Reform → BERT → Validator
                                                                  (case 1)
    πάλι όχι → case 2: ερώτηση προς τον πολίτη (κουμπιά)

Ως τις 7/12 το έκανε ο Welcome (Welcome.reform). Χωρίστηκε σε δικό του agent για να
αλλάζει και να μετριέται μόνος του, με δικό του μοντέλο:

    venv/bin/python -m multiagent.tune tune.agent=reform
    venv/bin/python -m multiagent.tune tune.agent=reform model@reform.model=qwen3_14b
    venv/bin/python -m multiagent.component component=reform 'once="…"'

Ο agent είναι η κλάση Reform· ρυθμίσεις στο configs/reform/default.yaml, system prompt
στο configs/reform/prompts/. Χωρίς αναδιατύπωση: reform=off.

Η συμπεριφορά είναι ακόμα ακριβώς του παλιού Welcome.reform (ίδιο prompt, ίδιοι έλεγχοι).
"""
from __future__ import annotations

import re

import connector as C
import requests

from multiagent import llm
from multiagent.config import Settings, plain, prompts_of
from multiagent.state import Step

# Η απάντηση του μοντέλου: μία νέα διατύπωση
# Το πεδίο λέγεται "rewritten" και όχι "text": με το "text" το qwen3:4b αντέγραφε το αίτημα (δοκιμή 9/12/2026: 0/15 δεκτές → 11/15)
SCHEMA = {"type": "object", "required": ["rewritten"], "properties": {"rewritten": {"type": "string"}}}


def _tokens(s: str) -> list:
    return C.normalize(re.sub(r"[^\w\s]", " ", s)).split()


class Reform:
    """Ο Reform agent: νέα διατύπωση ενός αιτήματος που δεν αναγνωρίστηκε (case 1)."""

    def __init__(self, *, model: llm.OllamaModel | None = None, enabled: bool = True,
                 prompts: dict | None = None):
        if enabled and model is None:
            raise ValueError("reform.model: χρειάζεται μοντέλο όταν enabled: true")
        self.model, self.enabled = model, bool(enabled)
        self.prompts = plain(prompts) if prompts is not None else prompts_of("reform")
        if "system" not in self.prompts:
            raise ValueError("reform.prompts: χρειάζεται το system")

    @classmethod
    def from_settings(cls, s: Settings) -> Reform:
        """Από τις παλιές ρυθμίσεις (config.py, μεταβλητές MA_*)."""
        return cls(model=llm.OllamaModel(name=s.model("reform"), url=s.url("reform"), timeout=s.timeout),
                   enabled=s.reform, prompts=prompts_of("reform"))

    def params(self) -> dict:
        return {"model": self.model.params() if self.model else None, "enabled": self.enabled,
                "prompts": self.prompts}

    def rewrite(self, text: str) -> tuple:
        """(νέα διατύπωση ή None, γραμμή ίχνους)."""
        model = self.model
        try:
            # 300 tokens: με 120 το JSON κοβόταν στη μέση στα φλύαρα μηνύματα (8 φορές στη μέτρηση 13/11).
            out, secs = model.chat_json(self.prompts["system"], text, SCHEMA, num_predict=300)
        except llm.ModelError as exc:
            cause = exc.__cause__
            if isinstance(cause, ValueError) and not isinstance(cause, requests.RequestException):
                # Το μοντέλο απάντησε, αλλά με χαλασμένο JSON (π.χ. κομμένο στη μέση): απόρριψη, όχι βλάβη
                return None, Step("reform", "rewrite", f"απορρίφθηκε (χαλασμένο JSON): {exc}"[:160], 0.0, model.name)
            return None, Step("reform", "rewrite", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0, model.name)
        new = re.sub(r"\s+", " ", str(out.get("rewritten", ""))).strip()
        ok, why = self.accept(new, text)
        if not ok:
            return None, Step("reform", "rewrite", f"απορρίφθηκε ({why}): {new}"[:160], secs, model.name)
        return new, Step("reform", "rewrite", new, secs, model.name)

    @staticmethod
    def accept(new: str, text: str) -> tuple:
        """(δεκτή;, λόγος). Ελληνική πρόταση 2–30 λέξεων, χωρίς αριθμούς και όχι ίδια με το αίτημα."""
        words = _tokens(new)
        letters = max(1, sum(c.isalpha() for c in new))
        if not 2 <= len(words) <= 30:
            return False, f"{len(words)} λέξεις"
        if sum("α" <= c <= "ω" for c in C.normalize(new)) < 0.6 * letters:
            return False, "όχι ελληνικά"
        if re.search(r"\d{3,}", new):
            return False, "αριθμός"
        if words == _tokens(text):
            return False, "ίδιο με το αίτημα"
        return True, ""


# Ο παλιός τρόπος (μεταβλητές MA_*): η ίδια μέθοδος, με ρυθμίσεις από το config.py.
def rewrite(text: str, settings: Settings) -> tuple:
    return Reform.from_settings(settings).rewrite(text)
