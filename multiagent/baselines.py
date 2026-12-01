"""
Βάσεις σύγκρισης για τον Validator, μόνο για μέτρηση (multiagent.tune): απλούστερες λύσεις στο ίδιο
σετ, για να φανεί πόσα προσθέτει ο Validator.

    validator=fixed validator.pick=bert    το BERT μόνο του: η σίγουρη απάντησή του, αλλιώς καμία (το bot)
    validator=fixed validator.pick=first   πάντα η 1η του BERT, όποια βεβαιότητα κι αν έχει
    validator=embed                        η υποψήφια με τίτλο και περιγραφή πιο κοντά στο μήνυμα (bge-m3)
    model@validator.model=qwen3_14b        μεγαλύτερο μοντέλο, ως LLM (ο δρόμος chat_json του Validator)
"""
from __future__ import annotations

import math
import time

import requests

from multiagent import llm
from multiagent.state import Classification, Step
from multiagent.validator import FixedValidator, Verdict, _line


def _cos(a: list, b: list) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class EmbeddingValidator(FixedValidator):
    """Validator χωρίς decision model: διαλέγει την υποψήφια με το μεγαλύτερο συνημίτονο ανάμεσα στο
    μήνυμα και στον τίτλο με την περιγραφή της (embeddings του Ollama). Κάτω από min_sim: «καμία».
    Δεν έχει τελικό έλεγχο. Αν το Ollama δεν απαντήσει, ό,τι και ο Validator: η σίγουρη του BERT."""

    def __init__(self, *, embed_model: str = "bge-m3", min_sim: float = 0.0, model=None, final_model=None,
                 timeout: int = 60):
        super().__init__(pick="first", mode="choose", final=False)
        self.embed_model, self.min_sim, self.timeout = embed_model, float(min_sim), int(timeout)
        url = getattr(model, "url", None) or llm.OLLAMA_URL
        self.model = llm.OllamaModel(name=embed_model, url=url, timeout=self.timeout)

    def params(self) -> dict:
        return {"embed_model": self.embed_model, "min_sim": self.min_sim, "mode": self.mode}

    def _embed(self, texts: list) -> list:
        try:
            r = requests.post(f"{self.model.url}/api/embed", timeout=self.timeout,
                              json={"model": self.embed_model, "input": texts, "keep_alive": llm.KEEP_ALIVE})
            r.raise_for_status()
            out = r.json()["embeddings"]
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise llm.ModelError(f"{self.embed_model}: {exc}") from exc
        if not isinstance(out, list) or len(out) != len(texts):
            raise llm.ModelError(f"{self.embed_model}: {len(texts)} κείμενα, άλλος αριθμός embeddings")
        return out

    def judge(self, message: str, cls: Classification) -> Verdict:
        cands = self.pool(cls)
        if not cands:
            return Verdict(None, Step("validator", "embed", "κανένας υποψήφιος προορισμός"))
        t0 = time.monotonic()
        try:
            vecs = self._embed([message] + [_line(c) for c in cands])
        except llm.ModelError as exc:
            chosen = cls.candidates[0] if cls.confident and cls.candidates else None
            return Verdict(chosen, Step("validator", "embed", f"το μοντέλο δεν απάντησε ({exc})"[:160], 0.0,
                                        self.embed_model))
        sims = [_cos(vecs[0], v) for v in vecs[1:]]
        best = max(range(len(cands)), key=lambda i: sims[i])
        chosen = cands[best] if sims[best] >= self.min_sim else None
        pick = "none" if chosen is None else ("first" if best == 0 else "other")
        note = f"πιο κοντά: «{cands[best].title}» ({sims[best]:.2f})"
        return Verdict(chosen, Step("validator", "embed", note, round(time.monotonic() - t0, 2), self.embed_model),
                       None, pick, scores=list(zip(cands, sims)))
