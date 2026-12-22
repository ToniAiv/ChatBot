"""
Παραδείγματα για τον Reform: οι προτάσεις εκπαίδευσης του BERT που μοιάζουν περισσότερο σε νόημα με το
μήνυμα του πολίτη (embeddings bge-m3 μέσω Ollama, συνημίτονο).

Γιατί: το BERT αναγνωρίζει τις λέξεις των προτάσεων εκπαίδευσής του, συνήθως τον όρο του Δήμου
(«ικριώματα», «παραχώρηση εξοπλισμού», «δημοτική ενημερότητα»), ενώ ο πολίτης γράφει «σκαλωσιές»,
«καρέκλες για τη γιορτή», «χαρτί ότι δεν χρωστάω». Το LLM του Reform δεν ξέρει αυτούς τους όρους·
τους βλέπει στα παραδείγματα (μετρήσεις 13–18/12: d40, d20, t12).

Οι προτάσεις εκπαίδευσης (datasets/intent_dataset_v6_clean.csv, ~23.000) μετατρέπονται σε embeddings
μία φορά και μένουν στο cache/ (στο .gitignore)· ξαναφτιάχνονται όταν αλλάξει το αρχείο ή το μοντέλο.
Στο LLM δίνονται μόνο οι προτάσεις, όχι τα intents τους.
"""
from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import requests

from multiagent import llm

DATASET = "datasets/intent_dataset_v6_clean.csv"


class Examples:
    """Οι προτάσεις εκπαίδευσης και τα embeddings τους· nearest() δίνει τις πιο κοντινές σε ένα μήνυμα."""

    def __init__(self, *, model: str = "bge-m3", url: str | None = None, dataset: str = DATASET,
                 cache: str | Path | None = None, timeout: int = 30, sentences: list | None = None):
        from multiagent import ROOT
        self.model, self.url, self.timeout = model, (url or llm.OLLAMA_URL).rstrip("/"), int(timeout)
        self.dataset = Path(dataset) if Path(dataset).is_absolute() else ROOT / dataset
        self.cache = Path(cache) if cache else ROOT / "cache"
        self._sentences = sentences          # για τα tests· αλλιώς από το dataset
        self._matrix = None

    # ── embeddings ────────────────────────────────────────────
    def embed(self, texts: list, timeout: int | None = None, batch: int = 128) -> np.ndarray:
        """Κανονικοποιημένα embeddings (μία γραμμή ανά κείμενο)· ModelError αν το Ollama δεν απαντήσει."""
        out = []
        try:
            for i in range(0, len(texts), batch):
                r = requests.post(f"{self.url}/api/embed", timeout=timeout or self.timeout,
                                  json={"model": self.model, "input": texts[i:i + batch], "keep_alive": llm.KEEP_ALIVE})
                r.raise_for_status()
                out += r.json()["embeddings"]
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise llm.ModelError(f"{self.model}: {exc}") from exc
        if len(out) != len(texts):
            raise llm.ModelError(f"{self.model}: {len(texts)} κείμενα, {len(out)} embeddings")
        m = np.asarray(out, dtype=np.float32)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    @property
    def sentences(self) -> list:
        if self._sentences is None:
            with open(self.dataset, encoding="utf-8") as f:
                rows = csv.DictReader(f)
                self._sentences = list(dict.fromkeys(r["text"].strip() for r in rows if r.get("text", "").strip()))
        return self._sentences

    def matrix(self) -> np.ndarray:
        """Τα embeddings όλων των προτάσεων, από το cache ή (την πρώτη φορά) από το Ollama."""
        if self._matrix is None:
            h = hashlib.sha1("\n".join(self.sentences).encode("utf-8")).hexdigest()[:12]
            path = self.cache / f"reform_examples_{self.model.replace(':', '_')}_{h}.npy"
            if path.exists():
                self._matrix = np.load(path)
            else:
                t0 = time.monotonic()
                print(f"🔄 Reform: embeddings για {len(self.sentences)} προτάσεις εκπαίδευσης (μία φορά)…", flush=True)
                self._matrix = self.embed(self.sentences, timeout=600)
                self.cache.mkdir(parents=True, exist_ok=True)
                np.save(path, self._matrix)
                print(f"✅ Reform: έτοιμα σε {time.monotonic() - t0:.0f} s → {path.name}", flush=True)
        return self._matrix

    def nearest(self, text: str, k: int) -> list:
        """Οι k πιο κοντινές προτάσεις εκπαίδευσης, η πιο κοντινή πρώτη: [(πρόταση, ομοιότητα)]."""
        if k <= 0:
            return []
        sims = self.matrix() @ self.embed([text])[0]
        best = np.argsort(-sims)[:k]
        return [(self.sentences[i], float(sims[i])) for i in best]
