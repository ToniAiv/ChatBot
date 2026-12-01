"""
Σετ για τον τελικό έλεγχο του Validator (check_final: «απαντά το κείμενο στο αίτημα;»), από τις 150
νέες ερωτήσεις (multiagent/sets/validator/claude_test.csv, claude_test2.csv). Για κάθε ερώτηση
υπηρεσίας με μία σωστή υπηρεσία, δύο γραμμές:

    yes   η απάντηση του bot για τη σωστή υπηρεσία: ο έλεγχος πρέπει να πει «ναι»
    no    η απάντηση για μια λάθος υπηρεσία, την πρώτη λάθος στις 5 του BERT (αλλιώς μια «αδελφή»
          της σωστής): ο έλεγχος πρέπει να πει «όχι». Είναι το λάθος που θα έκανε το σύστημα.

Στο σετ μπαίνει μόνο το intent της υπηρεσίας· το κείμενο της απάντησης το φτιάχνουν οι πίνακες του
bot την ώρα της μέτρησης (classifier.answer), ίδιο σε κάθε εκτέλεση. Το σετ γράφεται με το BERT (και
το llama3.1 για τη μετάφραση των αγγλικών), χωρίς το μοντέλο του τελικού ελέγχου.

    venv/bin/python scripts/make_final_set.py
    venv/bin/python -m multiagent.tune tune.agent=final
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multiagent import build, probes, tune                 # noqa: E402
from multiagent import classifier as K                     # noqa: E402
from multiagent import evaluate as E                       # noqa: E402

SOURCES = ("validator/claude_test", "validator/claude_test2")
OUT = ROOT / "multiagent" / "sets" / "final" / "claude_dev.csv"


def main() -> None:
    pipe = build.pipeline()
    pipe.classifier.load()
    rows, skipped = [], 0
    for name in SOURCES:
        for q in E.questions(name):
            targets = E.targets_of(q)
            if q["type"] != "service" or len(targets) != 1:
                continue
            cls = pipe.classifier.classify(q["text"])

            def right(c) -> bool:
                return tune._hit(E, pipe, c, cls, targets)

            good = next((c for c in cls.top if right(c)), None)
            if good is None:
                good = next((c for c in (K._candidate(i, 1.0) for i in probes.gold_intents(q)) if c and right(c)),
                            None)
            bad = next((c for c in cls.top if not right(c)), None) or probes.sibling_of(pipe, q, cls.top, right)
            if good is None or bad is None:
                skipped += 1
                continue
            base = {"text": q["text"], "type": "service", "lang": q.get("lang", ""), "of": q["id"]}
            rows.append({**base, "id": f"{q['id']}_yes", "expect": "yes", "service": good.intent,
                         "note": f"σωστή: {good.title}"})
            rows.append({**base, "id": f"{q['id']}_no", "expect": "no", "service": bad.intent,
                         "note": f"λάθος: {bad.title}"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "type", "expect", "service", "lang", "of", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} γραμμές ({len(rows) // 2} ερωτήσεις, {skipped} χωρίς σωστή ή λάθος υπηρεσία) → "
          f"{OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
