"""
Σετ για τον τελικό έλεγχο του Validator (check_final: «απαντά το κείμενο στο αίτημα;»):

    claude_dev        από τις 150 ερωτήσεις των validator/claude_test και claude_test2 (10η μέτρηση)
    claude_test       από τις 200 ερωτήσεις υπηρεσίας των validator/claude_none_test (24η μέτρηση) και
                      claude_citizen_test (25η), που ο τελικός έλεγχος δεν είχε δει (26η μέτρηση)
    claude_dept_dev   από το validator/claude_dept_test: σετ ανάπτυξης με σωστές απαντήσεις τμήματος
                      (στοιχεία επικοινωνίας), που στα δύο πρώτα είναι μόνο 2
    m22_test          από τα άλλα 11 σετ της 22ης μέτρησης, που ο τελικός έλεγχος δεν είχε δει: νέο σετ
                      για την απόφαση για το prompt του
    m28_test          από το validator/claude_m28_test: 466 νέες ερωτήσεις (17/12), δύο για κάθε intent
                      του μοντέλου, και το validator/claude_m28_test2: 354 ακόμα, δύο για κάθε intent
                      σελίδας, για την απόφαση για το validator.final_page (28η μέτρηση)

Για κάθε ερώτηση υπηρεσίας με μία σωστή υπηρεσία (ή δύο ισοδύναμες σελίδες, a/b), δύο γραμμές:

    yes   η απάντηση του bot για τη σωστή υπηρεσία: ο έλεγχος πρέπει να πει «ναι»
    no    η απάντηση για μια λάθος υπηρεσία, την πρώτη λάθος στις 5 του BERT (αλλιώς μια «αδελφή»
          της σωστής): ο έλεγχος πρέπει να πει «όχι». Είναι το λάθος που θα έκανε το σύστημα.

Στο σετ μπαίνει το intent της υπηρεσίας και το κείμενο της απάντησης (reply), όπως το φτιάχνουν οι
πίνακες του bot (classifier.answer). Το tune δείχνει στον τελικό έλεγχο αυτό το κείμενο, ίδιο σε κάθε
εκτέλεση. Χωρίς τη στήλη θα το έφτιαχνε την ώρα της μέτρησης, και όσες απαντήσεις γράφει το llama3.1 του
bot (intents εκτός πίνακα, ask_llama) θα άλλαζαν από εκτέλεση σε εκτέλεση (26η μέτρηση). Γι' αυτό και
ένα νέο τρέξιμο του σεναρίου δίνει σε αυτές άλλο κείμενο: το σετ που μετράμε είναι το αρχείο.

Κάθε ζεύγος ελέγχεται με το κείμενο που θα δει ο τελικός έλεγχος: το «ναι» πρέπει να δείχνει τη σωστή
σελίδα και το «όχι» άλλη· αλλιώς η ερώτηση μένει έξω. Το σετ γράφεται με το BERT, τους πίνακες του bot
και το llama3.1 του bot (μετάφραση των αγγλικών, απαντήσεις εκτός πίνακα), χωρίς το μοντέλο του τελικού
ελέγχου.

    venv/bin/python scripts/make_final_set.py [claude_dev | claude_test | claude_dept_dev | m22_test | m28_test]
    venv/bin/python -m multiagent.tune tune.agent=final ['tune.sets=[final/claude_test]']
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from multiagent import build, probes, tune                 # noqa: E402
from multiagent import classifier as K                     # noqa: E402
from multiagent import evaluate as E                       # noqa: E402

SOURCES = {"claude_dev": ("validator/claude_test", "validator/claude_test2"),
           "claude_test": ("validator/claude_none_test", "validator/claude_citizen_test"),
           "claude_dept_dev": ("validator/claude_dept_test",),
           "m22_test": ("validator/claude_pages_test", "validator/claude_deyah_tap_test", "validator/claude_pol_test",
                        "validator/claude_topics_test", "bakeoff", "holdout", "holdout2", "holdout3", "holdout4",
                        "holdout5", "holdout6"),
           "m28_test": ("validator/claude_m28_test", "validator/claude_m28_test2")}


def main(name: str = "claude_dev") -> None:
    out = ROOT / "multiagent" / "sets" / "final" / f"{name}.csv"
    pipe = build.pipeline()
    pipe.classifier.load()
    rows, skipped, seen = [], 0, Counter()
    for src in SOURCES[name]:
        for q in E.questions(src):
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
            # Η λάθος είναι πάντα άλλη σελίδα από τη σωστή: στο σετ μπαίνει μόνο το intent, και στη u095
            # της 25ης η 1η του BERT είχε το σωστό intent, με τη σελίδα του τμήματος ως απάντηση.
            bad = (next((c for c in cls.top if not right(c) and c.intent != getattr(good, "intent", None)), None)
                   or probes.sibling_of(pipe, q, cls.top, right))
            if good is None or bad is None:
                skipped += 1
                continue
            # Το κείμενο όπως θα το δει ο τελικός έλεγχος (tune._final χωρίς reply): από το intent μόνο.
            yes, no = (pipe.classifier.answer(c, cls) if c else "" for c in
                       (K._candidate(good.intent, 1.0), K._candidate(bad.intent, 1.0)))
            if not (yes and no and any(E.B.hit(yes, t) for t in targets)
                    and not any(E.B.hit(no, t) for t in targets)):
                skipped += 1
                continue
            # Τα σετ-πηγές έχουν κοινά id (π.χ. d01 σε πολλά holdout), και το tune κρατά μία γραμμή ανά id:
            # η 2η, 3η… ερώτηση με το ίδιο id παίρνει «-2», «-3»… (27η μέτρηση: είχαν τρέξει 646 από 1.102).
            seen[q["id"]] += 1
            qid = q["id"] if seen[q["id"]] == 1 else f"{q['id']}-{seen[q['id']]}"
            base = {"text": q["text"], "type": "service", "lang": q.get("lang", ""), "of": qid}
            rows.append({**base, "id": f"{qid}_yes", "expect": "yes", "service": good.intent,
                         "note": f"σωστή: {good.title}", "reply": yes})
            rows.append({**base, "id": f"{qid}_no", "expect": "no", "service": bad.intent,
                         "note": f"λάθος: {bad.title}", "reply": no})
    assert len({r["id"] for r in rows}) == len(rows), "διπλά id στο σετ"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "type", "expect", "service", "lang", "of", "note", "reply"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} γραμμές ({len(rows) // 2} ερωτήσεις, {skipped} χωρίς σωστή ή λάθος απάντηση) → "
          f"{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
