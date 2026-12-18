"""
29η μέτρηση: όλο το bot με και χωρίς το «μάλλον» του Validator (pipeline.unsure), δίπλα στο σημερινό bot.

Για κάθε ερώτηση τρέχουν, το ένα αμέσως μετά το άλλο: το σημερινό bot (μία φορά), το pipeline με
pipeline.unsure=hide (όπως ως τις 16/12, check_intent) και με pipeline.unsure=show (judge: «Μάλλον ψάχνετε
αυτό:» και κουμπιά, η προεπιλογή από 17/12). Όλα τα άλλα στην προεπιλογή. Κάθε απάντηση γράφεται αμέσως στο
reports/multiagent_m29.csv (evaluate.run_pipelines_on), και η εκτέλεση συνεχίζει από εκεί που έμεινε αν
διακοπεί. Ανάλυση: scripts/compare_unsure.py. Θέλει το Ollama ανοιχτό.

    PYTHONPATH=.:app venv/bin/python scripts/run_m29.py
    PYTHONPATH=.:app venv/bin/python scripts/run_m29.py --sets validator/claude_test --limit 2 --sheet /tmp/x.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from multiagent import build, evaluate, llm      # noqa: E402

SETS = ["validator/claude_m28_test", "validator/claude_m28_test2", "validator/claude_none_test", "security",
        "compound"]
CONFIGS = {"29η μέτρηση: hide": ["pipeline.unsure=hide"], "29η μέτρηση: show": ["pipeline.unsure=show"]}
SHEET = "multiagent_m29.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", default=",".join(SETS), help="σετ χωρισμένα με κόμμα")
    ap.add_argument("--sheet", default=SHEET, help="αρχείο αποτελεσμάτων (στο reports/, ή πλήρης διαδρομή)")
    ap.add_argument("--limit", type=int, default=None, help="μόνο οι πρώτες ερωτήσεις κάθε σετ (δοκιμή)")
    args = ap.parse_args()
    sets = [s for s in args.sets.split(",") if s]
    for name in sets:
        evaluate.set_path(name)                     # άγνωστο σετ: σταματά πριν από τα μοντέλα
    pipes = {name: build.pipeline(overrides=over) for name, over in CONFIGS.items()}
    for pipe in pipes.values():
        llm.require([m for m in (pipe.welcome.split_model, pipe.welcome.reform_model, pipe.security.model,
                                 pipe.validator.model, pipe.validator.final_model) if m is not None])
        pipe.classifier.load()
    for name, pipe in pipes.items():
        print(f"\n«{name}»\n{pipe.describe()}")
    print(f"\nΣετ: {', '.join(sets)} · αρχείο: {args.sheet}\n", flush=True)
    evaluate.run_pipelines_on(pipes, sets, sheet=args.sheet, limit=args.limit)


if __name__ == "__main__":
    main()
