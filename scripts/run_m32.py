"""
32η μέτρηση: ο τελικός έλεγχος του Validator (validator.final) σε όλο το bot, σε νέο σετ.

Τρέχει η προεπιλογή με τον τελικό έλεγχο ανοιχτό (validator.final=true, όπως μετρήθηκε στις 19/12· κλειστός
στην προεπιλογή από 20/12), μία φορά ανά ερώτηση, χωρίς το σημερινό bot δίπλα. Το final=false
δεν χρειάζεται δεύτερη εκτέλεση: ο τελικός έλεγχος τρέχει τελευταίος (pipeline, βήμα 8) και, όταν λέει «όχι»,
μόνο προσθέτει τη σημείωση final_note στο τέλος του αιτήματος (welcome.compose). Η απάντηση με final=false
είναι το ίδιο κείμενο χωρίς τις σημειώσεις· βαθμολογείται χωριστά (στήλες *_off).

Κάθε απάντηση γράφεται αμέσως στο reports/multiagent_m32.csv (evaluate.Sheet), και η εκτέλεση συνεχίζει από
εκεί που έμεινε αν διακοπεί. Πριν από τα μοντέλα ελέγχει το αποτύπωμα του σετ (sha256 του παγώματος) και ότι
ο τελικός έλεγχος είναι ανοιχτός. Ανάλυση: scripts/compare_m32.py. Θέλει το Ollama ανοιχτό.

    PYTHONPATH=.:app venv/bin/python scripts/run_m32.py
    PYTHONPATH=.:app venv/bin/python scripts/run_m32.py --set validator/claude_m28_test --limit 3 --sheet /tmp/x.csv
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from multiagent import build, evaluate, llm, welcome      # noqa: E402
from multiagent.state import Session                       # noqa: E402

SET = "validator/claude_m32_test"
FROZEN = "ab568b46b2aa60416b97984e74b908fc77b12c62a719dc2b9ca62e3655812674"     # 19/12/2026 04:04:03
CONFIG = "32η μέτρηση: προεπιλογή (final on)"
SHEET = "multiagent_m32.csv"
NOTES = tuple(welcome.TEXT[lang]["final_note"] for lang in welcome.TEXT)
FAILED = "το μοντέλο δεν απάντησε"                          # validator.check_final, όταν το μοντέλο αποτυγχάνει
FIELDS = ["config", "set", "id", "type", "lang", "expect", "correct", "partial", "answered", "correct_off",
          "partial_off", "answered_off", "opt", "labels", "how", "segments", "clarify", "answered_segs", "unsure",
          "final_checks", "final_fail", "final_errors", "notes", "s_final", "seconds", "s_welcome", "s_security",
          "s_validator", "llm_calls", "final_detail", "text", "reply", "trace"]


def without_notes(text: str) -> str:
    """Η απάντηση όπως θα ήταν με final=false."""
    for note in NOTES:
        text = text.replace("\n\n" + note, "")
    return text


def row(pipe, sname: str, q: dict) -> dict:
    reply = pipe.run(q["text"], Session())
    c, p, a = evaluate.grade(q, reply.text)
    off = without_notes(reply.text)
    co, po, ao = evaluate.grade(q, off)
    by = collections.defaultdict(float)
    for s in reply.trace:
        by[s.agent] += s.seconds
    finals = [s for s in reply.trace if s.agent == "validator" and s.action == "final"]
    segs = reply.segments
    return {
        "config": CONFIG, "set": sname, "id": q["id"], "type": q["type"], "lang": q.get("lang", ""),
        "expect": q["expect"], "correct": c, "partial": p, "answered": a,
        "correct_off": co, "partial_off": po, "answered_off": ao,
        "opt": evaluate.option_hit(q, reply.options),
        "labels": "|".join(s.label for s in segs) or "smalltalk",
        "how": "|".join(s.how or s.status for s in segs),
        "segments": len(segs), "clarify": sum(s.status == "clarify" for s in segs),
        "answered_segs": sum(s.status == "answered" for s in segs),
        # απαντήσεις με «Μάλλον ψάχνετε αυτό:» (pipeline.unsure=show)· οι άλλες είναι ευθείες
        "unsure": sum(s.status == "answered" and bool(s.unsure) for s in segs),
        "final_checks": len(finals), "final_fail": sum(s.final_ok is False for s in segs),
        "final_errors": sum(s.detail.startswith(FAILED) for s in finals),
        "notes": sum(reply.text.count(note) for note in NOTES),
        "s_final": round(sum(s.seconds for s in finals), 2), "seconds": reply.seconds,
        "s_welcome": round(by["welcome"], 2), "s_security": round(by["security"], 2),
        "s_validator": round(by["validator"], 2), "llm_calls": sum(bool(s.model) for s in reply.trace),
        "final_detail": " ‖ ".join(s.detail for s in finals), "text": q["text"],
        "reply": evaluate.flat(reply.text),
        "trace": " ‖ ".join(f"{s.agent}.{s.action}: {s.detail}" for s in reply.trace)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", default=SET, help="σετ (δοκιμή σε άλλο σετ: χωρίς έλεγχο αποτυπώματος)")
    ap.add_argument("--sheet", default=SHEET, help="αρχείο αποτελεσμάτων (στο reports/, ή πλήρης διαδρομή)")
    ap.add_argument("--limit", type=int, default=None, help="μόνο οι πρώτες ερωτήσεις (δοκιμή)")
    args = ap.parse_args()
    path = evaluate.set_path(args.set)
    if args.set == SET:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != FROZEN:
            raise SystemExit(f"Το σετ άλλαξε μετά το πάγωμα: sha256 {digest}, όχι {FROZEN}")
    pipe = build.pipeline(overrides=["validator.final=true"])   # όπως μετρήθηκε· κλειστός στην προεπιλογή από 20/12
    if not pipe.validator.final_on:
        raise SystemExit("Ο τελικός έλεγχος είναι κλειστός (validator.final=false): η μέτρηση τον θέλει ανοιχτό")
    llm.require([m for m in (pipe.welcome.split_model, pipe.welcome.reform_model, pipe.security.model,
                             pipe.validator.model, pipe.validator.final_model) if m is not None])
    pipe.classifier.load()
    print(f"\n«{CONFIG}»\n{pipe.describe()}\n\nΣετ: {args.set} · αρχείο: {args.sheet}\n", flush=True)
    table = evaluate.Sheet(args.sheet, FIELDS, ("config", "set", "id"))
    for q in evaluate.questions(args.set)[:args.limit]:
        if table.has(CONFIG, args.set, q["id"]):
            continue
        r = row(pipe, args.set, q)
        table.add(r)
        print(f"  {q['id']:6} {q['type']:12} {'✓' if r['correct_off'] else '✗'} σημειώσεις {r['notes']} "
              f"έλεγχοι {r['final_checks']} {r['seconds']:5.1f}s (τελικός {r['s_final']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
