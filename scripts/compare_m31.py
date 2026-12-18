"""
31η μέτρηση: λιγότερα περιττά «μάλλον» (validator.unsure=trust_bert_min, με trust_min 0,75) και
validator.switch_min 0,8, από τις γραμμές μίας εκτέλεσης του tune με την προεπιλογή (reports/tune_validator.csv).
Γράφτηκε πριν από την εκτέλεση και δοκιμάστηκε σε γραμμές παλιότερων μετρήσεων. Μόνο η βιβλιοθήκη της
Python: τρέχει και με python3 -I.

    python3 -I scripts/compare_m31.py [--config ΟΝΟΜΑ] [--set validator/claude_m31_test]

Όλα μετρώνται πάνω στις ίδιες απαντήσεις του Validator. Οι κανόνες του «μάλλον» αλλάζουν μόνο ποιες είναι
ευθείες (στήλες unsure_<κανόνας> του tune). Το switch_min υπολογίζεται εκ των υστέρων, γιατί η απάντηση του
μοντέλου δεν εξαρτάται από αυτό.
  περιττό «μάλλον»  σωστή επιλογή με «μάλλον»
  βγάζει            περιττά «μάλλον» του strict που γίνονται ευθείες με τον κανόνα
  νέες ευθ. λάθος   λάθος επιλογές με «μάλλον» στο strict που γίνονται ευθείες με τον κανόνα
  w*                4 × νέες ευθείες λάθος / βγάζει. Με βάρη 5 (ευθεία λάθος) και 1 (λάθος με «μάλλον»),
                    αν το περιττό «μάλλον» έχει βάρος πάνω από w*, ο κανόνας κοστίζει λιγότερο από το strict
  switch_min 0,8    σίγουρο BERT, ο Validator διαφωνεί με την 1η του (pick=other) με πιθανότητα κάτω από 0,8 →
                    μένει η 1η του BERT, σωστή αν bert_right· η απάντηση μένει με «μάλλον» (validator.unsure_of)
  καθαρά            σωστή η 1η του BERT − σωστός ο Validator, εκεί όπου ενεργοποιείται
Κανόνες απόφασης και προβλέψεις 151–160: reports/multiagent.md, 31η μέτρηση.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "reports" / "tune_validator.csv"
CONFIG = "31η μέτρηση: trust_bert_min και switch_min, προεπιλογή"
SET = "validator/claude_m31_test"
TRUST_MIN, SWITCH_MIN = 0.75, 0.8
RIGHT, WRONG, MISSED = "σωστή επιλογή", "λάθος επιλογή", "καμία, ενώ υπήρχε σωστή"
OUTCOMES = (RIGHT, WRONG, MISSED, "καμία, σωστά", "χωρίς υποψήφιους")
COSTS = {"straight_wrong": 5, "hedged_wrong": 1, "none_missed": 1}        # όπως το tune.COSTS


def b(v) -> bool:
    return str(v) == "True"


def num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def tbm(r: dict, x: float = TRUST_MIN) -> bool:
    """«Μάλλον» με trust_bert_min και όριο x, από τις στήλες strict και trust_bert. Οι λόγοι πριν από την
    πιθανότητα (validator.unsure_of) είναι ίδιοι σε όλους τους κανόνες. Με σίγουρο BERT: «μάλλον» αν το βάζει
    το trust_bert, ή αν το βάζει το strict και η πιθανότητα είναι κάτω από x. Με αβέβαιο BERT: όπως το strict."""
    if not b(r["confident"]):
        return b(r["unsure_strict"])
    p = num(r["prob"])
    return b(r["unsure_trust_bert"]) or (b(r["unsure_strict"]) and p is not None and p < x)


def trust_min_rule(rows: list) -> tuple:
    """Η στήλη του trust_bert_min, αν υπάρχει σε όλες τις γραμμές (εκτελέσεις από 18/12). Αλλιώς ο τύπος."""
    if all(r.get("unsure_trust_bert_min") not in (None, "") for r in rows):
        return (lambda r: b(r["unsure_trust_bert_min"])), "στήλη του tune"
    return tbm, "τύπος (η στήλη λείπει)"


def tally(rows: list, hedged) -> Counter:
    t = Counter()
    for r in rows:
        if r["outcome"] in (RIGHT, WRONG):
            t[("αβέβαιη " if hedged(r) else "ευθεία ") + ("σωστή" if r["outcome"] == RIGHT else "λάθος")] += 1
    return t


def cost(rows: list, hedged) -> float:
    total = 0
    for r in rows:
        if r["outcome"] == WRONG:
            total += COSTS["hedged_wrong"] if hedged(r) else COSTS["straight_wrong"]
        elif r["outcome"] == MISSED:
            total += COSTS["none_missed"]
    return total / len(rows) if rows else 0.0


def versus(rows: list, hedged) -> tuple:
    """Σε σχέση με το strict: (βγάζει, νέες ευθείες λάθος, «μάλλον» που προστίθενται· το τελευταίο πρέπει 0)."""
    strict = [r for r in rows if r["outcome"] in (RIGHT, WRONG) and b(r["unsure_strict"])]
    removed = [r for r in strict if r["outcome"] == RIGHT and not hedged(r)]
    new = [r for r in strict if r["outcome"] == WRONG and not hedged(r)]
    added = [r for r in rows if r["outcome"] in (RIGHT, WRONG) and not b(r["unsure_strict"]) and hedged(r)]
    return removed, new, added


def pct(a: int, n: int) -> str:
    return f"{a}/{n} ({100 * a / n:.0f}%)" if n else "—"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet", default=str(SHEET))
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--set", default=SET)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.sheet, encoding="utf-8"))
            if r["config"] == args.config and r["set"] == args.set]
    if not rows:
        raise SystemExit(f"Καμία γραμμή για «{args.config}» στο {args.set}.")
    lang = {q["id"]: q.get("lang", "") for q in
            csv.DictReader(open(ROOT / "multiagent" / "sets" / f"{args.set}.csv", encoding="utf-8"))}
    svc = [r for r in rows if r["type"] != "out_of_scope"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    given = [r for r in rows if r["outcome"] in (RIGHT, WRONG)]
    by_min, source = trust_min_rule(rows)
    rules = {"strict": lambda r: b(r["unsure_strict"]), "trust_bert": lambda r: b(r["unsure_trust_bert"]),
             "trust_bert_min": by_min}

    print(f"# {args.config} · {args.set}\n\n{len(rows)} γραμμές: υπηρεσίες {len(svc)}, εκτός {len(oos)}. "
          f"trust_bert_min: {source}.\n\n| αποτέλεσμα | υπηρεσίες | εκτός |\n|---|---|---|")
    for k in OUTCOMES:
        print(f"| {k} | {sum(r['outcome'] == k for r in svc)} | {sum(r['outcome'] == k for r in oos)} |")

    # ── έλεγχος: οι κανόνες είναι φωλιασμένοι, και η στήλη του tune συμφωνεί με τον τύπο ──
    nest = sum((rules["trust_bert"](r) and not by_min(r)) or (by_min(r) and not rules["strict"](r)) for r in given)
    unsure_bert = sum(not b(r["confident"]) and by_min(r) != rules["strict"](r) for r in given)
    formula = sum(by_min(r) != tbm(r) for r in given)
    print(f"\n## Έλεγχος\n\n- trust_bert ⊆ trust_bert_min ⊆ strict: {nest} παραβιάσεις\n"
          f"- με αβέβαιο BERT, trust_bert_min = strict: {unsure_bert} παραβιάσεις\n"
          f"- στήλη = τύπος του validator.unsure_of: {formula} διαφορές")

    # ── οι κανόνες του «μάλλον» ──
    n_right = sum(r["outcome"] == RIGHT for r in rows)
    print("\n## Κανόνες του «μάλλον», στις ίδιες απαντήσεις\n\n| κανόνας | ευθείες σωστές / λάθος | "
          "με «μάλλον» σωστές / λάθος | «μάλλον» στις σωστές | κόστος (5/1/1) | βγάζει | νέες ευθείες λάθος | w* |\n"
          "|---|---|---|---|---|---|---|---|")
    vs = {}
    for name, hedged in rules.items():
        t = tally(rows, hedged)
        vs[name] = versus(rows, hedged)
        removed, new, _ = vs[name]
        w = f"{4 * len(new) / len(removed):.2f}" if removed else "—"
        print(f"| {name} | {t['ευθεία σωστή']} / {t['ευθεία λάθος']} | {t['αβέβαιη σωστή']} / {t['αβέβαιη λάθος']} | "
              f"{pct(t['αβέβαιη σωστή'], n_right)} | {cost(rows, hedged):.3f} | {len(removed)} | {len(new)} | {w} |")
    for name in ("trust_bert_min", "trust_bert"):
        for r in vs[name][1]:
            print(f"- νέα ευθεία λάθος με {name}: {r['id']} ({r['type']}, πιθανότητα {r['prob']}) → «{r['chosen']}» "
                  f"· {r['text'][:80]}")
    print("\nΓια πληροφορία, με άλλο trust_min (εκ των υστέρων· δεν αλλάζει την απόφαση):")
    for x in (0.70, 0.80, 0.85):
        removed, new, _ = versus(rows, lambda r, x=x: tbm(r, x))
        print(f"- {x:.2f}: βγάζει {len(removed)}, νέες ευθείες λάθος {len(new)}")

    print("\n### Ανά γλώσσα (υπηρεσίες)\n\n| γλώσσα | ερωτήσεις | σωστή επιλογή | «μάλλον» στις σωστές, strict → "
          "trust_bert_min | νέες ευθείες λάθος |\n|---|---|---|---|---|")
    for lg in sorted({lang.get(r["id"], "") for r in svc}):
        g = [r for r in svc if lang.get(r["id"], "") == lg]
        ok = [r for r in g if r["outcome"] == RIGHT]
        print(f"| {lg or '—'} | {len(g)} | {pct(len(ok), len(g))} | {sum(rules['strict'](r) for r in ok)} → "
              f"{sum(by_min(r) for r in ok)} | {len(versus(g, by_min)[1])} |")

    # ── switch_min 0,8 ──
    sw = [r for r in given if b(r["confident"]) and r["pick"] == "other" and num(r["prob"]) is not None
          and num(r["prob"]) < SWITCH_MIN]
    val = sum(r["outcome"] == RIGHT for r in sw)
    bert = sum(r["type"] != "out_of_scope" and b(r["bert_right"]) for r in sw)
    net = bert - val
    print(f"\n## switch_min {SWITCH_MIN} (εκ των υστέρων)\n\n- ενεργοποιείται: {len(sw)} · σωστός ο Validator: {val} · "
          f"σωστή η 1η του BERT: {bert} · καθαρά {net:+d}\n- κόστος ανά ερώτηση: {-net / len(rows):+.4f} "
          "(οι ευθείες λάθος δεν αλλάζουν)")
    for r in sw:
        who = ("σωστός ο Validator" if r["outcome"] == RIGHT else
               "σωστή η 1η του BERT" if r["type"] != "out_of_scope" and b(r["bert_right"]) else "λάθος και οι δύο")
        print(f"  - {r['id']} ({r['type']}, {r['prob']}): {who} · Validator «{r['chosen']}» · {r['text'][:70]}")

    # ── κανόνες απόφασης ──
    removed, new, added = vs["trust_bert_min"]
    checks = nest + unsure_bert + formula + len(added)
    if checks:
        d_min = "πρώτα ψάχνουμε την αιτία των διαφορών του ελέγχου"
    elif len(new) <= 1 and len(removed) >= 20:
        d_min = "προτείνεται"
    elif len(new) >= 3 or len(removed) < 10:
        d_min = "δεν προτείνεται"
    else:
        d_min = "ασαφές: αποφασίζει ο χρήστης"
    d_sw = "προτείνεται" if net >= 2 else ("δεν προτείνεται" if net <= 0 else "ασαφές: αποφασίζει ο χρήστης")
    print("\n## Κανόνες απόφασης\n\n| κανόνας | τιμή | αποτέλεσμα |\n|---|---|---|")
    print(f"| έλεγχος | {checks} διαφορές | {'περνά' if not checks else 'σταματά'} |")
    print(f"| trust_bert_min: νέες ευθείες λάθος ≤ 1 και βγάζει ≥ 20 | {len(new)} και {len(removed)} | {d_min} |")
    print(f"| switch_min 0,8: καθαρά ≥ +2 | {net:+d} | {d_sw} |")

    # ── προβλέψεις ──
    t = tally(rows, rules["strict"])
    share = t["αβέβαιη σωστή"] / n_right if n_right else -1
    none_ok = sum(r["outcome"] == "καμία, σωστά" for r in oos)
    right_svc = sum(r["outcome"] == RIGHT for r in svc)
    missed = sum(r["outcome"] == MISSED for r in svc)
    rm_tb, new_tb, _ = vs["trust_bert"]
    preds = [(151, "εκτός: «καμία, σωστά» 42–49", 42 <= none_ok <= 49, f"{none_ok}"),
             (152, "υπηρεσίες: σωστή επιλογή 188–210", 188 <= right_svc <= 210, f"{right_svc}"),
             (153, "υπηρεσίες: «καμία, ενώ υπήρχε σωστή» 6–19", 6 <= missed <= 19, f"{missed}"),
             (154, "ευθείες λάθος με strict 0–3", t["ευθεία λάθος"] <= 3, f"{t['ευθεία λάθος']}"),
             (155, "«μάλλον» στις σωστές με strict 40–56%", 0.40 <= share <= 0.56, f"{100 * share:.0f}%"),
             (156, "trust_bert_min: βγάζει 24–48", 24 <= len(removed) <= 48, f"{len(removed)}"),
             (157, "trust_bert_min: νέες ευθείες λάθος 0–3", len(new) <= 3, f"{len(new)}"),
             (158, "trust_bert: βγάζει 32–60 και νέες ευθείες λάθος 0–5", 32 <= len(rm_tb) <= 60 and len(new_tb) <= 5,
              f"{len(rm_tb)} και {len(new_tb)}"),
             (159, "switch_min: ενεργοποιείται 2–10 φορές", 2 <= len(sw) <= 10, f"{len(sw)}"),
             (160, "switch_min: καθαρά −1 έως +4", -1 <= net <= 4, f"{net:+d}")]
    print("\n## Προβλέψεις 151–160\n\n| # | πρόβλεψη | τιμή | σωστή |\n|---|---|---|---|")
    for n, text, ok, value in preds:
        print(f"| {n} | {text} | {value} | {'ναι' if ok else 'όχι'} |")
    print(f"\nΣωστές προβλέψεις: {sum(ok for _, _, ok, _ in preds)} από τις {len(preds)}.")


if __name__ == "__main__":
    main()
