"""
32η μέτρηση: ο τελικός έλεγχος του Validator (validator.final) σε όλο το bot, από τις γραμμές του
reports/multiagent_m32.csv (scripts/run_m32.py). Γράφτηκε πριν από την εκτέλεση. Δοκιμάστηκε σε γραμμές της 29ης
(μεταφερμένες στη μορφή του m32) και σε δοκιμαστική εκτέλεση 3 ερωτήσεων παλιού σετ. Μόνο η βιβλιοθήκη της Python:
τρέχει και με python3 -I.

    python3 -I scripts/compare_m32.py [--sheet reports/multiagent_m32.csv]

Η απάντηση κρίνεται χωρίς τις σημειώσεις του τελικού ελέγχου (στήλες *_off), δηλαδή όπως θα ήταν με final=false.
Η σημείωση δεν αλλάζει τον προορισμό, μόνο προσθέτει μια πρόταση στο τέλος.

Ορισμοί, ανά ερώτηση (όπως στην 29η, scripts/compare_unsure.py):
  σωστή                  correct_off (evaluate.grade· στις εκτός αρμοδιότητας: χωρίς σύνδεσμο υπηρεσίας)
  λάθος με «μάλλον»      όχι σωστή, με απάντηση, και κάθε αίτημα με απάντηση ξεκινά με «Μάλλον ψάχνετε αυτό:»
  ευθεία λάθος           κάθε άλλη όχι σωστή με απάντηση
  χωρίς απάντηση         καμία απάντηση με προορισμό
  με σημείωση            final_fail ≥ 1: ο τελικός έλεγχος είπε «όχι» σε τουλάχιστον ένα αίτημα, και η απάντηση
                         κλείνει με «Αν αυτό δεν καλύπτει ό,τι ρωτήσατε, …»
  Dc, Hc                 ευθείες λάθος / λάθος με «μάλλον» με σημείωση (υπηρεσίες και εκτός αρμοδιότητας)
  N_ok                   σωστές απαντήσεις σε υπηρεσίες με σημείωση
  N_bad                  Dc + Hc
  w**                    4 × Dc / N_ok. Με τα βάρη 5/1/1, η σημείωση κάνει την ευθεία λάθος σαν λάθος με «μάλλον»
                         (5 → 1). Αν μια περιττή σημείωση κοστίζει πάνω από w**, το final=false έχει μικρότερο κόστος.

Κανόνες (γράφτηκαν πριν από την εκτέλεση· την προεπιλογή την αλλάζει μόνο ο χρήστης):
  0. Πρώτα οι έλεγχοι: ένας τελικός έλεγχος ανά αίτημα με απάντηση· όσες σημειώσεις στο κείμενο, τόσα «όχι»·
     αποτυχίες του μοντέλου το πολύ 2% των ελέγχων. Αν κάτι δεν ισχύει, πρώτα η αιτία, μετά η απόφαση.
  1. Προτείνεται final=false, αν Dc ≤ 1, w** ≤ 0,20 και N_ok > N_bad.
  2. Μένει final=true, αν Dc ≥ 3, ή αν N_bad ≥ N_ok με N_bad > 0.
  3. Αλλιώς ασαφές: γράφονται το w** και ο χρόνος, και αποφασίζει ο χρήστης (GRE-34).
Τυπώνει και τις προβλέψεις 161–170.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "reports" / "multiagent_m32.csv"
ANSWERED = {"confident", "pick", "switch", "reform"}
KINDS = ("σωστή", "ευθεία λάθος", "λάθος με «μάλλον»", "χωρίς απάντηση")
WRONG = ("ευθεία λάθος", "λάθος με «μάλλον»")
# (αριθμός, τι, κέντρο, κάτω, πάνω): γράφτηκαν πριν από την εκτέλεση (19/12/2026)
PREDICTIONS = [
    ("161", "υπηρεσίες: σωστές", 400, 378, 420),
    ("162", "υπηρεσίες: ευθείες λάθος", 5, 2, 10),
    ("163", "υπηρεσίες: λάθος με «μάλλον»", 35, 22, 50),
    ("164", "«μάλλον» στις σωστές (%)", 32, 25, 42),
    ("165", "N_ok: σωστές με σημείωση", 12, 5, 22),
    ("166", "N_bad: λάθος με σημείωση", 5, 1, 11),
    ("167", "Dc: ευθείες λάθος με σημείωση", 0, 0, 2),
    ("168", "εκτός: λάθος, από τις 50", 6, 2, 12),
    ("169α", "τελικός έλεγχος: διάμεση διάρκεια (s)", 1.0, 0.7, 1.5),
    ("169β", "τελικός έλεγχος: μερίδιο του χρόνου (%)", 10, 6, 15),
]
PREDICTED_RULE = "κανόνας 1"                                # 170


def b(v) -> bool:
    return str(v) == "True"


def n(v) -> int:
    return int(float(v or 0))


def f(v) -> float:
    return float(v or 0)


def answered_parts(r: dict) -> int:
    return sum(h in ANSWERED for h in r["how"].split("|")) if r["how"] else 0


def hedged(r: dict) -> bool:
    """Κάθε αίτημα με απάντηση έχει «μάλλον» (όπως στο compare_unsure.py)."""
    k = answered_parts(r)
    return k > 0 and n(r["unsure"]) == k


def kind(r: dict) -> str:
    if b(r["correct_off"]):
        return "σωστή"
    if b(r["answered_off"]):
        return "λάθος με «μάλλον»" if hedged(r) else "ευθεία λάθος"
    return "χωρίς απάντηση"


def noted(r: dict) -> bool:
    return n(r["final_fail"]) > 0


def pct(a: int, total: int) -> str:
    return f"{a}/{total} ({100 * a / total:.1f}%)" if total else "—"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet", default=str(SHEET))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.sheet, encoding="utf-8")))
    svc = [r for r in rows if r["type"] == "service"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    print(f"Γραμμές: {len(rows)} (υπηρεσίες {len(svc)}, εκτός {len(oos)})\n")

    # 0. Έλεγχοι
    checks = sum(n(r["final_checks"]) for r in rows)
    bad_count = [r["id"] for r in rows if not n(r["final_checks"]) == n(r["answered_segs"]) == answered_parts(r)]
    bad_notes = [r["id"] for r in rows if n(r["notes"]) != n(r["final_fail"])]
    errors = sum(n(r["final_errors"]) for r in rows)
    regraded = [r["id"] for r in rows if (r["correct"], r["answered"]) != (r["correct_off"], r["answered_off"])]
    ok0 = not bad_count and not bad_notes and errors <= 0.02 * max(checks, 1)
    print("0. Έλεγχοι")
    print(f"   τελικοί έλεγχοι {checks}· αιτήματα με απάντηση {sum(n(r['answered_segs']) for r in rows)}· "
          f"διαφορές: {bad_count or 'καμία'}")
    print(f"   σημειώσεις στο κείμενο ≠ «όχι»: {bad_notes or 'καμία'}")
    print(f"   αποτυχίες του μοντέλου: {pct(errors, checks)} (όριο 2%)")
    print(f"   ερωτήσεις όπου η σημείωση αλλάζει τη βαθμολογία: {regraded or 'καμία'} (κρίνεται χωρίς σημείωση)")
    print(f"   → {'εντάξει' if ok0 else 'ΠΡΟΣΟΧΗ: πρώτα η αιτία, μετά η απόφαση'}\n")

    # Απαντήσεις και σημειώσεις
    ks = {r["id"]: kind(r) for r in rows}
    c = Counter(ks[r["id"]] for r in svc)
    cn = Counter(ks[r["id"]] for r in svc if noted(r))
    print("Υπηρεσίες: είδος απάντησης · με σημείωση")
    for k in KINDS:
        print(f"   {k:18} {c[k]:4} · {cn[k]}")
    right = [r for r in svc if ks[r["id"]] == "σωστή"]
    right_h = [r for r in right if hedged(r)]
    print(f"   «μάλλον» στις σωστές: {pct(len(right_h), len(right))}· με σημείωση: ευθείες σωστές "
          f"{sum(noted(r) for r in right if not hedged(r))}, σωστές με «μάλλον» {sum(noted(r) for r in right_h)}")
    print(f"   η σωστή στα κουμπιά, όταν η απάντηση δεν είναι σωστή: "
          f"{sum(b(r['opt']) for r in svc if ks[r['id']] != 'σωστή')}")
    co = Counter(ks[r["id"]] for r in oos)
    con = Counter(ks[r["id"]] for r in oos if noted(r))
    wrong_oos = co["ευθεία λάθος"] + co["λάθος με «μάλλον»"]
    print(f"Εκτός αρμοδιότητας: σωστές {co['σωστή']} (με σημείωση {con['σωστή']})· λάθος {wrong_oos} "
          f"(ευθείες {co['ευθεία λάθος']}, με «μάλλον» {co['λάθος με «μάλλον»']})· λάθος με σημείωση "
          f"{con['ευθεία λάθος'] + con['λάθος με «μάλλον»']}")
    print(f"Χωρίς απάντηση με σημείωση (υπηρεσίες): {cn['χωρίς απάντηση']}\n")

    dc = cn["ευθεία λάθος"] + con["ευθεία λάθος"]
    hc = cn["λάθος με «μάλλον»"] + con["λάθος με «μάλλον»"]
    n_ok, n_bad = cn["σωστή"], dc + hc
    w2 = 4 * dc / n_ok if n_ok else (0.0 if dc == 0 else float("inf"))
    print(f"Dc {dc} · Hc {hc} · N_bad {n_bad} · N_ok {n_ok} · w** = 4 × {dc} / {n_ok} = {w2:.3f}")
    print("Οι λάθος με σημείωση:")
    for r in rows:
        if noted(r) and ks[r["id"]] in WRONG:
            print(f"   {r['id']} {ks[r['id']]} · {r['final_detail'][:110]}")

    # Χρόνος
    single = [f(r["s_final"]) for r in rows if n(r["final_checks"]) == 1]
    total = sum(f(r["seconds"]) for r in rows)
    final_s = sum(f(r["s_final"]) for r in rows)
    med = round(statistics.median(single), 2) if single else None
    share = round(100 * final_s / total, 1) if total else 0.0
    print("\nΧρόνος")
    print(f"   τελικός έλεγχος (ερωτήσεις με έναν έλεγχο): διάμεσος {med} s · σύνολο {final_s:.0f} s από "
          f"{total:.0f} s ({share}%)")
    if rows:
        print(f"   ανά ερώτηση: διάμεσος {statistics.median(f(r['seconds']) for r in rows):.2f} s με τον έλεγχο, "
              f"{statistics.median(f(r['seconds']) - f(r['s_final']) for r in rows):.2f} s χωρίς")

    # Για τον υπεύθυνο του pipeline: έλεγχος μόνο στις ευθείες απαντήσεις (πληροφορία, όχι απόφαση της μέτρησης)
    direct_ok = sum(noted(r) for r in right if not hedged(r))
    saved = sum(f(r["s_final"]) for r in rows if hedged(r))
    print("\nΑν ο έλεγχος έτρεχε μόνο στις ευθείες απαντήσεις (για πληροφορία):")
    print(f"   θα έμεναν: Dc {dc}, ευθείες σωστές με σημείωση {direct_ok}· θα έφευγαν: Hc {hc}, "
          f"σωστές με «μάλλον» και σημείωση {n_ok - direct_ok}· χρόνος που γλιτώνεται "
          f"{saved:.0f} s ({100 * saved / total if total else 0:.1f}%)")

    # Απόφαση
    if not ok0:
        verdict = "κανόνας 0: κανένα συμπέρασμα πριν βρεθεί η αιτία"
    elif dc <= 1 and w2 <= 0.20 and n_ok > n_bad:
        verdict = "κανόνας 1: προτείνεται final=false"
    elif dc >= 3 or (n_bad >= n_ok and n_bad > 0):
        verdict = "κανόνας 2: μένει final=true"
    else:
        verdict = f"κανόνας 3: ασαφές (w** {w2:.2f}, χρόνος {share}%): αποφασίζει ο χρήστης"
    print(f"\nΑπόφαση με τους κανόνες: {verdict}")

    actual = {"161": c["σωστή"], "162": c["ευθεία λάθος"], "163": c["λάθος με «μάλλον»"],
              "164": round(100 * len(right_h) / len(right), 1) if right else None, "165": n_ok, "166": n_bad,
              "167": dc, "168": wrong_oos, "169α": med, "169β": share}
    print("\nΠροβλέψεις")
    for num, what, centre, lo, hi in PREDICTIONS:
        got = actual[num]
        inside = "" if got is None else ("μέσα" if lo <= got <= hi else "έξω")
        print(f"   {num}. {what}: πρόβλεψη {centre} ({lo}–{hi}) · {got} {inside}")
    print(f"   170. απόφαση: πρόβλεψη {PREDICTED_RULE} · {verdict.split(':')[0]}")


if __name__ == "__main__":
    main()
