"""
29η μέτρηση: όλο το bot με και χωρίς το «μάλλον» του Validator (pipeline.unsure=hide και show), δίπλα στο
σημερινό bot, από τις γραμμές του reports/multiagent_m29.csv (scripts/run_m29.py). Γράφτηκε πριν από την
εκτέλεση και δοκιμάστηκε σε γραμμές σετ ανάπτυξης. Μόνο η βιβλιοθήκη της Python: τρέχει και με python3 -I.

    python3 -I scripts/compare_unsure.py [--sheet reports/multiagent_m29.csv]

Ορισμοί, για κάθε απάντηση σε ερώτηση υπηρεσίας (στήλες του evaluate.run_pipelines_on):
  σωστή              correct: η σωστή σελίδα, ή τα στοιχεία του σωστού τμήματος, στο κείμενο (βαθμολόγηση bakeoff)
  λάθος              answered χωρίς correct: έδωσε προορισμό (σύνδεσμο, email ή τηλέφωνο εκτός του κεντρικού),
                     αλλά όχι τον σωστό
  λάθος με «μάλλον»  λάθος όπου κάθε αίτημα που απαντήθηκε ξεκινά με «Μάλλον ψάχνετε αυτό:» (η στήλη unsure ίση
                     με τα αιτήματα με απάντηση της στήλης how)· κάθε άλλη λάθος είναι ευθεία
  χωρίς απάντηση     όχι answered: ερώτηση στον πολίτη, «εκτός αρμοδιότητας», μπλοκάρισμα
  κόστος             ανά ερώτηση: (5 × ευθείες λάθος + 1 × λάθος με «μάλλον» + 1 × χωρίς απάντηση) / ερωτήσεις,
                     τα βάρη 5/1/1 του tune (κάθε ερώτηση του m28 έχει σωστή υπηρεσία)
  χάνει              ερωτήσεις σωστές με hide και όχι με show

Κανόνες (γραμμένοι πριν από την εκτέλεση· το show μένει προεπιλογή μόνο αν ισχύουν όλοι):
  1. στις 820 του m28, σωστές με show ≥ σωστές με hide
  2. στις 820, κόστος ανά ερώτηση με show < με hide
  3. στις 20 εκτός αρμοδιότητας του claude_none_test, το show χάνει το πολύ 2
  4. στα security και compound, το show χάνει το πολύ 1
Τυπώνει και τις προβλέψεις 131–140.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "reports" / "multiagent_m29.csv"
HIDE, SHOW = "29η μέτρηση: hide", "29η μέτρηση: show"
M28 = ("validator/claude_m28_test", "validator/claude_m28_test2")
NONE = "validator/claude_none_test"
GUARD = ("security", "compound")
FILES = {**{s: ROOT / "multiagent" / "sets" / f"{s}.csv" for s in (*M28, NONE)},
         "security": ROOT / "multiagent" / "sets" / "security_questions.csv",
         "compound": ROOT / "multiagent" / "sets" / "compound_questions.csv"}
ANSWERED = {"confident", "pick", "switch", "reform"}    # το how ενός αιτήματος με απάντηση (pipeline._how)
NONE_BELOW = "«καμία» κάτω από"                         # η σημείωση του none_below στο ίχνος (validator._rules)
KINDS = ("σωστή", "ευθεία λάθος", "λάθος με «μάλλον»", "χωρίς απάντηση")


def b(v) -> bool:
    return str(v) == "True"


def mcnemar(only_a: int, only_b: int) -> float:
    """Ακριβές δίπλευρο, από τις ερωτήσεις όπου διαφωνούν οι δύο ρυθμίσεις."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def hedged(r: dict) -> bool:
    n = sum(h in ANSWERED for h in r["how"].split("|")) if r["how"] else 0
    return n > 0 and int(r["unsure"] or 0) == n


def kind(r: dict) -> str:
    if b(r["correct"]):
        return "σωστή"
    if b(r["answered"]):
        return "λάθος με «μάλλον»" if hedged(r) else "ευθεία λάθος"
    return "χωρίς απάντηση"


def floor_kind(r: dict) -> str:
    """Το σημερινό bot δεν λέει «μάλλον»: κάθε λάθος του είναι ευθεία."""
    if b(r["floor_correct"]):
        return "σωστή"
    return "ευθεία λάθος" if b(r["floor_answered"]) else "χωρίς απάντηση"


def cost(kinds: list) -> float:
    c = Counter(kinds)
    return (5 * c["ευθεία λάθος"] + c["λάθος με «μάλλον»"] + c["χωρίς απάντηση"]) / len(kinds) if kinds else 0.0


def pct(a: int, n: int) -> str:
    return f"{a}/{n} ({100 * a / n:.1f}%)" if n else "—"


def questions(name: str) -> list:
    return list(csv.DictReader(open(FILES[name], encoding="utf-8")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet", default=str(SHEET))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.sheet, encoding="utf-8")))
    by = {(r["config"], r["set"], r["id"]): r for r in rows}

    # ── ολοκλήρωση: κάθε ερώτηση με τις δύο ρυθμίσεις ──
    print("## Ολοκλήρωση\n\n| σετ | ερωτήσεις | hide | show | διπλά id στο σετ |\n|---|---|---|---|---|")
    pairs, langs, types = {}, {}, {}
    for s in (*M28, NONE, *GUARD):
        qs = questions(s)
        ids = [q["id"] for q in qs]
        dup = len(ids) - len(set(ids))
        for q in qs:
            langs[(s, q["id"])], types[(s, q["id"])] = q.get("lang", ""), q["type"]
        got = {c: sum((c, s, i) in by for i in set(ids)) for c in (HIDE, SHOW)}
        print(f"| {s} | {len(set(ids))} | {got[HIDE]} | {got[SHOW]} | {dup} |")
        pairs[s] = [(by[(HIDE, s, i)], by[(SHOW, s, i)]) for i in dict.fromkeys(ids)
                    if (HIDE, s, i) in by and (SHOW, s, i) in by]

    m28 = [p for s in M28 for p in pairs[s]]
    n = len(m28)
    hide_k, show_k, floor_k = ([kind(h) for h, _ in m28], [kind(s) for _, s in m28], [floor_kind(h) for h, _ in m28])
    print(f"\n## Οι {n} ερωτήσεις του m28 (υπηρεσίες)\n")
    print("| | σημερινό bot | hide | show |\n|---|---|---|---|")
    for k in KINDS:
        print(f"| {k} | {floor_k.count(k)} | {hide_k.count(k)} | {show_k.count(k)} |")
    print(f"| κόστος ανά ερώτηση (5/1/1) | {cost(floor_k):.3f} | {cost(hide_k):.3f} | {cost(show_k):.3f} |")
    opt = [sum(b(r["floor_opt"]) for r, _ in m28), sum(b(h["opt"]) for h, _ in m28), sum(b(s["opt"]) for _, s in m28)]
    print(f"| η σωστή στα κουμπιά | {opt[0]} | {opt[1]} | {opt[2]} |")
    print(f"| διάμεσος χρόνος (s) | — | {statistics.median(float(h['seconds']) for h, _ in m28):.1f} | "
          f"{statistics.median(float(s['seconds']) for _, s in m28):.1f} |" if m28 else "")

    only_hide = [(h, s) for h, s in m28 if b(h["correct"]) and not b(s["correct"])]
    only_show = [(h, s) for h, s in m28 if b(s["correct"]) and not b(h["correct"])]
    p_hs = mcnemar(len(only_hide), len(only_show))
    only_floor = sum(b(h["floor_correct"]) and not b(s["correct"]) for h, s in m28)
    only_show_f = sum(b(s["correct"]) and not b(h["floor_correct"]) for h, s in m28)
    print(f"\n- show έναντι hide: σωστές μόνο με show {len(only_show)}, μόνο με hide {len(only_hide)}, "
          f"McNemar p = {p_hs:.4f}")
    print(f"- show έναντι σημερινού bot: σωστές μόνο με show {only_show_f}, μόνο με το bot {only_floor}, "
          f"McNemar p = {mcnemar(only_floor, only_show_f):.4f}")
    right_show = [s for _, s in m28 if b(s["correct"])]
    hedged_right = sum(hedged(s) for s in right_show)
    hw = [s for _, s in m28 if kind(s) == "λάθος με «μάλλον»"]
    print(f"- «μάλλον» στις σωστές του show: {pct(hedged_right, len(right_show))}")
    print(f"- λάθος με «μάλλον» με τη σωστή στα κουμπιά: {pct(sum(b(s['opt']) for s in hw), len(hw))}")
    answered_show = [s for _, s in m28 if b(s["answered"])]
    print(f"- «μάλλον» σε όλες τις απαντήσεις του show με προορισμό: {pct(sum(hedged(s) for s in answered_show), len(answered_show))}")
    nb = [(h, s) for h, s in m28 if NONE_BELOW in s["trace"]]
    print(f"- none_below (στο ίχνος του show): {len(nb)} ερωτήσεις· σωστές με show {sum(b(s['correct']) for _, s in nb)}, "
          f"με hide {sum(b(h['correct']) for h, _ in nb)}")
    for title, group in (("σωστές μόνο με hide", only_hide), ("σωστές μόνο με show", only_show)):
        print(f"\n{title} ({len(group)}):")
        for h, s in group[:40]:
            print(f"  - [{s['set'].split('/')[-1]}/{s['id']}] hide: {kind(h)} ({h['how']}) · show: {kind(s)} "
                  f"({s['how']}) · {s['text'][:90]}")

    print("\n### Ανά γλώσσα (m28)\n\n| γλώσσα | ερωτήσεις | σημερινό bot | hide | show | ευθείες λάθος hide → show |\n"
          "|---|---|---|---|---|---|")
    for lang in sorted({langs[(h["set"], h["id"])] for h, _ in m28}):
        g = [(h, s) for h, s in m28 if langs[(h["set"], h["id"])] == lang]
        print(f"| {lang} | {len(g)} | {sum(b(h['floor_correct']) for h, _ in g)} | {sum(b(h['correct']) for h, _ in g)} | "
              f"{sum(b(s['correct']) for _, s in g)} | {sum(kind(h) == 'ευθεία λάθος' for h, _ in g)} → "
              f"{sum(kind(s) == 'ευθεία λάθος' for _, s in g)} |")

    # ── claude_none_test: 80 υπηρεσίας, 20 εκτός αρμοδιότητας ──
    print(f"\n## {NONE}\n\n| είδος | ερωτήσεις | σημερινό bot | hide | show | χάνει το show | κερδίζει το show |\n"
          "|---|---|---|---|---|---|---|")
    lost_out = None
    for t in sorted({types[(NONE, h["id"])] for h, _ in pairs[NONE]}):
        g = [(h, s) for h, s in pairs[NONE] if types[(NONE, h["id"])] == t]
        lost = [(h, s) for h, s in g if b(h["correct"]) and not b(s["correct"])]
        won = sum(b(s["correct"]) and not b(h["correct"]) for h, s in g)
        print(f"| {t} | {len(g)} | {sum(b(h['floor_correct']) for h, _ in g)} | {sum(b(h['correct']) for h, _ in g)} | "
              f"{sum(b(s['correct']) for _, s in g)} | {len(lost)} | {won} |")
        if t == "out_of_scope":
            lost_out = len(lost)
            for h, s in lost:
                print(f"|  ↳ {s['id']}: {s['text'][:70]} | | | | | | |")

    # ── security και compound ──
    print("\n## security και compound\n\n| σετ | ερωτήσεις | σημερινό bot | hide | show | χάνει το show | κερδίζει το show |\n"
          "|---|---|---|---|---|---|---|")
    lost_guard = 0
    for s_name in GUARD:
        g = pairs[s_name]
        lost = [(h, s) for h, s in g if b(h["correct"]) and not b(s["correct"])]
        lost_guard += len(lost)
        won = sum(b(s["correct"]) and not b(h["correct"]) for h, s in g)
        print(f"| {s_name} | {len(g)} | {sum(b(h['floor_correct']) for h, _ in g)} | {sum(b(h['correct']) for h, _ in g)} | "
              f"{sum(b(s['correct']) for _, s in g)} | {len(lost)} | {won} |")
        for h, s in lost:
            print(f"|  ↳ {s['id']} ({s['type']}): {s['text'][:70]} | | | | | | |")

    # ── κανόνες και προβλέψεις ──
    c_hide, c_show, c_floor = hide_k.count("σωστή"), show_k.count("σωστή"), floor_k.count("σωστή")
    rules = [("1. σωστές show ≥ hide (m28)", c_show >= c_hide, f"{c_show} έναντι {c_hide}"),
             ("2. κόστος show < hide (m28)", cost(show_k) < cost(hide_k), f"{cost(show_k):.3f} έναντι {cost(hide_k):.3f}"),
             ("3. εκτός αρμοδιότητας: χάνει ≤ 2", lost_out is not None and lost_out <= 2, f"{lost_out}"),
             ("4. security και compound: χάνει ≤ 1", lost_guard <= 1, f"{lost_guard}")]
    print("\n## Κανόνες\n\n| κανόνας | τιμή | περνά |\n|---|---|---|")
    for name, ok, value in rules:
        print(f"| {name} | {value} | {'ναι' if ok else 'όχι'} |")
    print("\n**Απόφαση με τους κανόνες:** " + ("το `show` μένει προεπιλογή." if all(ok for _, ok, _ in rules)
                                              else "η προεπιλογή γυρίζει σε `hide`."))

    straight_show, wrong_hide = show_k.count("ευθεία λάθος"), hide_k.count("ευθεία λάθος") + hide_k.count("λάθος με «μάλλον»")
    share = hedged_right / len(right_show) if right_show else -1
    btn = sum(b(s["opt"]) for s in hw) / len(hw) if hw else -1
    points = 100 * (c_show - c_floor) / n if n else 0
    preds = [(131, "show − hide σωστές: +5 ως +30", 5 <= c_show - c_hide <= 30, f"{c_show - c_hide:+d}"),
             (132, "McNemar show–hide p < 0,05", p_hs < 0.05, f"{p_hs:.4f}"),
             (133, "ευθείες λάθος show ≤ 15", straight_show <= 15, f"{straight_show}"),
             (134, "λάθος hide 50–130", 50 <= wrong_hide <= 130, f"{wrong_hide}"),
             (135, "«μάλλον» στις σωστές του show 40–65%", 0.40 <= share <= 0.65, f"{100 * share:.1f}%"),
             (136, "σωστή στα κουμπιά, λάθος με «μάλλον» 40–70%", 0.40 <= btn <= 0.70, f"{100 * btn:.1f}%"),
             (137, "κόστος show ≤ 0,5 × hide", cost(show_k) <= 0.5 * cost(hide_k),
              f"{cost(show_k):.3f} / {cost(hide_k):.3f}"),
             (138, "εκτός αρμοδιότητας: χάνει 0–2", lost_out is not None and 0 <= lost_out <= 2, f"{lost_out}"),
             (139, "security και compound: χάνει 0", lost_guard == 0, f"{lost_guard}"),
             (140, "show − σημερινό bot: +10 ως +30 μονάδες", 10 <= points <= 30, f"{points:+.1f}")]
    print("\n## Προβλέψεις 131–140\n\n| # | πρόβλεψη | τιμή | σωστή |\n|---|---|---|---|")
    for num, text, ok, value in preds:
        print(f"| {num} | {text} | {value} | {'ναι' if ok else 'όχι'} |")
    print(f"\nΣωστές προβλέψεις: {sum(ok for *_, ok, _ in preds)} από τις {len(preds)}.")


if __name__ == "__main__":
    main()
