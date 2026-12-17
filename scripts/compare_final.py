"""
Σύγκριση δύο ρυθμίσεων του τελικού ελέγχου του Validator (check_final) στο ίδιο σετ, από τις γραμμές του
reports/tune_final.csv. Γράφτηκε για την 28η μέτρηση (validator.final_page) πριν από την εκτέλεσή της και
δοκιμάστηκε σε γραμμές ανάπτυξης. Μόνο η βιβλιοθήκη της Python: τρέχει και με python3 -I, χωρίς το venv.

    python3 -I scripts/compare_final.py final/m28_test "<config βάσης>" "<config υποψήφιας>"

Τυπώνει πίνακες Markdown:
  - «όχι» σε λάθος απαντήσεις (πιάνει) και σε σωστές (σημείωση χωρίς λόγο), με McNemar ακριβές δίπλευρο
  - AUC της πιθανότητας «ναι» (0,5 = τύχη), χωρίς τις γραμμές όπου το μοντέλο δεν απάντησε
  - ίδιο σημείο λειτουργίας: το όριο της μιας ρύθμισης που πιάνει όσες και η άλλη, και πόσες σημειώσεις δίνει
  - ανά 1.000 απαντήσεις, με 11,2% λάθος (η αναλογία των 926 απαντήσεων των προηγούμενων αναλύσεων)
  - ανά είδος απάντησης, γλώσσα και κατάσταση αντιστοίχισης του σωστού intent (mappings/intent_to_service.csv)
  - διάμεσο χρόνο, γραμμές χωρίς περιγραφή σελίδας (πρέπει να έχουν τις ίδιες αποφάσεις) και τους κανόνες

Είδος απάντησης, από το intent της γραμμής (service) και την κατάστασή του στο mappings/intent_to_service.csv,
όπως διαλέγει το bot (classifier.answer, connector.load_service_table):
  τμήμα             no_service: στοιχεία επικοινωνίας τμήματος
  σελίδα με θέματα  verified/auto: σελίδα των πινάκων με θέματα στο configs/validator/topics/written_pages.yaml
  δήλωση            verified/auto: άλλη σελίδα με τίτλο για καταγγελία, βλάβη ή εγκαταλελειμμένα
  σελίδα            verified/auto: κάθε άλλη σελίδα των πινάκων (σύνδεσμος ή περιεχόμενο της σελίδας)
  llama3.1          κάθε άλλη κατάσταση (proposed): κείμενο που γράφει το llama3.1 του bot

Κανόνες (28η μέτρηση· τα όρια αλλάζουν με --margin και --time):
  1. η υποψήφια λέει «όχι» σε λιγότερες σωστές απαντήσεις, με p < 0,05
  2. πιάνει τουλάχιστον όσες λάθος η βάση, μείον 3% των λάθος γραμμών
  3. διάμεσος χρόνος το πολύ 1,5 φορές της βάσης
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROWS = ROOT / "reports" / "tune_final.csv"
TOPICS = ROOT / "configs" / "validator" / "topics" / "written_pages.yaml"
MAPPING = ROOT / "mappings" / "intent_to_service.csv"
WRONG_SHARE = 0.112
REPORT = re.compile(r"Καταγγελ|Βλάβ|βλάβ|Εγκαταλελειμμέν|εγκαταλελειμμέν")
PROB = re.compile(r"πιθανότητα (\d+(?:\.\d+)?)")
KINDS = ("σελίδα με θέματα", "δήλωση", "σελίδα", "τμήμα", "llama3.1")
FAILED = "το μοντέλο δεν απάντησε"
DESCRIBED = "με την περιγραφή"


def topic_titles() -> set:
    text = TOPICS.read_text(encoding="utf-8")
    return {m.group(1).strip() for m in re.finditer(r"^([^\s#][^:\n]*):\s*$", text, re.M)}


def kind(status: str, title: str, topics: set) -> str:
    if status == "no_service":
        return "τμήμα"
    if status in ("verified", "auto"):
        if title in topics:
            return "σελίδα με θέματα"
        return "δήλωση" if REPORT.search(title) else "σελίδα"
    return "llama3.1"


def mcnemar(b: int, c: int) -> float:
    """Ακριβές δίπλευρο: b, c οι γραμμές όπου διαφωνούν οι δύο ρυθμίσεις."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def auc(right: list, wrong: list) -> float | None:
    """P(πιθανότητα «ναι» σωστής > λάθος), οι ισοπαλίες μισές."""
    if not right or not wrong:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in right for b in wrong)
    return wins / (len(right) * len(wrong))


def fmt_p(p: float) -> str:
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def num(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def load(set_name: str, configs: list) -> tuple:
    name = set_name.split("/", 1)[1] if "/" in set_name else set_name
    with open(ROOT / "multiagent" / "sets" / "final" / f"{name}.csv", encoding="utf-8") as f:
        qs = {r["id"]: r for r in csv.DictReader(f)}
    arms = {c: {} for c in configs}
    with open(ROWS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["set"] == set_name and r["config"] in arms:
                failed = r["detail"].startswith(FAILED)
                m = PROB.search(r["detail"])
                arms[r["config"]][r["id"]] = {
                    "no": r["got"] == "no", "p": None if failed or not m else float(m.group(1)),
                    "failed": failed, "seconds": float(r["seconds"] or 0), "described": DESCRIBED in r["detail"]}
    return qs, arms


def counts(ids: list, qs: dict, arm: dict) -> tuple:
    wrong = [i for i in ids if qs[i]["expect"] == "no"]
    right = [i for i in ids if qs[i]["expect"] == "yes"]
    a = auc([arm[i]["p"] for i in right if arm[i]["p"] is not None],
            [arm[i]["p"] for i in wrong if arm[i]["p"] is not None])
    return (sum(arm[i]["no"] for i in wrong), len(wrong), sum(arm[i]["no"] for i in right), len(right), a)


def matched(ids: list, qs: dict, arm: dict, target: int) -> tuple:
    """Το μικρότερο όριο (βήμα 0,01) όπου η ρύθμιση πιάνει τουλάχιστον target λάθος: (όριο, πιάνει, σημειώσεις)."""
    wrong = [arm[i]["p"] for i in ids if qs[i]["expect"] == "no" and arm[i]["p"] is not None]
    right = [arm[i]["p"] for i in ids if qs[i]["expect"] == "yes" and arm[i]["p"] is not None]
    for step in range(0, 101):
        t = step / 100
        caught = sum(p < t for p in wrong)
        if caught >= target:
            return t, caught, sum(p < t for p in right)
    return 1.0, len(wrong), len(right)


def table(title: str, groups: dict, qs: dict, arms: dict, base: str, new: str) -> None:
    print(f"\n### {title}\n")
    print("| ομάδα | λάθος | σωστές | βάση: πιάνει · σημειώσεις · AUC | υποψήφια: πιάνει · σημειώσεις · AUC |")
    print("|---|---|---|---|---|")
    for g, ids in groups.items():
        if not ids:
            continue
        cells = []
        for c in (base, new):
            cw, nw, cr, nr, a = counts(ids, qs, arms[c])
            cells.append(f"{cw} · {cr} · {num(a, 3) if a is not None else '—'}")
        nw = sum(qs[i]["expect"] == "no" for i in ids)
        print(f"| {g} | {nw} | {len(ids) - nw} | {cells[0]} | {cells[1]} |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set")
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--margin", type=float, default=0.03, help="κανόνας 2: μερίδιο των λάθος γραμμών")
    ap.add_argument("--time", type=float, default=1.5, help="κανόνας 3: λόγος διάμεσων χρόνων")
    args = ap.parse_args()
    qs, arms = load(args.set, [args.base, args.new])
    base, new = args.base, args.new
    for c in (base, new):
        missing = set(qs) - set(arms[c])
        if missing:
            print(f"ΠΡΟΣΟΧΗ: «{c}» δεν έχει {len(missing)} από τις {len(qs)} γραμμές· η σύγκριση γίνεται στις κοινές.")
    ids = [i for i in qs if all(i in arms[c] for c in (base, new))]
    if not ids:
        print("Καμία κοινή γραμμή.")
        return 1

    topics = topic_titles()
    status = {}
    with open(MAPPING, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            status[r["intent"]] = r["status"]
    gold = {q["of"]: q["service"] for q in qs.values() if q["expect"] == "yes"}

    def title(q: dict) -> str:
        return q["note"].split(": ", 1)[1] if ": " in q["note"] else q["note"]

    kinds = {i: kind(status.get(qs[i]["service"], ""), title(qs[i]), topics) for i in ids}
    B, N = arms[base], arms[new]

    # ── κύριος πίνακας ──
    bw, nw_, br, nr_, ba = counts(ids, qs, B)
    cw, _, cr, _, ca = counts(ids, qs, N)
    wrong = [i for i in ids if qs[i]["expect"] == "no"]
    right = [i for i in ids if qs[i]["expect"] == "yes"]
    only_new_w = sum(N[i]["no"] and not B[i]["no"] for i in wrong)
    only_base_w = sum(B[i]["no"] and not N[i]["no"] for i in wrong)
    only_new_r = sum(N[i]["no"] and not B[i]["no"] for i in right)
    only_base_r = sum(B[i]["no"] and not N[i]["no"] for i in right)
    p_w, p_r = mcnemar(only_new_w, only_base_w), mcnemar(only_new_r, only_base_r)

    def per_k(caught: int, notes: int) -> str:
        return (f"{num(1000 * WRONG_SHARE * caught / nw_)} · "
                f"{num(1000 * (1 - WRONG_SHARE) * notes / nr_)}")

    secs = {c: [arms[c][i]["seconds"] for i in ids if not arms[c][i]["failed"]] for c in (base, new)}
    med = {c: statistics.median(secs[c]) if secs[c] else 0.0 for c in (base, new)}
    fails = {c: sum(arms[c][i]["failed"] for i in ids) for c in (base, new)}

    print(f"## {args.set}: {len(ids)} γραμμές ({nw_} λάθος, {nr_} σωστές απαντήσεις)\n")
    print("| ρύθμιση | «όχι» σε λάθος | «όχι» σε σωστές | AUC | ανά 1.000: πιάνει · σημειώσεις | διάμεσος χρόνος | "
          "χωρίς απάντηση μοντέλου |")
    print("|---|---|---|---|---|---|---|")
    print(f"| βάση: {base} | {bw} | {br} | {num(ba, 3)} | {per_k(bw, br)} | {num(med[base], 2)} s | {fails[base]} |")
    print(f"| υποψήφια: {new} | {cw} (μόνο υποψήφια {only_new_w} / μόνο βάση {only_base_w}, p {fmt_p(p_w)}) | "
          f"{cr} (μόνο υποψήφια {only_new_r} / μόνο βάση {only_base_r}, p {fmt_p(p_r)}) | {num(ca, 3)} | "
          f"{per_k(cw, cr)} | {num(med[new], 2)} s | {fails[new]} |")

    # ── ίδιο σημείο λειτουργίας ──
    print("\n### Ίδιο σημείο λειτουργίας (όριο με βήμα 0,01 στην πιθανότητα «ναι»)\n")
    print("| ρύθμιση | όριο | πιάνει | σημειώσεις |")
    print("|---|---|---|---|")
    t, c1, n1 = matched(ids, qs, B, cw)
    print(f"| βάση, για να πιάσει όσες η υποψήφια ({cw}) | {num(t, 2)} | {c1} | {n1} (υποψήφια: {cr}) |")
    t, c2, n2 = matched(ids, qs, N, bw)
    print(f"| υποψήφια, για να πιάσει όσες η βάση ({bw}) | {num(t, 2)} | {c2} | {n2} (βάση: {br}) |")

    # ── ομάδες ──
    table("Ανά είδος απάντησης", {k: [i for i in ids if kinds[i] == k] for k in KINDS}, qs, arms, base, new)
    langs = sorted({qs[i]["lang"] for i in ids}, key=lambda x: (x == "", x))
    table("Ανά γλώσσα της ερώτησης", {(l or "χωρίς στήλη"): [i for i in ids if qs[i]["lang"] == l] for l in langs},
          qs, arms, base, new)
    st = defaultdict(list)
    for i in ids:
        st[status.get(gold.get(qs[i]["of"], ""), "άγνωστη")].append(i)
    table("Ανά κατάσταση αντιστοίχισης του σωστού intent", dict(sorted(st.items())), qs, arms, base, new)

    # ── περιγραφή σελίδας ──
    with_d = [i for i in ids if N[i]["described"]]
    without = [i for i in ids if not N[i]["described"]]
    differ = sum(B[i]["no"] != N[i]["no"] for i in without)
    print("\n### Περιγραφή σελίδας στην υποψήφια\n")
    print(f"- με περιγραφή: {len(with_d)} γραμμές · χωρίς: {len(without)}, με {differ} διαφορετικές αποφάσεις "
          f"(πρέπει 0: εκεί οι δύο ρυθμίσεις βλέπουν το ίδιο)")
    for label, group in (("με περιγραφή", with_d), ("χωρίς", without)):
        s = [N[i]["seconds"] for i in group if not N[i]["failed"]]
        b = [B[i]["seconds"] for i in group if not B[i]["failed"]]
        if s and b:
            print(f"- διάμεσος χρόνος, {label}: βάση {num(statistics.median(b), 2)} s · "
                  f"υποψήφια {num(statistics.median(s), 2)} s")

    # ── κανόνες ──
    limit = math.ceil(args.margin * nw_)
    r1 = cr < br and p_r < 0.05
    r2 = cw >= bw - limit
    r3 = med[new] <= args.time * med[base] if med[base] else False
    print("\n### Κανόνες\n")
    print(f"1. «όχι» σε σωστές: {cr} έναντι {br}, p {fmt_p(p_r)} → {'περνά' if r1 else 'δεν περνά'}")
    print(f"2. πιάνει: {cw} έναντι {bw}, όριο {bw - limit} ({num(100 * args.margin, 0)}% των {nw_} = {limit}) → "
          f"{'περνά' if r2 else 'δεν περνά'}")
    print(f"3. διάμεσος χρόνος: {num(med[new], 2)} s έναντι {num(med[base], 2)} s, όριο "
          f"{num(args.time * med[base], 2)} s → {'περνά' if r3 else 'δεν περνά'}")
    print(f"\nΚαι οι τρεις: {'ναι' if r1 and r2 and r3 else 'όχι'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
