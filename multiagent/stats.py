"""
Στατιστικά για τη μέτρηση ενός agent (multiagent.tune): πόσο αξιόπιστη είναι μια πιθανότητα,
πόσα λάθη μένουν όταν δίνονται ευθείες οι πιο σίγουρες απαντήσεις, και αν μια διαφορά ανάμεσα
σε δύο εκτελέσεις στις ίδιες ερωτήσεις είναι πραγματική ή θόρυβος. Μόνο Python.

    wilson       διάστημα 95% για ένα ποσοστό (π.χ. 106 σωστές στις 150)
    calibration  βαθμονόμηση: σε κάθε ζώνη πιθανότητας, πόσες απαντήσεις ήταν σωστές· ECE και Brier
    aurc         κίνδυνος–κάλυψη: το μέσο ποσοστό λαθών, αν δίνονται ευθείες πρώτα οι πιο σίγουρες
    auc          πόσο καλά ένα σκορ ξεχωρίζει δύο ομάδες (1: τέλεια, 0,5: όπως η τύχη)
    mcnemar      ακριβές p για δύο εκτελέσεις στις ίδιες ερωτήσεις (μετρούν μόνο όσες διαφέρουν)
"""
from __future__ import annotations

import math

# Οι ζώνες της βαθμονόμησης: ο Validator εγκρίνει από 0,5, άρα οι πάνω ζώνες είναι πιο στενές.
EDGES = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """(κάτω, πάνω) όριο του διαστήματος 95% για το ποσοστό k/n (Wilson)."""
    if n == 0:
        return 0.0, 1.0
    p, zz = k / n, z * z
    mid = (p + zz / (2 * n)) / (1 + zz / n)
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def calibration(pairs: list, edges: tuple = EDGES) -> dict:
    """pairs: [(πιθανότητα, σωστή)]. Επιστρέφει {"bins": [(από, έως, πλήθος, μέση πιθανότητα,
    ποσοστό σωστών)], "ece": η μέση απόσταση πιθανότητας και ποσοστού σωστών, με βάρος το πλήθος
    κάθε ζώνης, "brier": το μέσο τετράγωνο της απόστασης πιθανότητας και αποτελέσματος}."""
    n = len(pairs)
    if not n:
        return {"bins": [], "ece": None, "brier": None}
    bins, ece = [], 0.0
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        last = i == len(edges) - 2
        b = [(p, ok) for p, ok in pairs if lo <= p < hi or (last and p >= hi)]
        if b:
            conf, acc = sum(p for p, _ in b) / len(b), sum(bool(ok) for _, ok in b) / len(b)
            ece += len(b) / n * abs(acc - conf)
            bins.append((lo, hi, len(b), conf, acc))
    brier = sum((p - bool(ok)) ** 2 for p, ok in pairs) / n
    return {"bins": bins, "ece": ece, "brier": brier}


def aurc(pairs: list) -> float | None:
    """Κίνδυνος–κάλυψη (AURC): οι απαντήσεις δίνονται ευθείες με σειρά πιθανότητας· για κάθε πλήθος k,
    το ποσοστό λαθών στις k πρώτες, και ο μέσος όρος για όλα τα k. Όσο μικρότερο τόσο καλύτερα· 0 όταν
    όλα τα λάθη έχουν τη χαμηλότερη πιθανότητα. Στις ισοπαλίες μετρά η μέση θέση των λαθών."""
    if not pairs:
        return None
    ranked = sorted(pairs, key=lambda x: -x[0])
    total, k, wrong_before, i = 0.0, 0, 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        size, wrong = j - i, sum(not ok for _, ok in ranked[i:j])
        for step in range(1, size + 1):
            k += 1
            total += (wrong_before + wrong * step / size) / k
        wrong_before += wrong
        i = j
    return total / len(ranked)


def auc(pos: list, neg: list) -> float | None:
    """Η πιθανότητα ένα σκορ της ομάδας pos να είναι μεγαλύτερο από ένα της neg (ROC AUC)."""
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def mcnemar(b: int, c: int) -> float:
    """Ακριβές δίπλευρο p: b ερωτήσεις σωστές μόνο στη μία εκτέλεση, c μόνο στην άλλη. Κάτω από
    0,05: η διαφορά δύσκολα είναι τύχη. Οι ερωτήσεις όπου συμφωνούν δεν μετρούν."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)
