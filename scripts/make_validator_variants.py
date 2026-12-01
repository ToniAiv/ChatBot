"""
Παραλλαγές των 150 νέων ερωτήσεων του Validator (multiagent/sets/validator/claude_test.csv και
claude_test2.csv). Δείχνουν αν ο Validator κρατά την ίδια επιλογή όταν αλλάζει μόνο ο τρόπος
γραφής, όχι το αίτημα (metamorphic testing):

    typo       δύο λέξεις με δύο γειτονικά γράμματα ανάποδα (όλες οι γλώσσες)
    filler     χαιρετισμός στην αρχή και «ευχαριστώ» στο τέλος (όλες οι γλώσσες)
    plain      ελληνικά χωρίς τόνους, όλα πεζά
    greeklish  ελληνικά με λατινικούς χαρακτήρες

Κανένα μοντέλο και καμία τύχη: κάθε εκτέλεση γράφει το ίδιο αρχείο,
multiagent/sets/validator/claude_variants_dev.csv, με στήλες variant (το είδος) και of (η αρχική).
Μετριέται μαζί με τις αρχικές, στην ίδια εκτέλεση του multiagent.tune (ο πίνακας τις ζευγαρώνει):

    venv/bin/python scripts/make_validator_variants.py
    venv/bin/python -m multiagent.tune tune.agent=validator \
        'tune.sets=[validator/claude_test,validator/claude_test2,validator/claude_variants_dev]' 'tune.name="παραλλαγές"'
"""
from __future__ import annotations

import csv
import re
import unicodedata
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = ROOT / "multiagent" / "sets" / "validator"
SOURCES = ("claude_test.csv", "claude_test2.csv")
OUT = SETS / "claude_variants_dev.csv"

FILLER = {"el": ("Καλησπέρα σας, θα ήθελα να ρωτήσω κάτι. ", " Ευχαριστώ πολύ!"),
          "en": ("Hello, I have a question. ", " Thank you very much!"),
          "greeklish": ("Kalispera sas, thelo na rotiso kati. ", " Efxaristo poly!")}
# Ελληνικά → greeklish, όπως γράφουν συνήθως οι πολίτες (πρώτα τα δίψηφα)
DIGRAPHS = (("ου", "ou"), ("αυ", "av"), ("ευ", "ev"), ("μπ", "mp"), ("ντ", "nt"), ("γγ", "gg"), ("γκ", "gk"))
LETTERS = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω",
                   ["a", "v", "g", "d", "e", "z", "i", "th", "i", "k", "l", "m", "n", "ks", "o", "p", "r", "s", "s",
                    "t", "y", "f", "x", "ps", "o"]))


def plain(text: str) -> str:
    """Χωρίς τόνους και διαλυτικά, όλα πεζά."""
    nfd = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")).lower()


def greeklish(text: str) -> str:
    out = plain(text)
    for gr, lat in DIGRAPHS:
        out = out.replace(gr, lat)
    return "".join(LETTERS.get(ch, ch) for ch in out)


def typo(text: str, key: str) -> str | None:
    """Δύο λέξεις (6+ γράμματα) με δύο γειτονικά γράμματα ανάποδα, όχι το πρώτο. Οι λέξεις και η θέση
    βγαίνουν από το id της ερώτησης, άρα είναι ίδιες σε κάθε εκτέλεση."""
    words = [w for w in dict.fromkeys(re.findall(r"\w+", text)) if len(w) >= 6 and w.isalpha()]
    if not words:
        return None
    out = text
    for k in range(min(2, len(words))):
        w = words[zlib.crc32(f"{key}:{k}".encode()) % len(words)]
        words.remove(w)
        p = 1 + zlib.crc32(f"{key}:{k}:p".encode()) % (len(w) - 3)
        out = re.sub(rf"\b{re.escape(w)}\b", w[:p] + w[p + 1] + w[p] + w[p + 2:], out, count=1)
    return out


def variants(row: dict) -> list:
    """[(είδος, κείμενο, γλώσσα)] για μία ερώτηση."""
    text, lang, out = row["text"], row.get("lang", "el"), []
    t = typo(text, row["id"])
    if t and t != text:
        out.append(("typo", t, lang))
    head, tail = FILLER.get(lang, FILLER["el"])
    out.append(("filler", head + text + tail, lang))
    if lang == "el":
        if plain(text) != text:
            out.append(("plain", plain(text), "el"))
        out.append(("greeklish", greeklish(text), "greeklish"))
    return out


def main() -> None:
    rows = []
    for name in SOURCES:
        with open(SETS / name, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for kind, text, lang in variants(r):
                    rows.append({"id": f"{r['id']}_{kind}", "text": text, "type": r["type"], "expect": r["expect"],
                                 "lang": lang, "variant": kind, "of": r["id"],
                                 "note": f"{kind} της {r['id']} ({name})"})
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "type", "expect", "lang", "variant", "of", "note"])
        w.writeheader()
        w.writerows(rows)
    kinds = {}
    for r in rows:
        kinds[r["variant"]] = kinds.get(r["variant"], 0) + 1
    print(f"{len(rows)} παραλλαγές → {OUT.relative_to(ROOT)}: " + ", ".join(f"{k} {n}" for k, n in kinds.items()))


if __name__ == "__main__":
    main()
