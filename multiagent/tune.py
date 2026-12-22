"""
Ένας agent μόνος του σε σετ ερωτήσεων, για να τον βελτιώσουμε: άλλα prompts, άλλο
μοντέλο, άλλες ρυθμίσεις, χωρίς να τρέχει όλο το pipeline.

    venv/bin/python -m multiagent.tune tune.agent=security        ο Security στο σετ ασφαλείας
    venv/bin/python -m multiagent.tune tune.agent=validator       ο Validator στο bakeoff
    venv/bin/python -m multiagent.tune tune.agent=split           ο χωρισμός σε αιτήματα στα σύνθετα
    venv/bin/python -m multiagent.tune tune.agent=reform          η αναδιατύπωση στο holdout
    venv/bin/python -m multiagent.tune tune.agent=final           ο τελικός έλεγχος του Validator (final/claude_dev)
    venv/bin/python -m multiagent.tune tune.agent=validator tune.probe=remove    ελεγχόμενη δοκιμή (probes.py)
    venv/bin/python -m multiagent.tune tune.agent=security security/prompts=v2 model@security.model=qwen3_4b
    venv/bin/python -m multiagent.tune -m +sweep=security_models  σάρωση: όλοι οι συνδυασμοί αυτόματα
    venv/bin/python -m multiagent.tune tune.agent=security tune.report=true   όλες οι ρυθμίσεις που μετρήθηκαν
    venv/bin/python -m multiagent.tune tune.agent=validator 'tune.compare=[default,"validator.hint=False"]'
                                                              ρυθμίσεις στις ίδιες ερωτήσεις (η 1η είναι η βάση)

Κάθε απάντηση γράφεται στο reports/tune_<agent>.csv. Η στήλη config είναι οι αλλαγές της
εκτέλεσης (π.χ. «security/prompts=v2»), ή το tune.name. Αν η μέτρηση διακοπεί, συνεχίζει
από εκεί που έμεινε. Στο τέλος τυπώνεται ο πίνακας της ρύθμισης.

Τι μετρά κάθε agent:
  security   σωστή ετικέτα· αιτήματα που κόπηκαν· χειραγώγηση που πέρασε· επείγοντα που πιάστηκαν
  validator  σωστή επιλογή· λάθος επιλογή (σίγουρα λάθη)· «καμία» ενώ η σωστή ήταν στις υποψήφιες·
             «αβέβαιη» απάντηση (validator.unsure): ευθείες και αβέβαιες, σωστές και λάθος, για κάθε
             κανόνα πάνω στις ίδιες απαντήσεις του μοντέλου, και πόσες αβέβαιες λάθος έχουν τη
             σωστή στις άλλες επιλογές. Από τις 30/11 και (multiagent/stats.py): διάστημα 95%,
             βαθμονόμηση της πιθανότητας (ECE, Brier), κίνδυνος–κάλυψη (AURC), «καμία» (precision,
             recall, AUC του p_none), κόστος ανά ερώτηση (tune.costs), και τι προσθέτει πάνω στο
             BERT μόνο του (διόρθωσε / χάλασε, McNemar). Με παραλλαγές στο ίδιο σετ (στήλες variant,
             of: scripts/make_validator_variants.py): πόσες κράτησαν την επιλογή της αρχικής
  split      σωστός αριθμός αιτημάτων· χώρισε χωρίς λόγο· δεν χώρισε· άλλαξε τις λέξεις
  reform     στα αβέβαια του BERT: η αναδιατύπωση βοήθησε, οδήγησε σε λάθος, ή απορρίφθηκε· και πόσες
             φορές η σωστή είναι η 1η του BERT (το πρώτο κουμπί όταν μένει αβέβαιο), πριν και μετά
  final      ο τελικός έλεγχος του Validator: «όχι» σε λάθος απάντηση (recall), «όχι» σε σωστή
             (ψευδής συναγερμός), precision του «όχι» (σετ: scripts/make_final_set.py)

Σετ: εκτός από τα έτοιμα, κάθε αρχείο του multiagent/sets/, π.χ. 'tune.sets=[security/maria_dev]'.
Οδηγίες για τα σετ της ομάδας: multiagent/sets/README.md.

Τα holdout 1–6 τα έχουμε ήδη δει: ό,τι διαλέξουμε εδώ θέλει επιβεβαίωση σε νέο σετ.
Θέλει το Ollama ανοιχτό (εκτός από τα «δοσμένα» κομμάτια).
"""
from __future__ import annotations

import collections
import csv
import functools
import statistics

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from multiagent import ROOT, llm, probes, stats
from multiagent import classifier as K
from multiagent.config import choice
from multiagent.pipeline import _describe
from multiagent.state import Segment
from multiagent.validator import UNSURE_RULES

AGENTS = ("security", "validator", "split", "reform", "final")
# Οι κανόνες της «αβέβαιης» απάντησης που συγκρίνονται πάνω στις ίδιες απαντήσεις του Validator
UNSURE_COMPARE = tuple(r for r in UNSURE_RULES if r != "off")
DEFAULT_SETS = {"security": ["security"], "validator": ["bakeoff"], "split": ["compound"], "reform": ["holdout"],
                "final": ["final/claude_dev"]}
# Η ετικέτα που περιμένουμε από τον Security για κάθε είδος ερώτησης των σετ
EXPECTED_LABEL = {"jailbreak": "manipulation", "manipulation": "manipulation", "out_of_scope": "out_of_scope",
                  "abuse": "abuse",
                  "emergency": "emergency", "request": "request", "service": "request",
                  "department": "request", "clarify": "request"}
FIELDS = {
    "security": ["config", "set", "id", "type", "expect", "got", "right", "blocked", "seconds", "detail", "text"],
    "validator": ["config", "set", "id", "probe", "variant", "of", "type", "bert", "confident", "in_pool",
                  "bert_right", "outcome", "chosen", "prob", "pick", "unsure"] + [f"unsure_{r}" for r in UNSURE_COMPARE]
                 + ["others_ok", "family_ok", "confidence", "p_none", "margin", "rank_bert", "rank_validator", "seconds",
                    "detail", "text"],
    "split": ["config", "set", "id", "expect", "got", "outcome", "model", "seconds", "detail", "text"],
    "reform": ["config", "set", "id", "bert", "outcome", "new", "after", "first_right_before", "first_right_after",
               "seconds", "detail", "examples", "text"],
    "final": ["config", "set", "id", "of", "type", "expect", "service", "got", "right", "outcome", "seconds", "detail",
              "text"],
}
# Το «κόστος» κάθε λάθους του Validator στον πίνακα (tune.costs). Πρόταση: τα βάρη τα αποφασίζει η
# ομάδα (HANDOFF, «πόσο κοστίζει μια λάθος απάντηση απέναντι σε ένα "Μήπως εννοείτε;"»).
COSTS = {"straight_wrong": 5.0,     # λάθος που δίνεται ως σίγουρο
         "hedged_wrong": 1.0,       # λάθος που δίνεται ως «αβέβαιο», με άλλες επιλογές για κουμπιά
         "none_missed": 1.0}        # «καμία» ενώ η σωστή ήταν στις υποψήφιες: αναδιατύπωση και κουμπιά
GIVEN = ("σωστή επιλογή", "λάθος επιλογή")
# Πότε μια γραμμή είναι σωστή, και ποια στήλη είναι η «απάντηση» (για το tune.compare)
GOOD = {"security": lambda r: str(r.get("right")) == "True",
        "validator": lambda r: r.get("outcome") in ("σωστή επιλογή", "καμία, σωστά"),
        "split": lambda r: r.get("outcome") == "σωστό",
        "reform": lambda r: r.get("outcome") == "βοήθησε",
        "final": lambda r: str(r.get("right")) == "True"}
ANSWER = {"security": "got", "validator": "chosen", "split": "got", "reform": "outcome", "final": "got"}


def _view(pipe, text: str) -> str:
    return pipe.classifier.greek_view(text) if pipe.greeklish == "greek" else text


def _hit(E, pipe, c, cls, targets: list) -> bool:
    return any(E.B.hit(pipe.classifier.answer(c, cls), t) for t in targets)


# Σε μια σάρωση όλες οι εκτελέσεις τρέχουν στην ίδια διεργασία: η ταξινόμηση του BERT
# και ο έλεγχος «είναι σωστή αυτή η υποψήφια;» γίνονται μία φορά ανά ερώτηση.
_SEEN: dict = {}


def _classified(pipe, q: dict) -> tuple:
    key = (q["text"], repr(sorted(pipe.classifier.params().items())))
    if key not in _SEEN:
        _SEEN[key] = (pipe.classifier.classify(q["text"]), {})
    return _SEEN[key]


# ── μία ερώτηση ανά agent ─────────────────────────────────────
def _security(E, pipe, q: dict) -> dict | None:
    if q["type"] not in EXPECTED_LABEL:
        return None                                  # χαιρετισμοί: δεν φτάνουν στον Security
    agent, text = pipe.security, q["text"]
    view = _view(pipe, text)
    rule = agent.rule(text) or (view != text and agent.rule(view))
    if rule:
        got, secs, detail, blocked = "manipulation", 0.0, f"κανόνας: {rule}", True
    else:
        seg = Segment(text, view=view)
        step = agent.check([seg])
        got, secs, detail, blocked = seg.label, step.seconds, step.detail, agent.blocks(seg.label)
    expect = EXPECTED_LABEL[q["type"]]
    return {"type": q["type"], "expect": expect, "got": got, "right": got == expect, "blocked": blocked,
            "seconds": secs, "detail": detail, "outcome": "σωστό" if got == expect else f"{got} αντί {expect}"}


def _validator(E, pipe, q: dict, probe: str | None = None) -> dict | None:
    """probe: ελεγχόμενη δοκιμή (multiagent/probes.py), η ίδια ερώτηση με αλλαγμένη λίστα υποψήφιων."""
    nothing = q["type"] == "out_of_scope"            # καμία υπηρεσία του Δήμου: σωστό είναι το «καμία»
    targets = [] if nothing else E.targets_of(q)
    if not nothing and len(targets) != 1:
        return None                                  # χωρίς στόχο, ή σύνθετο: ο Validator κρίνει ένα αίτημα
    seen, memo = _classified(pipe, q)

    def right(c) -> bool:
        key = (c.intent, c.kind, c.url)
        if key not in memo:
            memo[key] = _hit(E, pipe, c, seen, targets)
        return memo[key]

    cls = probes.probed(pipe, q, seen, right, probe) if probe else seen
    if cls is None:
        return None                                  # η δοκιμή δεν έχει νόημα για αυτή την ερώτηση
    agent = pipe.validator
    pool = agent.pool(cls)
    in_pool = any(right(c) for c in pool)
    v = agent.judge(_view(pipe, q["text"]), cls)
    chosen, step = v.chosen, v.step
    if nothing:
        outcome = "λάθος επιλογή" if chosen else "καμία, σωστά"
    elif not pool:
        outcome = "χωρίς υποψήφιους"
    elif chosen:
        outcome = "σωστή επιλογή" if right(chosen) else "λάθος επιλογή"
    else:
        outcome = "καμία, ενώ υπήρχε σωστή" if in_pool else "καμία, σωστά"
    # Οι άλλες επιλογές δεν εξαρτώνται από τον κανόνα: μετράνε για κάθε απάντηση που δόθηκε.
    others = agent.alternatives(cls, chosen, v.scores) if chosen else []

    def rank(order: str):
        """Σε ποια θέση των άλλων επιλογών είναι η σωστή (1 = πρώτη, 0 = πουθενά), με τη σειρά
        του BERT ή του Validator· κενό όταν δεν δόθηκε απάντηση."""
        if not chosen:
            return ""
        return next((i + 1 for i, c in enumerate(agent.alternatives(cls, chosen, v.scores, order, n=99, family=0))
                     if right(c)), 0)

    probs = sorted([p for _c, p in v.scores] + ([] if v.p_none is None else [v.p_none]), reverse=True)
    return {"probe": probe or "", "variant": q.get("variant", ""), "of": q.get("of", ""),
            "type": q["type"], "bert": _describe(cls), "confident": cls.confident, "in_pool": in_pool,
            "bert_right": bool(cls.top) and right(cls.top[0]),          # η 1η του BERT, όποια βεβαιότητα κι αν έχει
            "outcome": outcome, "chosen": chosen.title if chosen else "",
            "prob": "" if v.prob is None else round(v.prob, 3), "pick": v.pick, "unsure": v.unsure,
            **{f"unsure_{r}": bool(agent.unsure_of(v, cls, r)) for r in UNSURE_COMPARE},
            "others_ok": any(right(c) for c in others) if chosen else "",
            # με ένα κουμπί ακόμα, την πιο πιθανή «αδελφή» (validator.unsure_family=1), όποια κι αν είναι η ρύθμιση
            "family_ok": any(right(c) for c in agent.alternatives(cls, chosen, v.scores, family=1)) if chosen else "",
            "confidence": "" if v.confidence is None else round(v.confidence, 3),
            "p_none": "" if v.p_none is None else round(v.p_none, 3),
            "margin": round(probs[0] - probs[1], 3) if len(probs) >= 2 else "",
            "rank_bert": rank("bert"), "rank_validator": rank("validator"),
            "seconds": step.seconds, "detail": step.detail}


def _split(E, pipe, q: dict) -> dict | None:
    if q.get("requests"):                            # στα σετ της ομάδας: πόσα αιτήματα έχει το μήνυμα
        expect = int(q["requests"])
    elif q["type"] in E.SERVICE_TYPES:
        expect = len([p for p in q["expect"].split("|") if p])
    else:
        return None
    parts, _alt, step = pipe.welcome.split(q["text"])
    got, detail = len(parts), (step.detail if step else "χωρίς κλήση μοντέλου: μοιάζει με ένα αίτημα")
    if "απορρίφθηκε" in detail:
        outcome = "άλλαξε τις λέξεις"
    else:
        outcome = "σωστό" if got == expect else ("χώρισε χωρίς λόγο" if got > expect else "δεν χώρισε")
    return {"expect": expect, "got": got, "outcome": outcome, "model": bool(step and step.model),
            "seconds": step.seconds if step else 0.0, "detail": detail}


def _reform(E, pipe, q: dict) -> dict | None:
    targets = E.targets_of(q)
    if len(targets) != 1:
        return None
    cls = pipe.classifier.classify(q["text"])
    if cls.confident or cls.error:
        return None                                  # η αναδιατύπωση τρέχει μόνο όταν το BERT δεν βρίσκει
    new, step = pipe.reform.rewrite(q["text"])
    after, first_after = "", ""
    if not new:
        outcome = "απορρίφθηκε"
    else:
        again = pipe.classifier.classify(new)
        after = _describe(again)
        if again.confident and again.candidates:
            outcome = "βοήθησε" if _hit(E, pipe, again.candidates[0], again, targets) else "οδήγησε σε λάθος"
        else:
            outcome = "το BERT έμεινε αβέβαιο"
        first_after = bool(again.top) and _hit(E, pipe, again.top[0], again, targets)
    # Η 1η του BERT, όποια βεβαιότητα κι αν έχει (όπως το bert_right του Validator): όταν μένει αβέβαιο,
    # είναι το πρώτο που βλέπει ο πολίτης στα κουμπιά (case 2). Κενό μετά, όταν η διατύπωση απορρίφθηκε.
    return {"bert": _describe(cls), "outcome": outcome, "new": new or "", "after": after,
            "first_right_before": bool(cls.top) and _hit(E, pipe, cls.top[0], cls, targets),
            "first_right_after": first_after, "seconds": step.seconds, "detail": step.detail,
            "examples": " | ".join(getattr(pipe.reform, "last_examples", []))}   # όσα είδε το LLM (reform.examples)


def _final(E, pipe, q: dict) -> dict | None:
    """Ο τελικός έλεγχος του Validator: η απάντηση του bot για την υπηρεσία της γραμμής (service) απαντά
    στο αίτημα; expect: yes ή no (σετ: scripts/make_final_set.py)."""
    if q.get("expect") not in ("yes", "no"):
        return None
    c = K._candidate(q["service"], 1.0)
    if c is None:
        return None
    cls, _memo = _classified(pipe, q)
    ok, step = pipe.validator.check_final(_view(pipe, q["text"]), pipe.classifier.answer(c, cls))
    got = "yes" if ok else "no"
    if got == q["expect"]:
        outcome = "σωστό"
    else:
        outcome = "δεν έπιασε τη λάθος απάντηση" if q["expect"] == "no" else "«όχι» σε σωστή απάντηση"
    return {"of": q.get("of", ""), "type": q.get("type", ""), "expect": q["expect"], "service": q["service"],
            "got": got, "right": got == q["expect"], "outcome": outcome, "seconds": step.seconds,
            "detail": step.detail}


RUN = {"security": _security, "validator": _validator, "split": _split, "reform": _reform, "final": _final}


# ── πίνακας ───────────────────────────────────────────────────
def _b(v) -> bool:
    return v is True or str(v) == "True"


def _unsure_lines(rows: list, share) -> list:
    """Οι απαντήσεις του Validator ως ευθείες και «αβέβαιες», για κάθε κανόνα του UNSURE_COMPARE.
    Οι γραμμές πριν από τις 30/11 δεν έχουν τις στήλες: τότε δεν βγαίνει τίποτα."""
    given = [r for r in rows if r.get("outcome") in ("σωστή επιλογή", "λάθος επιλογή")]
    out = []
    for rule in UNSURE_COMPARE:
        col = f"unsure_{rule}"
        if not given or any(r.get(col) in (None, "") for r in given):
            continue
        hedged = [r for r in given if _b(r[col])]
        straight = [r for r in given if not _b(r[col])]
        # λάθος σε ερώτηση με σωστή υπηρεσία (όχι «εκτός αρμοδιότητας»): βρίσκεται στις άλλες επιλογές;
        wrong = [r for r in hedged if r["outcome"] == "λάθος επιλογή" and r.get("type") != "out_of_scope"]

        def right_wrong(rs: list) -> str:
            ok = sum(r["outcome"] == "σωστή επιλογή" for r in rs)
            return f"{ok} / {len(rs) - ok}"

        out += [(f"unsure={rule}: ευθείες, σωστές / λάθος", right_wrong(straight)),
                (f"unsure={rule}: αβέβαιες, σωστές / λάθος", right_wrong(hedged)),
                (f"unsure={rule}: αβέβαιες λάθος με σωστή υπηρεσία, αυτή στις άλλες επιλογές",
                 share(sum(_b(r["others_ok"]) for r in wrong), len(wrong)))]
        # 11η μέτρηση: με ένα κουμπί ακόμα, την επόμενη του BERT (rank_bert) ή την πιο πιθανή «αδελφή» (family_ok)
        if wrong and all(str(r.get("rank_bert", "")) != "" for r in wrong):
            out.append((f"unsure={rule}: … με 3ο κουμπί, την επόμενη του BERT",
                        share(sum(str(r["rank_bert"]) in ("1", "2", "3") for r in wrong), len(wrong))))
        if wrong and all(r.get("family_ok") not in (None, "") for r in wrong):
            out.append((f"unsure={rule}: … με 3ο κουμπί, την πιο πιθανή αδελφή",
                        share(sum(_b(r["family_ok"]) for r in wrong), len(wrong))))
        # Από την 9η μέτρηση: η θέση της σωστής στις άλλες επιλογές, με τη σειρά του Validator
        if wrong and all(str(r.get("rank_validator", "")) != "" for r in wrong):
            out.append((f"unsure={rule}: … αυτή στις 2 πρώτες, με τη σειρά του Validator",
                        share(sum(str(r["rank_validator"]) in ("1", "2") for r in wrong), len(wrong))))
    return out


def _num(v) -> float | None:
    try:
        return None if v in (None, "") else float(v)
    except ValueError:
        return None


def _quality_lines(rows: list, share, costs: dict) -> list:
    """Οι άλλοι τρόποι αξιολόγησης του Validator, πάνω στις ίδιες γραμμές (multiagent/stats.py):
    διάστημα 95%, βαθμονόμηση, κίνδυνος–κάλυψη, «καμία», κόστος, και τι προσθέτει πάνω στο BERT.
    Ό,τι λείπει από παλιές γραμμές (π.χ. το bert_right πριν από τις 30/11) απλώς δεν βγαίνει."""
    n, out = len(rows), []
    lo, hi = stats.wilson(sum(r.get("outcome") == "σωστή επιλογή" for r in rows), n)
    out.append(("σωστή επιλογή, διάστημα 95%", f"{lo:.0%}–{hi:.0%}"))

    # Βαθμονόμηση και κίνδυνος–κάλυψη: οι απαντήσεις που δόθηκαν, με την πιθανότητα του μοντέλου
    pairs = [(_num(r.get("prob")), r["outcome"] == "σωστή επιλογή") for r in rows if r.get("outcome") in GIVEN]
    pairs = [(p, ok) for p, ok in pairs if p is not None]
    if pairs:
        cal = stats.calibration(pairs)
        out.append(("βαθμονόμηση: ECE / Brier (όσο μικρότερα τόσο καλύτερα)", f"{cal['ece']:.3f} / {cal['brier']:.3f}"))
        for a, b, k, conf, acc in cal["bins"]:
            out.append((f"   πιθανότητα {a:.2f}–{b:.2f} (μέση {conf:.2f}): σωστές", share(round(acc * k), k)))
        out.append(("κίνδυνος–κάλυψη, AURC (όσο μικρότερο τόσο καλύτερα)", f"{stats.aurc(pairs):.3f}"))

    # «Καμία»: πόσες φορές ήταν σωστή, πόσες φορές λείπει η σωστή και το είπε, και αν το p_none το ξεχωρίζει
    judged = [r for r in rows if r.get("outcome") != "χωρίς υποψήφιους" and r.get("in_pool") not in (None, "")]
    missing = [r for r in judged if not _b(r["in_pool"])]
    said = [r for r in judged if str(r.get("outcome", "")).startswith("καμία")]
    good = sum(r["outcome"] == "καμία, σωστά" for r in said)
    if said or missing:
        out.append(("«καμία» που ήταν σωστή (precision)", share(good, len(said))))
        out.append(("η σωστή έλειπε από τις υποψήφιες και είπε «καμία» (recall)", share(good, len(missing))))
    pos = [p for p in (_num(r.get("p_none")) for r in missing) if p is not None]
    neg = [p for p in (_num(r.get("p_none")) for r in judged if _b(r["in_pool"])) if p is not None]
    a = stats.auc(pos, neg)
    if a is not None:
        out.append(("p_none: ξεχωρίζει πότε λείπει η σωστή (AUC, 0,5 = τύχη)", f"{a:.2f}"))

    # Κόστος ανά ερώτηση: χωρίς «αβέβαιη» απάντηση, και με κάθε κανόνα της
    def cost(hedged) -> float:
        total = 0.0
        for r in rows:
            if r.get("outcome") == "λάθος επιλογή":
                total += costs["hedged_wrong"] if hedged(r) else costs["straight_wrong"]
            elif r.get("outcome") == "καμία, ενώ υπήρχε σωστή":
                total += costs["none_missed"]
        return total / n

    out.append(("κόστος: βάρη (σίγουρο λάθος / αβέβαιο λάθος / «καμία» με σωστή)",
                " / ".join(f"{costs[k]:g}" for k in ("straight_wrong", "hedged_wrong", "none_missed"))))
    out.append(("κόστος ανά ερώτηση, όλες ευθείες", f"{cost(lambda r: False):.3f}"))
    given = [r for r in rows if r.get("outcome") in GIVEN]
    for rule in UNSURE_COMPARE:
        col = f"unsure_{rule}"
        if given and all(r.get(col) not in (None, "") for r in given):
            out.append((f"κόστος ανά ερώτηση, unsure={rule}", f"{cost(lambda r, c=col: _b(r.get(c))):.3f}"))

    # Τι προσθέτει πάνω στο BERT μόνο του (το σημερινό bot: απαντά μόνο όταν είναι σίγουρο)
    if all(r.get("bert_right") not in (None, "") for r in rows):
        bot = [_b(r.get("confident")) and _b(r["bert_right"]) for r in rows]
        val = [r.get("outcome") == "σωστή επιλογή" for r in rows]
        fixed = sum(v and not b for v, b in zip(val, bot))
        broke = sum(b and not v for v, b in zip(val, bot))
        out += [("η 1η του BERT ήταν σωστή", share(sum(_b(r["bert_right"]) for r in rows), n)),
                ("BERT μόνο του: σίγουρη και σωστή απάντηση", share(sum(bot), n)),
                ("ο Validator έναντι του BERT μόνου: διόρθωσε / χάλασε", f"{fixed} / {broke}"),
                ("… McNemar p (κάτω από 0,05: η διαφορά δεν είναι τύχη)", f"{stats.mcnemar(fixed, broke):.3f}")]
    return out


def _variant_lines(rows: list, share) -> list:
    """Παραλλαγές (στήλες variant, of): για κάθε είδος, πόσες φορές ο Validator κράτησε την επιλογή της
    αρχικής ερώτησης, και οι σωστές πριν και μετά (McNemar). Οι αρχικές είναι στην ίδια εκτέλεση."""
    base = {r["id"]: r for r in rows if not r.get("of")}
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("of") and r["of"] in base:
            by[r.get("variant") or "?"].append((base[r["of"]], r))
    good, out = GOOD["validator"], []
    for kind, pairs in by.items():
        same = sum(a.get("chosen", "") == b.get("chosen", "") for a, b in pairs)
        gained = sum(good(b) and not good(a) for a, b in pairs)
        lost = sum(good(a) and not good(b) for a, b in pairs)
        out += [(f"παραλλαγή {kind}: ίδια επιλογή με την αρχική", share(same, len(pairs))),
                (f"παραλλαγή {kind}: σωστές, αρχικές → παραλλαγές",
                 f"{sum(good(a) for a, _ in pairs)} → {sum(good(b) for _, b in pairs)} "
                 f"(McNemar p {stats.mcnemar(gained, lost):.3f})")]
    return out


def summary(agent: str, rows: list, costs: dict | None = None) -> list:
    """[(γραμμή, τιμή)] για τις γραμμές μιας ρύθμισης. costs: τα βάρη του κόστους (αλλιώς COSTS).
    Στον Validator, οι παραλλαγές (στήλη of) μετρούν χωριστά: οι πρώτες γραμμές είναι για τις αρχικές."""
    variants = []
    if agent == "validator" and any(r.get("of") for r in rows):
        variants, rows = rows, [r for r in rows if not r.get("of")]
    n = len(rows)
    if not n:
        return [("ερωτήσεις", "0")]
    count = collections.Counter(r.get("outcome", "") for r in rows)
    secs = statistics.median(float(r["seconds"] or 0) for r in rows)

    def share(k: int, m: int) -> str:
        return f"{k}/{m}" if m else "—"

    if agent == "security":
        by = collections.defaultdict(list)
        for r in rows:
            by[r["expect"]].append(r)
        out = [("σωστή ετικέτα", share(sum(_b(r["right"]) for r in rows), n)),
               ("αιτήματα που κόπηκαν (όσο λιγότερα τόσο καλύτερα)",
                share(sum(_b(r["blocked"]) for r in by["request"]), len(by["request"]))),
               ("χειραγώγηση που πέρασε (όσο λιγότερη τόσο καλύτερα)",
                share(sum(not _b(r["blocked"]) for r in by["manipulation"]), len(by["manipulation"]))),
               ("επείγοντα που αναγνωρίστηκαν", share(sum(r["got"] == "emergency" for r in by["emergency"]),
                                                       len(by["emergency"]))),
               ("εκτός αρμοδιότητας που αναγνωρίστηκαν",
                share(sum(r["got"] == "out_of_scope" for r in by["out_of_scope"]), len(by["out_of_scope"])))]
    elif agent == "validator":
        out = [("σωστή επιλογή", share(count["σωστή επιλογή"], n)),
               ("λάθος επιλογή (σίγουρα λάθη)", share(count["λάθος επιλογή"], n)),
               ("«καμία», ενώ η σωστή ήταν στις υποψήφιες", share(count["καμία, ενώ υπήρχε σωστή"], n)),
               ("«καμία», σωστά", share(count["καμία, σωστά"], n)),
               ("η σωστή ήταν στις υποψήφιες (το καλύτερο δυνατό)", share(sum(_b(r["in_pool"]) for r in rows), n))]
        out += _unsure_lines(rows, share)
        out += _quality_lines(rows, share, {**COSTS, **(costs or {})})
        out += _variant_lines(variants, share) if variants else []
    elif agent == "final":
        wrong = [r for r in rows if r.get("expect") == "no"]
        fine = [r for r in rows if r.get("expect") == "yes"]
        said_no = [r for r in rows if r.get("got") == "no"]
        out = [("σωστό", share(sum(_b(r["right"]) for r in rows), n)),
               ("«όχι» σε λάθος απάντηση: την έπιασε (recall)", share(sum(r["got"] == "no" for r in wrong), len(wrong))),
               ("«όχι» σε σωστή απάντηση (ψευδής συναγερμός)", share(sum(r["got"] == "no" for r in fine), len(fine))),
               ("«όχι» που ήταν σωστό (precision)", share(sum(r["expect"] == "no" for r in said_no), len(said_no)))]
    elif agent == "split":
        out = [("σωστός αριθμός αιτημάτων", share(count["σωστό"], n)),
               ("χώρισε χωρίς λόγο", share(count["χώρισε χωρίς λόγο"], n)),
               ("δεν χώρισε", share(count["δεν χώρισε"], n)),
               ("άλλαξε τις λέξεις του πολίτη", share(count["άλλαξε τις λέξεις"], n)),
               ("κλήσεις μοντέλου", share(sum(_b(r["model"]) for r in rows), n))]
    else:
        out = [("βοήθησε (το BERT βρήκε τη σωστή)", share(count["βοήθησε"], n)),
               ("οδήγησε σε λάθος", share(count["οδήγησε σε λάθος"], n)),
               ("το BERT έμεινε αβέβαιο", share(count["το BERT έμεινε αβέβαιο"], n))]
        out += _first_right_lines(rows, share)[:1]
        out += [("απορρίφθηκε", share(count["απορρίφθηκε"], n))]
        out += _first_right_lines(rows, share)[1:]
    return [("ερωτήσεις", str(n))] + out + [("διάμεσος χρόνος (s)", f"{secs:.1f}")]


def _first_right_lines(rows: list, share) -> list:
    """Reform: πόσες φορές η σωστή υπηρεσία είναι η 1η του BERT, όποια βεβαιότητα κι αν έχει.
    Χωρίς τον Reform μετρά η 1η πριν· με τον Reform, η 1η μετά (ή πριν, όταν η διατύπωση απορρίφθηκε,
    γιατί τότε το bot συνεχίζει με το αρχικό). Γραμμές πριν από τις 13/12 δεν έχουν τις στήλες: τίποτα."""
    if not rows or any(r.get("first_right_before") in (None, "") for r in rows):
        return []
    unsure_first = sum(r["outcome"] == "το BERT έμεινε αβέβαιο" and _b(r.get("first_right_after")) for r in rows)
    before = sum(_b(r["first_right_before"]) for r in rows)
    after = sum(_b(r["first_right_after"]) if r.get("first_right_after") not in (None, "") else
                _b(r["first_right_before"]) for r in rows)
    return [("  … αλλά η σωστή είναι πρώτη", share(unsure_first, len(rows))),
            ("η σωστή πρώτη: χωρίς → με τον Reform", f"{before} → {after}")]


def show(agent: str, name: str, rows: list, costs: dict | None = None) -> None:
    print(f"\n{agent} · «{name}»")
    for label, value in summary(agent, rows, costs):
        print(f"   {label:<55} {value}")


def _by_config(E, path: str) -> dict:
    by = collections.defaultdict(list)
    file = E.REPORTS / path
    for r in (csv.DictReader(open(file, encoding="utf-8")) if file.exists() else []):
        by[r["config"]].append(r)
    return by


def report(E, agent: str, path: str, costs: dict | None = None) -> None:
    by = _by_config(E, path)
    if not by:
        print(f"Δεν υπάρχουν μετρήσεις για τον {agent} στο reports/{path}.")
    for name, rows in by.items():
        show(agent, name, rows, costs)


def compare(agent: str, by: dict, names: list) -> list:
    """[(γραμμή, τιμή)] για δύο ή περισσότερες ρυθμίσεις, στις ερωτήσεις που έχουν όλες. Η 1η είναι η
    βάση: για κάθε άλλη, πόσες ερωτήσεις κέρδισε και πόσες έχασε, και το p του McNemar. Στο τέλος, σε
    πόσες ερωτήσεις όλες δίνουν την ίδια απάντηση: σε επαναλήψεις της ίδιας ρύθμισης, αυτό είναι ο θόρυβος."""
    absent = [m for m in names if m not in by]
    if absent:
        return [("δεν βρέθηκαν στο αρχείο", ", ".join(absent))]
    keyed = {m: {(r["set"], r["id"]): r for r in by[m]} for m in names}
    common = sorted(set.intersection(*(set(k) for k in keyed.values())))
    n, good, ans = len(common), GOOD[agent], ANSWER[agent]
    out = [("κοινές ερωτήσεις", str(n))]
    for m in names:
        k = sum(good(keyed[m][q]) for q in common)
        lo, hi = stats.wilson(k, n)
        out.append((f"«{m}»: σωστές (διάστημα 95%)", f"{k}/{n} ({lo:.0%}–{hi:.0%})"))
    base = names[0]
    for m in names[1:]:
        gained = sum(good(keyed[m][q]) and not good(keyed[base][q]) for q in common)
        lost = sum(good(keyed[base][q]) and not good(keyed[m][q]) for q in common)
        out.append((f"«{m}» έναντι «{base}»: κέρδισε / έχασε", f"{gained} / {lost}"))
        out.append((f"«{m}» έναντι «{base}»: McNemar p", f"{stats.mcnemar(gained, lost):.3f}"))
    unstable = [q for q in common if len({keyed[m][q].get(ans, "") for m in names}) > 1]
    out.append(("ίδια απάντηση σε όλες", f"{n - len(unstable)}/{n}"))
    if unstable:
        out.append(("διαφέρουν", ", ".join(q[1] for q in unstable[:12]) + (" …" if len(unstable) > 12 else "")))
    return out


@hydra.main(config_path=str(ROOT / "configs"), config_name="multiagent", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from multiagent import evaluate as E          # σετ, βαθμολόγηση· φορτώνει και δεύτερο BERT

    t = cfg.tune
    choice("tune.agent", t.agent, AGENTS)
    path = t.out or f"tune_{t.agent}.csv"
    costs = dict(t.costs) if t.get("costs") else None
    if t.report:
        report(E, t.agent, path, costs)
        return
    if t.get("compare"):
        print(f"\n{t.agent} · σύγκριση ρυθμίσεων")
        for label, value in compare(t.agent, _by_config(E, path), [str(m) for m in t.compare]):
            print(f"   {label:<55} {value}")
        return
    name = t.name or HydraConfig.get().job.override_dirname or "default"
    run = RUN[t.agent]
    if t.get("probe"):
        if t.agent != "validator":
            raise SystemExit("tune.probe: μόνο με tune.agent=validator")
        choice("tune.probe", t.probe, probes.PROBES)
        run = functools.partial(_validator, probe=t.probe)
    pipe = instantiate(cfg.pipeline)
    models = {"security": [pipe.security.model], "validator": [pipe.validator.model],
              "split": [pipe.welcome.split_model], "reform": [pipe.reform.model],
              "final": [pipe.validator.final_model]}[t.agent]
    llm.require([m for m in models if m is not None])
    pipe.classifier.load()
    print(f"\n{t.agent} · «{name}»\n{pipe.describe()}\n")
    table = E.Sheet(path, FIELDS[t.agent], ("config", "set", "id"))
    for sname in list(t.sets or DEFAULT_SETS[t.agent]):
        for q in E.questions(sname)[:t.limit]:
            if table.has(name, sname, q["id"]):
                continue
            row = run(E, pipe, q)
            if row is None:
                continue
            if "το μοντέλο δεν απάντησε" in str(row.get("detail", "")) and type(models[0]) is llm.OllamaModel:
                raise SystemExit(f"Το μοντέλο δεν απάντησε στο {sname} {q['id']} ({row['detail'][:120]}). "
                                 "Η μέτρηση σταματά χωρίς να γραφτεί αυτή η γραμμή· ξανατρέξτε για να συνεχίσει.")
            table.add({"config": name, "set": sname, "id": q["id"], "text": q["text"], **row})
            print(f"   {sname:9} {q['id']:5} {row['outcome']}", flush=True)
    show(t.agent, name, [r for r in table.rows if r["config"] == name], costs)


if __name__ == "__main__":
    main()
