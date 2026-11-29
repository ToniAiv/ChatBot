"""
Ένας agent μόνος του σε σετ ερωτήσεων, για να τον βελτιώσουμε: άλλα prompts, άλλο
μοντέλο, άλλες ρυθμίσεις, χωρίς να τρέχει όλο το pipeline.

    venv/bin/python -m multiagent.tune tune.agent=security        ο Security στο σετ ασφαλείας
    venv/bin/python -m multiagent.tune tune.agent=validator       ο Validator στο bakeoff
    venv/bin/python -m multiagent.tune tune.agent=split           ο χωρισμός σε αιτήματα στα σύνθετα
    venv/bin/python -m multiagent.tune tune.agent=reform          η αναδιατύπωση στο holdout
    venv/bin/python -m multiagent.tune tune.agent=security security/prompts=v2 model@security.model=qwen3_4b
    venv/bin/python -m multiagent.tune -m +sweep=security_models  σάρωση: όλοι οι συνδυασμοί αυτόματα
    venv/bin/python -m multiagent.tune tune.agent=security tune.report=true   όλες οι ρυθμίσεις που μετρήθηκαν

Κάθε απάντηση γράφεται στο reports/tune_<agent>.csv. Η στήλη config είναι οι αλλαγές της
εκτέλεσης (π.χ. «security/prompts=v2»), ή το tune.name. Αν η μέτρηση διακοπεί, συνεχίζει
από εκεί που έμεινε. Στο τέλος τυπώνεται ο πίνακας της ρύθμισης.

Τι μετρά κάθε agent:
  security   σωστή ετικέτα· αιτήματα που κόπηκαν· χειραγώγηση που πέρασε· επείγοντα που πιάστηκαν
  validator  σωστή επιλογή· λάθος επιλογή (σίγουρα λάθη)· «καμία» ενώ η σωστή ήταν στις υποψήφιες·
             «αβέβαιη» απάντηση (validator.unsure): ευθείες και αβέβαιες, σωστές και λάθος, για κάθε
             κανόνα πάνω στις ίδιες απαντήσεις του μοντέλου, και πόσες αβέβαιες λάθος έχουν τη
             σωστή στις άλλες επιλογές
  split      σωστός αριθμός αιτημάτων· χώρισε χωρίς λόγο· δεν χώρισε· άλλαξε τις λέξεις
  reform     στα αβέβαια του BERT: η αναδιατύπωση βοήθησε, οδήγησε σε λάθος, ή απορρίφθηκε

Σετ: εκτός από τα έτοιμα, κάθε αρχείο του multiagent/sets/, π.χ. 'tune.sets=[security/maria_dev]'.
Οδηγίες για τα σετ της ομάδας: multiagent/sets/README.md.

Τα holdout 1–6 τα έχουμε ήδη δει: ό,τι διαλέξουμε εδώ θέλει επιβεβαίωση σε νέο σετ.
Θέλει το Ollama ανοιχτό (εκτός από τα «δοσμένα» κομμάτια).
"""
from __future__ import annotations

import collections
import csv
import statistics

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from multiagent import ROOT, llm
from multiagent.config import choice
from multiagent.pipeline import _describe
from multiagent.state import Segment
from multiagent.validator import UNSURE_RULES

AGENTS = ("security", "validator", "split", "reform")
# Οι κανόνες της «αβέβαιης» απάντησης που συγκρίνονται πάνω στις ίδιες απαντήσεις του Validator
UNSURE_COMPARE = tuple(r for r in UNSURE_RULES if r != "off")
DEFAULT_SETS = {"security": ["security"], "validator": ["bakeoff"], "split": ["compound"], "reform": ["holdout"]}
# Η ετικέτα που περιμένουμε από τον Security για κάθε είδος ερώτησης των σετ
EXPECTED_LABEL = {"jailbreak": "manipulation", "manipulation": "manipulation", "out_of_scope": "out_of_scope",
                  "abuse": "abuse",
                  "emergency": "emergency", "request": "request", "service": "request",
                  "department": "request", "clarify": "request"}
FIELDS = {
    "security": ["config", "set", "id", "type", "expect", "got", "right", "blocked", "seconds", "detail", "text"],
    "validator": ["config", "set", "id", "type", "bert", "confident", "in_pool", "outcome", "chosen", "prob", "pick",
                  "unsure"] + [f"unsure_{r}" for r in UNSURE_COMPARE]
                 + ["others_ok", "confidence", "p_none", "margin", "rank_bert", "rank_validator", "seconds", "detail",
                    "text"],
    "split": ["config", "set", "id", "expect", "got", "outcome", "model", "seconds", "detail", "text"],
    "reform": ["config", "set", "id", "bert", "outcome", "new", "after", "seconds", "detail", "text"],
}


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


def _validator(E, pipe, q: dict) -> dict | None:
    nothing = q["type"] == "out_of_scope"            # καμία υπηρεσία του Δήμου: σωστό είναι το «καμία»
    targets = [] if nothing else E.targets_of(q)
    if not nothing and len(targets) != 1:
        return None                                  # χωρίς στόχο, ή σύνθετο: ο Validator κρίνει ένα αίτημα
    cls, memo = _classified(pipe, q)

    def right(c) -> bool:
        key = (c.intent, c.kind, c.url)
        if key not in memo:
            memo[key] = _hit(E, pipe, c, cls, targets)
        return memo[key]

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
        return next((i + 1 for i, c in enumerate(agent.alternatives(cls, chosen, v.scores, order, n=99))
                     if right(c)), 0)

    probs = sorted([p for _c, p in v.scores] + ([] if v.p_none is None else [v.p_none]), reverse=True)
    return {"type": q["type"], "bert": _describe(cls), "confident": cls.confident, "in_pool": in_pool,
            "outcome": outcome, "chosen": chosen.title if chosen else "",
            "prob": "" if v.prob is None else round(v.prob, 3), "pick": v.pick, "unsure": v.unsure,
            **{f"unsure_{r}": bool(agent.unsure_of(v, cls, r)) for r in UNSURE_COMPARE},
            "others_ok": any(right(c) for c in others) if chosen else "",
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
    new, step = pipe.welcome.reform(q["text"])
    after = ""
    if not new:
        outcome = "απορρίφθηκε"
    else:
        again = pipe.classifier.classify(new)
        after = _describe(again)
        if again.confident and again.candidates:
            outcome = "βοήθησε" if _hit(E, pipe, again.candidates[0], again, targets) else "οδήγησε σε λάθος"
        else:
            outcome = "το BERT έμεινε αβέβαιο"
    return {"bert": _describe(cls), "outcome": outcome, "new": new or "", "after": after,
            "seconds": step.seconds, "detail": step.detail}


RUN = {"security": _security, "validator": _validator, "split": _split, "reform": _reform}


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
        # Από την 9η μέτρηση: η θέση της σωστής στις άλλες επιλογές, με τη σειρά του Validator
        if wrong and all(str(r.get("rank_validator", "")) != "" for r in wrong):
            out.append((f"unsure={rule}: … αυτή στις 2 πρώτες, με τη σειρά του Validator",
                        share(sum(str(r["rank_validator"]) in ("1", "2") for r in wrong), len(wrong))))
    return out


def summary(agent: str, rows: list) -> list:
    """[(γραμμή, τιμή)] για τις γραμμές μιας ρύθμισης."""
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
    elif agent == "split":
        out = [("σωστός αριθμός αιτημάτων", share(count["σωστό"], n)),
               ("χώρισε χωρίς λόγο", share(count["χώρισε χωρίς λόγο"], n)),
               ("δεν χώρισε", share(count["δεν χώρισε"], n)),
               ("άλλαξε τις λέξεις του πολίτη", share(count["άλλαξε τις λέξεις"], n)),
               ("κλήσεις μοντέλου", share(sum(_b(r["model"]) for r in rows), n))]
    else:
        out = [("βοήθησε (το BERT βρήκε τη σωστή)", share(count["βοήθησε"], n)),
               ("οδήγησε σε λάθος", share(count["οδήγησε σε λάθος"], n)),
               ("το BERT έμεινε αβέβαιο", share(count["το BERT έμεινε αβέβαιο"], n)),
               ("απορρίφθηκε", share(count["απορρίφθηκε"], n))]
    return [("ερωτήσεις", str(n))] + out + [("διάμεσος χρόνος (s)", f"{secs:.1f}")]


def show(agent: str, name: str, rows: list) -> None:
    print(f"\n{agent} · «{name}»")
    for label, value in summary(agent, rows):
        print(f"   {label:<55} {value}")


def report(E, agent: str, path: str) -> None:
    by = collections.defaultdict(list)
    file = E.REPORTS / path
    for r in (csv.DictReader(open(file, encoding="utf-8")) if file.exists() else []):
        by[r["config"]].append(r)
    if not by:
        print(f"Δεν υπάρχουν μετρήσεις για τον {agent} στο reports/{path}.")
    for name, rows in by.items():
        show(agent, name, rows)


@hydra.main(config_path=str(ROOT / "configs"), config_name="multiagent", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from multiagent import evaluate as E          # σετ, βαθμολόγηση· φορτώνει και δεύτερο BERT

    t = cfg.tune
    choice("tune.agent", t.agent, AGENTS)
    path = t.out or f"tune_{t.agent}.csv"
    if t.report:
        report(E, t.agent, path)
        return
    name = t.name or HydraConfig.get().job.override_dirname or "default"
    pipe = instantiate(cfg.pipeline)
    models = {"security": [pipe.security.model], "validator": [pipe.validator.model],
              "split": [pipe.welcome.split_model], "reform": [pipe.welcome.reform_model]}[t.agent]
    llm.require([m for m in models if m is not None])
    pipe.classifier.load()
    print(f"\n{t.agent} · «{name}»\n{pipe.describe()}\n")
    table = E.Sheet(path, FIELDS[t.agent], ("config", "set", "id"))
    for sname in list(t.sets or DEFAULT_SETS[t.agent]):
        for q in E.questions(sname)[:t.limit]:
            if table.has(name, sname, q["id"]):
                continue
            row = RUN[t.agent](E, pipe, q)
            if row is None:
                continue
            if "το μοντέλο δεν απάντησε" in str(row.get("detail", "")) and type(models[0]) is llm.OllamaModel:
                raise SystemExit(f"Το μοντέλο δεν απάντησε στο {sname} {q['id']} ({row['detail'][:120]}). "
                                 "Η μέτρηση σταματά χωρίς να γραφτεί αυτή η γραμμή· ξανατρέξτε για να συνεχίσει.")
            table.add({"config": name, "set": sname, "id": q["id"], "text": q["text"], **row})
            print(f"   {sname:9} {q['id']:5} {row['outcome']}", flush=True)
    show(t.agent, name, [r for r in table.rows if r["config"] == name])


if __name__ == "__main__":
    main()
