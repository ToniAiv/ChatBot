"""
Ελεγχόμενες δοκιμές για τον Validator (multiagent.tune tune.probe=…): η ίδια ερώτηση, με αλλαγμένη
λίστα υποψήφιων. Έτσι ο Validator κρίνεται χωρίς τα λάθη του BERT. Μόνο για μέτρηση.

    remove       χωρίς τη σωστή υπηρεσία: σωστό είναι το «καμία»· το ακριβό λάθος είναι να διαλέξει άλλη.
                 Το BERT βλέπει τις υπόλοιπες όπως αν η σωστή δεν υπήρχε (without, από 2/12)
    right_first  η σωστή πρώτη και οι άλλες με τη σειρά του BERT   } με validator.hint=false: αλλάζει η
    right_last   η σωστή τελευταία                                 } επιλογή όταν αλλάζει μόνο η θέση;
    sibling      η τελευταία λάθος υποψήφια γίνεται μια «αδελφή» της σωστής (ίδια οικογένεια υπηρεσιών)
    top10        οι 10 πρώτες του BERT αντί για 5 (το BERT του bot δίνει 5· εδώ υπολογίζονται 10)

Κάθε δοκιμή κρατά μόνο τις ερωτήσεις όπου έχει νόημα (π.χ. με τη σωστή στις υποψήφιες), και δεν
αλλάζει την ταξινόμηση που κρατά η μνήμη του tune: δίνει αντίγραφο.
"""
from __future__ import annotations

import dataclasses

from multiagent import classifier as K

PROBES = ("remove", "right_first", "right_last", "sibling", "top10")


def top_k(pipe, cls, k: int = 10) -> list:
    """Οι k πρώτες υπηρεσίες του BERT για το κείμενο που είδε (cls.current), χωρίς διπλό προορισμό,
    όπως το classifier._top για τις 5. Ο ταξινομητής δεν αλλάζει."""
    import torch

    import connector as C
    S = pipe.classifier.load()
    inputs = S["tokenizer"](C.normalize(cls.current), return_tensors="pt", truncation=True, max_length=128,
                            padding=True)
    with torch.no_grad():
        probs = torch.softmax(S["model"](**inputs).logits, dim=-1)[0]
    out = []
    for i in torch.argsort(probs, descending=True)[:k]:
        c = K._candidate(S["label_encoder"].classes_[i.item()], probs[i].item())
        if c and not any(K.same_place(c, o) for o in out):
            out.append(c)
    return out


def gold_intents(q: dict) -> list:
    """Τα intents της σωστής υπηρεσίας μιας ερώτησης (expect: a/b όταν δεκτά είναι και τα δύο)."""
    return [i for i in str(q.get("expect", "")).split("|")[0].split("/") if i]


def sibling_of(pipe, q: dict, top: list, right):
    """Μια «αδελφή» της σωστής υπηρεσίας: ίδια οικογένεια (app/connector.py, load_groups), με σελίδα,
    που δεν είναι ήδη στις υποψήφιες και δεν είναι σωστή. Η πρώτη με αλφαβητική σειρά, για να είναι
    ίδια σε κάθε εκτέλεση. None αν δεν υπάρχει."""
    groups, gold = pipe.classifier.load()["groups"], gold_intents(q)
    for intent in gold:
        for g in groups["of"].get(intent, []):
            for other in sorted(groups["members"].get(g, [])):
                if other in gold:
                    continue
                c = K._candidate(other, 0.0)
                if c and not right(c) and not any(K.same_place(c, o) for o in top):
                    return c
    return None


def without(cls, right):
    """Η ταξινόμηση όπως θα την έδινε το BERT χωρίς τη σωστή υπηρεσία (δοκιμή remove).

    Φεύγουν η σωστή από τις υποψήφιες και τα intents που οδηγούν σε αυτήν. Οι πιθανότητες των
    υπόλοιπων ξαναμοιράζονται, p / (1 − p της σωστής): είναι το softmax του BERT χωρίς τη σωστή.
    Η βεβαιότητα και το «σίγουρο» βγαίνουν ξανά για τη νέα 1η, όπως στο classifier
    (destination_confidence, MIN_BERT_CONFIDENCE). Ως τις 2/12 έμεναν της σωστής: το hint έγραφε
    για την a τη βεβαιότητα της υπηρεσίας που αφαιρέθηκε, και το trust_bert θεωρούσε το BERT
    σίγουρο (12η μέτρηση, reports/multiagent.md)."""
    import connector as C

    def gone(intent: str, score: float) -> bool:
        c = K._candidate(intent, score)
        return c is not None and right(c)

    top = [c for c in cls.top if not right(c)]
    candidates = [c for c in cls.candidates if not right(c)]
    if cls.intents:
        marked = [(i, s, gone(i, s)) for i, s in cls.intents]
        rest = 1.0 - sum(s for _, s, g in marked if g)
        intents = [(i, s / rest if rest > 1e-9 else s) for i, s, g in marked if not g]
        S = K.load()
        confidence = C.destination_confidence(intents, S["service_table"], S["no_service"]) if intents else 0.0
    else:                               # ταξινόμηση χωρίς intents (π.χ. σε έλεγχο): από τις υποψήφιες
        rest = 1.0 - sum(c.score for c in cls.top if right(c))
        intents = []
        confidence = min(1.0, top[0].score / rest) if top and rest > 1e-9 else 0.0
    return dataclasses.replace(cls, top=top, candidates=candidates, intents=intents, confidence=confidence,
                               confident=confidence >= C.MIN_BERT_CONFIDENCE)


def probed(pipe, q: dict, cls, right, probe: str):
    """Η ταξινόμηση cls αλλαγμένη για τη δοκιμή probe, ή None όταν η δοκιμή δεν έχει νόημα για
    την ερώτηση. right(c): είναι σωστή η υποψήφια c;"""
    if probe not in PROBES:
        raise ValueError(f"tune.probe: «{probe}»· γίνεται {' ή '.join(PROBES)}")
    if not cls.top or (cls.candidates and cls.candidates[0].kind == "dept"):
        return None                     # χωρίς υποψήφιες, ή ρητή ερώτηση για τμήμα: τίποτα να αλλάξει
    if probe == "top10":
        return dataclasses.replace(cls, top=top_k(pipe, cls, 10))
    rights = [c for c in cls.top if right(c)]
    others = [c for c in cls.top if not right(c)]
    if not rights or not others:
        return None                     # οι άλλες δοκιμές θέλουν τη σωστή και μία λάθος στις υποψήφιες
    if probe == "remove":
        return without(cls, right)
    if probe in ("right_first", "right_last"):
        return dataclasses.replace(cls, top=rights + others if probe == "right_first" else others + rights)
    sib = sibling_of(pipe, q, cls.top, right)
    if sib is None:
        return None
    last = max(i for i, c in enumerate(cls.top) if not right(c))
    return dataclasses.replace(cls, top=[sib if i == last else c for i, c in enumerate(cls.top)])
