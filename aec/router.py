"""Confidence routing over AEC records, and the routable-coverage objective.

A row is one question for one population:
    {qid, domain, question, members, anchor, preds{m}, scores{m}, signals{m: {name: value}}}
`scores` are used only for fitting on SEARCH folds and for evaluation.
The router returns one member; its saved answer is delivered unchanged.
"""
from __future__ import annotations

import collections
import itertools
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from paretomem.metrics.choice_comparison import normalize_choice
from paretomem.metrics.text import token_f1

SIGNALS = [
    # S1 free text
    "s1_mean_lp", "s1_min_lp", "s1_first_lp", "s1_first_margin", "s1_first_entropy",
    # S1 multiple choice
    "s1_p_chosen", "s1_margin", "s1_entropy",
    # S2 self-verification
    "s2_supported", "s2_partial", "s2_contradicted", "s2_insufficient", "s2_margin",
    # S3 citation
    "s3_ids_exist", "s3_quote_in_cited", "s3_answer_in_quote", "s3_full", "s3_none", "s3_quote_in_anchor",
    # which signals are present
    "s1_valid", "s2_valid", "s3_valid",
    # exploration arm (stage 1): the saved support-v2 selector vote as one more witness
    "x_selector_chose",
]
DELTAS = (0.0, 0.05, 0.1, 0.2, 0.3)


def is_mcq(row):
    return row.get("domain") == "quality"


def same_answer(a, b, mcq):
    if mcq:
        return normalize_choice(a) is not None and normalize_choice(a) == normalize_choice(b)
    return token_f1(a, b) >= 0.8


def answer_clusters(row):
    ms, mcq = row["members"], is_mcq(row)
    parent = {m: m for m in ms}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            if same_answer(row["preds"][a], row["preds"][b], mcq):
                parent[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for m in ms:
        groups[find(m)].append(m)
    return list(groups.values())


def _vec(row, m):
    s = row["signals"].get(m, {})
    return [float(s.get(k, 0.0)) for k in SIGNALS] + [float(m == row["anchor"])]


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class ConfidenceRouter:
    """Two small calibrated models per domain: member-level, then answer-level."""

    def __init__(self, C: float = 1.0):
        self.C = C
        self.member, self.scaler, self.cluster, self.delta = {}, {}, {}, {}

    # ---- member level -------------------------------------------------------
    def _member_p(self, row):
        d = row.get("domain", "locomo")
        X = self.scaler[d].transform(np.array([_vec(row, m) for m in row["members"]]))
        return dict(zip(row["members"], self.member[d].predict_proba(X)[:, 1]))

    # ---- answer level -------------------------------------------------------
    def _cluster_rows(self, row):
        p = self._member_p(row)
        out = []
        for c in answer_clusters(row):
            ps = [p[m] for m in c]
            rep = row["anchor"] if row["anchor"] in c else max(c, key=lambda m: p[m])
            out.append((rep, c, [_logit(max(ps)), _logit(sum(ps) / len(ps)), (len(c) - 1) / 3.0,
                                 float(row["anchor"] in c)]))
        return out

    def fit(self, rows):
        for d in sorted({r.get("domain", "locomo") for r in rows}):
            rs = [r for r in rows if r.get("domain", "locomo") == d and len(answer_clusters(r)) > 1]
            y = np.array([int(r["scores"][m] >= 1) for r in rs for m in r["members"]])
            if len(rs) < 20 or len(set(y.tolist())) < 2:
                continue  # too little disagreement to calibrate: this domain stays on the anchor
            X = np.array([_vec(r, m) for r in rs for m in r["members"]])
            self.scaler[d] = StandardScaler().fit(X)
            self.member[d] = LogisticRegression(C=self.C, max_iter=3000).fit(self.scaler[d].transform(X), y)
            Xc, yc = [], []
            for r in rs:
                for rep, _, x in self._cluster_rows(r):
                    Xc.append(x)
                    yc.append(int(r["scores"][rep] >= 1))
            self.cluster[d] = LogisticRegression(C=self.C, max_iter=3000).fit(np.array(Xc), np.array(yc))
            best = (-10 ** 9, DELTAS[-1])
            for delta in DELTAS:  # larger delta wins ties: stay with the anchor unless it pays
                self.delta[d] = delta
                net = sum((r["scores"][self.route(r)] >= 1) - (r["scores"][r["anchor"]] >= 1) for r in rs)
                if net >= best[0]:
                    best = (net, delta)
            self.delta[d] = best[1]
        return self

    def answer_probabilities(self, row):
        d = row.get("domain", "locomo")
        cl = self._cluster_rows(row)
        p = self.cluster[d].predict_proba(np.array([x for _, _, x in cl]))[:, 1]
        return [(rep, c, float(v)) for (rep, c, _), v in zip(cl, p)]

    def route(self, row):
        if len(answer_clusters(row)) == 1:
            return row["anchor"]
        d = row.get("domain", "locomo")
        if d not in self.cluster:
            return row["anchor"]
        ap = self.answer_probabilities(row)
        a = next(i for i, (_, c, _) in enumerate(ap) if row["anchor"] in c)
        b = max(range(len(ap)), key=lambda i: ap[i][2])
        return ap[b][0] if b != a and ap[b][2] - ap[a][2] > self.delta[d] else row["anchor"]


# ------------------------------------------------------------------ evaluation
def group_of(qid):
    return qid.split(":")[1] if qid.startswith("quality:") else qid.split(":")[0]


def crossfit_route(rows, k=5, fold_of=None, make=ConfidenceRouter):
    """Route every row with a router fit on the other folds only."""
    if fold_of is None:
        gs = sorted({group_of(r["qid"]) for r in rows})
        gf = {g: i % k for i, g in enumerate(gs)}
        fold_of = lambda r: gf[group_of(r["qid"])]
    picks = [None] * len(rows)
    for f in sorted({fold_of(r) for r in rows}):
        tr = [r for r in rows if fold_of(r) != f]
        router = make().fit(tr)
        for i, r in enumerate(rows):
            if fold_of(r) == f:
                picks[i] = router.route(r)
    return picks


def outcome(rows, picks):
    """Delivered accuracy and the selector-style operating characteristic."""
    A = [r["scores"][r["anchor"]] >= 1 for r in rows]
    S = [r["scores"][p] >= 1 for r, p in zip(rows, picks)]
    resc = [i for i, r in enumerate(rows) if not A[i] and max(r["scores"].values()) >= 1]
    risk = [i for i, r in enumerate(rows) if A[i] and min(r["scores"].values()) < 1]
    got, lost = sum(S[i] for i in resc), sum(not S[i] for i in risk)
    return {"n": len(rows), "single": sum(A), "delivered": sum(S), "coverage": sum(max(r["scores"].values()) >= 1 for r in rows),
            "rescuable": len(resc), "rescued": got, "at_risk": len(risk), "harmed": lost,
            "sensitivity": got / len(resc) if resc else 0.0, "false_switch": lost / len(risk) if risk else 0.0,
            "net": got - lost}


def pair_discrimination(rows, score):
    """Contested pairs: anchor and another member disagree in correctness. How often does the
    correct one carry the higher score? `score(row, member)` is any label-free confidence."""
    win = tot = 0
    for r in rows:
        a = r["anchor"]
        for m in r["members"]:
            if m == a or (r["scores"][m] >= 1) == (r["scores"][a] >= 1):
                continue
            right, wrong = (m, a) if r["scores"][m] >= 1 else (a, m)
            sr, sw = score(r, right), score(r, wrong)
            win += 1.0 if sr > sw else 0.5 if sr == sw else 0.0
            tot += 1
    return (win / tot if tot else 0.0), tot


# ------------------------------------------------------------ routable coverage
def build_rows(cells, questions, pack, anchor):
    """cells[(qid, member)] = {pred, score, signals}; questions[qid] = {question, domain}."""
    rows = []
    for qid, q in questions.items():
        if any((qid, m) not in cells for m in pack):
            continue
        rows.append({"qid": qid, "domain": q.get("domain", "locomo"), "question": q.get("question", ""),
                     "members": list(pack), "anchor": anchor,
                     "preds": {m: cells[(qid, m)]["pred"] for m in pack},
                     "scores": {m: cells[(qid, m)]["score"] for m in pack},
                     "signals": {m: cells[(qid, m)].get("signals", {}) for m in pack}})
    return rows


def routable_coverage(cells, questions, pack, k=5):
    """Cross-fitted delivered accuracy of `pack` under confidence routing (no model calls)."""
    acc = {m: sum(cells[(q, m)]["score"] >= 1 for q in questions if (q, m) in cells) for m in pack}
    anchor = max(pack, key=lambda m: acc[m])
    rows = build_rows(cells, questions, pack, anchor)
    picks = crossfit_route(rows, k=k)
    return outcome(rows, picks), rows, picks


def routed_credit(rows, picks, harm_penalty=1.0):
    """Credit only for successes the router actually delivers; confident errors cost."""
    credit = collections.Counter()
    for r, p in zip(rows, picks):
        if r["scores"][p] >= 1:
            credit[p] += 1.0
        elif r["scores"][r["anchor"]] >= 1:
            credit[p] -= harm_penalty
    return dict(credit)


def best_pack(cells, questions, candidates, size=4, objective="routable"):
    best = None
    for pack in itertools.combinations(sorted(candidates), size):
        if objective == "coverage":
            val = sum(any(cells[(q, m)]["score"] >= 1 for m in pack) for q in questions)
        else:
            val = routable_coverage(cells, questions, pack)[0]["delivered"]
        if best is None or val > best[0]:
            best = (val, pack)
    return best
