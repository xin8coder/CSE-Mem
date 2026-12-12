import random

import pytest

from aec.router import (ConfidenceRouter, answer_clusters, best_pack, crossfit_route, outcome, pair_discrimination,
                        routable_coverage, routed_credit)

M = ["anchor", "m2", "m3", "m4"]


def make_rows(n=400, signal=3.0, seed=0, mcq=False):
    """Anchor right 78%; each other member right 60%, independently. Signal = noisy correctness."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        scores = {"anchor": float(rng.random() < 0.78)}
        scores.update({m: float(rng.random() < 0.60) for m in M[1:]})
        if mcq:
            preds = {m: ("A" if scores[m] else rng.choice("BCD")) for m in M}
        else:
            # every member words its answer differently, so agreement carries no information
            # and the confidence signal is the only thing the router can use
            preds = {m: " ".join(f"{m}{j}" for j in range(6)) for m in M}
        sig = {m: {"s2_supported": signal * scores[m] + rng.gauss(0, 1), "s2_valid": 1.0} for m in M}
        rows.append({"qid": f"conv-{i % 10}:{i}", "domain": "quality" if mcq else "locomo", "question": "q",
                     "members": M, "anchor": "anchor", "preds": preds, "scores": scores, "signals": sig})
    return rows


def test_clusters_group_equivalent_answers():
    r = make_rows(1)[0]
    r["preds"] = {"anchor": "Abstract art.", "m2": "abstract art", "m3": "painting", "m4": "drawing"}
    assert sorted(map(sorted, answer_clusters(r))) == [["anchor", "m2"], ["m3"], ["m4"]]
    r["domain"], r["preds"] = "quality", {"anchor": "B", "m2": "b", "m3": "D", "m4": "B"}
    assert sorted(map(len, answer_clusters(r))) == [1, 3]


def test_unanimous_question_returns_anchor_without_fitting_anything():
    r = make_rows(1)[0]
    r["preds"] = {m: "same" for m in M}
    assert ConfidenceRouter().route(r) == "anchor"


@pytest.mark.parametrize("mcq", [False, True])
def test_informative_signal_is_exploited_out_of_fold(mcq):
    rows = make_rows(600, signal=3.0, mcq=mcq)
    o = outcome(rows, crossfit_route(rows))
    assert o["net"] > 0.6 * o["rescuable"] and o["false_switch"] < 0.05
    d, n = pair_discrimination(rows, lambda r, m: r["signals"][m]["s2_supported"])
    assert d > 0.95 and n > 100


def test_uninformative_signal_brings_no_gain():
    rows = make_rows(600, signal=0.0)
    o = outcome(rows, crossfit_route(rows))
    assert abs(o["net"]) <= 0.1 * o["rescuable"]
    d, _ = pair_discrimination(rows, lambda r, m: r["signals"][m]["s2_supported"])
    assert 0.4 < d < 0.6


def test_permutation_control_destroys_the_gain():
    rows = make_rows(600, signal=3.0)
    rng = random.Random(1)
    for m in M:                                    # shuffle each member's signals across questions
        vals = [r["signals"][m] for r in rows]
        rng.shuffle(vals)
        for r, v in zip(rows, vals):
            r["signals"] = {**r["signals"], m: v}
    o = outcome(rows, crossfit_route(rows))
    assert abs(o["net"]) <= 0.1 * o["rescuable"]


def test_crossfit_never_fits_on_the_routed_fold():
    rows = make_rows(300, signal=3.0)
    seen = []

    class Spy(ConfidenceRouter):
        def fit(self, tr):
            seen.append({r["qid"] for r in tr})
            return super().fit(tr)

    picks = crossfit_route(rows, make=Spy)
    assert len(seen) == 5 and all(p is not None for p in picks)
    for f, train in enumerate(seen):
        held = {r["qid"] for r in rows if int(r["qid"].split(":")[0].split("-")[1]) % 5 == f}
        assert not (train & held)


def test_routable_coverage_prefers_identifiable_members_over_lottery_tickets():
    rng = random.Random(3)
    qs = {f"conv-{i % 10}:{i}": {"question": "q", "domain": "locomo"} for i in range(500)}
    cells = {}
    for q in qs:
        a = float(rng.random() < 0.78)
        word = lambda name: " ".join(f"{name}{j}" for j in range(6))   # disjoint vocabularies: no accidental clusters
        cells[(q, "anchor")] = {"pred": word("anchor"), "score": a,
                                "signals": {"s2_supported": 3.0 * a + rng.gauss(0, 1), "s2_valid": 1.0}}
        for name, acc, sig in (("good1", 0.62, 3.0), ("good2", 0.62, 3.0), ("good3", 0.62, 3.0),
                               ("lottery1", 0.66, 0.0), ("lottery2", 0.66, 0.0), ("lottery3", 0.66, 0.0)):
            u = float(rng.random() < acc)
            cells[(q, name)] = {"pred": word(name), "score": u,
                                "signals": {"s2_supported": sig * u + rng.gauss(0, 1), "s2_valid": 1.0}}
    cands = ["anchor", "good1", "good2", "good3", "lottery1", "lottery2", "lottery3"]
    cov_val, cov_pack = best_pack(cells, qs, cands, objective="coverage")
    rt_val, rt_pack = best_pack(cells, qs, cands, objective="routable")
    assert sum(m.startswith("lottery") for m in cov_pack) >= 2      # raw coverage likes the higher-accuracy lottery members
    assert sum(m.startswith("good") for m in rt_pack) == 3          # routable coverage keeps members whose wins are identifiable
    delivered_cov = routable_coverage(cells, qs, cov_pack)[0]["delivered"]
    assert rt_val > delivered_cov


def test_routed_credit_rewards_delivered_successes_and_charges_harms():
    rows = make_rows(4, signal=0.0)
    for r, (a, m) in zip(rows, [(0, 1), (1, 0), (1, 1), (0, 0)]):
        r["scores"] = {"anchor": float(a), "m2": float(m), "m3": 0.0, "m4": 0.0}
    credit = routed_credit(rows, ["m2", "m2", "anchor", "anchor"])
    assert credit == {"m2": 0.0, "anchor": 1.0}     # one rescue (+1) and one harm (-1) for m2
