"""S2 search set (2026-11-13): a history-rich search split added to the formal pool (additive; S/R/T unchanged).

Why: in S, 4 of the 6 equally weighted benchmarks rest on <= 3 independent histories (2Wiki 1, FactConsolidation 1,
HaluMem 2, LoCoMo 3), so +0.01-0.02 search steps were history-level noise and did not transfer to R.

  build_s2_pool.py plan       print what would be added and the S2 composition (no writes)
  build_s2_pool.py prepare    add the new histories (prep/) and questions (split "S2") to the formal pool; adds a
                              "cluster" field (independent unit: LongMemEval history, PersonaMem persona) to the
                              S2 questions and to every existing PersonaMem question
  build_s2_pool.py select     configs/memspace/formal-S2-20261113.qids.json
  build_s2_pool.py facts      fact extraction for the S2 histories (local reader, content-addressed cache)
  build_s2_pool.py timeline   timeline lines for the S2 histories (local reader, cached)
  build_s2_pool.py encode     dense vectors for chunks, facts, turns and questions of the S2 histories

S2 = LongMemEval + PersonaMem only (the two benchmarks with many independent units):
  LongMemEval  the 48 S histories + N_LME_NEW histories never used anywhere (LME-S has 500; the pool used 210),
               one question each, round-robin over question types.
  PersonaMem   32k, split by PERSONA (32k and 128k share the same 20 personas): personas used by no R or T context
               of the formal build (recomputed from its deterministic order, no T file is opened) and not in the
               ParetoMem final-locked persona set; all their 32k contexts; the 3 no-memory types stay excluded.
2Wiki, FactConsolidation, HaluMem and LoCoMo are not in S2; they stay in R / T (out-of-distribution transfer).
"""
import collections
import json
import os
import re
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_formal_pool as bf  # noqa: E402
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import h, make_units, order  # noqa: E402

ROOT, C, B = bf.ROOT, bf.C, bf.B
LME_FILE = B + "LongMemEval/longmemeval_s_cleaned.json"
OUT = C + "formal-S2-20261113.qids.json"
N_LME_NEW = 72
# ParetoMem configs/splits/personamem_original.qwen38_transfer.v1.yaml, partition "final" (one_time_final_evaluation)
LOCKED_PERSONAS = {14, 6, 9, 13, 0, 19}


def persona_plan():
    q = pd.read_csv(B + "PersonaMem/questions_32k.csv")
    per_ctx = q.groupby("shared_context_id").persona_id.agg(lambda s: set(int(x) for x in s))
    assert all(len(v) == 1 for v in per_ctx), "a shared context with several personas"
    per_ctx = {c: next(iter(v)) for c, v in per_ctx.items()}
    cids = order(sorted(set(q.shared_context_id)), "formal-personamem")  # same order as build_formal_pool
    formal = {c: ("S" if i < 8 else "R" if i < 16 else "T") for i, c in enumerate(cids[:28])}
    used_rt = {per_ctx[c] for c, s in formal.items() if s in ("R", "T")}
    keep = sorted(set(per_ctx.values()) - used_rt - LOCKED_PERSONAS)
    ctx = sorted(c for c in per_ctx if per_ctx[c] in keep)
    return q, per_ctx, formal, keep, ctx, used_rt


def lme_plan(pool):
    d = json.load(open(LME_FILE, encoding="utf-8"))
    in_pool = {x["history"] for x in pool.questions.values() if x["bench"] == "LongMemEval"}
    fresh = [r for r in d if r["question_id"] not in in_pool]
    by = collections.defaultdict(list)
    for r in fresh:
        t = "abstention" if r["question_id"].endswith("_abs") else r["question_type"]
        by[t].append(r["question_id"])
    for t in by:
        by[t] = order(by[t], "s2-lme")
    pick = []
    while len(pick) < N_LME_NEW and any(by.values()):
        for t in sorted(by):
            if by[t] and len(pick) < N_LME_NEW:
                pick.append(by[t].pop(0))
    rows = {r["question_id"]: r for r in d}
    return [rows[x] for x in pick], len(fresh)


def plan():
    pool = ms.Pool(ROOT)
    q, per_ctx, formal, keep, ctx, used_rt = persona_plan()
    lme, n_fresh = lme_plan(pool)
    new_ctx = [c for c in ctx if f"PersonaMem32k-{c[:12]}" not in {x["history"] for x in pool.questions.values()}]
    qk = q[q.shared_context_id.isin(ctx) & ~q.question_type.isin({t for b, t in bf.EXCLUDE_TYPES if b == "PersonaMem"})]
    out = {"personas_R_or_T": sorted(used_rt), "personas_locked": sorted(LOCKED_PERSONAS), "personas_S2": keep,
           "pm_contexts_S2": len(ctx), "pm_contexts_new": len(new_ctx), "pm_questions_S2": len(qk),
           "pm_questions_per_persona": qk.groupby("persona_id").size().to_dict(),
           "pm_types": qk.question_type.value_counts().to_dict(),
           "lme_unused_in_raw": n_fresh, "lme_new": len(lme),
           "lme_new_types": collections.Counter(r["question_type"] for r in lme)}
    print(json.dumps(out, indent=1, default=str))
    return pool, q, per_ctx, keep, ctx, lme


def pm_history(cid, g, msgs):
    """identical session cutting to build_formal_pool.load_personamem."""
    ends = set(int(x) for x in g.end_index_in_shared_context)
    sess, cur, sess_of_end = [], [], {}
    for i, m in enumerate(msgs):
        if m.get("role") == "system" and cur:
            sess.append({"date": f"part {len(sess) + 1:02d}", "turns": cur})
            cur = []
        text = re.sub(r"^(User|Assistant):\s*", "", str(m.get("content", "")).strip())
        cur.append({"role": m.get("role", "user"), "text": text})
        if i in ends:
            sess.append({"date": f"part {len(sess) + 1:02d}", "turns": cur})
            sess_of_end[i] = len(sess) - 1
            cur = []
    if cur:
        sess.append({"date": f"part {len(sess) + 1:02d}", "turns": cur})
    return sess, sess_of_end


def prepare():
    pool, q, per_ctx, keep, ctx, lme = plan()
    for f in ("questions.json", "gold-private.json"):
        bak = f"{ROOT}/{f}.bak-pre-S2-20261113"
        if not os.path.exists(bak):
            shutil.copy2(f"{ROOT}/{f}", bak)
    qs = cs.jload(f"{ROOT}/questions.json")
    gold = cs.jload(f"{ROOT}/gold-private.json")
    have = {x["qid"] for x in qs}
    hist_have = {x["history"] for x in qs}
    tk = cs.tk()
    stats = collections.Counter()

    def add_hist(hist):
        p = f"{ROOT}/prep/{hist['id']}.json"
        if os.path.exists(p):
            return
        turns, chunks, builds = make_units(hist, tk)
        cs.jsave(p, {"id": hist["id"], "bench": hist["bench"], "turns": turns, "chunks": chunks, "builds": builds})
        stats[hist["bench"] + ":new_histories"] += 1
        stats[hist["bench"] + ":tokens"] += sum(u["n"] for u in turns)

    for r in lme:  # same history / question format as crossing_lib.load_lme
        hid = r["question_id"]
        assert hid not in hist_have
        sess = [{"date": dt, "turns": [{"role": x["role"], "text": x["content"]} for x in s]}
                for s, dt in zip(r["haystack_sessions"], r["haystack_dates"])]
        add_hist({"id": hid, "bench": "LongMemEval", "sessions": sess})
        t = "abstention" if hid.endswith("_abs") else r["question_type"]
        qid = h("lme", hid)
        assert qid not in have
        qs.append({"qid": qid, "bench": "LongMemEval", "history": hid, "type": t, "question": r["question"],
                   "qdate": r["question_date"], "cutoff": len(sess) - 1, "split": "S2", "cluster": hid})
        gold[qid] = {"answer": str(r["answer"]), "lme_task": r["question_type"], "abstention": t == "abstention"}
        stats["LongMemEval:new_questions"] += 1

    ctxs = {}
    for line in open(B + "PersonaMem/shared_contexts_32k.jsonl", encoding="utf-8"):
        ctxs.update(json.loads(line))
    for cid, g in q[q.shared_context_id.isin(ctx)].groupby("shared_context_id"):
        hid = f"PersonaMem32k-{cid[:12]}"
        if hid in hist_have:  # an S context of the formal build: questions already in the pool
            continue
        sess, sess_of_end = pm_history(cid, g, ctxs[cid])
        add_hist({"id": hid, "bench": "PersonaMem", "sessions": sess})
        for _, r in g.iterrows():
            opts = [o.strip() for o in bf.lit(r.all_options)]
            letter = r.correct_answer.strip().strip("()").lower()
            gold_opt = next(o for o in opts if o.lower().startswith(f"({letter})"))
            text = (f'The user now says: "{r.user_question_or_message.strip()}"\n'
                    "Which of the following responses best fits this user, given everything you know about them?\n"
                    + "\n".join(opts) + "\nAnswer with the letter of the best option, e.g. (b).")
            qid = h("personamem", r.question_id)
            assert qid not in have
            qs.append({"qid": qid, "bench": "PersonaMem", "history": hid, "type": r.question_type, "question": text,
                       "qdate": "n/a", "cutoff": sess_of_end[int(r.end_index_in_shared_context)], "split": "S2"})
            gold[qid] = {"answer": gold_opt, "metric": "mc", "letter": letter, "search_id": r.question_id}
            stats["PersonaMem:new_questions"] += 1
    persona_of_q = {h("personamem", a): int(b) for a, b in zip(q.question_id, q.persona_id)}
    for x in qs:  # cluster = persona for every PersonaMem question (old ones included; additive field)
        if x["bench"] == "PersonaMem":
            x["cluster"] = f"persona-{persona_of_q[x['qid']]}"
    assert len({x["qid"] for x in qs}) == len(qs)
    cs.jsave(f"{ROOT}/gold-private.json", gold)
    cs.jsave(f"{ROOT}/questions.json", qs)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


def s2_qids(pool):
    Q = pool.questions
    S = json.load(open(C + "formal-S-20261112.qids.json"))
    keep = set(persona_plan()[3])
    out = [x for x in S if Q[x]["bench"] == "LongMemEval"]
    out += sorted(x for x, v in Q.items() if v.get("split") == "S2" and v["bench"] == "LongMemEval")
    out += sorted(x for x, v in Q.items() if v["bench"] == "PersonaMem" and int(v["cluster"].split("-")[1]) in keep
                  and ("PersonaMem", v["type"]) not in bf.EXCLUDE_TYPES)
    return out


def select():
    pool = ms.Pool(ROOT)
    Q = pool.questions
    ids = s2_qids(pool)
    hs = {Q[q]["history"] for q in ids}
    for s in ("R", "T"):  # history ids only
        other = {Q[q]["history"] for q in json.load(open(f"{C}formal-{s}-20261112.qids.json"))}
        assert not hs & other, f"S2 shares histories with {s}"
    pr = {Q[q]["cluster"] for q in json.load(open(f"{C}formal-R-20261112.qids.json")) if Q[q]["bench"] == "PersonaMem"}
    assert not pr & {Q[q]["cluster"] for q in ids if Q[q]["bench"] == "PersonaMem"}, "S2 shares personas with R"
    json.dump(ids, open(OUT, "w"))
    c = collections.Counter(f"{Q[q]['bench']}/{Q[q]['type']}" for q in ids)
    cl = collections.Counter(Q[q]["bench"] for q in {Q[x].get("cluster", Q[x]["history"]): x for x in ids}.values())
    print(json.dumps({"questions": len(ids), "clusters": dict(cl), "per_type": dict(sorted(c.items()))}, indent=1))


def s2_histories(pool):
    return sorted({pool.questions[q]["history"] for q in json.load(open(OUT))})


def facts():
    pool = ms.Pool(ROOT)
    hs = s2_histories(pool)
    todo = [x for x in hs if not ms.facts_available(pool, x)]
    print(json.dumps({"histories": len(hs), "need_facts": len(todo)}), flush=True)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, todo, ms.Dispatcher())}))


def timeline():
    pool = ms.Pool(ROOT)
    print(json.dumps({"timeline_calls": ms.ensure_timeline(pool, s2_histories(pool), ms.Dispatcher())}))


def encode():
    pool = ms.Pool(ROOT)
    hs = set(s2_histories(pool))
    texts = [q["question"] for q in pool.questions.values() if q["history"] in hs]
    for hid in sorted(hs):
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
        texts += [u["text"] for u in pr["turns"]]
    texts = list(dict.fromkeys(texts))
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}))


if __name__ == "__main__":
    {"plan": plan, "prepare": prepare, "select": select, "facts": facts, "timeline": timeline,
     "encode": encode}[sys.argv[1]]()
