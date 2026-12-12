"""Pool v2 (2026-11-13): every benchmark re-split at the level of independent clusters (user decision: all data may be
used, paper baselines will be re-run on the new benchmark). New pool root; histories that already exist elsewhere are
symlinked (facts / vectors / reader cells are content-addressed, so nothing is recomputed).

  build_pool_v2.py plan | prepare | select | facts | timeline | encode     (facts/timeline/encode: S + R histories)

Cluster = independent unit: LongMemEval history, HaluMem user, PersonaMem persona, LoCoMo conversation, 2Wiki history
(union of the paragraphs of ~58 questions, ~50k tokens). S / R / T never share a cluster.
Clusters used by an earlier SEARCH set (formal S, S2) are forced into S, so searched data never reaches R / T.

  bench        clusters   S / R / T            judged questions
  LongMemEval  500        S: searched + hash   S: hard types + <=EASY_CAP of each easy type; R <= 100; T <= 150
  HaluMem      20 users   8 / 4 / 8            per user, round-robin over types: S 12, R 12, T 12
  PersonaMem   20 pers.   8 / 4 / 8 (32k)      per persona, round-robin over the 4 memory types: S 12, R 12, T 12
  LoCoMo       10 conv.   4 / 2 / 4            categories 1-4, round-robin: S 24, R 30, T 40 per conversation
  2Wiki        17 hist.   8 / 3 / 6            S 12 (hard types first), R / T 16 per history
  FactCons.    T only (64k list, as in the formal T)
"""
import collections
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_formal_pool as bf  # noqa: E402
import build_s2_pool as s2  # noqa: E402
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import h, make_units, order  # noqa: E402

ROOT = "/home/cks/csemem_aec/pool-v2-20261113"
OLD = bf.ROOT  # pool-formal-20261112
C, B = bf.C, bf.B
HALU = B + "HaluMem/HaluMem-Medium.jsonl"
SPLITS = ("S", "R", "T")
N = {"HaluMem": (8, 4, 8), "PersonaMem": (8, 4, 8), "LoCoMo": (4, 2, 4), "2Wiki": (8, 3, 6)}
LME_RT = (100, 200)  # R / T histories (rest -> S)
EASY = {"single-session-user", "single-session-assistant"}
EASY_CAP = 6
PER = {"HaluMem": (12, 12, 12), "PersonaMem": (12, 12, 12), "LoCoMo": (24, 30, 40), "2Wiki": (12, 16, 16)}
LME_CAP = {"R": 100, "T": 150}
WIKI_HARD = ["compositional", "inference", "bridge_comparison", "comparison"]
N_WIKI_NEW = 9


def qfile(s):
    return f"{C}v2-{s}-20261113.qids.json"


def searched(oldpool):
    """clusters of earlier SEARCH sets (formal S + S2): forced into the new S."""
    Q = oldpool.questions
    ids = set(json.load(open(C + "formal-S-20261112.qids.json"))) | set(json.load(open(s2.OUT)))
    return {Q[q]["history"] for q in ids}, {Q[q].get("cluster") for q in ids if Q[q]["bench"] == "PersonaMem"}


def assign(clusters, forced, n, tag):
    """forced -> S; the rest in hash order fill S up to n[0], then R, then T."""
    rest = order(sorted(set(clusters) - set(forced)), tag)
    nS = max(0, n[0] - len(forced))
    out = {c: "S" for c in forced}
    for i, c in enumerate(rest):
        out[c] = "S" if i < nS else "R" if i < nS + n[1] else "T"
    return out


# ------------------------------------------------------------------------------------------------ loaders
def lme(old_hist):
    d = json.load(open(s2.LME_FILE, encoding="utf-8"))
    by = collections.defaultdict(list)
    for r in d:
        by["abstention" if r["question_id"].endswith("_abs") else r["question_type"]].append(r["question_id"])
    forced = {r["question_id"] for r in d if r["question_id"] in old_hist}
    split = {x: "S" for x in forced}
    tot = len(d) - len(forced)
    for t, ids in sorted(by.items()):  # type-stratified R / T quotas over the non-searched histories
        rest = order([x for x in ids if x not in forced], "v2-lme")
        nr = round(len(rest) * LME_RT[0] / tot)
        nt = round(len(rest) * LME_RT[1] / tot)
        for i, x in enumerate(rest):
            split[x] = "R" if i < nr else "T" if i < nr + nt else "S"
    hs, qs = [], []
    for r in d:
        hid = r["question_id"]
        t = "abstention" if hid.endswith("_abs") else r["question_type"]
        sess = [{"date": dt, "turns": [{"role": x["role"], "text": x["content"]} for x in s]}
                for s, dt in zip(r["haystack_sessions"], r["haystack_dates"])]
        hs.append({"id": hid, "bench": "LongMemEval", "sessions": sess})
        qs.append({"qid": h("lme", hid), "bench": "LongMemEval", "history": hid, "type": t, "question": r["question"],
                   "qdate": r["question_date"], "cutoff": len(sess) - 1, "split": split[hid], "cluster": hid,
                   "gold": {"answer": str(r["answer"]), "lme_task": r["question_type"], "abstention": t == "abstention"}})
    return hs, qs


def halumem(old_hist):
    rows = {r["uuid"]: r for r in (json.loads(x) for x in open(HALU, encoding="utf-8"))}
    split = assign(rows, {u for u in rows if u in old_hist}, N["HaluMem"], "v2-halumem")
    hs, qs = [], []
    for uid, r in rows.items():
        sess = []
        for si, s in enumerate(r["sessions"]):  # same format as crossing_lib.load_halumem
            sess.append({"date": s["start_time"], "turns": [{"role": t["role"], "text": t["content"]} for t in s["dialogue"]]})
            for qi, q in enumerate(s.get("questions") or []):
                qs.append({"qid": h("halumem", uid, si, qi), "bench": "HaluMem", "history": uid, "type": q["question_type"],
                           "question": q["question"], "qdate": s["end_time"], "cutoff": si, "split": split[uid],
                           "cluster": uid, "gold": {"answer": q["answer"]}})
        hs.append({"id": uid, "bench": "HaluMem", "sessions": sess})
    return hs, qs


def personamem(old_personas):
    q = pd.read_csv(B + "PersonaMem/questions_32k.csv")
    persona = {c: int(g.persona_id.iloc[0]) for c, g in q.groupby("shared_context_id")}
    forced = {int(p.split("-")[1]) for p in old_personas if p}
    split = assign(sorted(set(persona.values())), forced, N["PersonaMem"], "v2-personamem")
    ctx = {}
    for line in open(B + "PersonaMem/shared_contexts_32k.jsonl", encoding="utf-8"):
        ctx.update(json.loads(line))
    hs, qs = [], []
    for cid, g in q.groupby("shared_context_id"):
        sess, sess_of_end = s2.pm_history(cid, g, ctx[cid])
        hid = f"PersonaMem32k-{cid[:12]}"
        hs.append({"id": hid, "bench": "PersonaMem", "sessions": sess})
        sp = split[persona[cid]]
        for _, r in g.iterrows():
            opts = [o.strip() for o in bf.lit(r.all_options)]
            letter = r.correct_answer.strip().strip("()").lower()
            gold_opt = next(o for o in opts if o.lower().startswith(f"({letter})"))
            text = (f'The user now says: "{r.user_question_or_message.strip()}"\n'
                    "Which of the following responses best fits this user, given everything you know about them?\n"
                    + "\n".join(opts) + "\nAnswer with the letter of the best option, e.g. (b).")
            qs.append({"qid": h("personamem", r.question_id), "bench": "PersonaMem", "history": hid,
                       "type": r.question_type, "question": text, "qdate": "n/a",
                       "cutoff": sess_of_end[int(r.end_index_in_shared_context)], "split": sp,
                       "cluster": f"persona-{persona[cid]}",
                       "gold": {"answer": gold_opt, "metric": "mc", "letter": letter, "search_id": r.question_id}})
    return hs, qs


def locomo(old_hist):
    convs = cs.jload(bf.LOCOMO)
    split = assign([c["sample_id"] for c in convs], {c["sample_id"] for c in convs if f"LoCoMo-{c['sample_id']}" in old_hist},
                   N["LoCoMo"], "v2-locomo")
    hs, qs = [], []
    for conv in convs:  # same history format as build_formal_pool.load_locomo; all questions of categories 1-4
        cid = conv["sample_id"]
        c = conv["conversation"]
        a = c["speaker_a"]
        n, sess = 1, []
        while f"session_{n}" in c:
            turns = []
            for t in c[f"session_{n}"]:
                text = f"{t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    text += f" [shares a photo: {t['blip_caption']}]"
                turns.append({"role": "user" if t["speaker"] == a else "assistant", "text": text})
            sess.append({"date": c[f"session_{n}_date_time"], "turns": turns})
            n += 1
        hid = f"LoCoMo-{cid}"
        hs.append({"id": hid, "bench": "LoCoMo", "sessions": sess})
        for i, q in enumerate(conv["qa"]):
            cat = int(q["category"])
            if cat not in bf.LOCOMO_TYPE or "answer" not in q:
                continue
            sid = f"{cid}:{i}"
            qs.append({"qid": h("locomo", sid), "bench": "LoCoMo", "history": hid, "type": bf.LOCOMO_TYPE[cat],
                       "question": q["question"], "qdate": sess[-1]["date"], "cutoff": len(sess) - 1, "split": split[cid],
                       "cluster": hid, "gold": {"answer": str(q["answer"]), "search_id": sid,
                                                "lme_task": "temporal-reasoning" if cat == 2 else "single-session-user",
                                                "abstention": False}})
    return hs, qs


def wiki(oldpool):
    """reuse the 8 existing 2Wiki histories (distractor64 = old S, S2H0-4 never evaluated -> S; R64 -> R; T64 -> T) and
    build N_WIKI_NEW new ones from the VALID / TEST / RESERVE questions (2 -> S, 2 -> R, 5 -> T)."""
    Q = oldpool.questions
    fixed = {"2Wiki-SEARCH-distractor64": "S", "2Wiki-SEARCH-R64": "R", "2Wiki-SEARCH-T64": "T",
             **{f"2Wiki-SEARCH-S2H{k}": "S" for k in range(5)}}
    hs, qs = [], []
    for hid, sp in fixed.items():
        hs.append({"id": hid, "bench": "2Wiki", "reuse": True})
        for q, v in Q.items():
            if v["history"] == hid:
                qs.append({**{k: x for k, x in v.items() if k not in ("split", "prior")}, "split": sp, "cluster": hid,
                           "gold": oldpool.gold[q]})
    rows = []
    for f in ("VALID", "TEST", "RESERVE"):
        rows += cs.jload(f"{bf.WIKI}/{f}-scoring-private.json")
    rid = {r["_id"]: r for r in rows}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["type"]].append(r["_id"])
    groups = [[] for _ in range(N_WIKI_NEW)]
    for t in sorted(by):
        for k, i in enumerate(order(by[t], "v2-2wiki")):
            groups[k % N_WIKI_NEW].append(i)
    sp_new = ["S", "S", "R", "R"] + ["T"] * (N_WIKI_NEW - 4)
    for k, ids in enumerate(groups):
        hid = f"2Wiki-V2-{k}"
        paras = {}
        for i in ids:
            for title, sents in bf.lit(rid[i]["context"]):
                paras.setdefault((title, " ".join(x.strip() for x in sents if x.strip())), None)
        paras = sorted(paras, key=lambda x: h("2wiki-para", *x))
        sess = [{"date": t, "turns": [{"role": "document", "text": f"{t}: {x}"}]} for t, x in paras]
        hs.append({"id": hid, "bench": "2Wiki", "sessions": sess})
        for i in ids:
            r = rid[i]
            qs.append({"qid": h("2wiki", i), "bench": "2Wiki", "history": hid, "type": r["type"], "question": r["question"],
                       "qdate": "n/a", "cutoff": len(sess) - 1, "split": sp_new[k], "cluster": hid,
                       "gold": {"answer": r["answer"]}})
    return hs, qs


def factcons(oldpool):
    Q = oldpool.questions
    qs = [{**{k: x for k, x in v.items() if k not in ("split", "prior")}, "split": "T", "cluster": v["history"],
           "gold": oldpool.gold[q]} for q, v in Q.items() if v["bench"] == "FactConsolidation" and v["split"] == "T"]
    return [{"id": h_, "bench": "FactConsolidation", "reuse": True} for h_ in sorted({q["history"] for q in qs})], qs


def load_all():
    oldpool = ms.Pool(OLD)
    old_hist, old_pers = searched(oldpool)
    hs, qs = [], []
    for f in (lambda: lme(old_hist), lambda: halumem(old_hist), lambda: personamem(old_pers), lambda: locomo(old_hist),
              lambda: wiki(oldpool), lambda: factcons(oldpool)):
        a, b = f()
        hs += a
        qs += b
    return oldpool, hs, qs


def stats(qs):
    out = {}
    for b in sorted({q["bench"] for q in qs}):
        out[b] = {s: {"clusters": len({q["cluster"] for q in qs if q["bench"] == b and q["split"] == s}),
                      "questions": sum(q["bench"] == b and q["split"] == s for q in qs)} for s in SPLITS}
    return out


def plan():
    _, hs, qs = load_all()
    cl = collections.defaultdict(set)
    for q in qs:
        cl[(q["bench"], q["cluster"])].add(q["split"])
    assert all(len(v) == 1 for v in cl.values()), "a cluster in two splits"
    print(json.dumps(stats(qs), indent=1))


# ------------------------------------------------------------------------------------------------ commands
def prepare():
    oldpool, hs, qs = load_all()
    os.makedirs(f"{ROOT}/prep", exist_ok=True)
    tk = cs.tk()
    st = collections.Counter()
    for hd in hs:
        dst = f"{ROOT}/prep/{hd['id']}.json"
        if os.path.lexists(dst):
            continue
        src = f"{OLD}/prep/{hd['id']}.json"
        if os.path.exists(src):  # identical construction: reuse
            os.symlink(os.path.realpath(src), dst)
            st[hd["bench"] + ":linked"] += 1
            continue
        assert not hd.get("reuse"), hd["id"]
        turns, chunks, builds = make_units(hd, tk)
        cs.jsave(dst, {"id": hd["id"], "bench": hd["bench"], "turns": turns, "chunks": chunks, "builds": builds})
        st[hd["bench"] + ":built"] += 1
    gold = {}
    for q in qs:
        gold[q["qid"]] = q.pop("gold")
    assert len(gold) == len(qs), "duplicate qid"
    cs.jsave(f"{ROOT}/gold-private.json", gold)
    cs.jsave(f"{ROOT}/questions.json", qs)
    print(json.dumps({"histories": dict(sorted(st.items())), "splits": stats(qs)}, indent=1))


def rr(ids, Q, n, first=()):
    """round-robin over types (types in `first` lead), hash order within a type."""
    by = collections.defaultdict(list)
    for q in ids:
        by[Q[q]["type"]].append(q)
    types = [t for t in first if t in by] + sorted(t for t in by if t not in first)
    for t in types:
        by[t] = order(by[t], "v2-pick")
    out = []
    while len(out) < n and any(by.values()):
        for t in types:
            if by[t] and len(out) < n:
                out.append(by[t].pop(0))
    return out


def select():
    pool = ms.Pool(ROOT)
    Q = pool.questions
    sets = {s: [] for s in SPLITS}
    for s in SPLITS:
        k = SPLITS.index(s)
        lm = [q for q, v in Q.items() if v["bench"] == "LongMemEval" and v["split"] == s]
        if s == "S":
            easy = collections.defaultdict(list)
            for q in order(lm, "v2-pick"):
                if Q[q]["type"] in EASY:
                    easy[Q[q]["type"]].append(q)
                else:
                    sets[s].append(q)
            sets[s] += [q for v in easy.values() for q in v[:EASY_CAP]]
        else:
            sets[s] += rr(lm, Q, LME_CAP[s])
        for b in ("HaluMem", "PersonaMem", "LoCoMo", "2Wiki"):
            by = collections.defaultdict(list)
            for q, v in Q.items():
                if v["bench"] == b and v["split"] == s and (b, v["type"]) not in bf.EXCLUDE_TYPES:
                    by[v["cluster"]].append(q)
            for c in sorted(by):
                sets[s] += rr(by[c], Q, PER[b][k], WIKI_HARD if (b == "2Wiki" and s == "S") else ())
        if s == "T":
            sets[s] += rr([q for q, v in Q.items() if v["bench"] == "FactConsolidation"], Q, 72)  # as in formal T
    cl = {s: {(Q[q]["bench"], Q[q]["cluster"]) for q in v} for s, v in sets.items()}
    assert not (cl["S"] & cl["R"]) and not (cl["S"] & cl["T"]) and not (cl["R"] & cl["T"])
    out = {}
    for s, v in sets.items():
        json.dump(v, open(qfile(s), "w"))
        out[s] = {"questions": len(v),
                  "clusters": dict(collections.Counter(b for b, _ in cl[s])),
                  "per_type": dict(sorted(collections.Counter(f"{Q[q]['bench']}/{Q[q]['type']}" for q in v).items()))}
    print(json.dumps(out, indent=1))


def sr_hists(pool):
    return sorted({pool.questions[q]["history"] for s in ("S", "R") for q in json.load(open(qfile(s)))})


def facts():
    pool = ms.Pool(ROOT)
    hs = sr_hists(pool)
    todo = [x for x in hs if not ms.facts_available(pool, x)]
    print(json.dumps({"histories": len(hs), "need_facts": len(todo)}), flush=True)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, todo, ms.Dispatcher())}))


def timeline():
    pool = ms.Pool(ROOT)
    print(json.dumps({"timeline_calls": ms.ensure_timeline(pool, sr_hists(pool), ms.Dispatcher())}))


def encode():
    pool = ms.Pool(ROOT)
    hs = set(sr_hists(pool))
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
