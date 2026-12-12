"""Formal composite pool (BEAM replaced): S (search) / R (router training) / T (test), disjoint.

  build_formal_pool.py prepare    pool root: questions, gold, preps (new histories built, old ones symlinked)
  build_formal_pool.py facts      fact extraction for every history used by S/R/T (local reader, cached)
  build_formal_pool.py encode     dense vectors for chunks, facts and questions of those histories
  build_formal_pool.py select     configs/memspace/formal-{S,R,T}-20261112.qids.json

Benchmarks (6) and how the splits are made (histories never shared between splits, except FactConsolidation):
  2Wiki        SEARCH file only. S = the existing distractor64 history; R / T = new histories, each the union of the
               context paragraphs of 16 further SEARCH questions per type.
  HaluMem      the 10 sampled users only. S = the 2 users of the earlier search; R = 3 users; T = 5 users.
  LongMemEval  one history per question. S = earlier search + held-out questions; R / T = other histories.
  LoCoMo       only the 311 LoCoMo SEARCH qids of csemem-main-baselines-LoCoMo-SEARCH (VALID/TEST never read).
               Conversations: S 3, R 3, T 4. Judge: LME template (temporal template for category 2).
  PersonaMem   32k, shared contexts: S 8, R 8, T 12. Sessions are cut at system messages AND at every question's
               end index, so a question sees exactly the messages before it. Multiple choice, scored locally.
  FactConsol.  MemoryAgentBench Conflict_Resolution: S / R = the 32k fact list (sh + mh, split by question);
               T = the 64k fact list (questions also in 32k removed). Scored locally (answer containment).
BEAM and QuALITY are not used. Questions per split and benchmark: S 48, R 48, T 72, round-robin over types.
"""
import ast
import collections
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import h, make_units, order  # noqa: E402

ROOT = "/home/cks/csemem_aec/pool-formal-20261112"
OLD = "/home/cks/csemem_aec/pool-diverse-20261111"
C = "/home/cks/csemem_aec/configs/memspace/"
B = "/home/cks/ParetoMem/assets/benchmarks/"
WIKI = "/mnt/data2/cks/csemem-2Wiki-author-shared-manifest-20261029-v3"
LOCOMO = "/home/cks/ParetoMem/third_party/locomo/data/locomo10.json"
LOCOMO_PLAN = "/mnt/data2/cks/csemem-main-baselines-LoCoMo-SEARCH-20261109-v183/plan.json"
OLD_S = [C + "dev-diverse-search-v2-20261111.qids.json", C + "dev-diverse-heldout-20261112.qids.json"]
OLD_WIKI = "2Wiki-SEARCH-distractor64"
N = {"S": 48, "R": 48, "T": 72}
# no-memory floor on S+R (formal-no-memory-20261112-v1): these PersonaMem types are answered from the options alone
# (0.87 / 0.71 / 0.62 without any memory, chance 0.25), so they do not measure memory and are excluded everywhere.
EXCLUDE_TYPES = {("PersonaMem", "recalling_the_reasons_behind_previous_updates"), ("PersonaMem", "suggest_new_ideas"),
                 ("PersonaMem", "track_full_preference_evolution")}
SPLITS = ("S", "R", "T")


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


# ------------------------------------------------------------------------------------------------ loaders
def load_2wiki():
    rows = cs.jload(f"{WIKI}/SEARCH-scoring-private.json")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["type"]].append(r["_id"])
    rid = {r["_id"]: r for r in rows}
    hs, qs = [], []
    for k, split in ((1, "R"), (2, "T")):  # slice 0 = the existing S history
        keep = [i for ids in by.values() for i in order(ids, "diverse-2wiki")[16 * k:16 * (k + 1)]]
        paras = {}
        for i in keep:
            for title, sents in lit(rid[i]["context"]):
                paras.setdefault((title, " ".join(x.strip() for x in sents if x.strip())), None)
        paras = sorted(paras, key=lambda x: h("2wiki-para", *x))
        hid = f"2Wiki-SEARCH-{split}64"
        sess = [{"date": t, "turns": [{"role": "document", "text": f"{t}: {x}"}]} for t, x in paras]
        hs.append({"id": hid, "bench": "2Wiki", "sessions": sess})
        for i in keep:
            r = rid[i]
            qs.append({"qid": h("2wiki", i), "bench": "2Wiki", "history": hid, "type": r["type"], "question": r["question"],
                       "qdate": "n/a", "cutoff": len(sess) - 1, "gold": {"answer": r["answer"]}, "split": split})
    return hs, qs


LOCOMO_TYPE = {1: "cat1", 2: "cat2-temporal", 3: "cat3", 4: "cat4"}


def load_locomo():
    search = [x for x in cs.jload(LOCOMO_PLAN)["SEARCH_qids"] if x.startswith("conv-")]
    want = set(search)
    convs = order(sorted({x.split(":")[0] for x in search}), "formal-locomo")
    split_of = {c: ("S" if i < 3 else "R" if i < 6 else "T") for i, c in enumerate(convs)}
    hs, qs = [], []
    for conv in cs.jload(LOCOMO):
        cid = conv["sample_id"]
        if cid not in split_of:
            continue
        c = conv["conversation"]
        a = c["speaker_a"]
        n = 1
        sess = []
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
            sid = f"{cid}:{i}"
            if sid not in want:  # VALID/TEST questions are skipped without being looked at
                continue
            cat = int(q["category"])
            qs.append({"qid": h("locomo", sid), "bench": "LoCoMo", "history": hid, "type": LOCOMO_TYPE[cat],
                       "question": q["question"], "qdate": sess[-1]["date"], "cutoff": len(sess) - 1, "split": split_of[cid],
                       "gold": {"answer": str(q["answer"]), "search_id": sid,
                                "lme_task": "temporal-reasoning" if cat == 2 else "single-session-user", "abstention": False}})
    return hs, qs


def load_personamem():
    q = pd.read_csv(B + "PersonaMem/questions_32k.csv")
    ctx = {}
    for line in open(B + "PersonaMem/shared_contexts_32k.jsonl", encoding="utf-8"):
        ctx.update(json.loads(line))
    cids = order(sorted(set(q.shared_context_id)), "formal-personamem")
    split_of = {c: ("S" if i < 8 else "R" if i < 16 else "T") for i, c in enumerate(cids[:28])}
    hs, qs = [], []
    for cid, g in q.groupby("shared_context_id"):
        if cid not in split_of:
            continue
        msgs = ctx[cid]
        ends = set(int(x) for x in g.end_index_in_shared_context)
        sess, cur, start = [], [], 0
        sess_of_end = {}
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
        hid = f"PersonaMem32k-{cid[:12]}"
        hs.append({"id": hid, "bench": "PersonaMem", "sessions": sess})
        for _, r in g.iterrows():
            opts = [o.strip() for o in lit(r.all_options)]  # python-literal list
            letter = r.correct_answer.strip().strip("()").lower()
            gold_opt = next(o for o in opts if o.lower().startswith(f"({letter})"))
            text = (f'The user now says: "{r.user_question_or_message.strip()}"\n'
                    "Which of the following responses best fits this user, given everything you know about them?\n"
                    + "\n".join(opts) + "\nAnswer with the letter of the best option, e.g. (b).")
            qs.append({"qid": h("personamem", r.question_id), "bench": "PersonaMem", "history": hid,
                       "type": r.question_type, "question": text, "qdate": "n/a",
                       "cutoff": sess_of_end[int(r.end_index_in_shared_context)], "split": split_of[cid],
                       "gold": {"answer": gold_opt, "metric": "mc", "letter": letter, "search_id": r.question_id}})
    return hs, qs


FC_NOTE = ("\n(The memory contains a numbered list of facts. A fact with a larger number is newer and replaces any "
           "older fact it conflicts with. Answer with the entity only.)")


def load_fc():
    d = pd.read_parquet(B + "MemoryAgentBench/data/Conflict_Resolution-00000-of-00001.parquet")
    rows = {r["metadata"]["source"]: r for _, r in d.iterrows()}
    hs, qs = [], []
    seen = set()
    for size in ("32k", "64k"):
        ctx = rows[f"factconsolidation_mh_{size}"]["context"]
        facts = [x.strip() for x in ctx.split("\n") if re.match(r"^\d+\.", x.strip())]
        sess = [{"date": f"facts {i}-{min(i + 49, len(facts) - 1)}",
                 "turns": [{"role": "document", "text": f} for f in facts[i:i + 50]]} for i in range(0, len(facts), 50)]
        hid = f"FactConsolidation-{size}"
        hs.append({"id": hid, "bench": "FactConsolidation", "sessions": sess})
        for kind in ("sh", "mh"):
            r = rows[f"factconsolidation_{kind}_{size}"]
            for j, (qq, aa) in enumerate(zip(r["questions"], r["answers"])):
                if size == "64k" and qq in seen:
                    continue
                seen.add(qq)
                sid = f"factconsolidation_{kind}_{size}_no{j}"
                split = "T" if size == "64k" else ("S" if int(h("fc-split", sid), 16) % 2 == 0 else "R")
                qs.append({"qid": h("fc", sid), "bench": "FactConsolidation", "history": hid,
                           "type": "single_hop" if kind == "sh" else "multi_hop", "question": qq + FC_NOTE,
                           "qdate": "n/a", "cutoff": len(sess) - 1, "split": split,
                           "gold": {"answer": str(list(aa)[0]), "aliases": [str(x) for x in aa], "metric": "contains",
                                    "search_id": sid}})
    return hs, qs


def old_questions():
    """HaluMem / LongMemEval / existing 2Wiki history from the diverse pool, with their split."""
    pool = ms.Pool(OLD)
    olds = set()
    for f in OLD_S:
        olds |= set(json.load(open(f)))
    Q = pool.questions
    halu_s = sorted({Q[q]["history"] for q in olds if Q[q]["bench"] == "HaluMem"})
    rest = order(sorted({q["history"] for q in Q.values() if q["bench"] == "HaluMem"} - set(halu_s)), "formal-halumem")
    halu = {**{x: "S" for x in halu_s}, **{x: "R" for x in rest[:3]}, **{x: "T" for x in rest[3:8]}}
    lme_s = {Q[q]["history"] for q in olds if Q[q]["bench"] == "LongMemEval"}
    out = []
    for q in Q.values():
        b = q["bench"]
        if b == "HaluMem":
            sp = halu.get(q["history"])
        elif b == "2Wiki":
            sp = "S" if q["history"] == OLD_WIKI else None
        elif b == "LongMemEval":
            sp = "S" if q["history"] in lme_s else "RT"  # R or T decided in select (history = question)
        else:
            sp = None
        if sp:
            out.append(dict(q, split=sp, gold=pool.gold[q["qid"]], prior=q["qid"] in olds))
    return out


# ------------------------------------------------------------------------------------------------ commands
def prepare():
    os.makedirs(f"{ROOT}/prep", exist_ok=True)
    qs, gold, stats = [], {}, collections.Counter()
    for q in old_questions():
        src = f"{OLD}/prep/{q['history']}.json"
        dst = f"{ROOT}/prep/{q['history']}.json"
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(src), dst)
        gold[q["qid"]] = q.pop("gold")
        qs.append(q)
    for loader in (load_2wiki, load_locomo, load_personamem, load_fc):
        hs, new = loader()
        for hist in hs:
            turns, chunks, builds = make_units(hist, cs.tk())
            cs.jsave(f"{ROOT}/prep/{hist['id']}.json", {"id": hist["id"], "bench": hist["bench"], "turns": turns,
                                                        "chunks": chunks, "builds": builds})
            stats[hist["bench"] + ":histories"] += 1
            stats[hist["bench"] + ":tokens"] += sum(u["n"] for u in turns)
            stats[hist["bench"] + ":builds"] += len(builds)
        for q in new:
            gold[q["qid"]] = q.pop("gold")
            qs.append(q)
    assert len({q["qid"] for q in qs}) == len(qs)
    for q in qs:
        stats[f"{q['bench']}/{q['split']}"] += 1
    cs.jsave(f"{ROOT}/gold-private.json", gold)
    cs.jsave(f"{ROOT}/questions.json", qs)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


def round_robin(qids, pool, n, prior=()):
    by = collections.defaultdict(list)
    for q in qids:
        by[pool.questions[q]["type"]].append(q)
    for t in by:
        by[t] = sorted(order(by[t], "formal-pick"), key=lambda q: q not in prior)
    out = []
    while len(out) < n and any(by.values()):
        for t in sorted(by):
            if by[t] and len(out) < n:
                out.append(by[t].pop(0))
    return out


def select():
    pool = ms.Pool(ROOT)
    Q = pool.questions
    prior = {q for q, x in Q.items() if x.get("prior")}
    sets = {s: [] for s in SPLITS}
    for b in sorted({x["bench"] for x in Q.values()}):
        if b == "LongMemEval":
            s = [q for q, x in Q.items() if x["bench"] == b and x["split"] == "S"]
            sets["S"] += round_robin(s, pool, N["S"], prior)
            rt = [q for q, x in Q.items() if x["bench"] == b and x["split"] == "RT"]
            # prefer histories whose facts are already extracted (that set was fixed before any outcome was seen)
            ready = {q for q in rt if ms.facts_available(pool, Q[q]["history"])}
            by = collections.defaultdict(list)
            for q in rt:
                by[Q[q]["type"]].append(q)
            r_, t_ = [], []
            for t, ids in sorted(by.items()):
                ids = sorted(order(ids, "formal-lme"), key=lambda q: q not in ready)
                r_ += ids[0::2]
                t_ += ids[1::2]
            sets["R"] += round_robin(r_, pool, N["R"])
            sets["T"] += round_robin(t_, pool, N["T"])
            continue
        for s in SPLITS:
            ids = [q for q, x in Q.items() if x["bench"] == b and x["split"] == s and (b, x["type"]) not in EXCLUDE_TYPES]
            sets[s] += round_robin(ids, pool, N[s], prior if s == "S" else ())
    hist = {s: {Q[q]["history"] for q in v} for s, v in sets.items()}
    assert not (hist["S"] & hist["T"]) and not (hist["R"] & hist["T"])
    assert not (hist["S"] & hist["R"]) - {"FactConsolidation-32k"}
    out = {}
    for s, v in sets.items():
        json.dump(v, open(f"{C}formal-{s}-20261112.qids.json", "w"))
        c = collections.Counter(f"{Q[q]['bench']}/{Q[q]['type']}" for q in v)
        hb = collections.Counter(Q[q]["bench"] for q in {Q[x]["history"]: x for x in v}.values())
        out[s] = {"questions": len(v), "histories": dict(hb), "per_type": dict(sorted(c.items()))}
    print(json.dumps(out, indent=1))


def used_histories(pool):
    hs = set()
    for s in SPLITS:
        p = f"{C}formal-{s}-20261112.qids.json"
        hs |= {pool.questions[q]["history"] for q in json.load(open(p))}
    return sorted(hs)


def facts():
    pool = ms.Pool(ROOT)
    hs = used_histories(pool)
    todo = [x for x in hs if not ms.facts_available(pool, x)]
    print(json.dumps({"histories": len(hs), "need_facts": len(todo)}), flush=True)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, todo, ms.Dispatcher())}))


def encode():
    pool = ms.Pool(ROOT)
    hs = set(used_histories(pool))
    texts = [q["question"] for q in pool.questions.values() if q["history"] in hs]
    for hid in sorted(hs):
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
        texts += [u["text"] for u in pr["turns"]]  # turn and user stores (dense / rrf)
    texts = list(dict.fromkeys(texts))
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}))


if __name__ == "__main__":
    {"prepare": prepare, "facts": facts, "encode": encode, "select": select}[sys.argv[1]]()
