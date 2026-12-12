"""Ability x mechanism crossing screen. usage: crossing_screen.py prepare|build|encode|answer|judge|analyze|all"""
import base64
import collections
import glob
import importlib.util
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossing_lib import (AXIS, BM25, FACTS, MECHANISMS, P, READER, ROOT, TOKENIZER, chat_ids, h, load_beam,  # noqa: E402
                          load_halumem, load_lme, make_units, pack, render_chunk, render_turn, rrf, text_of)

PORTS = (18801, 18802, 18803, 18831, 18867, 19845)
MODEL = "csemem-coder390-FP8-20261104-v1"
JUDGE_MODEL = "gpt-4o-mini"
_tk = None


def tk():
    global _tk
    if _tk is None:
        from transformers import AutoTokenizer
        _tk = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    return _tk


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def jsave(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"  # unique per process/thread: concurrent writers of one cache file
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False)
    os.replace(tmp, p)


def runner(sub):
    from aec.lean_runner import Endpoint, LeanRunner
    return LeanRunner([Endpoint(f"http://127.0.0.1:{p}", MODEL, 32) for p in PORTS], os.path.join(ROOT, sub))


# ------------------------------------------------------------------------------------------------ prepare
def prepare():
    if os.path.exists(f"{ROOT}/questions.json"):
        print("prepared already")
        return
    hs, qs = [], []
    for loader in (load_halumem, load_beam, load_lme):
        a, b = loader()
        hs += a
        qs += b
    stats = collections.Counter()
    for hist in hs:
        turns, chunks, builds = make_units(hist, tk())
        jsave(f"{ROOT}/prep/{hist['id']}.json", {"id": hist["id"], "bench": hist["bench"], "turns": turns,
                                                 "chunks": chunks, "builds": builds})
        stats[hist["bench"] + ":turns"] += len(turns)
        stats[hist["bench"] + ":chunks"] += len(chunks)
        stats[hist["bench"] + ":builds"] += len(builds)
        stats[hist["bench"] + ":tokens"] += sum(u["n"] for u in turns)
    gold = {q["qid"]: q.pop("gold") for q in qs}
    jsave(f"{ROOT}/gold-private.json", gold)
    jsave(f"{ROOT}/questions.json", qs)
    jsave(f"{ROOT}/plan.json", {"seed": "crossing-screen-20261111-v1", "mechanisms": AXIS, "reader_model": MODEL,
                                "judge_model": JUDGE_MODEL, "evidence_budget": 8192, "reader_max_tokens": 512,
                                "questions": dict(collections.Counter(q["bench"] for q in qs)),
                                "histories": dict(collections.Counter(x["bench"] for x in hs)),
                                "reserved_untouched": "BEAM-100K (all 20 histories: other session's validation/final holdout); "
                                                      "BEAM-500K histories outside the 15 sampled; HaluMem users outside the 10 sampled",
                                "units": dict(stats)})
    print(json.dumps(dict(stats)), dict(collections.Counter((q["bench"], q["type"]) for q in qs)))


def preps():
    for p in sorted(glob.glob(f"{ROOT}/prep/*.json")):
        yield jload(p)


# ------------------------------------------------------------------------------------------------ build (facts)
def build_text(pr, idx):
    t = pr["turns"]
    return t[idx[0]]["date"], "\n".join(render_turn(t[i], False) for i in idx)


def lme_fact_histories():
    """LongMemEval re-dates shared sessions per haystack, so facts cannot be shared; build them for 10 per type only."""
    from crossing_lib import order
    by = collections.defaultdict(list)
    for q in jload(f"{ROOT}/questions.json"):
        if q["bench"] == "LongMemEval":
            by[q["type"]].append(q["history"])
    return {x for lst in by.values() for x in order(lst, "lme-facts")[:10]}


def build():
    jobs, seen = [], set()
    keep_lme = lme_fact_histories()
    rank = {"HaluMem": 0, "BEAM": 1, "LongMemEval": 2}
    for pr in sorted(preps(), key=lambda p: rank[p["bench"]]):
        if pr["bench"] == "LongMemEval" and pr["id"] not in keep_lme:
            continue
        for idx in pr["builds"]:
            date, text = build_text(pr, idx)
            key = h("facts", date, text)
            if key in seen:
                continue
            seen.add(key)
            jobs.append((key, {"prompt": chat_ids(tk(), FACTS.format(date=date, text=text)), "max_tokens": 1024,
                               "temperature": 0, "add_special_tokens": False}, {"bench": pr["bench"]}))
    print("unique build chunks", len(jobs), flush=True)
    print(json.dumps(runner("facts").run(jobs, progress_every=500)), flush=True)


def facts_of(pr):
    out = []
    for idx in pr["builds"]:
        date, text = build_text(pr, idx)
        p = f"{ROOT}/facts/{h('facts', date, text)}.json"
        if not os.path.exists(p):
            continue
        s = pr["turns"][idx[0]]["s"]
        for line in text_of(p).splitlines():
            line = line.strip()
            if line.startswith("- ") and len(line) > 4:
                out.append({"s": s, "date": date, "text": line[2:].strip()})
    return out


# ------------------------------------------------------------------------------------------------ encode
ENC = "http://127.0.0.1:18892/qwen"
_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def vpath(text):
    k = h("vec", text)
    return f"{ROOT}/vec/{k[:2]}/{k}.npy"


def encode_all(texts):
    todo = list(dict.fromkeys(t for t in texts if not os.path.exists(vpath(t))))
    ns = json.load(_op.open(ENC + "/health", timeout=30))["namespace"]
    t0 = time.time()
    for i in range(0, len(todo), 32):
        batch = todo[i:i + 32]
        body = {"namespace": ns, "texts": batch, "kwargs": {"normalize_embeddings": True, "convert_to_tensor": False}}
        for attempt in range(4):
            try:
                r = json.load(_op.open(urllib.request.Request(ENC + "/encode", data=json.dumps(body).encode(),
                                                              headers={"Content-Type": "application/json"}), timeout=900))
                break
            except Exception as e:  # noqa: BLE001
                print("encoder retry", attempt, repr(e)[:200], flush=True)
                time.sleep(10)
        else:
            raise RuntimeError("encoder failed")
        v = np.load(io.BytesIO(base64.b64decode(r["npy_base64"])), allow_pickle=False)
        for t, row in zip(batch, v):
            p = vpath(t)
            if os.path.exists(p):
                continue
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{os.getpid()}.tmp.npy"
            np.save(tmp, row.astype(np.float16), allow_pickle=False)
            os.replace(tmp, p)
        if (i // 32) % 50 == 0:
            print(json.dumps({"encoded": i + len(batch), "of": len(todo), "seconds": round(time.time() - t0)}), flush=True)
    return len(todo)


def chunk_dense_text(pr, idx):
    return render_chunk(pr["turns"], idx, False)


def encode():
    texts = [q["question"] for q in jload(f"{ROOT}/questions.json")]
    for pr in preps():
        texts += [chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [u["text"] for u in pr["turns"] if u["role"] == "user"]
        texts += [f["text"] for f in facts_of(pr)]
    print("texts", len(texts), "new", encode_all(texts), flush=True)


def vecs(texts):
    return np.stack([np.load(vpath(t)).astype(np.float32) for t in texts]) if texts else np.zeros((0, 1024), np.float32)


# ------------------------------------------------------------------------------------------------ contexts
class HistoryIndex:
    def __init__(self, pr, facts=True):
        self.pr, T = pr, pr["turns"]
        self.T = T
        self.C = pr["chunks"]
        self.U = [i for i, u in enumerate(T) if u["role"] == "user"]
        self.F = facts_of(pr) if facts else []
        self.bm_turn = BM25([u["text"] for u in T])
        self.bm_chunk = BM25([chunk_dense_text(pr, c) for c in self.C])
        self.bm_user = BM25([T[i]["text"] for i in self.U])
        self.bm_fact = BM25([f["text"] for f in self.F]) if self.F else None
        self.v_chunk = vecs([chunk_dense_text(pr, c) for c in self.C])
        self.v_user = vecs([T[i]["text"] for i in self.U])
        self.v_fact = vecs([f["text"] for f in self.F])
        self.fact_n = [len(tk().encode(f["text"], add_special_tokens=False)) + 14 for f in self.F]

    def context(self, mech, q, qv):
        T, cut = self.T, q["cutoff"]
        ok_t = lambda i: T[i]["s"] <= cut
        ok_c = lambda c: T[self.C[c][0]]["s"] <= cut
        if mech == "no_memory":
            return "(no memory records available)"
        if mech == "lex_turn":
            sc = self.bm_turn.scores(q["question"])
            ranked = [i for i in sorted(range(len(T)), key=lambda i: -sc[i]) if ok_t(i) and sc[i] > 0]
            groups, used, total = [], set(), 0
            for i in ranked:
                g = [j for j in (i - 1, i, i + 1) if 0 <= j < len(T) and T[j]["s"] == T[i]["s"] and ok_t(j) and j not in used]
                cost = sum(T[j]["n"] for j in g) + 4
                if not g or total + cost > 8192:
                    continue
                used.update(g)
                groups.append(g)
                total += cost
            return "\n---\n".join("\n".join(render_turn(T[j], False) for j in g) for g in groups)
        if mech == "dense_chunk":
            sim = self.v_chunk @ qv
            ranked = [c for c in np.argsort(-sim).tolist() if ok_c(c)]
            sel = pack(ranked, lambda c: sum(T[i]["n"] for i in self.C[c]) + 8)
            return "\n\n".join(chunk_dense_text(self.pr, self.C[c]) for c in sorted(sel))
        if mech == "hybrid_time":
            sc = self.bm_chunk.scores(q["question"])
            lex = [c for c in sorted(range(len(self.C)), key=lambda c: -sc[c]) if ok_c(c)]
            den = [c for c in np.argsort(-(self.v_chunk @ qv)).tolist() if ok_c(c)]
            sel = pack(rrf(lex, den), lambda c: sum(T[i]["n"] for i in self.C[c]) + 16)
            return "\n\n".join(render_chunk(T, self.C[c], True) for c in sorted(sel))
        if mech == "user_turns":
            idx = [k for k, i in enumerate(self.U) if ok_t(i)]
            sc = self.bm_user.scores(q["question"])
            lex = sorted(idx, key=lambda k: -sc[k])
            okk = set(idx)
            den = [k for k in np.argsort(-(self.v_user @ qv)).tolist() if k in okk]
            sel = pack(rrf(lex, den), lambda k: T[self.U[k]]["n"] + 18)
            return "\n".join(render_turn(T[self.U[k]], True) for k in sorted(sel))
        if mech == "recency_window":
            sel, used = [], 0
            for i in range(len(T) - 1, -1, -1):
                if not ok_t(i):
                    continue
                if used + T[i]["n"] + 18 > 8192:
                    break
                sel.append(i)
                used += T[i]["n"] + 18
            return "\n".join(render_turn(T[i], True) for i in sorted(sel))
        if mech == "facts_ts":
            idx = [k for k, f in enumerate(self.F) if f["s"] <= cut]
            if not idx:
                return "(no memory records available)"
            okk = set(idx)
            sc = self.bm_fact.scores(q["question"])
            lex = sorted(idx, key=lambda k: -sc[k])
            den = [k for k in np.argsort(-(self.v_fact @ qv)).tolist() if k in okk]
            sel = pack(rrf(lex, den), lambda k: self.fact_n[k])
            return "\n".join(f"- [{self.F[k]['date']}] {self.F[k]['text']}" for k in sorted(sel, key=lambda k: (self.F[k]["s"], k)))
        raise ValueError(mech)


def answer():
    qs = jload(f"{ROOT}/questions.json")
    by = collections.defaultdict(list)
    for q in qs:
        by[q["history"]].append(q)
    jobs, ctx_stats = [], collections.Counter()
    for pr in preps():
        idx = HistoryIndex(pr)
        for q in by[pr["id"]]:
            qv = vecs([q["question"]])[0]
            for m in MECHANISMS:
                if m == "facts_ts" and not idx.F:
                    continue  # facts not built for this history (LongMemEval subset)
                mem = idx.context(m, q, qv)
                ids = chat_ids(tk(), READER.format(memory=mem, qdate=q["qdate"], question=q["question"]))
                ctx_stats[m] += len(ids)
                jobs.append((h("ans", q["qid"], m), {"prompt": ids, "max_tokens": 512, "temperature": 0,
                                                    "add_special_tokens": False}, {"qid": q["qid"], "mech": m}))
    print("reader jobs", len(jobs), {m: ctx_stats[m] // max(1, len(qs)) for m in MECHANISMS}, flush=True)
    print(json.dumps(runner("answer").run(jobs, progress_every=500)), flush=True)


# ------------------------------------------------------------------------------------------------ judge
LME = {}
LME_LOCK = threading.Lock()


def lme_prompt(task, question, answer_, response, abstention):
    if "get_anscheck_prompt" not in LME:
        with LME_LOCK:  # 2026-11-28: build privately, publish only the finished function (thread race)
            if "get_anscheck_prompt" not in LME:
                spec = importlib.util.spec_from_file_location("lme_eval_src", f"{P}/third_party/LongMemEval/src/evaluation/evaluate_qa.py")
                src = open(spec.origin, encoding="utf-8").read()
                body = src[src.index("def get_anscheck_prompt"):src.index("if __name__")]
                ns = {}
                exec(body, ns)  # pure template function copied from the official evaluator
                LME["get_anscheck_prompt"] = ns["get_anscheck_prompt"]
    return LME["get_anscheck_prompt"](task, question, answer_, response, abstention=abstention)


BEAM_T = {}


def beam_template():
    if not BEAM_T:
        src = open(f"{P}/third_party/BEAM/src/prompts.py", encoding="utf-8").read()
        m = re.search(r'unified_llm_judge_base_prompt = """(.*?)"""', src, re.S)
        BEAM_T["t"] = m.group(1)
    return BEAM_T["t"]


def judge_jobs():
    qs = {q["qid"]: q for q in jload(f"{ROOT}/questions.json")}
    gold = jload(f"{ROOT}/gold-private.json")
    jobs = []
    for qid, q in qs.items():
        g = gold[qid]
        for m in MECHANISMS:
            p = f"{ROOT}/answer/{h('ans', qid, m)}.json"
            if not os.path.exists(p):
                continue
            resp = text_of(p)
            if q["bench"] == "BEAM":
                for ri, item in enumerate(g["rubric"]):
                    vals = {"question": q["question"], "rubric_item": str(item), "llm_response": resp}
                    prompt = re.sub(r"<(question|rubric_item|llm_response)>", lambda x: vals[x[1]], beam_template())
                    jobs.append((h("judge", qid, m, ri, resp), {"model": JUDGE_MODEL, "temperature": 0, "max_tokens": 400,
                                 "messages": [{"role": "user", "content": prompt}]}, {"qid": qid, "mech": m, "item": ri}))
            else:
                if q["bench"] == "LongMemEval":
                    task, abst = g["lme_task"], g["abstention"]
                else:
                    task = {"Dynamic Update": "knowledge-update", "Memory Conflict": "knowledge-update"}.get(q["type"], "single-session-user")
                    abst = q["type"] == "Memory Boundary"
                prompt = lme_prompt(task, q["question"], g["answer"], resp, abst)
                jobs.append((h("judge", qid, m, 0, resp), {"model": JUDGE_MODEL, "temperature": 0, "max_tokens": 10,
                             "messages": [{"role": "user", "content": prompt}]}, {"qid": qid, "mech": m, "item": 0}))
    return jobs


def judge():
    from aec.openai_runner import run
    jobs = judge_jobs()
    print("judge jobs", len(jobs), flush=True)
    print(json.dumps(run(jobs, os.path.join(ROOT, "judge"), workers=24, progress_every=1000)), flush=True)


def grade(text, bench):
    if bench != "BEAM":
        return 1.0 if text.strip().lower().startswith("yes") else 0.0
    from json_repair import repair_json
    try:
        s = json.loads(repair_json(text)).get("score")
        return float(s) if s in (0, 0.5, 1, 0.0, 1.0) else None
    except Exception:  # noqa: BLE001
        return None


def scores():
    qs = {q["qid"]: q for q in jload(f"{ROOT}/questions.json")}
    S = collections.defaultdict(dict)
    items = collections.defaultdict(list)
    for p in glob.glob(f"{ROOT}/judge/*.json"):
        r = jload(p)
        meta = r["meta"]
        g = grade(r["response"]["choices"][0]["message"]["content"] or "", qs[meta["qid"]]["bench"])
        if g is not None:
            items[(meta["qid"], meta["mech"])].append(g)
    for (qid, m), v in items.items():
        S[qid][m] = float(np.mean(v))
    return qs, S


if __name__ == "__main__":
    stage = sys.argv[1]
    steps = ["prepare", "build", "encode", "answer", "judge"] if stage == "all" else [stage]
    for s in steps:
        print(f"=== {s} {time.strftime('%H:%M:%S')}", flush=True)
        globals()[s]()
    print("=== done", time.strftime("%H:%M:%S"), flush=True)
