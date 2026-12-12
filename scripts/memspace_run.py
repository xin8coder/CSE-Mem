"""MemSpace driver.

  memspace_run.py migrate                 re-key the crossing-screen answers/judgments into the content-addressed cache
  memspace_run.py verify  <config.json>   rebuild the five seed mechanisms with the NEW assembler; every prompt must hit
  memspace_run.py search  <config.json>   evolutionary search on the configured (single or mixed) benchmark set
  memspace_run.py size                    canonical size of the design space

Config (json):
  {"name": "...", "pool": "<prepared pool dir>",
   "benchmarks": {"HaluMem": {"weight": 1, "per_type_per_history": 5}, "BEAM": {"weight": 1},
                  "LongMemEval": {"weight": 1, "histories": "with_facts"}},       # one entry = single-benchmark run
   "seeds": ["hybrid_time", ...], "init_random": 4, "generations": 3, "offspring": 8, "parents": 4, "seed": 1}
"""
import collections
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memspace as ms  # noqa: E402
import crossing_screen as cs  # noqa: E402
from crossing_lib import MECHANISMS, READER, chat_ids, h  # noqa: E402

EXP_ROOT = "/mnt/data2/cks/csemem-memspace-experiments"


def link(src, dst):
    if os.path.exists(dst):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.link(src, dst)
    return True


def migrate():
    for sub in ("facts", "vec"):
        p = os.path.join(ms.CACHE, sub)
        if not os.path.lexists(p):
            os.makedirs(ms.CACHE, exist_ok=True)
            os.symlink(os.path.realpath(os.path.join(cs.ROOT, sub)), p)
    qs = cs.jload(f"{cs.ROOT}/questions.json")
    by = collections.defaultdict(list)
    for q in qs:
        by[q["history"]].append(q)
    stats = collections.Counter()
    t0 = time.time()
    for pr in cs.preps():
        idx = cs.HistoryIndex(pr)
        for q in by[pr["id"]]:
            qv = cs.vecs([q["question"]])[0]
            for m in MECHANISMS:
                old = f"{cs.ROOT}/answer/{h('ans', q['qid'], m)}.json"
                if not os.path.exists(old):
                    continue
                ids = chat_ids(cs.tk(), READER.format(memory=idx.context(m, q, qv), qdate=q["qdate"], question=q["question"]))
                if len(ids) != cs.jload(old)["prompt_tokens_sent"]:
                    stats["prompt_mismatch"] += 1
                    continue
                stats["reader_linked" if link(old, ms.shard("reader", ms.reader_key(ids))) else "reader_present"] += 1
    for name in os.listdir(f"{cs.ROOT}/judge"):
        if not name.endswith(".json"):
            continue
        r = cs.jload(f"{cs.ROOT}/judge/{name}")
        req = r["request"]
        k = ms.judge_key(req["messages"][0]["content"], req["max_tokens"])
        stats["judge_linked" if link(f"{cs.ROOT}/judge/{name}", ms.shard("judge", k)) else "judge_present"] += 1
    print(json.dumps({**stats, "seconds": round(time.time() - t0)}), flush=True)


def load_cfg(path):
    c = json.load(open(path, encoding="utf-8"))
    pool = ms.Pool(c["pool"])
    if c.get("qids_file"):  # fixed question subset (e.g. the small dev set used to save judge cost)
        qids = json.load(open(c["qids_file"]))
    else:
        qids = ms.select_questions(pool, c["benchmarks"])
    weights = {b: s.get("weight", 1.0) for b, s in c["benchmarks"].items()}
    return c, pool, qids, weights


def verify(path):
    c, pool, qids, weights = load_cfg(path)
    ev = ms.Evaluator(pool, qids)
    tk = cs.tk()
    out = {}
    for name in ("lex_turn", "dense_chunk", "hybrid_time", "user_turns", "facts_ts"):
        cfg = ms.canon(ms.SEEDS[name])
        hit = miss = 0
        for hid, ids_ in ev.by_hist.items():
            hx = ms.HIndex(pool, hid, cfg["store"] == "facts")
            for qid in ids_:
                if cfg["store"] == "facts" and not hx.F:
                    continue
                ids = ms.build_prompt(hx, ev.rk, tk, pool.questions[qid], cfg, [])
                if os.path.exists(ms.shard("reader", ms.reader_key(ids))):
                    hit += 1
                else:
                    miss += 1
        ev.rk.flush()
        out[name] = {"hit": hit, "miss": miss}
        print(name, out[name], flush=True)
    return out


def search(path):
    c, pool, qids, weights = load_cfg(path)
    rng = random.Random(c.get("seed", 1))
    exp = os.path.join(EXP_ROOT, c["name"])
    os.makedirs(exp, exist_ok=True)
    json.dump({**c, "questions": len(qids), "by_bench": collections.Counter(pool.questions[q]["bench"] for q in qids),
               "space_size": ms.space_size(), "cache": ms.CACHE}, open(f"{exp}/config.json", "w"), indent=1)
    json.dump(qids, open(f"{exp}/qids.json", "w"))
    print("questions", len(qids), dict(collections.Counter(pool.questions[q]["bench"] for q in qids)), flush=True)
    rec_path = f"{exp}/designs.jsonl"
    done = {}
    if os.path.exists(rec_path):
        for line in open(rec_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
    disp, judge = ms.Dispatcher(), ms.Judge()
    ev = ms.Evaluator(pool, qids)
    need_facts = {pool.questions[q]["history"] for q in qids}
    ms.ensure_facts(pool, sorted(need_facts), disp) if c.get("build_facts") else None

    def evaluate(batch, gen, origin):
        todo = {ms.design_id(cfg): cfg for cfg in batch if ms.design_id(cfg) not in done}
        if not todo:
            return
        print(f"=== generation {gen}: {len(todo)} designs {time.strftime('%H:%M:%S')}", flush=True)
        scores, toks, stats = ev.evaluate(todo, disp, judge)
        print(json.dumps({"generation": gen, **stats}), flush=True)
        with open(rec_path, "a", encoding="utf-8") as f:
            for did, cfg in todo.items():
                s = ms.summarise(pool, qids, scores.get(did, {}), weights)
                r = {"id": did, "generation": gen, "origin": origin.get(did, ""), "config": cfg, **s,
                     "prompt_tokens": round(toks.get(did, 0)), "stats": stats if did == next(iter(todo)) else None}
                done[did] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(f"{exp}/per_question.jsonl", "a", encoding="utf-8") as f:
            for did, sc in scores.items():
                f.write(json.dumps({"id": did, "scores": sc}) + "\n")
        with open(f"{exp}/cells.jsonl", "a", encoding="utf-8") as f:
            for (did, qid), (k, n) in ev.last_cells.items():
                f.write(json.dumps({"id": did, "qid": qid, "key": k, "prompt_tokens": n}) + "\n")

    # generation 0: seeds + random
    origin = {}
    batch = []
    for name in c.get("seeds", []):
        cfg = ms.canon(ms.SEEDS[name])
        origin[ms.design_id(cfg)] = "seed:" + name
        batch.append(cfg)
    for _ in range(c.get("init_random", 0)):
        cfg = ms.random_design(rng)
        origin.setdefault(ms.design_id(cfg), "random")
        batch.append(cfg)
    evaluate(batch, 0, origin)
    for gen in range(1, c.get("generations", 1)):
        ranked = sorted((r for r in done.values() if r["objective"] is not None), key=lambda r: -r["objective"])
        parents = [r["config"] for r in ranked[:c.get("parents", 4)]]
        batch, origin, tries = [], {}, 0
        seen = set(done)
        while len(batch) < c.get("offspring", 8) and tries < 2000:
            tries += 1
            if len(parents) >= 2 and rng.random() < 0.35:
                a, b = rng.sample(parents, 2)
                cfg, how = ms.mutate(ms.crossover(a, b, rng), rng, 1), "crossover+mutate"
            else:
                p = rng.choice(parents)
                cfg, how = ms.mutate(p, rng, rng.choice([1, 1, 2])), "mutate"
            did = ms.design_id(cfg)
            if did in seen:
                continue
            seen.add(did)
            origin[did] = how
            batch.append(cfg)
        evaluate(batch, gen, origin)
    report(exp, pool, qids)


def report(exp, pool, qids):
    rows = [json.loads(l) for l in open(f"{exp}/designs.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["objective"] is not None]
    rows.sort(key=lambda r: -r["objective"])
    benches = sorted({b for r in rows for b in r["bench"]})
    lines = [f"# {os.path.basename(exp)}: {len(rows)} designs, {len(qids)} questions", "",
             "| rank | id | gen | origin | objective | " + " | ".join(benches) + " | prompt tok | config (non-default) |",
             "|---" * (7 + len(benches)) + "|"]
    for i, r in enumerate(rows, 1):
        diff = {g: v for g, v in r["config"].items() if ms.DEFAULT.get(g) != v}
        lines.append(f"| {i} | {r['id']} | {r['generation']} | {r['origin']} | {r['objective']:.4f} | "
                     + " | ".join(f"{r['bench'].get(b, float('nan')):.3f}" for b in benches)
                     + f" | {r['prompt_tokens']} | {json.dumps(diff)} |")
    # pareto (objective up, tokens down)
    front, best_tok = [], float("inf")
    for r in sorted(rows, key=lambda r: (r["prompt_tokens"], -r["objective"])):
        if not front or r["objective"] > front[-1]["objective"]:
            front.append(r)
    lines += ["", "Pareto front (objective vs prompt tokens): " + ", ".join(f"{r['id']} ({r['objective']:.3f}, {r['prompt_tokens']})"
                                                                              for r in front)]
    open(f"{exp}/report.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "migrate":
        migrate()
    elif cmd == "verify":
        verify(sys.argv[2])
    elif cmd == "search":
        search(sys.argv[2])
    elif cmd == "report":
        c, pool, qids, _ = load_cfg(sys.argv[2])
        report(os.path.join(EXP_ROOT, c["name"]), pool, qids)
    elif cmd == "cells":  # backfill cells.jsonl for an experiment run before cells were saved
        c, pool, qids, _ = load_cfg(sys.argv[2])
        exp = os.path.join(EXP_ROOT, c["name"])
        rows = [json.loads(l) for l in open(f"{exp}/designs.jsonl", encoding="utf-8")]
        ev = ms.Evaluator(pool, qids)
        keys = ev.cell_keys({r["id"]: r["config"] for r in rows})
        miss = sum(1 for k in keys.values() if not os.path.exists(ms.shard("reader", k)))
        with open(f"{exp}/cells.jsonl", "w", encoding="utf-8") as f:
            for (did, qid), k in keys.items():
                f.write(json.dumps({"id": did, "qid": qid, "key": k}) + "\n")
        print(json.dumps({"cells": len(keys), "missing_in_cache": miss}))
    elif cmd == "size":
        print(ms.space_size())
