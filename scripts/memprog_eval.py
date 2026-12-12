"""Evaluate memory programs (default: the classic-method seeds) on a question set.

usage: memprog_eval.py <experiment name> <pool root> <qids file> [seeds|combos|extra|all|programs.json]
programs.json: {"name": program, ...}; env MEMPROG_ONLY=name1,name2 restricts the set.
Writes designs.jsonl / per_question.jsonl / cells.jsonl in the memspace experiment layout (config = program).
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memprog as mp  # noqa: E402
import memspace as ms  # noqa: E402
import memspace_run as mr  # noqa: E402


def main():
    name, root, qfile = sys.argv[1:4]
    arg = sys.argv[4] if len(sys.argv) > 4 else "seeds"
    named = {"seeds": mp.SEEDS, "combos": mp.COMBOS, "all": {**mp.SEEDS, **mp.COMBOS},
             "extra": {**mp.COMBOS, **{n: mp.SEEDS[n] for n in ("no_memory", "first_ctx")}}}
    progs = dict(named[arg]) if arg in named else json.load(open(arg))
    only = [x for x in os.environ.get("MEMPROG_ONLY", "").split(",") if x]
    if only:
        progs = {n: p for n, p in progs.items() if n in only}
    pool = ms.Pool(root)
    qids = json.load(open(qfile))
    exp = os.path.join(mr.EXP_ROOT, name)
    os.makedirs(exp, exist_ok=True)
    json.dump(qids, open(f"{exp}/qids.json", "w"))
    todo = {mp.prog_id(p): mp.canon(p) for p in progs.values()}
    names = {mp.prog_id(p): n for n, p in progs.items()}
    print(json.dumps({"programs": {names[d]: mp.describe(p) for d, p in todo.items()}}, indent=1), flush=True)
    ev = mp.ProgEvaluator(pool, qids)
    disp, judge = ms.Dispatcher(), ms.Judge()
    scores, toks, stats = ev.evaluate(todo, disp, judge)
    weights = collections.defaultdict(lambda: 1.0)
    rows = []
    with open(f"{exp}/designs.jsonl", "w", encoding="utf-8") as f:
        for d, p in todo.items():
            s = ms.summarise(pool, qids, scores.get(d, {}), weights)
            r = {"id": d, "name": names[d], "origin": f"seed:{names[d]}", "config": p, "describe": mp.describe(p),
                 "ms_id": (ms.design_id(c) if (c := mp.as_ms_cfg(p)) else None), **s,
                 "prompt_tokens": round(toks.get(d, 0))}
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{exp}/per_question.jsonl", "w", encoding="utf-8") as f:
        for d, sc in scores.items():
            f.write(json.dumps({"id": d, "scores": sc}) + "\n")
    with open(f"{exp}/cells.jsonl", "w", encoding="utf-8") as f:
        for (d, q), (k, n) in ev.last_cells.items():
            f.write(json.dumps({"id": d, "qid": q, "key": k, "prompt_tokens": n}) + "\n")
    with open(f"{exp}/loop_queries.json", "w", encoding="utf-8") as f:
        json.dump({f"{d}|{q}": v for (d, q), v in ev.B.loopq.items()}, f, ensure_ascii=False)
    out = {"stats": stats, "quality": {r["name"]: r["objective"] for r in sorted(rows, key=lambda r: -(r["objective"] or 0))},
           "n": {r["name"]: sum(r["n"].values()) for r in rows}}
    json.dump(out, open(f"{exp}/summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
