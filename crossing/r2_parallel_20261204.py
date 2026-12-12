"""Parallelize only the already-admitted D2 scopes; replay saved prefixes without new inference."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_queue_20261202 as q

ROOT = q.ROOT
PLAN = ROOT / "parallel-plan-20261204.json"


class ReplayVerified(Exception):
    """CPU/cache-only verification reached the last committed round."""


class CacheOnlyDispatcher:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def run(self, tasks, *args, **kwargs):
        tasks = list(tasks)
        missing = [task[0] for task in tasks if not Path(q.ms.shard("reader", task[0])).is_file()]
        if missing:
            raise RuntimeError(f"saved prefix has {len(missing)} missing reader replies; no replay inference allowed")
        return self.delegate.run(tasks, *args, **kwargs)


class CacheOnlyJudge:
    def __init__(self, delegate):
        self.delegate = delegate

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def submit(self, prompt, max_tokens):
        key = q.ms.judge_key(prompt, max_tokens)
        if not Path(q.ms.shard("judge", key)).is_file():
            raise RuntimeError("saved prefix judge reply absent; no replay regrading allowed")
        return self.delegate.submit(prompt, max_tokens)


class ResumeSearch(q.Search):
    """Original run_evolvemem loop; restore its exact RNG path and durable receipts."""
    def __init__(self, root, n, d, kind, qids, scope_name, restore_from=None):
        previous = Path(restore_from) if restore_from is not None else root
        self.saved_designs = {x["id"]: x for x in q.lines(previous / "designs.jsonl")}
        self.saved_scores = {x["id"]: x["scores"] for x in q.lines(previous / "per_question.jsonl")}
        self.saved_rounds = list(q.lines(previous / "search_log.jsonl"))
        self.saved_budget = list(q.lines(previous / "budget.jsonl"))
        self.round_position = self.budget_position = 0
        super().__init__(root, n, d, kind, qids, scope_name)

    def reserve(self, qty, stage, programs):
        if self.budget_position < len(self.saved_budget):
            old = self.saved_budget[self.budget_position]
            if (old["qty"], old["stage"], old["programs"], old["subtotal"]) != (
                    qty, stage, programs, self.spent + qty):
                raise RuntimeError("saved admission prefix differs from deterministic continuation")
            self.spent = old["subtotal"]
            self.budget_position += 1
            return
        return super().reserve(qty, stage, programs)

    def evaluate(self, programs, origin):
        todo = {}
        for p in programs:
            p = q.mp.canon(p)
            pid = q.mp.prog_id(p)
            if pid not in self.U:
                todo.setdefault(pid, p)
        if origin not in ("seed", "library") and todo:
            cost = len(todo) * self.dim
            if self.spent + cost > self.cap_cells:
                return []
            self.reserve(cost, "full-S", list(todo))
        cached = {pid: p for pid, p in todo.items()
                  if pid in self.saved_designs and set(self.saved_scores.get(pid, {})) == set(self.qids)}
        if cached:
            scores, _, _ = self.ev.evaluate(cached, CacheOnlyDispatcher(self.disp), CacheOnlyJudge(self.judge))
            cells = self.ev.last_cells
            for pid, p in cached.items():
                prior = self.saved_designs[pid]
                if prior["config"] != p or prior["origin"] != origin:
                    raise RuntimeError("saved program/origin differs during deterministic continuation")
                if any(abs(scores[pid][qid] - self.saved_scores[pid][qid]) > 1e-12 for qid in self.qids):
                    raise RuntimeError("saved authoritative grades differ from cached prefix")
                self.progs[pid], self.origin[pid] = p, origin
                self.U[pid] = q.np.array([self.saved_scores[pid][qid] for qid in self.qids])
                self.keys[pid] = {qid: cells[(pid, qid)][0] for qid in self.qids}
        # Original evaluator writes only genuinely unfinished/new designs.
        return q.old.Search.evaluate(self, programs, origin)

    def propose(self, *args, **kwargs):
        if self.round_position < len(self.saved_rounds) or self.budget_position < len(self.saved_budget):
            real = self.disp
            self.disp = CacheOnlyDispatcher(real)
            try:
                return super().propose(*args, **kwargs)
            finally:
                self.disp = real
        return super().propose(*args, **kwargs)

    def record(self, it, **kwargs):
        if self.round_position < len(self.saved_rounds):
            expected = self.saved_rounds[self.round_position]
            if {"iteration": it, **kwargs} != expected:
                raise RuntimeError("saved round differs during deterministic continuation")
            self.round_position += 1
            q.save(self.root / "resume-prefix-verified.json", {
                "time": time.time(), "verified_committed_rounds": self.round_position,
                "restored_budget_rows": self.budget_position,
                "new_generation_or_judging_for_replay": 0,
                "existing_rounds_and_budget_not_appended_again": True,
            })
            if getattr(self, "stop_after_replay", False) and self.round_position == len(self.saved_rounds):
                raise ReplayVerified("all saved committed rounds reproduced from cached receipts")
            return
        return super().record(it, **kwargs)


def groups(n, d):
    config = q.conf(n, d)
    ids = q.ids(n, d)
    pool = q.ScopedPool(config["pool"], ids)
    ht = q.read(q.source(n, d) / "htypes.json")["types"]
    by = {}
    for qid in ids:
        by.setdefault(ht[pool.questions[qid]["history"]], []).append(qid)
    return [(j, group, by[group]) for j, group in enumerate(sorted(by))]


def validate_niche(path, scope):
    final = q.read(path / "final.json")
    if set(q.read(path / "qids.json")) != set(scope):
        raise RuntimeError("niche scope mismatch")
    records = list(q.lines(path / "per_question.jsonl"))
    selected = [x for x in records if x["id"] == final["selected"]]
    if not selected or set(selected[-1]["scores"]) != set(scope):
        raise RuntimeError("final niche lacks complete authoritative S grades")
    budget = list(q.lines(path / "budget.jsonl"))
    spent = budget[-1]["subtotal"] if budget else 0
    if spent > 15 * len(scope):
        raise RuntimeError("niche evaluation cap exceeded")
    return final, spent


def niche_worker(tag, n, d, j, group, scope):
    root = ROOT / tag / f"niche-{j}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "parallel-owner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q.save(root / "parallel-owner.json", {"pid": os.getpid(), "time": time.time(),
               "tag": tag, "niche": j, "S_questions": len(scope), "scope": group})
        if not (root / "final.json").is_file():
            search = ResumeSearch(root, n, d, "D2", scope, group)
            search.run_evolvemem()
            search.judge.pool.shutdown(wait=True)
            search.log.close()
        validate_niche(root, scope)
    return tag, j


def freeze_job(tag, n, d, roster):
    root = ROOT / tag
    routes, programs, spent, rounds = {}, {}, 0, {}
    for j, group, scope in roster:
        path = root / f"niche-{j}"
        final, cost = validate_niche(path, scope)
        routes[group] = final["selected"]
        programs[final["selected"]] = final["program"]
        spent += cost
        rounds[group] = max((x.get("iteration", 0) for x in q.lines(path / "search_log.jsonl")), default=0)
    p0 = q.mp.prog_id(q.mp.canon(q.mp.SEEDS["rag_hybrid"]))
    programs.setdefault(p0, q.mp.canon(q.mp.SEEDS["rag_hybrid"]))
    final = {"kind": "D2", "n": n, "draw": d, "p0": p0, "routes": routes,
             "programs": programs, "spent": spent, "cap": 15 * n, "rounds": rounds,
             "s_ids_sha": q.digest(q.C / f"{q.identifier(n,d)}-20261126.qids.json"),
             "ward_sha": q.digest(q.source(n, d) / "htypes.json"), "time": time.time()}
    if spent > 15 * n:
        raise RuntimeError("total D2 budget exceeded")
    q.save(root / "frozen-S.json", final)


def r_worker(tag):
    root = ROOT / tag
    with (root / "R-owner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = q.read(root / "frozen-S.json")
        q.final_R(root, final)
        r = q.read(root / "R-scores.json")
        if r["n"] != 1194 or len(r["route"]) != 1194 or r["freeze_sha"] != q.digest(root / "frozen-S.json"):
            raise RuntimeError("invalid complete frozen R receipt")
        q.save(root / "complete.json", {"tag": tag, "time": time.time(),
               "search_sha": q.digest(root / "frozen-S.json"), "r_sha": q.digest(root / "R-scores.json")})
    return tag, "R"


def run():
    plan = q.read(PLAN)
    allowed = [("D2", 378, 2), ("D2", 378, 3)]
    if plan["jobs"] != [list(x) for x in allowed] or any(x not in q.JOBS for x in allowed):
        raise RuntimeError("parallel plan outside already-authorized scope")
    with (ROOT / "queue-owner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q.preflight()
        tasks = {}
        pending = {}
        states = {}
        rosters = {}

        def publish():
            record = {"phase": "parallel", "time": time.time(), "pid": os.getpid(),
                      "max_parallel_niche_workers": 4, "tasks": states,
                      "no_new_seed_or_protocol": True, "shared_reader_task_cap": 24}
            q.save(ROOT / "parallel-state-20261204.json", record)
            q.save(ROOT / "queue-state.json", record)

        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
            for _, n, d in allowed:
                tag = f"D2-{q.identifier(n,d)}"
                root = ROOT / tag
                root.mkdir(parents=True, exist_ok=True)
                if (root / "complete.json").is_file():
                    states[tag] = {"phase": "complete"}
                    continue
                if (root / "R-started.json").is_file():
                    raise RuntimeError("unfinished R already admitted; no automatic duplicate")
                if not (root / "started.json").is_file():
                    q.save(root / "started.json", {"time": time.time(), "kind": "D2", "n": n,
                           "draw": d, "pid": os.getpid(), "parallel_admission": True})
                roster = rosters[tag] = groups(n, d)
                states[tag] = {"phase": "search", "n": n, "draw": d,
                               "niches_total": len(roster), "niches_frozen": 0}
                pending[tag] = set()
                for j, group, scope in roster:
                    if (root / f"niche-{j}/final.json").is_file():
                        validate_niche(root / f"niche-{j}", scope)
                        states[tag]["niches_frozen"] += 1
                    else:
                        future = pool.submit(niche_worker, tag, n, d, j, group, scope)
                        tasks[future] = (tag, j)
                        pending[tag].add(j)
                if not pending[tag]:
                    freeze_job(tag, n, d, roster)
                    states[tag]["phase"] = "R"
                    tasks[pool.submit(r_worker, tag)] = (tag, "R")
            publish()
            while tasks:
                future = next(as_completed(tasks))
                tag, part = tasks.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    q.save(ROOT / "queue-state.json", {"phase": "R2_BLOCKED", "tag": tag,
                           "time": time.time(), "reason": f"parallel {part}: {type(exc).__name__}: {exc}"})
                    raise
                if part == "R":
                    states[tag]["phase"] = "complete"
                else:
                    pending[tag].remove(part)
                    states[tag]["niches_frozen"] += 1
                    if not pending[tag]:
                        state = states[tag]
                        freeze_job(tag, state["n"], state["draw"], rosters[tag])
                        state["phase"] = "R"
                        tasks[pool.submit(r_worker, tag)] = (tag, "R")
                publish()
        complete = []
        for kind, n, d in q.JOBS:
            path = ROOT / f"{kind}-{q.identifier(n,d)}"
            receipt = q.read(path / "complete.json")
            if receipt["search_sha"] != q.digest(path / "frozen-S.json") or receipt["r_sha"] != q.digest(path / "R-scores.json"):
                raise RuntimeError("complete roster receipt digest mismatch")
            complete.append(receipt["tag"])
        q.save(ROOT / "queue-state.json", {"phase": "queue_completed", "time": time.time(),
               "expected": len(q.JOBS), "complete": complete, "parallel_schedule": True})


if __name__ == "__main__":
    run()
