"""Search over memory programs (memprog.py) with baseline algorithms re-implemented in one shared setting.

Every algorithm gets the same evaluator (cached), the same LLM proposer (local reader), the same question split
and the same number of evaluated candidates; only the search logic differs. Every candidate is evaluated on all
S questions so that both halves can be reported; each algorithm uses them as its paper does.

  evolvemem  EvolveMem (arXiv 2605.13941): one lineage, one LLM-diagnosed proposal per round, revert to the best when
             the score drops by > 0.01, random perturbation after 2 stagnant rounds, return the best round. Feedback
             and selection on the SAME questions (all of S), as in the paper.
  mstar      M* (arXiv 2604.11811): a pool initialised from 3 seed programs, parent drawn by softmax(score / 0.15) over
             validation scores, every mutant joins the pool, return the argmax-validation program. Feedback from the
             training half, fitness on the validation half.
  prismem    PrisMem (arXiv 2610.06361): stage I cold start (accept if validation improves); stage II capability
             refinement (target capability by deficiency, discounted by how often it was chosen; one specialist per
             capability); stage III trace-guided integration of specialists into the base (reject if validation does not
             improve or any capability drops by more than THETA). Capabilities come from gold-free question intents.
  random     random search: uniform parent from the pool (library + evaluated), one random structural edit per
             round, argmax validation-half program; a sanity baseline for every search method.
  absorb     ours: a library of classic-method programs; each round credits teachers (cluster-bootstrap LCB > 0 advantage
             over the learner on a gold-free feature, S_train), grafts their components into the learner (structured
             operators, no LLM) and accepts a graft only through the Absorb gates (directed conversion, support over >= 2
             clusters, retention, not worse on S_a); what cannot be absorbed into one program becomes a gated route
             (routing layer, routes.json).
  cse        ours, self-evolving: Absorb with the LLM (same local proposer) as the designer of absorptions: an
             LLM-designed graft per credited teacher next to the structured grafts, on-demand failure-directed
             reflection when no teacher remains or a round accepts nothing, and LLM-designed dedicated programs for the
             routes. Credit, gates and routing rule are those of absorb.
  cse2       ours, v2: scoped collective evolution over label-free history types (Ward clustering of observable history
             descriptors, fit on S). Each type has an incumbent program; teachers are credited against it; candidates
             (teacher as route, LLM graft, structured grafts, on-demand LLM reflection) replace the default learner
             through the global gates or the incumbent of a type through the scoped gates (history LCB > 0 on S_c within
             the type, not worse on S_a within the type, directed conversion). No benchmark label is used.
  cse3       ours, v3: evidence-adaptive collective self-evolution. Same label-free history types. (1) Collective routing:
             every type is served by its champion, the best library program that passes the split-stability gate
             against the default (P0). (2) Evolution where the evidence suffices: types with >= min_histories
             independent histories are evolved from their champion (LLM reflection on the champion's failures, LLM
             absorption of a complementary program, structured graft), the target type chosen by
             histories x headroom / (1 + times chosen). (3) Collective admission: every new program is a candidate for
             every type; it replaces a type's champion only if it passes the split-stability gate (majority of 200
             random history splits of S with LCB_10 > 0 on S_c and not worse on S_a) against the champion AND against
             the best library program of the type (Occam). Ties go to the simpler program. Stops at the budget
             (programs evaluated on S, library included).
Capability labels, intents, splits and seeds are shared. usage: memprog_search.py <config.json>
"""
import collections
import json
import math
import os
import random
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 2026-11-28: CPU oversubscription
    os.environ.setdefault(_v, os.environ.get("MEMPROG_BLAS_THREADS", "2"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memprog as mp  # noqa: E402
import memspace as ms  # noqa: E402
import memspace_run as mr  # noqa: E402
from crossing_lib import chat_ids  # noqa: E402

PROPOSE_MT = 1500
THETA = 0.05
CAPS = {"factual": ["lookup"], "temporal": ["temporal", "ordering"], "preference": ["preference", "instruction"],
        "synthesis": ["aggregation", "summary", "multihop"], "update": ["update", "other"]}
CAP_OF = {i: c for c, v in CAPS.items() for i in v}

PROG_DOC = """A memory program is a JSON object:
{"sources": [1-3 evidence sections, each {"store", "unit", "window", "index", "share", "filter", "post", "expand"}],
 "queries": subset of ["decompose", "hop", "hyde"], "time", "order", "budget", "loop", "policy", "reason", "verify"}
- store: raw (original dialogue) | user (only what the user said) | facts (LLM-extracted atomic facts with dates) |
  timeline (one topic line per conversation segment) | session (one card per session: date, topics, its facts) |
  entity (facts grouped by person / place / thing) | none (no memory)
- unit (raw only): chunk (~1K-token dialogue spans) | turn (single turns, lexical index only); window (raw turns): 0 | 1
- index: bm25 (exact words) | dense (embeddings) | rrf (fusion of both) | recent (latest records first, ignores the
  question) | first (records in input order) | ppr (facts only: personalised PageRank over the fact-entity graph)
- share: fraction of the evidence budget for the section (shares of all sections sum to 1)
- filter: none | time (an LLM reads the question; records from the period it refers to are put first)
- post: none | latest (facts: drop facts superseded by a later near-duplicate) | recency (boost newer records) |
  spread (at most 1 chunk or 2 records per session first) | recency+spread
- expand: 0 | 1 (also include the neighbouring chunk / facts of every hit, same session)
- queries: decompose (LLM sub-queries) | hop (LLM bridge queries read from a first retrieval) | hyde (an LLM-written
  hypothetical answer used as a query); all are fused with the question by RRF
- time: none | dated (session dates on records); order: relevance | chronological; budget: 4096 | 8192 | 16384 tokens
- loop: 0 | 1 | 2 rounds of agentic search (the reader reads the evidence and writes follow-up queries)
- policy: standard | conservative (answer only with explicit support) | eager (best guess from the closest records)
- reason: none | enumerate (list every relevant record with its date, merge, count/compare, then 'Final answer:') |
  chrono (dated timeline of the relevant events, relative dates resolved, then 'Final answer:')
- verify: 0 | 1 (a second reader call checks the draft answer against the evidence)"""
ALT_DOC = """
- alt (optional): a second complete program (without its own alt). Both programs answer; when their answers differ,
  one more reader call reads both evidence sets and arbitrates (up to 3 reader calls instead of 1 per question)"""


def softmax_pick(rng, items, scores, tau):
    m = max(scores)
    w = [math.exp((s - m) / tau) for s in scores]
    r = rng.random() * sum(w)
    for it, x in zip(items, w):
        r -= x
        if r <= 0:
            return it
    return items[-1]


class Search:
    def __init__(self, path):
        self.c = c = json.load(open(path))
        self.pool = ms.Pool(c["pool"])
        self.qids = json.load(open(c["qids_file"]))
        self.exp = os.path.join(mr.EXP_ROOT, c["name"])
        os.makedirs(self.exp, exist_ok=True)
        json.dump(self.qids, open(f"{self.exp}/qids.json", "w"))
        json.dump(c, open(f"{self.exp}/config.json", "w"), indent=1)
        self.rng = random.Random(c["seed"])
        Q = [self.pool.questions[q] for q in self.qids]
        self.bench = np.array([q["bench"] for q in Q])
        self.cluster = np.array([f"{q['bench']}|{q.get('cluster', q['history'])}" for q in Q])
        self.train = self.split(c.get("split_seed", 0))     # shared by every algorithm and seed
        self.disp, self.judge = ms.Dispatcher(), ms.Judge()
        self.ev = mp.ProgEvaluator(self.pool, self.qids)
        intents = ms.question_intents(self.pool, self.qids, self.disp)
        self.cap = np.array([CAP_OF.get(intents.get(q, "other"), "update") for q in self.qids])
        self.progs, self.U, self.keys, self.origin = {}, {}, {}, {}
        self.log = open(f"{self.exp}/search_log.jsonl", "a")

    def split(self, seed):
        """cluster halves within each benchmark (benchmarks with < 4 clusters are split by question)."""
        rng = np.random.default_rng(seed)
        m = np.zeros(len(self.qids), bool)
        for b in sorted(set(self.bench)):
            ib = np.where(self.bench == b)[0]
            cl = sorted(set(self.cluster[ib]))
            if len(cl) >= 4:
                take = set(rng.permutation(cl)[: len(cl) // 2])
                m[ib] = [x in take for x in self.cluster[ib]]
            else:
                m[rng.permutation(ib)[: len(ib) // 2]] = True
        return m

    # ---------------------------------------------------------------------------------------------- evaluation
    def w(self, mask):
        b = self.bench[mask]
        out = np.zeros(len(self.qids))
        B = sorted(set(b))
        for x in B:
            sel = mask & (self.bench == x)
            out[sel] = 1.0 / len(B) / sel.sum()
        return out

    def quality(self, pid, part="all", cap=None):
        mask = {"all": np.ones(len(self.qids), bool), "train": self.train, "val": ~self.train}[part]
        if cap is not None:
            mask = mask & (self.cap == cap)
            if not mask.any():
                return 0.0
            return float(self.U[pid][mask].mean())
        return float(self.w(mask) @ self.U[pid])

    def evaluate(self, progs, origin):
        """progs: list of programs -> list of ids (complete designs only)."""
        todo = {}
        for p in progs:
            p = mp.canon(p)
            d = mp.prog_id(p)
            if d not in self.U and d not in todo:
                todo[d] = p
        if todo:
            scores, toks, stats = self.ev.evaluate(todo, self.disp, self.judge)
            cells = dict(self.ev.last_cells)
            for _ in range(self.c.get("eval_retries", 0)):  # cells already done are cached; only missing ones rerun
                miss = {d: p for d, p in todo.items() if not all(q in scores.get(d, {}) for q in self.qids)}
                if not miss:
                    break
                print(json.dumps({"retry_incomplete": sorted(miss)}), flush=True)
                s2, _, _ = self.ev.evaluate(miss, self.disp, self.judge)
                cells.update(self.ev.last_cells)
                for d in miss:
                    scores[d] = {**scores.get(d, {}), **s2.get(d, {})}
            for d, p in todo.items():
                sc = scores.get(d, {})
                if not all(q in sc for q in self.qids):
                    print(json.dumps({"incomplete": d, "missing": sum(q not in sc for q in self.qids)}), flush=True)
                    continue
                self.progs[d], self.origin[d] = p, origin
                self.U[d] = np.array([sc[q] for q in self.qids])
                self.keys[d] = {q: cells[(d, q)][0] for q in self.qids}
                r = {"id": d, "origin": origin, "config": p, "describe": mp.describe(p),
                     **{f"q_{x}": round(self.quality(d, x), 4) for x in ("all", "train", "val")}}
                with open(f"{self.exp}/designs.jsonl", "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                with open(f"{self.exp}/per_question.jsonl", "a") as f:
                    f.write(json.dumps({"id": d, "scores": sc}) + "\n")
        out = []
        for p in progs:
            d = mp.prog_id(p)
            if d in self.U and d not in out:
                out.append(d)
        return out

    # ---------------------------------------------------------------------------------------------- proposals
    def answer(self, pid, qid):
        t = self.ev.answer_text(self.keys[pid][qid]) if pid in self.keys else None
        return (t or "").strip()

    def failures(self, pid, mask, k, cap=None):
        idx = [i for i in np.where(mask & (self.U[pid] < 0.5))[0] if cap is None or self.cap[i] == cap]
        self.rng.shuffle(idx)
        by = collections.defaultdict(list)
        for i in idx:
            by[self.bench[i]].append(i)
        pick = []
        while len(pick) < k and any(by.values()):
            for b in sorted(by):
                if by[b] and len(pick) < k:
                    pick.append(by[b].pop())
        rows = []
        for i in pick:
            qid = self.qids[i]
            g = self.pool.gold[qid]
            ref = g.get("answer") or "; ".join(map(str, g.get("rubric", [])))
            row = (f"- question: {self.pool.questions[qid]['question'][:600]}\n  reference answer: {str(ref)[:300]}\n"
                   f"  program's answer (wrong): {self.answer(pid, qid)[:300]!r}")
            if self.c.get("evidence_feedback"):
                cov = self.coverage(self.evidence(pid, qid), ref)
                if cov is not None:
                    row += ("\n  diagnosis: the reference answer IS in the program's evidence (reading/answering "
                            "failure)" if cov >= .8 else "\n  diagnosis: the reference answer is NOT in the program's "
                            f"evidence ({100 * cov:.0f}% of its words found; retrieval/memory failure)")
            rows.append(row)
        return rows

    # evidence-aware feedback: rebuild a program's evidence for one question from the shared stores and caches
    def evidence(self, pid, qid):
        try:
            q = self.pool.questions[qid]
            return self.ev.B.memory(self.ev.hx(q["history"]), q, self.progs[pid], pid)
        except Exception as e:  # noqa: BLE001  (feedback only; never affects scores)
            print(json.dumps({"evidence_unavailable": pid, "qid": qid, "err": str(e)[:120]}), flush=True)
            return None

    @staticmethod
    def _words(t):
        import re
        return [w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if len(w) > 2 or w.isdigit()]

    def coverage(self, ev, ref):
        if ev is None:
            return None
        w = set(self._words(ref))
        if len(w) < 3:  # short / computed answers (numbers, dates) match evidence by chance: no diagnosis
            return None
        e = set(self._words(ev))
        return len(w & e) / len(w)

    def evidence_diff(self, a, b, qid, ref, k=3):
        """lines of a's evidence that b's evidence lacks, ranked by overlap with question + reference answer."""
        ea, eb = self.evidence(a, qid), self.evidence(b, qid)
        if ea is None or eb is None:
            return []
        have = set(x.strip() for x in eb.splitlines())
        key = set(self._words(ref)) - set(self._words(self.pool.questions[qid]["question"]))
        if len(key) < 2:  # only answer words that the question does not already contain are informative
            return []
        cand = [x.strip() for x in ea.splitlines() if x.strip() and x.strip() not in have and len(x.strip()) > 20]
        sc = [(len(key & set(self._words(x))), x) for x in cand]
        sc = sorted([t for t in sc if t[0] >= max(2, len(key) // 2)], key=lambda t: -t[0])
        return [x[:220] for _, x in sc[:k]]

    def scores_line(self, pid, part):
        mask = {"all": np.ones(len(self.qids), bool), "train": self.train, "val": ~self.train}[part]
        b = {x: round(float(self.U[pid][mask & (self.bench == x)].mean()), 3) for x in sorted(set(self.bench))}
        cap = {x: round(self.quality(pid, part, x), 3) for x in CAPS}
        return (f"quality {self.quality(pid, part):.3f}; by {getattr(self, 'group_label', 'benchmark')} "
                f"{json.dumps(b)}; by question kind {json.dumps(cap)}")

    def propose(self, pid, fails, extra="", task="Diagnose the failures and propose ONE improved program.",
                fallback=True):
        doc = PROG_DOC + (ALT_DOC if self.c.get("arbitrate") else "")
        prompt = (f"You improve the memory mechanism of a long-term-memory assistant. {task}\n\n{doc}\n\n"
                  f"Current program {pid}:\n{json.dumps(self.progs[pid])}\nIts results: "
                  f"{self.scores_line(pid, 'train' if self.c['algo'] != 'evolvemem' else 'all')}\n\n"
                  + (extra + "\n\n" if extra else "") +
                  ("Failure records of the current program:\n" + "\n".join(fails) if fails else "") +
                  f"\n\nPrograms already tried (do not repeat): {json.dumps([mp.describe(self.progs[d]) for d in list(self.progs)[-10:]])}"
                  "\n\nReturn JSON: {\"diagnosis\": \"<= 60 words\", \"program\": <the complete new program>}. Output only JSON.")
        from json_repair import repair_json
        feedback, err = "", None
        for attempt in range(1 if fallback else 1 + self.c.get("propose_repairs", 1)):
            ids = chat_ids(self.ev.tk, prompt + feedback)
            key = ms.reader_key(ids, PROPOSE_MT)
            for _ in range(3):
                self.disp.run([(key, np.asarray(ids, np.int32), PROPOSE_MT, {"propose": pid}, "propose|" + key)],
                              progress_every=1)
                if os.path.exists(ms.shard("reader", key)):
                    break
            txt = ms.resp_text(ms.shard("reader", key)) if os.path.exists(ms.shard("reader", key)) else ""
            try:
                js = json.loads(repair_json(txt[txt.find("{"):]))
                prog = mp.canon(js["program"])
                if mp.prog_id(prog) in self.U:
                    feedback = (f"\n\nYour previous answer proposed {mp.describe(prog)}, which has already been "
                                "evaluated. Propose a DIFFERENT program.")
                    raise ValueError("already evaluated")
                return prog, f"llm({pid}){'[repaired]' if attempt else ''}: {str(js.get('diagnosis', ''))[:200]}"
            except Exception as e:  # noqa: BLE001
                err = e
                if "already evaluated" not in repr(e):
                    feedback = (f"\n\nYour previous answer could not be used ({repr(e)[:150]}). Return a complete, "
                                "valid program as JSON.")
        if not fallback:
            print(json.dumps({"proposal_unusable": pid, "error": repr(err)[:120]}), flush=True)
            return None, f"llm({pid}) unusable"
        m = self.mutate(self.progs[pid])
        return m, f"mutation({pid}) [proposal unusable: {repr(err)[:80]}]"

    def mutate(self, prog):
        """random structural edit (fallback and perturbation)."""
        for _ in range(50):
            p = json.loads(json.dumps(mp.canon(prog)))
            op = self.rng.choice(["source", "source", "add", "drop", "query", "scalar", "scalar"])
            S = p["sources"]
            if op == "source":
                s = self.rng.choice(S)
                f = self.rng.choice(["store", "index", "filter", "post", "expand", "unit", "window"])
                s[f] = self.rng.choice({"store": mp.STORES[:-1], "index": mp.INDEXES, "filter": mp.FILTERS,
                                        "post": mp.POSTS, "expand": [0, 1], "unit": mp.UNITS, "window": [0, 1]}[f])
            elif op == "add" and len(S) < mp.MAX_SOURCES:
                S.append({"store": self.rng.choice(["facts", "session", "entity", "user", "raw"]), "share": 0.3})
                for s in S[:-1]:
                    s["share"] = s["share"] * 0.7
            elif op == "drop" and len(S) > 1:
                S.pop(self.rng.randrange(len(S)))
            elif op == "query":
                t = self.rng.choice(mp.QUERY_TOOLS)
                p["queries"] = [x for x in p["queries"] if x != t] if t in p["queries"] else p["queries"] + [t]
            else:
                k = self.rng.choice(list(mp.SCALARS))
                p[k] = self.rng.choice(mp.SCALARS[k])
            try:
                c = mp.canon(p)
            except ValueError:
                continue
            if mp.prog_id(c) not in self.U and c != mp.canon(prog):
                return c
        return mp.canon(prog)

    def record(self, it, **kw):
        self.log.write(json.dumps({"iteration": it, **kw}, ensure_ascii=False) + "\n")
        self.log.flush()
        print(json.dumps({"iteration": it, **kw}, ensure_ascii=False)[:600], flush=True)

    def finish(self, best, rule):
        out = {"selected": best, "rule": rule, "describe": mp.describe(self.progs[best]), "program": self.progs[best],
               "q_all": round(self.quality(best), 4), "q_train": round(self.quality(best, "train"), 4),
               "q_val": round(self.quality(best, "val"), 4), "evaluated": len(self.progs)}
        json.dump(out, open(f"{self.exp}/final.json", "w"), indent=1)
        print(json.dumps(out), flush=True)

    # ---------------------------------------------------------------------------------------------- algorithms
    def run_evolvemem(self):
        n = self.c["iterations"]
        cur = best = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        stagnant, prev = 0, self.quality(cur)
        for it in range(1, n + 1):
            if stagnant >= 2:
                prog, how = self.mutate(self.progs[cur]), f"perturbation({cur})"
                stagnant = 0
            else:
                prog, how = self.propose(cur, self.failures(cur, np.ones(len(self.qids), bool), 8))
            got = self.evaluate([prog], how)
            if not got:
                self.record(it, failed=how)
                continue
            new = got[0]
            f_new, f_best = self.quality(new), self.quality(best)
            stagnant = stagnant + 1 if abs(f_new - prev) < 0.005 else 0
            prev = f_new
            if f_new > f_best:
                best = new
            cur = best if f_new < f_best - 0.01 else new
            self.record(it, candidate=new, origin=how, q_all=round(f_new, 4), best=best, q_best=round(self.quality(best), 4))
        self.finish(best, "argmax over rounds of the score on all of S (in-sample, as in EvolveMem)")

    def run_mstar(self):
        n = self.c["iterations"]
        pool = self.evaluate([mp.SEEDS[x] for x in self.c.get("init_pool", ["rag_hybrid", "mem0", "raptor"])], "seed")
        for it in range(1, n + 1):
            par = softmax_pick(self.rng, pool, [self.quality(d, "val") for d in pool], 0.15)
            prog, how = self.propose(par, self.failures(par, self.train, 8))
            got = self.evaluate([prog], how)
            if got:
                pool.append(got[0])
            best = max(pool, key=lambda d: self.quality(d, "val"))
            self.record(it, parent=par, candidate=got[0] if got else None, origin=how,
                        q_val=round(self.quality(got[0], "val"), 4) if got else None, best=best,
                        q_best_val=round(self.quality(best, "val"), 4))
        self.finish(max(pool, key=lambda d: self.quality(d, "val")), "argmax validation-half score over the pool (M*)")

    def run_prismem(self):
        n = self.c["iterations"]
        t1, t3 = self.c.get("cold_start", 3), self.c.get("integration", 3)
        base = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        spec = {c: base for c in CAPS}
        chosen = collections.Counter()
        it = 0
        for _ in range(t1):  # stage I: cold start with capability-wise feedback
            it += 1
            prog, how = self.propose(base, self.failures(base, self.train, 5),
                                     task="Diagnose the failures (grouped by question kind) and propose ONE improved program.")
            got = self.evaluate([prog], "stageI:" + how)
            if got and self.quality(got[0], "val") > self.quality(base, "val"):
                base = got[0]
            self.update_specialists(spec, got)
            self.record(it, stage="I", candidate=got[0] if got else None, base=base, q_base_val=round(self.quality(base, "val"), 4))
        for _ in range(n - t1 - t3):  # stage II: capability refinement
            it += 1
            def prio(c):
                defic = 1 - self.quality(base, "val", c)
                impact = max(self.quality(spec[c2], "val", c) - self.quality(base, "val", c) for c2 in CAPS)
                return (defic + 0.5 * max(0.0, impact)) / (1 + chosen[c])
            target = max(CAPS, key=prio)
            chosen[target] += 1
            src = spec[target]
            fails = self.failures(src, self.train, 5, cap=target) or self.failures(src, self.train, 5)
            prog, how = self.propose(src, fails, task=f"Improve the program on questions of kind '{target}' "
                                     f"({', '.join(CAPS[target])}) without hurting other kinds. Propose ONE program.")
            got = self.evaluate([prog], f"stageII[{target}]:" + how)
            self.update_specialists(spec, got)
            if got and self.quality(got[0], "val") > self.quality(base, "val"):
                base = got[0]
            self.record(it, stage="II", target=target, candidate=got[0] if got else None, base=base,
                        specialists=spec, q_base_val=round(self.quality(base, "val"), 4))
        for _ in range(t3):  # stage III: trace-guided integration
            it += 1
            donors = sorted({spec[c] for c in CAPS} - {base},
                            key=lambda d: -float(((self.U[d] >= 0.5) & (self.U[base] < 0.5) & self.train).sum()))[:2]
            if not donors:
                break
            blocks = []
            for d in donors:
                diff = [i for i in np.where((self.U[d] >= 0.5) & (self.U[base] < 0.5) & self.train)[0]]
                self.rng.shuffle(diff)
                rows = [f"  - question: {self.pool.questions[self.qids[i]]['question'][:400]}\n"
                        f"    base answer (wrong): {self.answer(base, self.qids[i])[:200]!r}\n"
                        f"    specialist answer (right): {self.answer(d, self.qids[i])[:200]!r}" for i in diff[:3]]
                blocks.append(f"Specialist {d}: {json.dumps(self.progs[d])}\n" + "\n".join(rows))
            prog, how = self.propose(base, self.failures(base, self.train, 3), extra="\n\n".join(blocks),
                                     task="Merge the mechanisms that make the specialists below succeed into the "
                                          "current (base) program, keeping what the base does well. Propose ONE program.")
            got = self.evaluate([prog], "stageIII:" + how)
            ok = False
            if got:
                g = got[0]
                ok = self.quality(g, "val") > self.quality(base, "val") and \
                    all(self.quality(g, "val", c) >= self.quality(base, "val", c) - THETA for c in CAPS)
                if ok:
                    base = g
            self.record(it, stage="III", candidate=got[0] if got else None, accepted=ok, base=base,
                        q_base_val=round(self.quality(base, "val"), 4))
        self.finish(base, "frozen base after integration (PrisMem): best validation-half program")

    def run_random(self):
        """random search: random structural edits of programs drawn uniformly from the pool (library + all
        evaluated programs); return the argmax validation-half program (same selection rule as M*)."""
        n = self.c["iterations"]
        pool = self.evaluate([mp.SEEDS[x] for x in self.c.get("library", ["rag_hybrid"])], "library")
        for it in range(1, n + 1):
            par = self.rng.choice(pool)
            got = self.evaluate([self.mutate(self.progs[par])], f"random({par})")
            pool = list(dict.fromkeys(pool + got))
            best = max(pool, key=lambda d: self.quality(d, "val"))
            self.record(it, parent=par, candidate=got[0] if got else None, best=best,
                        q_best_val=round(self.quality(best, "val"), 4))
        self.finish(max(pool, key=lambda d: self.quality(d, "val")), "random search: argmax validation-half score")

    def update_specialists(self, spec, got):
        for d in got or []:
            for c in CAPS:
                if self.quality(d, "val", c) > self.quality(spec[c], "val", c):
                    spec[c] = d

    # ---------------------------------------------------------------------------------------------- Absorb (ours)
    def lcb(self, diff, mask, q=10, n=400):
        """cluster-bootstrap lower quantile of the mean of diff over mask (clusters resampled)."""
        cl = sorted(set(self.cluster[mask]))
        if len(cl) < 2:
            return -1.0
        per = [diff[mask & (self.cluster == c)] for c in cl]
        rng = np.random.default_rng(len(cl) * 7919 + int(mask.sum()))
        bs = []
        for _ in range(n):
            pick = rng.integers(0, len(cl), len(cl))
            v = np.concatenate([per[k] for k in pick])
            bs.append(v.mean())
        return float(np.percentile(bs, q))

    def features(self):
        """gold-free question features: benchmark, question kind (capability), and both."""
        out = {}
        for b in sorted(set(self.bench)):
            out[f"bench={b}"] = self.bench == b
        for c in CAPS:
            out[f"kind={c}"] = self.cap == c
        return {k: m for k, m in out.items() if (m & self.train).sum() >= 8}

    def credit(self, learner, library):
        """teachers: library programs with a robust (LCB > 0) advantage over the learner on some feature, S_train only."""
        rows = []
        for t in library:
            if t == learner:
                continue
            diff = self.U[t] - self.U[learner]
            for f, m in self.features().items():
                mk = m & self.train
                adv = float(diff[mk].mean())
                if adv <= 0:
                    continue
                lo = self.lcb(diff, mk, self.c.get("lcb_q", 10))
                if lo > 0:
                    rows.append((adv * mk.sum(), t, f, adv, lo))
        rows.sort(key=lambda r: -r[0])
        best = {}
        for r in rows:
            best.setdefault(r[1], r)
        return list(best.values())

    @staticmethod
    def grafts(lp, tp):
        """structured absorption operators: move one component (or all) of the teacher into the learner."""
        L, T = mp.canon(lp), mp.canon(tp)
        out = []

        def add(name, p):
            try:
                c = mp.canon(p)
            except ValueError:
                return
            if c != L and all(c != x for _, x in out):
                out.append((name, c))

        qs = sorted(set(L["queries"]) | set(T["queries"]))
        p = json.loads(json.dumps(L)); p["queries"] = qs; add("queries", p)
        for k in ("reason", "loop", "verify", "budget", "policy", "order"):
            if T[k] != L[k] and T[k] not in ("none", 0, "standard"):
                p = json.loads(json.dumps(L)); p[k] = T[k]; add(k, p)
        lkeys = {(s["store"], s["unit"]) for s in L["sources"]}
        new = [s for s in T["sources"] if (s["store"], s["unit"]) not in lkeys and s["store"] != "none"]
        if new and len(L["sources"]) < mp.MAX_SOURCES:
            p = json.loads(json.dumps(L))
            for s in p["sources"]:
                s["share"] *= 0.75
            p["sources"].append({**new[0], "share": 0.25})
            add("section", p)
        for s in T["sources"]:
            for i, ls in enumerate(L["sources"]):
                if (s["store"], s["unit"]) == (ls["store"], ls["unit"]) and \
                        any(s[k] != ls[k] for k in ("index", "filter", "post", "expand", "window")):
                    p = json.loads(json.dumps(L))
                    p["sources"][i] = {**s, "share": ls["share"]}
                    add("access", p)
        p = json.loads(json.dumps(L))  # whole answer procedure of the teacher
        p["queries"] = qs
        for k in ("reason", "loop", "verify", "policy"):
            p[k] = T[k] if T[k] not in ("none", 0, "standard") else L[k]
        add("procedure", p)
        return out

    def gates(self, g, learner, teacher):
        """Absorb gates on S_train: directed conversion, support, retention; then the S_a (validation-half) gate."""
        tr = self.train
        Ug, Ul, Ut = self.U[g] >= 0.5, self.U[learner] >= 0.5, self.U[teacher] >= 0.5
        tgt, ctl = tr & Ut & ~Ul, tr & ~Ut & ~Ul
        conv_t = float(Ug[tgt].mean()) if tgt.any() else 0.0
        conv_c = float(Ug[ctl].mean()) if ctl.any() else 0.0
        gains, losses = int((tr & Ug & ~Ul).sum()), int((tr & ~Ug & Ul).sum())
        diff = self.U[g] - self.U[learner]
        pos_cl = sum(1 for c in set(self.cluster[tr]) if diff[tr & (self.cluster == c)].sum() > 0)
        d_tr = self.quality(g, "train") - self.quality(learner, "train")
        d_va = self.quality(g, "val") - self.quality(learner, "val")
        ok = {"directed": conv_t > conv_c, "support": pos_cl >= 2 and d_tr > self.c.get("lam", 0.005),
              "retention": losses <= self.c.get("rho", 0.5) * gains, "S_a": d_va >= 0}
        return all(ok.values()), {"conv_t": round(conv_t, 3), "conv_c": round(conv_c, 3), "gains": gains,
                                  "losses": losses, "pos_clusters": pos_cl, "d_train": round(d_tr, 4),
                                  "d_val": round(d_va, 4), **ok}

    def routes(self, learner, library):
        """soft absorption = the routing layer: a feature value goes to another program only if that program beats the
        learner robustly on S_train (cluster LCB > 0) and is not worse on S_a."""
        table = {}
        for kind in self.c.get("route_on", ["bench"]):
            vals = sorted(set(self.bench)) if kind == "bench" else list(CAPS)
            arr = self.bench if kind == "bench" else self.cap
            for v in vals:
                m = arr == v
                best, gain = None, 0.0
                for t in library:
                    if t == learner:
                        continue
                    diff = self.U[t] - self.U[learner]
                    a_tr, a_va = float(diff[m & self.train].mean()), float(diff[m & ~self.train].mean())
                    if a_tr > gain and a_va >= 0 and self.lcb(diff, m & self.train, self.c.get("lcb_q", 10)) > 0:
                        best, gain = t, a_tr
                if best:
                    table[f"{kind}={v}"] = best
            if table:
                break  # one routing feature (the first that yields routes)
        return table

    def routed(self, learner, table):
        u = self.U[learner].copy()
        for f, t in table.items():
            kind, v = f.split("=", 1)
            m = (self.bench if kind == "bench" else self.cap) == v
            u[m] = self.U[t][m]
        return u

    def run_absorb(self):
        n, K = self.c["iterations"], self.c.get("cands_per_iter", 4)
        library = self.evaluate([mp.SEEDS[x] for x in self.c.get("library", list(mp.SEEDS))], "library")
        learner = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        tried = set()
        for it in range(1, n + 1):
            teachers = [r for r in self.credit(learner, library) if (learner, r[1]) not in tried]
            if not teachers:
                self.record(it, stop="no teacher with a robust advantage over the learner")
                break
            cands = []
            for _, t, f, adv, lo in teachers[: self.c.get("teachers_per_iter", 2)]:
                tried.add((learner, t))
                for op, p in self.grafts(self.progs[learner], self.progs[t]):
                    if mp.prog_id(p) not in self.U and all(mp.prog_id(p) != mp.prog_id(x[2]) for x in cands):
                        cands.append((t, op, p, f))
            cands = cands[:K]
            got = self.evaluate([p for _, _, p, _ in cands], f"absorb@{it}")
            res = []
            for t, op, p, f in cands:
                d = mp.prog_id(p)
                if d not in self.U:
                    continue
                ok, info = self.gates(d, learner, t)
                res.append({"cand": d, "teacher": t, "op": op, "feature": f, "pass": ok, **info})
            passed = [r for r in res if r["pass"]]
            prev = learner
            if passed:
                learner = max(passed, key=lambda r: r["d_train"])["cand"]
            library = list(dict.fromkeys(library + got))
            self.record(it, learner=learner, accepted=learner != prev, teachers=[(t, f, round(a, 3), round(l, 3))
                        for _, t, f, a, l in teachers[: self.c.get("teachers_per_iter", 2)]], candidates=res,
                        q_train=round(self.quality(learner, "train"), 4), q_val=round(self.quality(learner, "val"), 4))
        table = self.routes(learner, library)
        u = self.routed(learner, table)
        qr = {x: round(float(self.w(m) @ u), 4) for x, m in
              (("all", np.ones(len(self.qids), bool)), ("train", self.train), ("val", ~self.train))}
        out = {"routes": table, "routes_describe": {f: mp.describe(self.progs[t]) for f, t in table.items()},
               "route_programs": {t: self.progs[t] for t in set(table.values())}, "routed_quality_S": qr}
        json.dump(out, open(f"{self.exp}/routes.json", "w"), indent=1)
        print(json.dumps(out)[:1500], flush=True)
        self.finish(learner, "Absorb: learner after gated absorption (S_train credit and gates, S_a gate); "
                             "routes.json holds the soft absorptions (routing layer)")

    # ---------------------------------------------------------------------------------------------- CSE (ours)
    # Collective self-evolution: the Absorb loop with the LLM as the designer of absorptions. Credit and gates are
    # unchanged; prompts only see S_train (gold answers of S_train, as in the baselines); S_a is used by the gates.
    def contrast(self, a, b, mask, k):
        """S_train questions on mask that program a answers and program b misses."""
        idx = list(np.where(mask & self.train & (self.U[a] >= 0.5) & (self.U[b] < 0.5))[0])
        self.rng.shuffle(idx)
        rows = []
        for i in idx[:k]:
            q = self.qids[i]
            row = (f"- [{self.bench[i]}] question: {self.pool.questions[q]['question'][:400]}\n"
                   f"  answer of {a} (right): {self.answer(a, q)[:200]!r}\n"
                   f"  answer of {b} (wrong): {self.answer(b, q)[:200]!r}")
            if self.c.get("evidence_feedback"):
                g = self.pool.gold[q]
                ref = g.get("answer") or "; ".join(map(str, g.get("rubric", [])))
                cb = self.coverage(self.evidence(b, q), ref)
                if cb is not None:
                    row += (f"\n  reference answer in {b}'s evidence: " + ("yes" if cb >= .8 else f"no ({100 * cb:.0f}%)"))
                lines = self.evidence_diff(a, b, q, ref)
                if lines:
                    row += f"\n  evidence only {a} retrieved:\n" + "\n".join(f"    | {x}" for x in lines)
            rows.append(row)
        return rows

    def llm_absorb(self, learner, teacher, feat):
        """LLM-designed hard absorption: merge the component that explains the teacher's credited advantage."""
        m = self.features()[feat]
        allq = np.ones(len(self.qids), bool)
        extra = (f"Teacher program {teacher} beats the learner robustly (across histories) on questions with {feat}:\n"
                 f"{json.dumps(self.progs[teacher])}\nTeacher results: {self.scores_line(teacher, 'train')}\n\n"
                 "Questions the teacher answers and the learner misses:\n" + "\n".join(self.contrast(teacher, learner, m, 4))
                 + "\n\nQuestions the learner answers and the teacher misses (these must be kept):\n"
                 + "\n".join(self.contrast(learner, teacher, allq, 3)))
        task = ("Absorb into the current (learner) program the component of the teacher that explains the teacher's "
                "advantage, while keeping what the learner does well; change as little as needed. Propose ONE program.")
        return self.propose(learner, [], extra=extra, task=task, fallback=False)

    def llm_reflect(self, learner, feat):
        """on-demand failure-directed reflection (LLM mutation) on the learner's weakest feature."""
        m = self.features()[feat]
        task = (f"Diagnose the failures on questions with {feat} and propose ONE improved program that fixes them "
                "without hurting other questions.")
        return self.propose(learner, self.failures(learner, self.train & m, 6), task=task, fallback=False)

    def llm_route_designs(self, learner, library):
        """LLM-designed soft absorption: one dedicated program per benchmark, built from its strongest programs."""
        progs = []
        for v in sorted(set(self.bench)):
            m = self.bench == v
            tr = m & self.train
            adv = sorted(((float((self.U[t] - self.U[learner])[tr].mean()), t) for t in library if t != learner),
                         reverse=True)
            top = [t for a, t in adv[:2] if a > 0]
            if not top:
                continue
            blocks = [f"Program {t} (accuracy on these questions {self.U[t][tr].mean():.3f}): {json.dumps(self.progs[t])}\n"
                      + "\n".join(self.contrast(t, learner, m, 2)) for t in top]
            extra = (f"Questions with bench={v} are routed to a dedicated program. The current program reaches "
                     f"{self.U[learner][tr].mean():.3f} on them. The strongest programs on these questions:\n"
                     + "\n\n".join(blocks))
            task = (f"Design ONE program dedicated to bench={v} questions that combines what makes these programs "
                    "succeed. Propose ONE program.")
            p, how = self.propose(learner, self.failures(learner, tr, 3), extra=extra, task=task, fallback=False)
            if p is not None:
                progs.append(p)
                self.record(0, route_design=v, origin=how, describe=mp.describe(p))
        return self.evaluate(progs, "route-design") if progs else []

    def gates_free(self, g, learner):
        """gates for a reflection candidate (no teacher): support, retention, S_a."""
        ok, info = self.gates(g, learner, learner)
        info["directed"] = True
        return all(info[k] for k in ("directed", "support", "retention", "S_a")), info

    def run_cse(self):
        n, K = self.c["iterations"], self.c.get("cands_per_iter", 7)
        T, S = self.c.get("teachers_per_iter", 2), self.c.get("structured_per_teacher", 2)
        library = self.evaluate([mp.SEEDS[x] for x in self.c.get("library", list(mp.SEEDS))], "library")
        learner = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        tried, stall = set(), 0
        for it in range(1, n + 1):
            teachers = [r for r in self.credit(learner, library) if (learner, r[1]) not in tried][:T]
            llm_c, refl_c, struct_c = [], [], []
            for _, t, f, adv, lo in teachers:
                tried.add((learner, t))
                p, how = self.llm_absorb(learner, t, f)
                if p is not None:
                    llm_c.append((t, "llm-graft", p, f, how))
                struct_c.append([(t, op, q, f, "structured") for op, q in self.grafts(self.progs[learner], self.progs[t])][:S])
            if not teachers or stall >= 1:  # reflection on demand
                feats = [k for k in self.features() if k.startswith("bench=")]
                f = min(feats, key=lambda k: float(self.U[learner][self.features()[k] & self.train].mean()))
                p, how = self.llm_reflect(learner, f)
                if p is not None:
                    refl_c.append((None, "reflect", p, f, how))
            flat = [x for i in range(S) for lst in struct_c for x in lst[i:i + 1]]
            cands, seen = [], set()
            for c in llm_c + refl_c + flat:
                d = mp.prog_id(mp.canon(c[2]))
                if d not in seen and d != learner:
                    seen.add(d)
                    cands.append(c)
            cands = cands[:K]
            if not cands:
                self.record(it, stop="no teacher and no usable reflection")
                break
            got = self.evaluate([c[2] for c in cands], f"cse@{it}")
            res = []
            for t, op, p, f, how in cands:
                d = mp.prog_id(mp.canon(p))
                if d not in self.U:
                    continue
                ok, info = self.gates(d, learner, t) if t else self.gates_free(d, learner)
                res.append({"cand": d, "teacher": t, "op": op, "feature": f, "origin": how[:160], "pass": ok, **info})
            passed = [r for r in res if r["pass"]]
            prev = learner
            if passed:
                learner = max(passed, key=lambda r: r["d_train"])["cand"]
            stall = 0 if learner != prev else stall + 1
            library = list(dict.fromkeys(library + got))
            self.record(it, learner=learner, accepted=learner != prev, describe=mp.describe(self.progs[learner]),
                        teachers=[(t, f, round(a, 3), round(l, 3)) for _, t, f, a, l in teachers], candidates=res,
                        q_train=round(self.quality(learner, "train"), 4), q_val=round(self.quality(learner, "val"), 4))
            if not teachers and learner == prev and stall >= self.c.get("patience", 2):
                self.record(it, stop="no robust teacher and reflection stalled")
                break
        designs = self.llm_route_designs(learner, library)
        library = list(dict.fromkeys(library + designs))
        table = self.routes(learner, library)
        u = self.routed(learner, table)
        qr = {x: round(float(self.w(m) @ u), 4) for x, m in
              (("all", np.ones(len(self.qids), bool)), ("train", self.train), ("val", ~self.train))}
        out = {"routes": table, "routes_describe": {f: mp.describe(self.progs[t]) for f, t in table.items()},
               "route_programs": {t: self.progs[t] for t in set(table.values())}, "routed_quality_S": qr,
               "route_designs": designs}
        json.dump(out, open(f"{self.exp}/routes.json", "w"), indent=1)
        print(json.dumps(out)[:1500], flush=True)
        self.finish(learner, "CSE: learner after LLM-guided gated absorption and on-demand reflection; routes.json "
                             "holds the gated routes, including LLM-designed route programs")

    # ---------------------------------------------------------------------------------------------- CSE v2 (ours)
    # Scoped collective evolution over label-free history types. Every history type has an incumbent program
    # (default: the learner). Teachers are credited against the incumbent of a type; candidates (the teacher as a
    # route, an LLM-designed graft, structured grafts, on-demand LLM reflection) replace the learner if they pass the
    # global gates, or the incumbent of the type if they pass the scoped gates. No benchmark label is used.
    NAMED = r"^[A-Z][\w.'-]{1,20}( [A-Z][\w.'-]{1,20})?: "

    def history_types(self):
        """Ward clustering of observable history descriptors on the S histories; every history goes to the nearest centroid."""
        import re
        named = re.compile(self.NAMED)
        k = self.c.get("htypes", 5)
        feats = self.c.get("htype_features", "struct9")
        if feats != "struct9":  # history_features.py: struct8 / flux12 / struct8+flux12, cached per history
            import history_features as hf
            hs = sorted({self.pool.questions[q]["history"] for q in self.qids} |
                        {self.pool.questions[q]["history"] for f in self.c.get("assign_qids", [])
                         for q in json.load(open(f))})
            cpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "crossing",
                                 f"hist_features_{hf.VERSION}.json")
            cache = json.load(open(cpath)) if os.path.exists(cpath) else {}
            D, named_vals = {}, {}
            for h in hs:
                key = f"{feats}|{h}"
                if key not in cache:
                    vec, nv = hf.describe(self.pool.prep(h)["turns"], ms.load_vecs, feats)
                    cache[key] = {"vec": [float(v) for v in vec], "named": {a: float(b) for a, b in nv.items()}}
                D[h], named_vals[h] = cache[key]["vec"], cache[key]["named"]
            json.dump(cache, open(cpath + ".tmp", "w"))
            os.replace(cpath + ".tmp", cpath)
            keys = list(next(iter(named_vals.values())).keys())
            return self._cluster_types(hs, D, k, feats, {h: [named_vals[h][x] for x in keys] for h in hs}, keys)
        hs = sorted({q["history"] for q in self.pool.questions.values()})
        keys = ["turns_log2", "sessions", "turns_per_session", "words_per_turn", "frac_document", "frac_system",
                "frac_assistant", "frac_named_speaker", "persona_preamble"]
        D = {}
        for h in hs:
            t = self.pool.prep(h)["turns"]
            n = max(1, len(t))
            roles = collections.Counter(x.get("role", "") for x in t)
            conv = [x for x in t if x.get("role") in ("user", "assistant")]
            sess = len({x.get("s") for x in t})
            first = " ".join(str(x.get("text", "")) for x in t[:3]).lower()
            D[h] = [math.log2(n), sess, n / max(1, sess), sum(len(str(x.get("text", "")).split()) for x in t) / n,
                    roles["document"] / n, roles["system"] / n, roles["assistant"] / n,
                    sum(1 for x in conv if named.match(str(x.get("text", "")))) / max(1, len(conv)),
                    float("persona" in first)]
        return self._cluster_types(hs, D, k, "struct9", D, keys)

    def _cluster_types(self, hs, D, k, feats, named, keys):
        hS = sorted({self.pool.questions[q]["history"] for q in self.qids})
        X = np.array([D[h] for h in hS])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        from scipy.cluster.hierarchy import fcluster, linkage  # Ward: deterministic, robust to unequal group sizes
        L = linkage(Z, method="ward")
        if k == "auto":  # number of types chosen by the silhouette of the S histories (no label, no answer)
            from sklearn.metrics import silhouette_score
            kmax = self.c.get("htypes_max", 8)
            sil = {j: float(silhouette_score(Z, fcluster(L, j, criterion="maxclust"))) for j in range(2, kmax + 1)}
            k = max(sil, key=lambda j: (round(sil[j], 6), -j))
            self.k_choice = {"k": k, "silhouette": {j: round(v, 4) for j, v in sil.items()}}
        lab = fcluster(L, k, criterion="maxclust")
        C = np.array([Z[lab == j].mean(0) for j in sorted(set(lab))])
        typ = {h: f"htype=h{int(((((np.array(D[h]) - mu) / sd) - C) ** 2).sum(-1).argmin())}" for h in hs}
        summ = {}
        for j in range(k):
            m = [named[h] for h in hS if typ[h] == f"htype=h{j}"]
            if m:
                summ[f"htype=h{j}"] = {kk: round(float(v), 2) for kk, v in zip(keys, np.mean(m, 0))}
        json.dump({"features": feats, "types": typ, "summary": summ, "keys": keys, "mu": mu.tolist(),
                   "sd": sd.tolist(), "centroids": C.tolist(), "k_choice": getattr(self, "k_choice", None)},
                  open(f"{self.exp}/htypes.json", "w"))
        return np.array([typ[self.pool.questions[q]["history"]] for q in self.qids]), summ

    def scope_text(self, f):
        if f == "gen":
            return "histories of every type (one generalist program that serves all users)"
        d = self.htsum.get(f, {})
        return (f"histories of type {f.split('=')[1]} (mean descriptors: {d['sessions']:.0f} sessions, "
                f"{d['turns_per_session']:.0f} turns per session, {d['words_per_turn']:.0f} words per turn, "
                f"{100 * d['frac_document']:.0f}% document records, {100 * d['frac_named_speaker']:.0f}% turns with "
                f"named speakers" + (f", {100 * d['persona_preamble']:.0f}% start with a persona" if
                                     "persona_preamble" in d else "") + ")") if d else f

    def served(self, f):
        if f == "gen":
            return self.gen
        return self.table.get(f, self.learner)

    def balanced(self, p):
        return float(self.w(np.ones(len(self.qids), bool)) @ self.U[p])

    def headroom(self, ref, f):
        """detectable fixable headroom of type f relative to ref, on the credit half: share of the type's credit-half
        questions ref misses that >= 2 other evaluated programs answer (H2), and the noise of one program-vs-ref
        comparison on the type (median history-clustered SE over the population)."""
        m = (self.htype == f) & self.train
        others = [p for p in self.progs if p != ref and p in self.U]
        nright = np.sum([self.U[p] >= 0.5 for p in others], axis=0)
        h2 = float(((self.U[ref] < 0.5) & (nright >= 2))[m].mean())
        se = float(np.median([self.hstats(p, ref, f)[1] for p in others]))
        return h2, se

    def priority(self, x, types):
        if x == "gen":  # a generalist offspring is admitted type by type against the served champions: its
            # priority is the mean per-type detectable headroom of the routed system (not pooled evidence)
            hs = [self.headroom(self.served(f), f) for f in types]
            d = float(np.mean([h / max(s, 1e-3) for h, s in hs]))
            return float(np.mean([h for h, _ in hs])), float(np.median([s for _, s in hs])), d
        else:
            h2, se = self.headroom(self.served(x), x)
        return h2, se, h2 / max(se, 1e-3)

    def system(self):
        u = self.U[self.learner].copy()
        for f, t in self.table.items():
            m = self.htype == f
            u[m] = self.U[t][m]
        return u

    def scoped_gate(self, g, s, t, f):
        m = self.htype == f
        diff = self.U[g] - self.U[s]
        d_c, d_a = float(diff[m & self.train].mean()), float(diff[m & ~self.train].mean())
        lo = self.lcb(diff, m & self.train, self.c.get("lcb_q", 10))
        directed = True
        if t is not None and g != t:
            Ug, Us, Ut = self.U[g] >= 0.5, self.U[s] >= 0.5, self.U[t] >= 0.5
            tgt, ctl = m & self.train & Ut & ~Us, m & self.train & ~Ut & ~Us
            directed = (float(Ug[tgt].mean()) if tgt.any() else 0.0) > (float(Ug[ctl].mean()) if ctl.any() else 0.0)
        ok = lo > 0 and d_a >= 0 and directed
        return ok, {"scope_d_c": round(d_c, 4), "scope_d_a": round(d_a, 4), "scope_lcb": round(lo, 4),
                    "scope_directed": directed}

    def credit2(self, library, tried):
        """per history type, the library program with the largest robust advantage over the type's incumbent."""
        rows = []
        for f in sorted(set(self.htype)):
            m = (self.htype == f) & self.train
            if m.sum() < 8:
                continue
            s = self.served(f)
            best = None
            for t in library:
                if t == s or (s, t) in tried:
                    continue
                diff = self.U[t] - self.U[s]
                adv = float(diff[m].mean())
                if adv > 0 and (best is None or adv > best[3]):
                    lo = self.lcb(diff, m, self.c.get("lcb_q", 10))
                    if lo > 0:
                        best = (adv * m.sum(), t, f, adv, lo)
            if best:
                rows.append(best)
        return sorted(rows, key=lambda r: -r[0])

    def llm_absorb_scope(self, s, t, f):
        m = self.htype == f
        extra = (f"Program {t} beats the current program robustly (across histories) on {self.scope_text(f)}:\n"
                 f"{json.dumps(self.progs[t])}\nIts results: {self.scores_line(t, 'train')}\n\n"
                 "Questions it answers and the current program misses:\n" + "\n".join(self.contrast(t, s, m, 4)) +
                 "\n\nQuestions of this type that the current program answers and it misses (these must be kept):\n"
                 + "\n".join(self.contrast(s, t, m, 3)))
        task = ("The current program serves these histories. Absorb into it the component of the other program that "
                "explains its advantage on them, keeping what the current program does well. Propose ONE program.")
        return self.propose(s, [], extra=extra, task=task, fallback=False)

    def run_cse2(self):
        n, T, S = self.c["iterations"], self.c.get("teachers_per_iter", 2), self.c.get("structured_per_teacher", 2)
        self.htype, self.htsum = self.history_types()
        print(json.dumps({"htypes": {f: int((self.htype == f).sum()) for f in sorted(set(self.htype))},
                          "summary": self.htsum}), flush=True)
        library = self.evaluate([mp.SEEDS[x] for x in self.c.get("library", list(mp.SEEDS))], "library")
        self.learner = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        self.table, tried, stall = {}, set(), 0
        for it in range(1, n + 1):
            pairs = self.credit2(library, tried)[:T]
            cands = []  # (scope, served, teacher, op, program, origin)
            for _, t, f, adv, lo in pairs:
                s = self.served(f)
                tried.add((s, t))
                cands.append((f, s, t, "route", self.progs[t], "teacher as route"))
                p, how = self.llm_absorb_scope(s, t, f)
                if p is not None:
                    cands.append((f, s, t, "llm-graft", p, how))
                for op, q in self.grafts(self.progs[s], self.progs[t])[:S]:
                    cands.append((f, s, t, op, q, "structured"))
            if not pairs or stall >= 1:
                fs = [f for f in sorted(set(self.htype)) if ((self.htype == f) & self.train).sum() >= 8]
                f = min(fs, key=lambda x: float(self.U[self.served(x)][(self.htype == x) & self.train].mean()))
                s = self.served(f)
                task = (f"Diagnose the failures on {self.scope_text(f)} and propose ONE improved program for them.")
                p, how = self.propose(s, self.failures(s, self.train & (self.htype == f), 6), task=task,
                                      fallback=False)
                if p is not None:
                    cands.append((f, s, None, "reflect", p, how))
            seen, uniq = set(), []
            for c in cands:
                d = mp.prog_id(mp.canon(c[4]))
                if (c[0], d) not in seen and d != c[1]:
                    seen.add((c[0], d))
                    uniq.append(c)
            if not uniq:
                self.record(it, stop="no teacher and no usable reflection")
                break
            got = self.evaluate([c[4] for c in uniq], f"cse2@{it}")
            res = []
            for f, s, t, op, p, how in uniq:
                d = mp.prog_id(mp.canon(p))
                if d not in self.U:
                    continue
                r = {"cand": d, "scope": f, "served": s, "teacher": t, "op": op, "origin": how[:160]}
                if s == self.learner and op != "route":
                    okg, info = self.gates(d, self.learner, t) if t else self.gates_free(d, self.learner)
                    r.update({"global_pass": okg, **info})
                oks, info = self.scoped_gate(d, s, t, f)
                r.update({"scoped_pass": oks, **info})
                res.append(r)
            changed = []
            glob = [r for r in res if r.get("global_pass")]
            if glob:
                self.learner = max(glob, key=lambda r: r["d_train"])["cand"]
                changed.append(("learner", self.learner))
            for f in sorted({r["scope"] for r in res}):
                s = self.served(f)
                ok = []
                for r in res:
                    if r["scope"] == f and r["cand"] != s:
                        passed, info = self.scoped_gate(r["cand"], s, r["teacher"], f)  # re-check vs current incumbent
                        if passed:
                            ok.append((info["scope_d_c"], r["cand"]))
                if ok:
                    self.table[f] = max(ok)[1]
                    changed.append((f, self.table[f]))
            for f in [f for f, t in self.table.items() if t == self.learner]:
                del self.table[f]
            stall = 0 if changed else stall + 1
            library = list(dict.fromkeys(library + got))
            u = self.system()
            self.record(it, learner=self.learner, table=dict(self.table), changed=changed,
                        pairs=[(t, f, round(a, 3), round(l, 3)) for _, t, f, a, l in pairs], candidates=res,
                        sys_train=round(float(self.w(self.train) @ u), 4), sys_val=round(float(self.w(~self.train) @ u), 4))
            if not pairs and not changed and stall >= self.c.get("patience", 2):
                self.record(it, stop="no robust teacher and reflection stalled")
                break
        u = self.system()
        qr = {x: round(float(self.w(m) @ u), 4) for x, m in
              (("all", np.ones(len(self.qids), bool)), ("train", self.train), ("val", ~self.train))}
        out = {"routes": self.table, "routes_describe": {f: mp.describe(self.progs[t]) for f, t in self.table.items()},
               "route_programs": {t: self.progs[t] for t in set(self.table.values())}, "routed_quality_S": qr,
               "feature": "htype", "htypes_file": "htypes.json", "htype_summary": self.htsum}
        json.dump(out, open(f"{self.exp}/routes.json", "w"), indent=1)
        print(json.dumps(out)[:2000], flush=True)
        self.finish(self.learner, "CSE v2: default learner after scoped collective evolution over label-free history "
                                  "types; routes.json maps history types to their incumbents")

    # ---------------------------------------------------------------------------------------------- CSE v3 (ours)
    # Evidence-adaptive collective self-evolution: routing among library programs everywhere, LLM evolution only where
    # the number of independent histories supports it, and admission of every new program by a split-stability gate.
    def complexity(self, d, c=None):
        c = c or self.progs[d]
        if "alt" in c:  # an arbitrated program costs both paths plus the arbiter
            return self.complexity(None, mp.primary(c)) + self.complexity(None, c["alt"]) + 1
        return (len(c["sources"]) + len(c["queries"]) + c["loop"] + (c["reason"] != "none") + c["verify"]
                + sum(s.get("expand", 0) > 0 or s.get("post", "none") != "none" or s.get("filter", "none") != "none"
                      for s in c["sources"]))

    def nhist(self, f):
        return len(set(self.cluster[self.htype == f]))

    def stab_setup(self):
        K = self.c.get("splits", 200)
        self.SPL, self._pi = {}, {}
        for f in sorted(set(self.htype)):
            m = self.htype == f
            ib = np.where(m)[0]
            cl = sorted(set(self.cluster[ib]))
            lst = []
            for k in range(K):
                rng = np.random.default_rng(1000 + k)
                t = np.zeros(len(self.qids), bool)
                if len(cl) >= 4:
                    take = set(rng.permutation(cl)[: len(cl) // 2])
                    t[ib] = [x in take for x in self.cluster[ib]]
                else:
                    t[rng.permutation(ib)[: len(ib) // 2]] = True
                lst.append(t)
            self.SPL[f] = lst

    def pi(self, a, b, f):
        """split stability: fraction of random history splits of the type in which a passes the scoped gate over b
        (cluster-bootstrap LCB_q of a - b > 0 on the credit half, mean a - b >= 0 on the acceptance half)."""
        if self.c.get("gate") == "t":
            return self.tgate(a, b, f)
        if self.c.get("gate") == "plain":
            return 1.0 if self.hstats(a, b, f)[0] > 1e-9 else 0.0
        if self.c.get("gate") == "eb":
            return 1.0 if self.ebpost(b, f).get(a, 0.0) > 1e-9 else 0.0
        if self.c.get("gate") in ("eb_lcb", "pool_lcb"):
            return 1.0 if self.eblcb(b, f).get(a, 0.0) > 1e-9 else 0.0
        key = (a, b, f)
        if key in self._pi:
            return self._pi[key]
        m = self.htype == f
        diff = self.U[a] - self.U[b]
        q, nb = self.c.get("lcb_q", 10), self.c.get("lcb_boot", 300)
        ok = 0
        for k, t in enumerate(self.SPL[f]):
            mk = m & t
            cl, inv = np.unique(self.cluster[mk], return_inverse=True)
            if len(cl) < 2 or diff[m & ~t].mean() < 0:
                continue
            s = np.bincount(inv, weights=diff[mk], minlength=len(cl))
            n = np.bincount(inv, minlength=len(cl)).astype(float)
            idx = np.random.default_rng(5000 + k).integers(0, len(cl), (nb, len(cl)))
            ok += float(np.percentile(s[idx].sum(1) / n[idx].sum(1), q)) > 0
        self._pi[key] = ok / len(self.SPL[f])
        return self._pi[key]

    def hstats(self, a, b, f):
        """history-level (cluster-weighted) mean difference a - b on type f and its standard error."""
        m = self.htype == f
        diff = (self.U[a] - self.U[b])[m]
        cl, inv = np.unique(self.cluster[m], return_inverse=True)
        G = len(cl)
        n = np.bincount(inv).astype(float)
        mu = np.bincount(inv, weights=diff) / n
        w = n / n.sum()
        est = float(w @ mu)
        se = float(np.sqrt(G / (G - 1) * np.sum((w * (mu - est)) ** 2))) if G > 1 else 1.0
        return est, max(se, 1e-3)

    def ebpost(self, ref, f):
        """selection-aware population shrinkage: the gains over ref of all members that have competed for type f
        share a normal prior centred at 0 whose spread is estimated from the whole population (method of moments);
        returns the posterior mean gain of every member. The more noise-only competitors, the smaller the spread and
        the stronger the shrinkage, so the correction grows with the number of programs tried."""
        key = ("eb", ref, f, len(self.progs))
        if key in self._pi:
            return self._pi[key]
        rows = [(p,) + self.hstats(p, ref, f) for p in self.progs if p != ref and p in self.U]
        est = np.array([r[1] for r in rows])
        se2 = np.array([r[2] ** 2 for r in rows])
        tau2 = max(0.0, float(np.mean(est ** 2) - np.mean(se2))) if rows else 0.0
        post = {r[0]: tau2 / (tau2 + v) * e for r, e, v in zip(rows, est, se2)}
        self._pi[key] = post
        self._eb = getattr(self, "_eb", {})
        self._eb[(ref, f)] = {"tau": round(tau2 ** 0.5 * 100, 2), "n": len(rows)}
        return post

    def eblcb(self, ref, f):
        """credible lower bound of the gain over ref under the population prior: posterior mean - z * posterior sd,
        posterior variance tau^2 se^2 / (tau^2 + se^2). Unlike the posterior mean, the bound can change the sign, so a
        gain the size of one or two questions on few histories is not admitted."""
        key = ("eblcb", ref, f, len(self.progs))
        if key in self._pi:
            return self._pi[key]
        z = self.c.get("lcb_z", 1.0)
        rows = [(p,) + self.hstats(p, ref, f) for p in self.progs if p != ref and p in self.U]
        est = np.array([r[1] for r in rows])
        se2 = np.array([r[2] ** 2 for r in rows])
        tau2 = max(0.0, float(np.mean(est ** 2) - np.mean(se2))) if rows else 0.0
        out = {r[0]: tau2 / (tau2 + v) * e - z * float(np.sqrt(tau2 * v / (tau2 + v)))
               for r, e, v in zip(rows, est, se2)}
        self._pi[key] = out
        return out

    def poolpost(self, ref, f):
        """pool_lcb: posterior gain over ref on type f with a cross-type prior: prior mean = the member's
        history-level gain over ref on the other types, spread of the type-specific deviation estimated from the
        population (method of moments). Generalists are judged with the evidence of all types, specialists mostly with
        their own type's."""
        key = ("pool", ref, f, len(self.progs))
        if key in self._pi:
            return self._pi[key]
        others = [h for h in getattr(self, "types_list", []) if h != f]
        rows = []
        for p in self.progs:
            if p == ref or p not in self.U:
                continue
            e, s = self.hstats(p, ref, f)
            mu = float(np.mean([self.hstats(p, ref, h)[0] for h in others])) if others else 0.0
            rows.append((p, e, s, mu))
        d = np.array([r[1] - r[3] for r in rows])
        se2 = np.array([r[2] ** 2 for r in rows])
        t2 = max(0.0, float(np.mean(d ** 2) - np.mean(se2))) if rows else 0.0
        out = {r[0]: r[3] + (t2 / (t2 + v) if t2 > 0 else 0.0) * (r[1] - r[3]) for r, v in zip(rows, se2)}
        self._pi[key] = out
        return out

    def pool_choice(self, cands, ref, f):
        """pool_lcb: the candidate with the largest pooled posterior gain over ref, admitted only if that gain and the
        type's own credible lower bound are both positive; otherwise ref."""
        post, loc = self.poolpost(ref, f), self.eblcb(ref, f)
        c = [d for d in cands if d != ref and d in post]
        if not c:
            return ref
        k = max(c, key=lambda d: post[d])
        return k if post[k] > 1e-9 and loc.get(k, 0.0) > 1e-9 else ref

    def eb_champion(self, cands, default, f):
        """library routing under shrinkage: the member with the largest positive posterior gain over the default
        (gate eb_lcb: the largest positive credible lower bound)."""
        post = self.eblcb(default, f) if self.c.get("gate") == "eb_lcb" else self.ebpost(default, f)
        best = max((d for d in cands if d != default), key=lambda d: post.get(d, 0.0), default=None)
        return best if best is not None and post.get(best, 0.0) > 1e-9 else default

    def competitors(self):
        """programs that have competed for a type so far: every evaluated non-default program and every screened one."""
        return max(1, len(self.progs) - 1 + getattr(self, "screened", 0))

    def tgate(self, a, b, f):
        """selection-aware gate (1.0 = pass): one-sided lower bound of the history-level mean difference a - b on
        the type, t quantile with (histories - 1) degrees of freedom, level alpha divided by the number of programs
        that competed so far (Bonferroni). Calibrated on S by sign-flipping history differences (gate_calib.py)."""
        from scipy import stats
        mm = self.competitors()
        key = (a, b, f, mm)
        if key in self._pi:
            return self._pi[key]
        m = self.htype == f
        diff = (self.U[a] - self.U[b])[m]
        cl, inv = np.unique(self.cluster[m], return_inverse=True)
        G = len(cl)
        if G < 2:
            self._pi[key] = 0.0
            return 0.0
        n = np.bincount(inv).astype(float)
        mu = np.bincount(inv, weights=diff) / n
        w = n / n.sum()
        est = float(w @ mu)
        se = float(np.sqrt(G / (G - 1) * np.sum((w * (mu - est)) ** 2)))
        lcb = est - stats.t.ppf(1 - self.c.get("gate_alpha", 0.1) / mm, G - 1) * se
        self._pi[key] = 1.0 if lcb > 0 else 0.0
        self._lcb = getattr(self, "_lcb", {})
        self._lcb[key] = round(lcb * 100, 2)
        return self._pi[key]

    def best_of(self, cands, f):
        m = self.htype == f
        return max(cands, key=lambda d: (round(float(self.U[d][m].mean()), 6), -self.complexity(d), d in self.LIB))

    def llm_complement(self, s, t, f):
        """LLM-designed absorption of a complementary program into the champion of a type."""
        m = self.htype == f
        extra = (f"Program {t} answers some questions on {self.scope_text(f)} that the current program misses, although "
                 f"the current program is better on them overall:\n{json.dumps(self.progs[t])}\nIts results: "
                 f"{self.scores_line(t, 'train')}\n\nQuestions it answers and the current program misses:\n"
                 + "\n".join(self.contrast(t, s, m, 4)) +
                 "\n\nQuestions of this type that the current program answers and it misses (these must be kept):\n"
                 + "\n".join(self.contrast(s, t, m, 3)))
        task = ("The current program serves these histories. Absorb into it the component of the other program that "
                "explains its wins above, keeping what the current program does well; change as little as needed. "
                "Propose ONE program.")
        return self.propose(s, [], extra=extra, task=task, fallback=False)

    def screen(self, cands, s, f, it):
        """cheap pre-test of candidates on the credit-half questions of the target type (the half the LLM saw);
        candidates below the champion there are dropped, the rest are ranked. Full-S evaluation and admission are
        unchanged; screening calls are counted separately (self.screened)."""
        m = self.gen_mask if f == "gen" else (self.htype == f) & self.train
        sq = [self.qids[i] for i in np.where(m)[0]]
        if not hasattr(self, "sev"):
            self.sev, self.screened = {}, 0
        if f not in self.sev:
            self.sev[f] = mp.ProgEvaluator(self.pool, sq)
        todo = {}
        for c in cands:
            p = mp.canon(c[1])
            todo[mp.prog_id(p)] = p
        scores, _, _ = self.sev[f].evaluate(todo, self.disp, self.judge)
        self.screened += len(todo)
        base = float(self.U[s][m].mean())
        rows = []
        for c in cands:
            d = mp.prog_id(mp.canon(c[1]))
            sc = scores.get(d, {})
            v = float(np.mean([sc[q] for q in sq])) if all(q in sc for q in sq) else -1.0
            rows.append((v, c, d))
        rows.sort(key=lambda r: -r[0])
        if self.c.get("screen_strict"):
            keep = [r[1] for r in rows if r[0] > base + 1e-9]
        else:
            keep = [r[1] for r in rows if r[0] >= base]
        kept_ids = {mp.prog_id(mp.canon(c[1])) for c in keep}
        with open(f"{self.exp}/population.jsonl", "a") as fp:
            for v, c, d in rows:
                prog = mp.canon(c[1])
                fp.write(json.dumps({"iteration": it, "target": f, "champion": s, "champion_screen": round(base, 4),
                                     "id": d, "operator": c[0], "note": str(c[2])[:400] if len(c) > 2 else "",
                                     "config": prog, "describe": mp.describe(prog), "screen": round(v, 4),
                                     "kept": d in kept_ids, "n_screen": len(sq),
                                     "scores": {q: scores.get(d, {}).get(q) for q in sq}}, ensure_ascii=False) + "\n")
        self.record(it, stage="screen", target=f, champion=s, champion_screen=round(base, 4),
                    screened=[(r[2], r[1][0], round(r[0], 4)) for r in rows], kept=len(keep),
                    screened_total=self.screened)
        return keep

    def run_cse4(self):
        """label-free, count-free collective self-evolution: every decision reads history types and the record only.
        Benchmark labels are replaced by the history types everywhere the search reads a group (type-balanced
        objective, credit/acceptance halves stratified by type, failure examples and score lines per type); the number
        of types can be chosen by silhouette; every type may be evolved and the split-stability gate alone decides."""
        self.generic = True
        self.htype, self.htsum = self.history_types()
        Q = [self.pool.questions[q] for q in self.qids]
        self.bench = self.htype.copy()
        self.group_label = "history type"
        self.cluster = np.array([str(q.get("cluster", q["history"])) for q in Q])
        self.train = self.split(self.c.get("split_seed", 0))
        self.run_cse3()

    def run_cse3(self):
        thr, budget = self.c.get("stability", 0.5), self.c.get("budget", 31)
        per_it, nmin = self.c.get("cands_per_iter", 3), self.c.get("min_histories", 16)
        generic = getattr(self, "generic", False)
        if not generic:
            self.htype, self.htsum = self.history_types()
        types = sorted(set(self.htype))
        if getattr(self, "k_choice", None):
            self.record(0, stage="types", **self.k_choice)
        print(json.dumps({"htypes": {f: [int((self.htype == f).sum()), self.nhist(f)] for f in types},
                          "summary": self.htsum}), flush=True)
        self.LIB = library = self.evaluate([mp.SEEDS[x] for x in self.c.get("library", list(mp.SEEDS))], "library")
        self.learner = default = self.evaluate([mp.SEEDS[self.c.get("init", "rag_hybrid")]], "seed")[0]
        self.stab_setup()
        bestlib = {f: self.best_of(library, f) for f in types}
        # (1) collective routing among library programs
        self.table = {}
        self.types_list = list(types)
        for f in types:
            if self.c.get("lib_gate") == "plain":
                ch = self.best_of([l for l in library if l != default and self.hstats(l, default, f)[0] > 1e-9]
                                  + [default], f)
            elif self.c.get("gate") == "pool_lcb":
                ch = self.pool_choice(library, default, f)
            elif self.c.get("gate") in ("eb", "eb_lcb"):
                ch = self.eb_champion(library, default, f)
            else:
                adm = [l for l in library if l != default and self.pi(l, default, f) > thr]
                ch = self.best_of(adm + [default], f)
            if ch != default:
                self.table[f] = ch
        self.record(0, stage="routing", table=dict(self.table), best_library=bestlib,
                    admissible={f: {l: self.pi(l, default, f) for l in library if l != default
                                    and self.pi(l, default, f) > thr} for f in types})
        # (2) evolution where the evidence suffices, (3) collective admission
        eligible = types if generic else [f for f in types if self.nhist(f) >= nmin]
        chosen, tried, stall, it = collections.Counter(), set(), 0, 0
        dry = collections.Counter()
        if self.c.get("generalist"):
            self.gen = max(self.progs, key=lambda d: (round(self.balanced(d), 6), -self.complexity(d)))
            eligible = list(eligible) + ["gen"]
            grng = np.random.default_rng(self.c.get("split_seed", 0) + 77)
            self.gen_mask = np.zeros(len(self.qids), bool)
            for f in types:
                ib = np.where((self.htype == f) & self.train)[0]
                self.gen_mask[grng.permutation(ib)[: self.c.get("gen_screen_per_type", 30)]] = True
            self.record(0, stage="generalist", gen=self.gen, balanced=round(self.balanced(self.gen), 4))

        def verifiable(x):  # v2: shrinkage factor of gains over the niche elite in the current population
            ref = self.served(x)
            rows = [self.hstats(p, ref, x) for p in self.progs if p != ref and p in self.U]
            if not rows:
                return 1.0
            est = np.array([r[0] for r in rows])
            se2 = np.array([r[1] ** 2 for r in rows])
            tau2 = max(0.0, float(np.mean(est ** 2) - np.mean(se2)))
            return max(0.05, tau2 / (tau2 + float(np.median(se2))))

        def gap(x):  # headroom of the type-balanced objective, discounted by the rounds the type already received
            g = 1 - float(self.U[self.served(x)][self.htype == x].mean())
            if self.c.get("alloc") == "verifiable":
                g *= verifiable(x)
            return (g if generic else self.nhist(x) * g) / (1 + chosen[x])
        max_rounds = self.c.get("max_rounds", 10 ** 6)
        while eligible and len(self.progs) < budget and it < max_rounds:
            it += 1
            if self.c.get("alloc") == "verifiable":
                self.record(it, stage="alloc", gap={x: round(gap(x), 4) for x in eligible},
                            verifiable={x: round(verifiable(x), 3) for x in eligible})
            if self.c.get("alloc") == "headroom":
                R = self.c.get("exhaust_rounds", 2)
                if all(dry[x] >= R for x in eligible):
                    self.record(it, stage="alloc_reset", dry=dict(dry))
                    dry.clear()
                pr = {x: self.priority(x, types) for x in eligible}
                score = {x: (pr[x][2] / (1 + chosen[x]) if dry[x] < R else -1.0) for x in eligible}
                f = max(eligible, key=lambda x: score[x])
                self.record(it, stage="alloc", target=f,
                            prio={x: {"H2": round(100 * pr[x][0], 2), "se": round(100 * pr[x][1], 2),
                                      "D": round(pr[x][2], 3), "score": round(score[x], 3), "dry": dry[x],
                                      "chosen": chosen[x]} for x in eligible})
            else:
                f = max(eligible, key=gap)
            chosen[f] += 1
            s = self.served(f)
            m = np.ones(len(self.qids), bool) if f == "gen" else self.htype == f
            cands = []
            nscreen = self.c.get("screen", 0)
            reps = 2 if nscreen else 1  # with screening: two proposals per channel, the screen keeps the best
            # reflect_reps (user 2026-12-01): reflective proposals per generation; default = reps (unchanged)
            for _ in range(int(self.c.get("reflect_reps", reps))):
                p, how = self.propose(s, self.failures(s, self.train & m, 6), fallback=False,
                                      task=f"Diagnose the failures on {self.scope_text(f)} and propose ONE improved "
                                           "program for them.")
                if p is not None:
                    cands.append(("reflect", p, how))
            mt = m & self.train
            pool = [d for d in self.progs if d != s and (s, d) not in tried]
            partners = sorted(pool, key=lambda d: (int(((self.U[d] >= 0.5) & (self.U[s] < 0.5) & mt).sum()),
                                                   float(self.U[d][m].mean())), reverse=True)[:reps]
            if self.c.get("no_crossover"):  # ablation (user 2026-11-23): reflective mutation only, no absorption
                partners = []
            for t in partners:
                tried.add((s, t))
                p, how = self.llm_complement(s, t, f)
                if p is not None:
                    cands.append(("llm-graft", p, how))
                for op, q in self.grafts(self.progs[s], self.progs[t]):
                    if mp.prog_id(q) not in self.U:
                        cands.append((op, q, f"structured({t})"))
                        break
            if self.c.get("arbitrate"):
                # hard absorption by arbitration: the champion keeps its path and gains the path of the program that
                # best complements it on the credit half of the type (largest pair oracle), with an arbiter call
                base = mp.primary(self.progs[s])
                comp = sorted((d for d in self.progs if mp.primary(self.progs[d]) != base),
                              key=lambda d: float(np.maximum(self.U[s], self.U[d])[mt].mean()), reverse=True)
                for t in comp[:reps]:
                    cands.append(("arbitrate", {**base, "alt": mp.primary(self.progs[t])}, f"arbitrate({s}|{t})"))
            seen, uniq = set(), []
            for c in cands:
                d = mp.prog_id(mp.canon(c[1]))
                if d not in seen and d not in self.U:
                    seen.add(d)
                    uniq.append(c)
            if nscreen and uniq:
                uniq = self.screen(uniq, s, f, it)
            uniq = uniq[: min(per_it, budget - len(self.progs))]
            if not uniq:
                stall += 1
                dry[f] += 1
                self.record(it, target=f, stop_reason="no usable candidate", stall=stall)
                if stall >= self.c.get("patience", 3):
                    break
                continue
            got = self.evaluate([c[1] for c in uniq], f"{'cse4' if generic else 'cse3'}@{it}[{f}]")
            res, changed = [], []
            if self.c.get("gate") == "pool_lcb":
                if not hasattr(self, "table0"):
                    self.table0 = dict(self.table)
                evo = [p for p in self.progs if p not in library and p != default and p in self.U]
                for f2 in types:
                    ref = self.table0.get(f2, default)
                    new = self.pool_choice(evo, ref, f2)
                    old = self.served(f2)
                    res.append({"scope": f2, "ref": ref, "chosen": new,
                                "pooled": round(self.poolpost(ref, f2).get(new, 0.0), 4) if new != ref else None,
                                "local_lcb": round(self.eblcb(ref, f2).get(new, 0.0), 4) if new != ref else None})
                    if new != old:
                        if new == default:
                            self.table.pop(f2, None)
                        else:
                            self.table[f2] = new
                        changed.append((f2, new))
                types_adm = []
            else:
                types_adm = types
            for f2 in types_adm:
                ch = self.served(f2)
                adm = []
                for e in got:
                    r = {"cand": e, "scope": f2, "pi_champion": self.pi(e, ch, f2) if e != ch else None,
                         "pi_best_library": self.pi(e, bestlib[f2], f2) if e != bestlib[f2] else None,
                         "d_S": round(float((self.U[e] - self.U[ch])[self.htype == f2].mean()), 4)}
                    r["admit"] = bool(e != ch and r["pi_champion"] > thr and
                                      (r["pi_best_library"] is None or r["pi_best_library"] > thr))
                    if r["admit"]:
                        adm.append(e)
                    if f2 == f or r["admit"]:
                        res.append(r)
                new = self.best_of(adm + [ch], f2)
                if new != ch:
                    self.table[f2] = new
                    changed.append((f2, new))
            if self.c.get("generalist"):
                g = max(self.progs, key=lambda d: (round(self.balanced(d), 6), -self.complexity(d)))
                if g != self.gen:
                    changed.append(("gen", g))
                    self.gen = g
            dry[f] = 0 if changed else dry[f] + 1
            stall = 0 if changed else stall + 1
            u = self.system()
            self.record(it, target=f, champion=s, candidates=[(c[0], c[2][:160]) for c in uniq], admission=res,
                        changed=changed, table=dict(self.table), evaluated=len(self.progs),
                        sys_S=round(float(self.w(np.ones(len(self.qids), bool)) @ u), 4))
            if stall >= self.c.get("patience", 3):
                self.record(it, stop="no admission in patience rounds")
                break
        u = self.system()
        qr = {x: round(float(self.w(mm) @ u), 4) for x, mm in
              (("all", np.ones(len(self.qids), bool)), ("train", self.train), ("val", ~self.train))}
        out = {"routes": self.table, "routes_describe": {f: mp.describe(self.progs[t]) for f, t in self.table.items()},
               "route_programs": {t: self.progs[t] for t in set(self.table.values())}, "routed_quality_S": qr,
               "feature": "htype", "htypes_file": "htypes.json", "htype_summary": self.htsum,
               "eligible_for_evolution": eligible, "budget": budget,
               "generalist": getattr(self, "gen", None)}
        json.dump(out, open(f"{self.exp}/routes.json", "w"), indent=1)
        print(json.dumps(out)[:2000], flush=True)
        self.finish(self.learner, ("CSE v4 (label-free, count-free)" if generic else "CSE v3") +
                    ": default P0; routes.json maps label-free history types to champions chosen by split stability "
                    "(collective routing, evolution, collective admission)")


def main():
    s = Search(sys.argv[1])
    getattr(s, "run_" + s.c["algo"])()


if __name__ == "__main__":
    main()
