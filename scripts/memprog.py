"""MemProg: open mechanism layer over cached stores and tools (design: MEMPROG_DESIGN.zh-CN.md).

A mechanism is a JSON program:
  {"sources": [{store, unit, window, index, share, filter, post, expand}, ...1-3],
   "queries": subset of QUERY_TOOLS, "time", "order", "budget", "loop", "policy", "reason", "verify"}
Build layer (shared, content-addressed): raw / user / facts / timeline (cached LLM products) plus two stores
derived from them with NO new LLM calls: session cards and entity cards.
Query tools (one cached call per question, program-independent): decompose, hop (memspace caches), hyde, time.
Program-dependent calls (cached by prompt): loop (agentic search rounds) and verify (draft check).
Programs expressible in the memspace gene space are built by memspace itself, so their prompts (and every cached
reader / judge result) are byte-identical to earlier experiments.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 2026-11-28: CPU oversubscription
    os.environ.setdefault(_v, os.environ.get("MEMPROG_BLAS_THREADS", "2"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memspace as ms  # noqa: E402
from crossing_lib import chat_ids, h, pack, render_chunk, render_turn, rrf  # noqa: E402

# ================================================================================================ program space
STORES = ["raw", "user", "facts", "timeline", "session", "entity", "none"]
UNITS = ["chunk", "turn"]
INDEXES = ["bm25", "dense", "rrf", "recent", "first", "ppr"]
FILTERS = ["none", "time"]
POSTS = ["none", "latest", "recency", "spread", "recency+spread"]
QUERY_TOOLS = ["decompose", "hop", "hyde"]
SHARES = [round(0.05 * i, 2) for i in range(1, 20)]
SRC_DEFAULT = {"store": "raw", "unit": "chunk", "window": 0, "index": "rrf", "share": 1.0, "filter": "none",
               "post": "none", "expand": 0}
PROG_DEFAULT = {"sources": [SRC_DEFAULT], "queries": [], "time": "dated", "order": "chronological", "budget": 8192,
                "loop": 0, "policy": "standard", "reason": "none", "verify": 0}
SCALARS = {"time": ["none", "dated"], "order": ["relevance", "chronological"], "budget": [4096, 8192, 16384],
           "loop": [0, 1, 2], "policy": list(ms.ABSTAIN), "reason": list(ms.REASON), "verify": [0, 1]}
LABEL = {**ms.LABEL, "session": "Session overviews", "entity": "Notes by person, place or thing", "none": "No memory"}
MAX_SOURCES = 3


def _pick(vals, v, name):
    x = next((a for a in vals if str(a) == str(v)), None)
    if x is None:
        raise ValueError(f"{name}={v!r}")
    return x


def canon_source(s):
    c = {**SRC_DEFAULT, **(s or {})}
    c = {k: c[k] for k in SRC_DEFAULT}
    c["store"] = _pick(STORES, c["store"], "store")
    c["unit"] = _pick(UNITS, c["unit"], "unit")
    c["window"] = _pick([0, 1], c["window"], "window")
    c["index"] = _pick(INDEXES, c["index"], "index")
    c["filter"] = _pick(FILTERS, c["filter"], "filter")
    c["post"] = _pick(POSTS, c["post"], "post")
    c["expand"] = _pick([0, 1], c["expand"], "expand")
    c["share"] = float(c["share"])
    if c["store"] == "none":  # no-memory baseline
        return {**SRC_DEFAULT, "store": "none", "share": c["share"]}
    if c["store"] != "raw":
        c["unit"] = "chunk"
    if not (c["store"] == "raw" and c["unit"] == "turn"):
        c["window"] = 0
    if c["store"] == "raw" and c["unit"] == "turn" and c["index"] not in ("bm25", "recent"):
        c["index"] = "bm25"  # single turns have no dense vectors
    if c["index"] == "ppr" and c["store"] != "facts":
        c["index"] = "rrf"
    if c["post"] == "latest" and c["store"] != "facts":
        c["post"] = "none"
    if c["expand"] and not (c["store"] == "facts" or (c["store"] == "raw" and c["unit"] == "chunk")):
        c["expand"] = 0
    if c["filter"] == "time" and c["index"] in ("recent", "first"):
        c["filter"] = "none"  # recency order already
    return c


def _shares(srcs):
    tot = sum(max(0.0, s["share"]) for s in srcs) or float(len(srcs))
    raw = [max(0.0, s["share"]) / tot if tot else 1 / len(srcs) for s in srcs]
    if len(srcs) == 1:
        return [1.0]
    out = [min(SHARES, key=lambda v: abs(v - r)) for r in raw[:-1]]
    rest = round(1 - sum(out), 2)
    if rest < 0.05:  # keep every section >= 5%
        out = [round(1 / len(srcs), 2)] * (len(srcs) - 1)
        rest = round(1 - sum(out), 2)
    return out + [rest]


def canon(prog):
    p = {**PROG_DEFAULT, **(prog or {})}
    srcs, seen = [], set()
    for s in (p["sources"] or [SRC_DEFAULT])[:MAX_SOURCES]:
        c = canon_source(s)
        key = json.dumps({k: v for k, v in c.items() if k != "share"}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        srcs.append(c)
    for c, sh in zip(srcs, _shares(srcs)):
        c["share"] = sh
    out = {"sources": srcs, "queries": sorted({_pick(QUERY_TOOLS, x, "query") for x in p["queries"] or []})}
    for k, vals in SCALARS.items():
        out[k] = _pick(vals, p[k], k)
    if p.get("alt"):  # second retrieval path + answer arbitration (key absent otherwise: ids of older programs kept)
        alt = canon(primary(p["alt"]))
        if alt != out:
            out["alt"] = alt
    return out


def primary(p):
    """the program without its arbitrated second path."""
    return {k: v for k, v in (p or {}).items() if k != "alt"}


def norm_answer(t):
    return " ".join(re.findall(r"[a-z0-9]+", str(t).lower()))


def prog_id(prog):
    return "p" + h("memprog", json.dumps(canon(prog), sort_keys=True))[:11]


def as_ms_cfg(prog):
    """the memspace cfg that builds the same prompt, or None (then memprog builds it)."""
    p = canon(prog)
    S = p["sources"]
    if "alt" in p or p["loop"] or p["verify"] or "hyde" in p["queries"] or len(S) > 2:
        return None
    if any(s["store"] not in ms.GENES["store"] or s["index"] not in ms.GENES["index"] or s["filter"] != "none" or
           s["expand"] or s["post"] == "latest" for s in S):
        return None
    if len({s["post"] for s in S}) != 1:
        return None
    turn = [s["store"] == "raw" and s["unit"] == "turn" for s in S]   # memspace ranks raw turns by bm25 always
    idx = {s["index"] for s, t in zip(S, turn) if not t}
    if len(idx) > 1:
        return None
    raw = [s for s in S if s["store"] == "raw"]
    a = S[0]
    cfg = {"store": a["store"], "granularity": raw[0]["unit"] if raw else "chunk",
           "window": raw[0]["window"] if raw else 0, "index": idx.pop() if idx else "bm25",
           "time": p["time"], "order": p["order"], "budget": p["budget"],
           "query_plan": "decompose" if "decompose" in p["queries"] else "none",
           "abstain": p["policy"], "hops": int("hop" in p["queries"]), "reason": p["reason"],
           "recency": "boost" if "recency" in a["post"] else "none",
           "spread": "sessions" if "spread" in a["post"] else "none"}
    if len(S) == 2:
        b = S[1]
        if b["store"] not in ms.GENES["second"] or a["share"] not in ms.GENES["mix"] or b["store"] == a["store"]:
            return None
        cfg["second"], cfg["mix"] = b["store"], a["share"]
    try:
        c = ms.canon(cfg)
    except ValueError:
        return None
    if c["store"] != a["store"] or c["second"] != (S[1]["store"] if len(S) == 2 else "none") or \
            (c["index"] != cfg["index"] and not all(turn)):
        return None
    return c


def describe(prog):
    p = canon(prog)
    parts = []
    for s in p["sources"]:
        t = f"{s['store']}" + (f"/{s['unit']}" if s["store"] == "raw" else "") + f"/{s['index']}"
        t += "".join(f"+{x}" for x in (s["filter"] if s["filter"] != "none" else None,
                                        s["post"] if s["post"] != "none" else None,
                                        "expand" if s["expand"] else None, "win1" if s["window"] else None) if x)
        parts.append(f"{t}@{s['share']}")
    extra = [f"q:{'+'.join(p['queries'])}"] if p["queries"] else []
    extra += [f"loop{p['loop']}"] if p["loop"] else []
    extra += [f"reason:{p['reason']}"] if p["reason"] != "none" else []
    extra += ["verify"] if p["verify"] else []
    extra += [p["policy"]] if p["policy"] != "standard" else []
    out = " | ".join(parts) + f" ({p['budget']}, {p['time']}, {p['order']})" + (" " + " ".join(extra) if extra else "")
    return out + (f" || arbitrate with: {describe(p['alt'])}" if "alt" in p else "")


def src(store="raw", **kw):
    return {"store": store, **kw}


# classic memory methods as seed programs (sources are approximations built from the shared stores)
SEEDS = {
    "rag_hybrid": {"sources": [src()]},                                                       # = P0 (bd5c2eba0c77)
    "rag_bm25_turn": {"sources": [src(unit="turn", window=1, index="bm25")], "time": "none", "order": "relevance"},
    "rag_dense": {"sources": [src(index="dense")], "time": "none"},
    "recent_ctx": {"sources": [src(index="recent")], "budget": 16384},                        # long context, latest 16k
    "mem0": {"sources": [src("facts", post="latest")]},
    "amem": {"sources": [src("facts", expand=1, share=0.6), src("entity", share=0.4)]},
    "zep": {"sources": [src("entity", share=0.5), src("facts", filter="time", post="latest", share=0.5)]},
    "hipporag": {"sources": [src("facts", index="ppr")]},
    "raptor": {"sources": [src("session", index="dense", share=0.3), src(share=0.7)]},
    "readagent": {"sources": [src("session", share=0.4), src(share=0.6)], "loop": 1},
    "memgpt": {"sources": [src("facts", index="recent", share=0.25), src(share=0.75)], "loop": 2},
    "lme_recipe": {"sources": [src(filter="time", share=0.6), src("facts", filter="time", share=0.4)],
                   "reason": "chrono"},
    "react_search": {"sources": [src()], "loop": 2, "reason": "enumerate"},
    "cove": {"sources": [src()], "verify": 1},
    "hyde": {"sources": [src()], "queries": ["hyde"]},
    "hop_enum": {"sources": [src()], "queries": ["hop"], "reason": "enumerate"},              # Absorb core
    # reference baselines
    "no_memory": {"sources": [src("none")]},
    "first_ctx": {"sources": [src(index="first")], "budget": 16384},  # naive input-order truncation (M* seed-like)
}
# combinations of classic mechanisms (2026-11-13): each pairs a mechanism with the strongest answer procedure
COMBOS = {
    "hop_enum_facts": {"sources": [src(share=0.75), src("facts", share=0.25)], "queries": ["hop"], "reason": "enumerate"},
    "hop_enum_16k": {"sources": [src()], "queries": ["hop"], "reason": "enumerate", "budget": 16384},
    "hyde_hop_enum": {"sources": [src()], "queries": ["hop", "hyde"], "reason": "enumerate"},
    "raptor_enum": {"sources": [src("session", index="dense", share=0.3), src(share=0.7)], "reason": "enumerate"},
    "readagent_enum": {"sources": [src("session", share=0.4), src(share=0.6)], "loop": 1, "reason": "enumerate"},
    "react_facts_enum": {"sources": [src(share=0.75), src("facts", share=0.25)], "loop": 2, "reason": "enumerate"},
    "hipporag_raw": {"sources": [src("facts", index="ppr", share=0.5), src(share=0.5)]},
    "mem0_raw_enum": {"sources": [src("facts", post="latest", share=0.5), src(share=0.5)], "reason": "enumerate"},
    "zep_raw_chrono": {"sources": [src("entity", share=0.3), src(share=0.7)], "reason": "chrono"},
    "lme_enum": {"sources": [src(filter="time", share=0.6), src("facts", filter="time", share=0.4)], "reason": "enumerate"},
    "three_way_enum": {"sources": [src(share=0.5), src("facts", share=0.25), src("session", share=0.25)],
                       "queries": ["hop"], "reason": "enumerate"},
    "cove_hop_enum": {"sources": [src()], "queries": ["hop"], "reason": "enumerate", "verify": 1},
    "expand_enum": {"sources": [src(expand=1)], "queries": ["hop"], "reason": "enumerate"},
    "user_raw_enum": {"sources": [src(share=0.75), src("user", share=0.25)], "queries": ["hop"], "reason": "enumerate"},
}

# ================================================================================================ tools (prompts)
HYDE = ("Question about past conversations with a user: {question}\n\nWrite one short sentence that a past "
        "conversation record answering this question might contain (invent plausible specifics). Output only the "
        "sentence.")
TSCOPE = ("Current date: {qdate}\nQuestion: {question}\n\nIf answering requires records from a specific period (for "
          "example 'last week', 'in March', 'two months ago', 'the first week of June'), output that period as "
          "'YYYY-MM-DD to YYYY-MM-DD'. If the question does not restrict the period, output NONE. Output only the "
          "period or NONE.")
LOOP = ("Below are memory records retrieved for a question about past conversations with a user (or documents the "
        "user shared).\n\n<memory>\n{memory}\n</memory>\n\nCurrent date: {qdate}\nQuestion: {question}\n\nRetrieval "
        "often misses records: further occurrences of the same kind of item or event, a later update of something, or a "
        "fact about a person, place, item or event named above. Write at most 2 short search queries that would find "
        "such missing records, using the specific names, events or dates involved. One query per line, no numbering, no "
        "explanations. Output DONE only if the records above certainly contain everything needed.")
VERIFY = ("\n\nA draft answer to this question was:\n{draft}\n\nCheck the draft against the memory records above: "
          "confirm every date, number, name and count it relies on, and look for records it missed or that were "
          "updated later. Then end with one line of the form 'Final answer: <the corrected or confirmed answer>'.")
ARB = ("Two retrieval strategies gathered memory records about past conversations with a user (or documents the user "
       "shared) for the same question, and each produced a candidate answer.\n\n<memory strategy=\"1\">\n{m1}\n</memory>"
       "\n\n<memory strategy=\"2\">\n{m2}\n</memory>\n\nCurrent date: {qdate}\nQuestion: {question}\n\nCandidate answer 1: "
       "{a1}\nCandidate answer 2: {a2}\n\nThe candidates disagree. Check each against the records of both strategies: "
       "which records support it, whether a needed record is missing, outdated or misread, and whether every date, "
       "number, name and count is right. A candidate that says the information is unavailable is wrong if either set "
       "of records contains it. Then end with one line of the form 'Final answer: <the best-supported answer>' (one of "
       "the candidates or a corrected answer).")
ARB_BUDGET = 16384  # both paths' memories together; each path keeps its share of its own budget
HYDE_MT, TSCOPE_MT, LOOP_MT, VERIFY_MT = 48, 24, 64, 768
LOOP_BUDGET = 6144
SESSION_CARD_TOK, ENTITY_CARD_FACTS = 600, 15
LATEST_SIM, LATEST_TOP = 0.85, 300
PPR_ALPHA, PPR_ITERS, PPR_SEEDS = 0.5, 20, 20

# ================================================================================================ entities / dates
_MONTHS = ("january february march april may june july august september october november december jan feb mar apr jun "
           "jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday").split()
_STOP = set(_MONTHS) | set("the a an user assistant update i he she they we it this that his her their its my our "
                           "on in at of for to and or but if as by with from after before during since when".split())
_CAP = re.compile(r"\b[A-Z][\w'&\-]*(?:\s+(?:of|the|de|la|von|van|and|&)\s+[A-Z][\w'&\-]*|\s+[A-Z][\w'&\-]*)*")


def entities(text):
    """{normalised name: surface form} of the capitalised names in a fact (rule-based, no model calls)."""
    out = {}
    for m in _CAP.finditer(text):
        words = m.group(0).split()
        while words and words[0].lower() in _STOP:
            words = words[1:]
        disp = re.sub(r"['’]s$", "", " ".join(words)).strip(" '-&’")
        name = disp.lower()
        if len(name) >= 3 and name not in _STOP and not name.isdigit():
            out.setdefault(name, disp)
    return out


_dcache = {}
_YEAR = re.compile(r"\b(1[5-9]|20)\d\d\b")


def parse_date(s):
    if s not in _dcache:
        d = None
        if s and _YEAR.search(s):
            try:
                import dateutil.parser
                d = dateutil.parser.parse(re.sub(r"\(\w+\)", " ", s), fuzzy=True, default=dt.datetime(2000, 1, 1)).date()
            except (ValueError, OverflowError):
                d = None
        _dcache[s] = d
    return _dcache[s]


def parse_range(text):
    ds = re.findall(r"\d{4}-\d{2}-\d{2}", text or "")
    if len(ds) < 1 or "none" in (text or "").lower()[:6]:
        return None
    try:
        a = dt.date.fromisoformat(ds[0])
        b = dt.date.fromisoformat(ds[-1])
    except ValueError:
        return None
    if b < a:
        a, b = b, a
    return a - dt.timedelta(days=1), b + dt.timedelta(days=1)


# ================================================================================================ history index
class PIndex(ms.HIndex):
    """memspace history index + derived stores (session cards, entity cards) + fact graph."""

    def __init__(self, pool, hid):
        super().__init__(pool, hid, True)
        self._ents, self._ecards, self._scards = None, {}, None

    # ---- session cards: one per session (date, its topic lines, its facts); vector = mean of member vectors
    def sessions(self):
        if self._scards is None:
            by = collections.OrderedDict()
            for u in self.T:
                by.setdefault(u["s"], {"s": u["s"], "date": u["date"], "topics": [], "facts": []})
            for e in self.L:
                by[e["s"]]["topics"].append(e["text"])
            for k, f in enumerate(self.F):
                by[f["s"]]["facts"].append(k)
            self._scards = list(by.values())
        return self._scards

    def fact_ents(self):
        if self._ents is None:
            self._ents = [entities(f["text"]) for f in self.F]
        return self._ents

    def entity_cards(self, cut):
        """entities over admissible facts only (cards depend on the question's cutoff: no future leakage)."""
        if cut not in self._ecards:
            adm = [k for k, f in enumerate(self.F) if f["s"] <= cut]
            by = collections.defaultdict(list)
            for k in adm:
                for e in self.fact_ents()[k]:
                    by[e].append(k)
            cap = max(25, int(0.1 * len(adm)))
            self._ecards[cut] = [{"name": e, "display": self.fact_ents()[ks[0]][e], "facts": ks}
                                 for e, ks in sorted(by.items()) if len(ks) <= cap]
        return self._ecards[cut]

    def texts(self, unit):
        if unit == "session":
            if unit not in self._t:
                self._t[unit] = [(c["date"] + ": " + " ".join(c["topics"] + [self.F[k]["text"] for k in c["facts"]]))[:6000]
                                 for c in self.sessions()]
            return self._t[unit]
        if unit.startswith("entity@"):
            if unit not in self._t:
                cards = self.entity_cards(int(unit.split("@")[1]))
                self._t[unit] = [(c["name"] + ": " + " ".join(self.F[k]["text"] for k in c["facts"]))[:4000] for c in cards]
            return self._t[unit]
        return super().texts(unit)

    def vec(self, unit):
        if unit == "session" or unit.startswith("entity@"):
            if unit not in self._v:
                fv = super().vec("facts") if self.F else np.zeros((0, 1024), np.float32)
                tv = super().vec("timeline") if self.L else np.zeros((0, 1024), np.float32)
                tpos = collections.defaultdict(list)
                for i, e in enumerate(self.L):
                    tpos[e["s"]].append(i)
                rows = []
                if unit == "session":
                    for c in self.sessions():
                        m = [fv[k] for k in c["facts"]] + [tv[i] for i in tpos[c["s"]]]
                        rows.append(np.mean(m, 0) if m else np.zeros(1024, np.float32))
                else:
                    for c in self.entity_cards(int(unit.split("@")[1])):
                        rows.append(np.mean([fv[k] for k in c["facts"]], 0))
                V = np.array(rows, np.float32).reshape(-1, 1024)
                n = np.linalg.norm(V, axis=1, keepdims=True)
                self._v[unit] = V / np.maximum(n, 1e-6)
            return self._v[unit]
        return super().vec(unit)


# ================================================================================================ ranking
class Builder:
    """evidence and prompts for programs. qside: per-question tool outputs; loopq: per (program, qid) loop queries."""

    def __init__(self, pool, rk, tk):
        self.pool, self.rk, self.tk = pool, rk, tk
        self.subs, self.hops, self.hyde, self.trange = {}, {}, {}, {}
        self.loopq = {}
        self.force_own = False  # tests: build memspace-expressible programs with memprog's own builder

    def queries(self, p, pid, q):
        qid = q["qid"]
        out = [q["question"]]
        if "decompose" in p["queries"]:
            out += self.subs.get(qid, [])
        if "hop" in p["queries"]:
            out += self.hops.get(qid, [])
        if "hyde" in p["queries"] and self.hyde.get(qid):
            out.append(self.hyde[qid])
        return out + self.loopq.get((pid, qid), [])

    def ppr(self, hx, q, queries, adm):
        base = self.rk.get(hx, q, queries, "facts", "rrf", lambda k: hx.F[k]["s"] <= q["cutoff"])
        if not adm:
            return base
        idx = {k: i for i, k in enumerate(adm)}
        ents = sorted({e for k in adm for e in hx.fact_ents()[k]})
        eidx = {e: j for j, e in enumerate(ents)}
        M = np.zeros((len(adm), len(ents)), np.float32)
        for k in adm:
            for e in hx.fact_ents()[k]:
                M[idx[k], eidx[e]] = 1
        p0 = np.zeros(len(adm), np.float32)
        for r, k in enumerate(base[:PPR_SEEDS]):
            p0[idx[k]] += 1.0 / (r + 1)
        ql = q["question"].lower()
        for e, j in eidx.items():
            if e in ql:
                p0 += M[:, j] / max(1.0, M[:, j].sum())
        if p0.sum() == 0:
            return base
        p0 /= p0.sum()
        df, de = M.sum(1), M.sum(0)
        x = p0.copy()
        for _ in range(PPR_ITERS):
            y = M.T @ (x / np.maximum(df, 1))           # fact -> entity
            walk = M @ (y / np.maximum(de, 1))           # entity -> fact
            dangling = float(x[df == 0].sum())
            x = (1 - PPR_ALPHA) * p0 + PPR_ALPHA * (walk + dangling * p0)
        pos = {k: r for r, k in enumerate(base)}
        return sorted(adm, key=lambda k: (-round(float(x[idx[k]]), 9), pos.get(k, 10 ** 9)))

    def rank(self, hx, q, queries, s, unit, ok, sess):
        n = len(hx.texts(unit))
        if s["index"] == "recent":
            ranked = sorted((i for i in range(n) if ok(i)), key=lambda i: (-sess(i), -i))
        elif s["index"] == "first":  # naive: history in input order, truncated by the budget
            ranked = sorted((i for i in range(n) if ok(i)), key=lambda i: (sess(i), i))
        elif s["index"] == "ppr":
            ranked = self.ppr(hx, q, queries, [k for k in range(n) if ok(k)])
        else:
            ranked = self.rk.get(hx, q, queries, unit, s["index"], ok)
        if s["filter"] == "time" and self.trange.get(q["qid"]):
            a, b = self.trange[q["qid"]]

            def inside(i):
                d = parse_date(self._date(hx, unit, i))
                return d is not None and a <= d <= b
            ranked = [i for i in ranked if inside(i)] + [i for i in ranked if not inside(i)]
        if s["post"] == "latest" and unit == "facts":
            top = ranked[:LATEST_TOP]
            V = hx.vec("facts")[top] if top else None
            drop = set()
            if top:
                S = V @ V.T
                for x, k in enumerate(top):
                    for y, j in enumerate(top):
                        if j != k and S[x, y] >= LATEST_SIM and (hx.F[j]["s"], j) > (hx.F[k]["s"], k):
                            drop.add(k)
                            break
            ranked = [k for k in top if k not in drop] + list(ranked[LATEST_TOP:])
        cfg = {"recency": "boost" if "recency" in s["post"] else "none",
               "spread": "sessions" if "spread" in s["post"] else "none"}
        ranked = ms.adjust(ranked, sess, cfg, ms.SPREAD_CAP_CHUNK if unit == "chunk" else ms.SPREAD_CAP)
        if s["expand"]:
            out, seen = [], set()
            for i in ranked:
                for j in (i, i + 1, i - 1):
                    if 0 <= j < n and j not in seen and ok(j) and sess(j) == sess(i):
                        seen.add(j)
                        out.append(j)
            ranked = out
        return ranked

    def _date(self, hx, unit, i):
        if unit == "chunk":
            return hx.T[hx.C[i][0]]["date"]
        if unit == "turn":
            return hx.T[i]["date"]
        if unit == "user":
            return hx.T[hx.U[i]]["date"]
        if unit == "facts":
            return hx.F[i]["date"]
        if unit == "timeline":
            return hx.L[i]["date"]
        if unit == "session":
            return hx.sessions()[i]["date"]
        return ""

    def context(self, hx, q, queries, s, p, budget):
        T, cut, dated = hx.T, q["cutoff"], p["time"] == "dated"
        chrono = p["order"] == "chronological"
        tk = self.tk
        st = s["store"]
        if st == "none":
            return ms.NO_MEM
        if st == "raw" and s["unit"] == "turn":
            ranked = self.rank(hx, q, queries, s, "turn", lambda i: T[i]["s"] <= cut, lambda i: T[i]["s"])
            w = s["window"]
            groups, used, total = [], set(), 0
            for i in ranked:
                g = [j for j in range(i - w, i + w + 1) if 0 <= j < len(T) and T[j]["s"] == T[i]["s"] and
                     T[j]["s"] <= cut and j not in used]
                cost = sum(T[j]["n"] + (14 if dated else 0) for j in g) + 4
                if not g or total + cost > budget:
                    continue
                used.update(g)
                groups.append(g)
                total += cost
            if chrono:
                groups.sort(key=lambda g: g[0])
            return "\n---\n".join("\n".join(render_turn(T[j], dated) for j in g) for g in groups)
        if st == "raw":
            ranked = self.rank(hx, q, queries, s, "chunk", lambda c: T[hx.C[c][0]]["s"] <= cut,
                               lambda c: T[hx.C[c][0]]["s"])
            sel = pack(ranked, lambda c: sum(T[i]["n"] for i in hx.C[c]) + (16 if dated else 8), budget)
            if chrono:
                sel = sorted(sel)
            return "\n\n".join(render_chunk(T, hx.C[c], dated) for c in sel)
        if st == "user":
            ranked = self.rank(hx, q, queries, s, "user", lambda k: T[hx.U[k]]["s"] <= cut, lambda k: T[hx.U[k]]["s"])
            sel = pack(ranked, lambda k: T[hx.U[k]]["n"] + (18 if dated else 4), budget)
            if chrono:
                sel = sorted(sel)
            return "\n".join(render_turn(T[hx.U[k]], dated) for k in sel)
        if st == "facts":
            if not any(f["s"] <= cut for f in hx.F):
                return ms.NO_MEM
            ranked = self.rank(hx, q, queries, s, "facts", lambda k: hx.F[k]["s"] <= cut, lambda k: hx.F[k]["s"])
            sel = pack(ranked, lambda k: hx.fact_cost(k, dated, tk), budget)
            if chrono:
                sel = sorted(sel, key=lambda k: (hx.F[k]["s"], k))
            return "\n".join(("- [%s] %s" % (hx.F[k]["date"], hx.F[k]["text"])) if dated else ("- " + hx.F[k]["text"])
                             for k in sel)
        if st == "timeline":
            L = hx.L
            if not any(e["s"] <= cut for e in L):
                return ms.NO_MEM
            ranked = self.rank(hx, q, queries, s, "timeline", lambda k: L[k]["s"] <= cut, lambda k: L[k]["s"])
            sel = pack(ranked, lambda k: hx.timeline_cost(k, dated, tk), budget)
            if chrono:
                sel = sorted(sel, key=lambda k: L[k]["pos"])
            return "\n".join(("- [%s] %s" % (L[k]["date"], L[k]["text"])) if dated else ("- " + L[k]["text"]) for k in sel)
        if st == "session":
            SC = hx.sessions()
            ranked = self.rank(hx, q, queries, s, "session", lambda i: SC[i]["s"] <= cut, lambda i: SC[i]["s"])
            rend = {}

            def card(i):
                c = SC[i]
                head = (f"[Session date: {c['date']}]\n" if dated else "")
                lines = ["Topics: " + "; ".join(c["topics"])] if c["topics"] else []
                n = len(tk.encode(head + "\n".join(lines), add_special_tokens=False)) + 4
                for k in c["facts"]:
                    cost = hx.fact_cost(k, False, tk)
                    if n + cost > SESSION_CARD_TOK:
                        break
                    lines.append("- " + hx.F[k]["text"])
                    n += cost
                rend[i] = (head + "\n".join(lines), n)
                return n
            sel = pack(ranked, lambda i: rend[i][1] if i in rend else card(i), budget)
            if chrono:
                sel = sorted(sel, key=lambda i: SC[i]["s"])
            return "\n\n".join(rend[i][0] for i in sel if rend[i][0].strip())
        if st == "entity":
            if not any(f["s"] <= cut for f in hx.F):
                return ms.NO_MEM
            unit = f"entity@{cut}"
            EC = hx.entity_cards(cut)
            if not EC:
                return ms.NO_MEM
            ranked = self.rank(hx, q, queries, s, unit, lambda i: True,
                               lambda i: max(hx.F[k]["s"] for k in EC[i]["facts"]))
            shown, out, total = set(), [], 0
            for i in ranked:
                ks = [k for k in EC[i]["facts"] if k not in shown][-ENTITY_CARD_FACTS:]
                if not ks:
                    continue
                cost = sum(hx.fact_cost(k, dated, tk) for k in ks) + 8
                if total + cost > budget:
                    continue
                shown.update(ks)
                out.append((i, ks))
                total += cost
                if total > budget - 64:
                    break
            if chrono:
                out.sort(key=lambda x: min(hx.F[k]["s"] for k in x[1]))
            return "\n\n".join(EC[i]["display"] + ":\n" + "\n".join(
                ("- [%s] %s" % (hx.F[k]["date"], hx.F[k]["text"])) if dated else ("- " + hx.F[k]["text"])
                for k in sorted(ks, key=lambda k: (hx.F[k]["s"], k))) for i, ks in out)
        raise ValueError(st)

    def memory(self, hx, q, p, pid, budget=None):
        if "alt" in p:  # an arbitrated program's own memory is its primary path's
            p = primary(p)
            pid = prog_id(p)
        queries = self.queries(p, pid, q)
        budget = budget or p["budget"]
        S = p["sources"]
        if len(S) == 1:
            return self.context(hx, q, queries, S[0], p, budget)
        parts, left = [], budget
        for i, s in enumerate(S):
            b = left if i == len(S) - 1 else int(budget * s["share"])
            left -= b
            parts.append(f"[{LABEL[s['store']]}]\n{self.context(hx, q, queries, s, p, b)}")
        return "\n\n".join(parts)

    def reader_text(self, hx, q, p, pid):
        mem = self.memory(hx, q, p, pid)
        return ms.ABSTAIN[p["policy"]].format(memory=mem, qdate=q["qdate"], question=q["question"])

    def arb_ids(self, hx, q, p, a1, a2):
        """arbitration call between the two paths' answers, over both paths' memories."""
        p1, p2 = primary(p), p["alt"]
        b1, b2 = p1["budget"], p2["budget"]
        sc = min(1.0, ARB_BUDGET / (b1 + b2))
        m1 = self.memory(hx, q, p1, prog_id(p1), int(b1 * sc))
        m2 = self.memory(hx, q, p2, prog_id(p2), int(b2 * sc))
        text = ARB.format(m1=m1, m2=m2, qdate=q["qdate"], question=q["question"], a1=a1[:600], a2=a2[:600])
        return chat_ids(self.tk, text), VERIFY_MT

    def draft_prog(self, p):
        return {**p, "verify": 0}

    def prompt(self, hx, q, p, pid, draft=None):
        """(ids, max_tokens) of the graded reader call."""
        cfg = None if self.force_own else as_ms_cfg(p)
        if cfg is not None:
            subs = self.subs.get(q["qid"], [])
            hopq = self.hops.get(q["qid"], [])
            ids = ms.build_prompt(hx, self.rk, self.tk, q, cfg, subs, hopq) if cfg["hops"] else \
                ms.build_prompt(hx, self.rk, self.tk, q, cfg, subs)
            return ids, ms.reader_tokens(cfg)
        text = self.reader_text(hx, q, p, pid)
        if p["verify"]:
            return chat_ids(self.tk, text + VERIFY.format(draft=draft or "(none)")), VERIFY_MT
        return chat_ids(self.tk, text + ms.REASON[p["reason"]]), ms.reader_tokens({"reason": p["reason"]})




# ================================================================================================ evaluator
# Pipelined evaluation: histories are assembled in parallel worker processes (fork: they inherit the tool outputs
# and loop state of the parent) and each finished history's new reader calls are dispatched at once, so the
# readers work while the remaining prompts are still being assembled.
ASSEMBLE_WORKERS = int(os.environ.get("MEMPROG_WORKERS", "6"))  # 2026-11-28: was 16
FEEDERS, BATCH = int(os.environ.get("MEMPROG_FEEDERS", "8")), int(os.environ.get("MEMPROG_BATCH", "48"))
_CTX = None


def _work(args):
    kind, hid, arg = args
    return hid, _CTX.items(kind, hid, arg)


class ProgEvaluator(ms.Evaluator):
    """memspace Evaluator over programs: designs = {program id: program}. Same caches, judge and scoring."""

    def __init__(self, pool, qids):
        super().__init__(pool, qids)
        self.B = Builder(pool, self.rk, self.tk)
        self._hx = (None, None)
        self.drafts = {}

    def hx(self, hid):
        if self._hx[0] != hid:
            self._hx = (hid, PIndex(self.pool, hid))
        return self._hx[1]

    def tool(self, name, fmt, mt, parse):
        jobs, keys = [], {}
        for qid in self.qids:
            q = self.pool.questions[qid]
            ids = chat_ids(self.tk, fmt.format(question=q["question"], qdate=q["qdate"]))
            k = ms.reader_key(ids, mt)
            keys[qid] = k
            if not os.path.exists(ms.shard("reader", k)):
                jobs.append((k, np.asarray(ids, np.int32), mt, {name: qid}, f"{name}-{qid}"))
        if jobs:
            print(f"{name} calls", len(jobs), self.disp.run(jobs, progress_every=200), flush=True)
        out = {}
        for qid, k in keys.items():
            pth = ms.shard("reader", k)
            out[qid] = parse(ms.resp_text(pth) if os.path.exists(pth) else "")
        return out

    def missing_store(self, hx, p):
        if "alt" in p:
            return self.missing_store(hx, primary(p)) or self.missing_store(hx, p["alt"])
        st = {s["store"] for s in p["sources"]}
        if st & {"facts", "entity"} and not hx.F:
            return True
        if "timeline" in st and not hx.L:
            return True
        return False

    # ---- one history's prompts for a stage (runs in a worker process)
    def items(self, kind, hid, arg):
        """[(cell, key, ids or None if cached, max_tokens, prompt tokens, meta, group)], cell = (program id, qid)."""
        hx = self.hx(hid)
        designs, rnd = arg if kind == "loop" else (arg, 0)
        out = []
        for qid in self.by_hist[hid]:
            q = self.pool.questions[qid]
            for d, p in designs.items():
                if self.missing_store(hx, p):
                    continue
                if kind == "loop":
                    if p["loop"] < rnd or self.B.loopq.get((d, qid), [None])[-1:] == ["DONE"]:
                        continue
                    mem = self.B.memory(hx, q, p, d, min(p["budget"], LOOP_BUDGET))
                    ids = chat_ids(self.tk, LOOP.format(memory=mem, qdate=q["qdate"], question=q["question"]))
                    mt = LOOP_MT
                elif kind == "draft":
                    ids, mt = self.B.prompt(hx, q, self.B.draft_prog(p), d)
                elif "alt" in p:  # arbitrated program: the paths' answers come from the "paths" stage
                    k1 = self.paths.get((prog_id(primary(p)), qid))
                    k2 = self.paths.get((prog_id(p["alt"]), qid))
                    if k1 is None or k2 is None:
                        continue
                    a1, a2 = (self.answer_text(k1) or "").strip(), (self.answer_text(k2) or "").strip()
                    if norm_answer(a1) == norm_answer(a2):  # agreement: the primary path's answer, no extra call
                        out.append(((d, qid), k1, None, VERIFY_MT if k1 in self.reason_keys else ms.READER_MAX_TOKENS,
                                    0, {"qid": qid, "design": d, "stage": kind}, qid))
                        continue
                    ids, mt = self.B.arb_ids(hx, q, p, a1, a2)
                else:
                    if p["verify"] and (d, qid) not in self.drafts:
                        continue
                    ids, mt = self.B.prompt(hx, q, p, d, self.drafts.get((d, qid)))
                k = ms.reader_key(ids, mt)
                new = not os.path.exists(ms.shard("reader", k))
                out.append(((d, qid), k, np.asarray(ids, np.int32) if new else None, mt, len(ids),
                            {"qid": qid, "design": d, "stage": kind}, qid))
        self.rk.flush()
        return out

    def pipeline(self, kind, arg, disp, on_done=None):
        """assemble every history in parallel and stream the new reader calls to the dispatcher."""
        global _CTX
        _CTX = self
        hids = list(self.by_hist)
        cells, jobs, pending, futs = {}, {}, [], []
        counts, lock, t0 = collections.Counter(), threading.Lock(), time.time()
        done = [0]

        def submit(batch):
            r = disp.run(batch, on_done=on_done, progress_every=10 ** 9)
            with lock:
                counts.update(r)
                done[0] += len(batch)
                if done[0] // 500 != (done[0] - len(batch)) // 500:
                    print(json.dumps({"stage": kind, "reader_done": done[0], "queued": len(jobs), **counts,
                                      "seconds": round(time.time() - t0)}), flush=True)
        feed = ThreadPoolExecutor(FEEDERS)
        with multiprocessing.get_context("fork").Pool(max(1, min(ASSEMBLE_WORKERS, len(hids)))) as pool:
            for hid, items in pool.imap_unordered(_work, [(kind, hd, arg) for hd in hids]):
                for cell, k, ids, mt, n, meta, grp in items:
                    cells[cell] = (k, n)
                    if mt != ms.READER_MAX_TOKENS:
                        self.reason_keys.add(k)
                    if ids is not None and k not in jobs:
                        jobs[k] = (k, ids, mt, meta, grp)
                        pending.append(jobs[k])
                if len(pending) >= BATCH:
                    futs.append(feed.submit(submit, pending))
                    pending = []
        assembled = round(time.time() - t0)
        if pending:
            futs.append(feed.submit(submit, pending))
        for f in futs:
            f.result()
        feed.shutdown()
        for rnd in range(1, 3):  # retry failed calls so designs stay complete
            miss = [j for k, j in jobs.items() if not os.path.exists(ms.shard("reader", k))]
            if not miss:
                break
            print(json.dumps({"stage": kind, "retry_round": rnd, "missing_reader_calls": len(miss)}), flush=True)
            counts.update({f"retry{rnd}_{x}": v for x, v in disp.run(miss, on_done=on_done).items()})
        print(json.dumps({"stage": kind, "cells": len(cells), "new_reader_calls": len(jobs), **counts,
                          "assemble_seconds": assembled, "seconds": round(time.time() - t0)}), flush=True)
        return cells

    # ---- stages
    def prepare(self, designs, disp):
        self.disp = disp
        designs = {d: canon(p) for d, p in designs.items()}
        base = {d: p for d, p in designs.items() if "alt" not in p}  # single-path programs, incl. arbitrated paths
        paths = {}
        for p in designs.values():
            if "alt" in p:
                for x in (primary(p), p["alt"]):
                    paths[prog_id(x)] = x
        base.update(paths)
        allq = [x for p in base.values() for x in p["queries"]]
        allsrc = [s for p in base.values() for s in p["sources"]]
        if "decompose" in allq and not self.B.subs:
            self.B.subs = self.subqueries(disp)
        if "hop" in allq and not self.B.hops:
            self.B.hops = self.hopqueries(disp)
        if "hyde" in allq and not self.B.hyde:
            self.B.hyde = self.tool("hyde", HYDE, HYDE_MT, lambda t: t.strip().splitlines()[0][:300] if t.strip() else "")
            ms.ensure_vectors([x for x in self.B.hyde.values() if x])
        if any(s["filter"] == "time" for s in allsrc) and not self.B.trange:
            self.B.trange = self.tool("tscope", TSCOPE, TSCOPE_MT, parse_range)
        if any(s["store"] in ("timeline", "session") for s in allsrc):
            ms.ensure_timeline(self.pool, list(self.by_hist), disp)
        if any(s["store"] in ("session", "entity") or s["index"] == "ppr" or s["post"] == "latest" for s in allsrc):
            ms.ensure_vectors([f["text"] for hid in self.by_hist for f in ms.facts_of(self.pool.prep(hid))])
        self.run_loops(base, disp)
        self.drafts = self.run_drafts(base, disp)
        self.paths = {}
        if paths:  # answers of both paths of every arbitrated program (cached when a path was evaluated before)
            cells = self.pipeline("cells", paths, disp)
            self.paths = {cell: k for cell, (k, n) in cells.items()}
        return designs, {}, False

    def run_loops(self, designs, disp):
        lp = {d: p for d, p in designs.items() if p["loop"]}
        for rnd in range(1, 1 + max([p["loop"] for p in lp.values()] or [0])):
            cells = self.pipeline("loop", (lp, rnd), disp)
            new = []
            for (d, qid), (k, n) in cells.items():
                pth = ms.shard("reader", k)
                t = ms.resp_text(pth) if os.path.exists(pth) else "DONE"
                lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", x).strip() for x in t.splitlines()]
                qs = [x for x in lines if 3 <= len(x) <= 300 and x.upper().strip(". ") != "DONE"][:2]
                cur = [x for x in self.B.loopq.get((d, qid), []) if x != "DONE"]
                self.B.loopq[(d, qid)] = cur + qs if qs else cur + ["DONE"]
                new += qs
            ms.ensure_vectors(new)
        for key in list(self.B.loopq):
            self.B.loopq[key] = [x for x in self.B.loopq[key] if x != "DONE"]

    def run_drafts(self, designs, disp):
        vp = {d: p for d, p in designs.items() if p["verify"]}
        if not vp:
            return {}
        cells = self.pipeline("draft", vp, disp)
        out = {}
        for key, (k, n) in cells.items():
            if os.path.exists(ms.shard("reader", k)):
                out[key] = (self.answer_text(k) or "").strip()[:1500]
        return out

    def cells_of(self, hx_unused, q, designs, subs):
        """serial path (memspace cell_keys and tests); evaluate() uses the parallel pipeline."""
        hx = self.hx(q["history"])
        out = []
        for d, p in designs.items():
            if self.missing_store(hx, p):
                continue
            if p["verify"] and (d, q["qid"]) not in self.drafts:
                continue
            ids, mt = self.B.prompt(hx, q, p, d, self.drafts.get((d, q["qid"])))
            out.append((d, p, ids, mt))
        return out

    def evaluate(self, designs, disp, judge):
        designs, _, _ = self.prepare(designs, disp)
        t0 = time.time()
        submitted, sub_lock = set(), threading.Lock()

        def submit_judge(k, qid):
            t = self.answer_text(k)
            if t is None:
                return
            with sub_lock:
                if k in submitted:
                    return
                submitted.add(k)
            for prompt, mt in ms.judge_requests(self.pool, self.pool.questions[qid], t):
                judge.submit(prompt, mt)

        before = ms.prefix_cache_counters()
        cells = self.pipeline("cells", designs, disp, on_done=lambda j: submit_judge(j[0], j[3]["qid"]))
        after = ms.prefix_cache_counters()
        dq = sum(after[p][0] - before.get(p, (0, 0))[0] for p in after)
        dh = sum(after[p][1] - before.get(p, (0, 0))[1] for p in after)
        for (d, qid), (k, n) in cells.items():  # cached cells (and anything not judged yet)
            if k not in submitted:
                submit_judge(k, qid)
        jstat = judge.wait()
        scores, tokens = collections.defaultdict(dict), collections.defaultdict(list)
        for (d, qid), (k, n) in cells.items():
            t = self.answer_text(k)
            if t is None:
                continue
            q = self.pool.questions[qid]
            ls = ms.local_score(self.pool, q, t)
            vals = [ls] if ls is not None else \
                [ms.judge_score(ms.judge_key(pr, mt), q["bench"]) for pr, mt in ms.judge_requests(self.pool, q, t)]
            vals = [v for v in vals if v is not None]
            if vals:
                scores[d][qid] = float(np.mean(vals))
                tokens[d].append(n)
        stats = {"judge": jstat, "prefix_cache_hit_rate": round(dh / dq, 4) if dq else None,
                 "prefix_tokens_queried": dq, "seconds": round(time.time() - t0)}
        self.last_cells = cells
        return scores, {d: float(np.mean(v)) for d, v in tokens.items()}, stats
