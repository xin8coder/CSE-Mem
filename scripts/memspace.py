"""MemSpace: coarse memory-mechanism design space + content-addressed cached evaluator.

Space: about 9 coarse genes, every value backed by the crossing screen (docs: SPACE_AND_BENCHMARK_AUDIT.zh-CN.md).
Inactive genes are canonicalised, so two configs that build the same prompt are the same design.

Cache layers (all content-addressed, shared by every experiment, single or mixed benchmark):
  facts/  key = h("facts", session_date, build_chunk_text)          (LLM fact extraction, built lazily)
  vec/    key = h("vec", text)                                       (Qwen3-Embedding vectors)
  hidx/   per (pool, history, store) packed float16 vector matrix     (avoids thousands of tiny npy reads)
  rank/   per (pool, qid) json: ranked unit ids per (store, gran, index, queries)
  reader/ key = h("reader", model, max_tokens, temperature, prompt-ids digest)   -> any design that yields the same
          prompt (other genes, other experiments) reuses the answer
  judge/  key = h("judge", judge_model, max_tokens, judge-prompt)    -> same response is never judged twice
Reader dispatch: jobs grouped by question, each group pinned to one endpoint, group leader first, so vLLM's
automatic prefix cache serves the shared preamble + memory prefix of the other designs.
"""
from __future__ import annotations

import collections
import hashlib
import http.client
import itertools
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 2026-11-28: CPU oversubscription
    os.environ.setdefault(_v, os.environ.get("MEMPROG_BLAS_THREADS", "2"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing_screen as cs  # noqa: E402
from crossing_lib import BM25, FACTS, READER, chat_ids, h, order, pack, render_chunk, render_turn, rrf  # noqa: E402

CACHE = os.environ.get("MEMSPACE_CACHE", "/mnt/data2/cks/csemem-memspace-cache-20261111-v1")
MODEL, JUDGE_MODEL = cs.MODEL, cs.JUDGE_MODEL
# 18801 is the instance on gpu222 GPU1; the user asked (2026-11-11) to stop using GPU1, so it is excluded.
EXCLUDED_PORTS = {int(x) for x in os.environ.get("MEMSPACE_EXCLUDE_PORTS", "18801").split(",") if x}
# Extra reader endpoints tunnelled to localhost (2026-11-12: gpu31 GPU4,5 instance on 18832, authorised by the user).
EXTRA_PORTS = tuple(int(x) for x in os.environ.get("MEMSPACE_EXTRA_PORTS", "").split(",") if x)
PORTS = tuple(p for p in cs.PORTS + EXTRA_PORTS if p not in EXCLUDED_PORTS)
# work stealing: a request whose preferred endpoint is full may go to any endpoint below SPILL x limit
# (0.5 keeps question groups on their endpoint for the prefix cache; 1.0 keeps every endpoint busy)
SPILL = float(os.environ.get("MEMSPACE_SPILL", "0.5"))
READER_MAX_TOKENS = 512
NO_MEM = "(no memory records available)"

# ================================================================================================ space
GENES = {
    "store": ["raw", "user", "facts", "timeline"],  # primary store (timeline: one topic line per segment, LLM-built)
    "granularity": ["turn", "chunk"],            # raw store unit (active iff raw is used)
    "window": [0, 1],                            # +-neighbour turns (active iff raw store at turn granularity)
    "index": ["bm25", "dense", "rrf"],           # raw/turn is lexical only (no dense vectors for single turns)
    "second": ["none", "raw", "user", "facts"],  # optional second store (must differ from the primary)
    "mix": [0.75, 0.5],                          # primary share of the evidence budget (active iff second store)
    "time": ["none", "dated"],                   # session dates on records
    "order": ["relevance", "chronological"],     # evidence order in the prompt
    "budget": [4096, 8192, 16384],               # evidence tokens
    "query_plan": ["none", "decompose"],         # LLM sub-queries fused by RRF
    "abstain": ["standard", "conservative", "eager"],  # reader answering policy
    # ---- mechanism genes (2026-11-13). Default = off, so every earlier design keeps its prompt and its id.
    "hops": [0, 1],                              # +1 retrieval hop: queries for bridge entities read from a probe
    "reason": ["none", "enumerate", "chrono"],   # reader works through the evidence before a 'Final answer:' line
    "recency": ["none", "boost"],                # fuse the top candidates with their recency (latest session first)
    "spread": ["none", "sessions"],              # per-session cap (1 chunk / 2 smaller units) before any further unit
}
BASE_GENES = ["store", "granularity", "window", "index", "second", "mix", "time", "order", "budget", "query_plan",
              "abstain"]
MECH_GENES = ["hops", "reason", "recency", "spread"]
# conditional rules: [feature, gene, value] -- for questions whose gold-free intent is <feature>, <gene> takes <value>
RULE_GENES = ["second", "index", "order", "budget", "query_plan", "abstain"] + MECH_GENES
MAX_RULES, MAX_ROUTES = 6, 4
SPACES = {"base": BASE_GENES, "mech": BASE_GENES + MECH_GENES + ["rules"]}
DEFAULT = {"store": "raw", "granularity": "chunk", "window": 0, "index": "rrf", "second": "none", "mix": 0.75,
           "time": "dated", "order": "chronological", "budget": 8192, "query_plan": "none", "abstain": "standard",
           "hops": 0, "reason": "none", "recency": "none", "spread": "none"}
assert list(GENES) == BASE_GENES + MECH_GENES and set(DEFAULT) == set(GENES)
# the five crossing-screen mechanisms expressed in the new space (their answers are reused from the cache)
SEEDS = {
    "lex_turn": {"store": "raw", "granularity": "turn", "window": 1, "time": "none", "order": "relevance"},
    "dense_chunk": {"store": "raw", "granularity": "chunk", "index": "dense", "time": "none", "order": "chronological"},
    "hybrid_time": {"store": "raw", "granularity": "chunk", "index": "rrf", "time": "dated", "order": "chronological"},
    "user_turns": {"store": "user", "index": "rrf", "time": "dated", "order": "chronological"},
    "facts_ts": {"store": "facts", "index": "rrf", "time": "dated", "order": "chronological"},
    "timeline_ts": {"store": "timeline", "index": "rrf", "time": "dated", "order": "chronological"},
    # store_mix candidates suggested by the pair oracles
    "hybrid+user": {"store": "raw", "granularity": "chunk", "index": "rrf", "second": "user", "mix": 0.5},
    "hybrid+facts": {"store": "raw", "granularity": "chunk", "index": "rrf", "second": "facts", "mix": 0.5},
    "lex+user": {"store": "raw", "granularity": "turn", "window": 1, "index": "rrf", "second": "user", "mix": 0.5,
                 "time": "none", "order": "relevance"},
}


def canon(cfg):
    c = {**DEFAULT, **cfg}
    for g, vals in GENES.items():
        if c[g] not in vals:
            raise ValueError(f"{g}={c[g]!r}")
    if c["second"] == c["store"]:
        c["second"] = "none"
    stores = {c["store"]} | ({c["second"]} - {"none"})
    if "raw" not in stores:
        c["granularity"] = "chunk"
    if not ("raw" in stores and c["granularity"] == "turn"):
        c["window"] = 0
    if stores == {"raw"} and c["granularity"] == "turn":
        c["index"] = "bm25"  # the only store in use is lexical-only
    if c["second"] == "none":
        c["mix"] = 0.75
    out = {g: c[g] for g in GENES}
    out["rules"] = canon_rules(out, cfg.get("rules") or [])
    out["routes"] = canon_routes(out, cfg.get("routes") or [])
    return out


def legal_value(g, v):
    return next((x for x in GENES[g] if str(x) == str(v)), None)


# ---- features (gold-free, observable at deployment): LLM intent, question form (regex), and their conjunction
QTYPES = ["q:options", "q:count", "q:when", "q:order", "q:yesno", "q:wh"]
_QT = [("q:count", re.compile(r"\bhow (many|much)\b|\bnumber of\b|\bin total\b|\btotal\b", re.I)),
       ("q:when", re.compile(r"\bwhen\b|\bwhat (date|day|time|year|month)\b|\bhow long\b|\bago\b|\bsince\b", re.I)),
       ("q:order", re.compile(r"\border\b|\bfirst\b|\blast\b|\bearliest\b|\blatest\b|\bmost recent", re.I)),
       ("q:yesno", re.compile(r"^\s*(is|are|was|were|do|does|did|can|could|has|have|had|would|will|should)\b", re.I))]


def qtype(question):
    if "\nOptions:" in question or re.search(r"\(a\)[\s\S]*\(b\)", question):
        return "q:options"
    text = question.split("\nOptions:")[0]
    return next((t for t, rx in _QT if rx.search(text)), "q:wh")


def valid_feature(f):
    if f in FEATURES or f in QTYPES:
        return True
    a, _, b = str(f).partition("&")
    return a in FEATURES and b in QTYPES


def feature_rank(f):
    """(specificity, order): question form < intent < intent&form; later (more specific) rules win."""
    if f in QTYPES:
        return (0, QTYPES.index(f))
    if f in FEATURES:
        return (1, FEATURES.index(f))
    a, _, b = f.partition("&")
    return (2, FEATURES.index(a) * len(QTYPES) + QTYPES.index(b))


def features_of(intent, question):
    t = qtype(question)
    return frozenset({intent, t, f"{intent}&{t}"})


def _feats(x):
    return frozenset({x}) if isinstance(x, str) else frozenset(x)


def apply_rules(core, rules, feats):
    """core: canonical genes -> canonical rule-free genes for a question with these features."""
    feats = _feats(feats)
    c = {g: core[g] for g in GENES}
    for f, g, v in sorted((r for r in rules if r[0] in feats), key=lambda r: feature_rank(r[0])):
        c[g] = v
    return canon(c)


def canon_rules(core, rules):
    """legal, one per (feature, gene), no-op rules dropped (a rule must change the effective design of its feature),
    sorted, at most MAX_RULES."""
    if not rules:
        return []
    out, seen = [], set()
    for r in rules:
        if not (isinstance(r, (list, tuple)) and len(r) == 3):
            raise ValueError(f"rule {r!r}")
        f, g, v = r
        if not valid_feature(f) or g not in RULE_GENES or legal_value(g, v) is None:
            raise ValueError(f"rule {r!r}")
        if (f, g) not in seen:
            seen.add((f, g))
            out.append([f, g, legal_value(g, v)])
    out.sort(key=lambda r: (feature_rank(r[0]), list(GENES).index(r[1])))
    base = {g: core[g] for g in GENES}
    keep = []
    for f in dict.fromkeys(r[0] for r in out):
        rs = [r for r in out if r[0] == f]
        full = apply_rules(base, rs, f)
        keep += [r for r in rs if apply_rules(base, [x for x in rs if x is not r], f) != full]
    return keep[:MAX_RULES]


def plain(cfg):
    """canonical genes only (no rules, no routes)."""
    c = canon(cfg)
    return canon({g: c[g] for g in GENES})


def canon_routes(core, routes):
    """soft absorption: [feature, rule-free target design]; one per feature, no-op routes dropped, sorted,
    at most MAX_ROUTES."""
    if not routes:
        return []
    out, seen = [], set()
    for r in routes:
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and isinstance(r[1], dict)) or not valid_feature(r[0]):
            raise ValueError(f"route {r!r}")
        if r[0] in seen:
            continue
        seen.add(r[0])
        t = plain(r[1])
        if t != apply_rules(core, core["rules"], r[0]):
            out.append([r[0], t])
    out.sort(key=lambda r: feature_rank(r[0]))
    return out[:MAX_ROUTES]


def effective(cfg, feats):
    """the rule-free design a question with these features is answered with: the most specific route if any, else
    the core with the rules that fire."""
    c = canon(cfg)
    feats = _feats(feats)
    rt = [r for r in c["routes"] if r[0] in feats]
    if rt:
        return canon(max(rt, key=lambda r: feature_rank(r[0]))[1])
    return apply_rules(c, c["rules"], feats) if c["rules"] else plain(c)


def complexity(cfg):
    """number of distinct retrieval pipelines a deployment needs (routes add pipelines)."""
    c = canon(cfg)
    return 1 + len({json.dumps(r[1], sort_keys=True) for r in c["routes"]})


def design_id(cfg):
    """mechanism genes enter the hash only when not at their default, rules / routes only when present: earlier ids
    are kept."""
    c = canon(cfg)
    d = {g: c[g] for g in BASE_GENES}
    d.update({g: c[g] for g in MECH_GENES if c[g] != DEFAULT[g]})
    if c["rules"]:
        d["rules"] = c["rules"]
    if c["routes"]:
        d["routes"] = [[f, design_id(t)] for f, t in c["routes"]]
    return h("design", json.dumps(d, sort_keys=True))[:12]


def space_size(genes=None):
    genes = [g for g in (genes or BASE_GENES) if g in GENES]
    seen = set()
    for vals in itertools.product(*(GENES[g] for g in genes)):
        seen.add(json.dumps(canon(dict(zip(genes, vals))), sort_keys=True))
    return len(seen)


def random_design(rng, genes=None):
    return canon({g: rng.choice(GENES[g]) for g in (genes or BASE_GENES) if g in GENES})


def mutate_rules(c, rng, genes):
    """remove, change or add one rule (rule genes restricted to the genes the search may change)."""
    rules = [list(r) for r in c["rules"]]
    rg = [g for g in RULE_GENES if g in genes]
    op = rng.choice(["add", "add", "change", "drop"]) if rules else "add"
    if op == "drop":
        rules.pop(rng.randrange(len(rules)))
        return rules
    if op == "change":
        r = rules[rng.randrange(len(rules))]
        if rng.random() < 0.5:
            r[0] = rng.choice(FEATURES)
        else:
            r[2] = rng.choice(GENES[r[1]])
        return rules
    if len(rules) >= MAX_RULES:
        rules.pop(rng.randrange(len(rules)))
    g = rng.choice(rg)
    rules.append([rng.choice(FEATURES), g, rng.choice([v for v in GENES[g] if v != c[g]])])
    return rules


def mutate(cfg, rng, k=1, genes=None):
    c = canon(cfg)
    pool_genes = list(genes or BASE_GENES)
    for _ in range(100):
        d = dict(c)
        for g in rng.sample(pool_genes, k):
            if g == "rules":
                d["rules"] = mutate_rules(d, rng, pool_genes)
            else:
                d[g] = rng.choice([v for v in GENES[g] if v != d[g]])
        try:
            d = canon(d)
        except ValueError:
            continue
        if d != c:
            return d
    return c


def crossover(a, b, rng, genes=None):
    a, b = canon(a), canon(b)
    return canon({g: (a if rng.random() < 0.5 else b)[g] for g in (genes or BASE_GENES)} |
                 {g: a[g] for g in GENES if g not in (genes or BASE_GENES)})


# ================================================================================================ prompts
ABSTAIN = {
    "standard": READER,
    "conservative": READER.replace(
        "If the memory does not contain the information needed, say that you don't know or that it was not mentioned.",
        "Answer only if the memory explicitly supports the answer; if it does not, reply that this was not mentioned."),
    "eager": READER.replace(
        "If the memory does not contain the information needed, say that you don't know or that it was not mentioned.",
        "If the memory only partly covers the question, give your best answer from the closest relevant records; "
        "say that it was not mentioned only when nothing relevant exists."),
}
assert len(set(ABSTAIN.values())) == 3
PLAN = ("Rewrite the user's question into at most 3 short search queries that together would retrieve every past "
        "conversation record needed to answer it (people, events, dates, preferences involved). One query per line, "
        "no numbering, no explanations.\n\nQuestion: {question}")
LABEL = {"raw": "Conversation excerpts", "user": "What the user said", "facts": "Extracted facts",
         "timeline": "Topic timeline"}
TIMELINE = ("Below is an excerpt of a conversation between a user and an assistant (or of a document). Session date or "
            "label: {date}.\n\n{text}\n\nIn ONE short line (at most 20 words), name the main topic, event or concern the "
            "user brought up in this excerpt (for a document: its main subject). Output only that line.")


# gold-free question intent (observable at deployment; no benchmark names): used as routing cells
INTENTS = {
    "lookup": "recall one specific fact (who / what / where / which)",
    "update": "the current or latest state of something that changed over time",
    "temporal": "dates, times, durations, or how long before / after something happened",
    "ordering": "list several things in the order they happened or were brought up",
    "aggregation": "count, total, or collect items across many conversations",
    "multihop": "combine or compare several facts (relations, comparisons, chains of facts)",
    "preference": "a recommendation or advice personalised to the user's tastes, habits or situation",
    "summary": "summarise or give an overview of a topic or of past discussions",
    "instruction": "respond in a way that follows instructions or rules the user gave earlier",
}
INTENT = ("Classify the question below by what kind of information it asks for. Categories:\n{cats}\n\n"
          "Question: {question}\n\nReply with exactly one category name.")
FEATURES = list(INTENTS) + ["other"]  # rule conditions (question_intents output)

# ---- mechanism prompts (2026-11-13)
FINAL = "final answer:"
REASON = {
    "none": "",
    "enumerate": ("\n\nBefore answering, go through the memory and list, as short bullet points with their dates, every "
                  "record relevant to the question; merge records that describe the same item or event, and count, add "
                  "up or compare the items if the question needs it. Then end with one line of the form "
                  "'Final answer: <your answer>'."),
    "chrono": ("\n\nBefore answering, write down the events relevant to the question with their absolute dates in "
               "chronological order (convert relative expressions such as 'last week' or 'two days ago' into dates "
               "using the date of the record they appear in), and work out any time difference or order step by step. "
               "Then end with one line of the form 'Final answer: <your answer>'."),
}
REASON_MAX_TOKENS = 1024
HOP = ("Below are memory records from past conversations with a user (or documents the user shared).\n\n<memory>\n"
       "{memory}\n</memory>\n\nQuestion: {question}\n\nAnswering may need information that is not in these records yet, "
       "for example a further fact about a person, place, item or event that the records mention. Write at most 2 short "
       "search queries for the missing information, using the specific names found in the records. One query per line, "
       "no numbering, no explanations. If nothing is missing, output NONE.")
HOP_BUDGET, HOP_MAX_TOKENS = 3072, 64
RECENCY_TOP, SPREAD_CAP, SPREAD_CAP_CHUNK = 60, 2, 1


def reader_tokens(cfg):
    return READER_MAX_TOKENS if cfg.get("reason", "none") == "none" else REASON_MAX_TOKENS


def final_answer(text):
    """the part of a reasoning response that is graded (whole text if the final line is missing)."""
    i = text.lower().rfind(FINAL)
    return text[i + len(FINAL):].strip() if i >= 0 else text


def adjust(ranked, sess, cfg, cap=SPREAD_CAP):
    """mechanism re-ranking on top of the index ranking: recency fusion and per-session spread."""
    if cfg.get("recency", "none") == "boost" and ranked:
        top = list(ranked[:RECENCY_TOP])
        pos = {u: p for p, u in enumerate(top)}
        ranked = rrf(top, sorted(top, key=lambda u: (-sess(u), pos[u]))) + list(ranked[RECENCY_TOP:])
    if cfg.get("spread", "none") == "sessions":
        cnt = collections.Counter()
        first, rest = [], []
        for u in ranked:
            (first if cnt[sess(u)] < cap else rest).append(u)
            cnt[sess(u)] += 1
        ranked = first + rest
    return ranked


def question_intents(pool, qids, disp):
    """one cached local-reader call per question -> {qid: intent}."""
    tk = cs.tk()
    cats = "\n".join(f"- {k}: {v}" for k, v in INTENTS.items())
    keys, jobs = {}, []
    for qid in qids:
        q = pool.questions[qid]
        text = q["question"].split("\nOptions:")[0]
        ids = chat_ids(tk, INTENT.format(cats=cats, question=text))
        k = reader_key(ids, 8)
        keys[qid] = k
        if not os.path.exists(shard("reader", k)):
            jobs.append((k, np.asarray(ids, np.int32), 8, {"intent": qid}, "intent-" + qid))
    if jobs:
        print("intent calls", len(jobs), disp.run(jobs, progress_every=200), flush=True)
    out = {}
    for qid, k in keys.items():
        p = shard("reader", k)
        t = resp_text(p).lower() if os.path.exists(p) else ""
        out[qid] = next((c for c in INTENTS if c in t), "other")
    return out


# ================================================================================================ cache helpers
def shard(sub, key):
    d = os.path.join(CACHE, sub, key[:2])
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, key + ".json")


def reader_key(ids, max_tokens=READER_MAX_TOKENS, temperature=0):
    dig = hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()
    return h("reader", MODEL, max_tokens, temperature, dig)


def judge_key(content, max_tokens):
    return h("judge", JUDGE_MODEL, max_tokens, content)


def resp_text(path):
    return (cs.jload(path)["response"]["choices"][0]["text"] or "").strip()


class Pool:
    """A prepared question pool (questions.json, gold-private.json, prep/). The crossing screen pool is DEV."""

    def __init__(self, root):
        self.root = root
        self.name = h("pool", os.path.realpath(root))[:8]
        self.questions = {q["qid"]: q for q in cs.jload(f"{root}/questions.json")}
        self._gold = None

    @property
    def gold(self):
        if self._gold is None:
            self._gold = cs.jload(f"{self.root}/gold-private.json")
        return self._gold

    def prep(self, hid):
        return cs.jload(f"{self.root}/prep/{hid}.json")


def select_questions(pool, spec):
    """spec: {bench: {"per_type_per_history": int|None, "histories": "all"|"with_facts", "max_histories": int|None}}"""
    out = []
    for bench, s in spec.items():
        qs = [q for q in pool.questions.values() if q["bench"] == bench]
        hist = sorted({q["history"] for q in qs})
        if s.get("histories") == "with_facts":
            hist = [x for x in hist if facts_available(pool, x)]
        if s.get("max_histories"):
            hist = order(hist, "memspace-hist")[:s["max_histories"]]
        hs = set(hist)
        by = collections.defaultdict(list)
        for q in qs:
            if q["history"] in hs:
                by[(q["history"], q["type"])].append(q["qid"])
        k = s.get("per_type_per_history")
        for key, ids in sorted(by.items()):
            out += order(ids, "memspace-q")[:k] if k else ids
    return out


_facts_cov = {}


def facts_available(pool, hid):
    if (pool.root, hid) not in _facts_cov:
        pr = pool.prep(hid)
        _facts_cov[(pool.root, hid)] = all(os.path.exists(fact_path(*cs.build_text(pr, idx))) for idx in pr["builds"])
    return _facts_cov[(pool.root, hid)]


def fact_path(date, text):
    return os.path.join(CACHE, "facts", h("facts", date, text) + ".json")


def facts_of(pr):
    out = []
    for idx in pr["builds"]:
        date, text = cs.build_text(pr, idx)
        p = fact_path(date, text)
        if not os.path.exists(p):
            continue
        s = pr["turns"][idx[0]]["s"]
        for line in resp_text(p).splitlines():
            line = line.strip()
            if line.startswith("- ") and len(line) > 4:
                out.append({"s": s, "date": date, "text": line[2:].strip()})
    return out


def vpath(text):
    k = h("vec", text)
    return os.path.join(CACHE, "vec", k[:2], k + ".npy")


def ensure_vectors(texts):
    """CACHE/vec is the same directory the encoder pipeline writes (symlink), so cs.encode_all fills it."""
    assert os.path.realpath(os.path.join(CACHE, "vec")) == os.path.realpath(os.path.join(cs.ROOT, "vec"))
    return cs.encode_all([t for t in texts if t])


_qv = {}


def load_vecs(texts):
    return np.stack([np.load(vpath(t)).astype(np.float32) for t in texts]) if texts else np.zeros((0, 1024), np.float32)


def qvec(text):
    if text not in _qv:
        _qv[text] = load_vecs([text])[0]
    return _qv[text]


def ensure_facts(pool, hids, disp):
    """lazy fact extraction for the histories an experiment needs (same content key as the crossing screen)."""
    tk = cs.tk()
    jobs, seen = [], set()
    for hid in hids:
        pr = pool.prep(hid)
        for idx in pr["builds"]:
            date, text = cs.build_text(pr, idx)
            k = h("facts", date, text)
            if k in seen or os.path.exists(fact_path(date, text)):
                continue
            seen.add(k)
            jobs.append((k, np.asarray(chat_ids(tk, FACTS.format(date=date, text=text)), np.int32), 1024, {"hist": hid},
                         "facts-" + hid))
    if jobs:
        print("fact extraction calls", len(jobs), flush=True)
        disp.run(jobs, progress_every=500, out_sub="facts", flat=True)
        _facts_cov.clear()
    return len(jobs)


def timeline_path(date, text):
    return os.path.join(CACHE, "timeline", h("timeline", date, text) + ".json")


def timeline_of(pr):
    """one entry per build segment, in conversation order: {"s", "pos", "date", "text"}."""
    out = []
    for pos, idx in enumerate(pr["builds"]):
        date, text = cs.build_text(pr, idx)
        p = timeline_path(date, text)
        if not os.path.exists(p):
            continue
        line = next((x.strip() for x in resp_text(p).splitlines() if x.strip()), "")
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()[:240]
        if line:
            out.append({"s": pr["turns"][idx[0]]["s"], "pos": pos, "date": date, "text": line})
    return out


def ensure_timeline(pool, hids, disp):
    """lazy timeline construction (local reader, content-addressed) + vectors for the timeline lines."""
    tk = cs.tk()
    jobs, seen = [], set()
    for hid in hids:
        pr = pool.prep(hid)
        for idx in pr["builds"]:
            date, text = cs.build_text(pr, idx)
            k = h("timeline", date, text)
            if k in seen or os.path.exists(timeline_path(date, text)):
                continue
            seen.add(k)
            jobs.append((k, np.asarray(chat_ids(tk, TIMELINE.format(date=date, text=text)), np.int32), 48, {"hist": hid},
                         "timeline-" + hid))
    if jobs:
        print("timeline calls", len(jobs), flush=True)
        disp.run(jobs, progress_every=500, out_sub="timeline", flat=True)
    ensure_vectors([e["text"] for hid in hids for e in timeline_of(pool.prep(hid))])
    return len(jobs)


# ================================================================================================ history index
class HIndex:
    def __init__(self, pool, hid, need_facts):
        pr = pool.prep(hid)
        self.pr, self.T, self.C = pr, pr["turns"], pr["chunks"]
        self.U = [i for i, u in enumerate(self.T) if u["role"] == "user"]
        self.F = facts_of(pr) if need_facts else []
        self.key = f"{pool.name}-{hid}"
        self._bm, self._v, self._t = {}, {}, {}
        self.fact_tok = None
        self._L, self._L_tok = None, None

    @property
    def L(self):
        if self._L is None:
            self._L = timeline_of(self.pr)
        return self._L

    def timeline_cost(self, k, dated, tk):
        if self._L_tok is None:
            self._L_tok = [len(tk.encode(e["text"], add_special_tokens=False)) for e in self.L]
        return self._L_tok[k] + (14 if dated else 4)

    def texts(self, unit):
        if unit not in self._t:
            if unit == "turn":
                self._t[unit] = [u["text"] for u in self.T]
            elif unit == "chunk":
                self._t[unit] = [cs.chunk_dense_text(self.pr, c) for c in self.C]
            elif unit == "user":
                self._t[unit] = [self.T[i]["text"] for i in self.U]
            elif unit == "facts":
                self._t[unit] = [f["text"] for f in self.F]
            elif unit == "timeline":
                self._t[unit] = [e["text"] for e in self.L]
            else:
                raise ValueError(unit)
        return self._t[unit]

    def bm(self, unit):
        if unit not in self._bm:
            self._bm[unit] = BM25(self.texts(unit))
        return self._bm[unit]

    def vec(self, unit):
        if unit not in self._v:
            p = os.path.join(CACHE, "hidx", f"{self.key}-{unit}-{h('n', len(self.texts(unit)))[:6]}.npy")
            if os.path.exists(p):
                self._v[unit] = np.load(p).astype(np.float32)
            else:
                v = load_vecs(self.texts(unit))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp.npy"  # unique: parallel builders of one index
                np.save(tmp, v.astype(np.float16), allow_pickle=False)
                os.replace(tmp, p)
                self._v[unit] = v
        return self._v[unit]

    def fact_cost(self, k, dated, tk):
        if self.fact_tok is None:
            self.fact_tok = [len(tk.encode(f["text"], add_special_tokens=False)) for f in self.F]
        return self.fact_tok[k] + (14 if dated else 4)


class Ranker:
    """Ranked candidate lists per (question, store, unit, index), cached in memory and on disk per question."""

    def __init__(self, pool):
        self.pool = pool
        self.mem = {}

    def _path(self, qid):
        return shard("rank", h("rank", self.pool.name, qid))

    def get(self, hx, q, queries, unit, index, ok):
        """filter by the question's cutoff BEFORE fusion (RRF positions are among admissible units only)."""
        qid = q["qid"]
        if qid not in self.mem:
            p = self._path(qid)
            self.mem[qid] = cs.jload(p) if os.path.exists(p) else {}
            self.mem[qid]["_dirty"] = False
        d = self.mem[qid]
        n = len(hx.texts(unit))
        key = f"{unit}|{index}|{h('qs', *queries)[:10]}|{n}|{q['cutoff']}"
        if key not in d:
            adm = [i for i in range(n) if ok(i)]
            lists = []
            for qq in queries:
                if index in ("bm25", "rrf"):
                    sc = hx.bm(unit).scores(qq)
                    lst = sorted(adm, key=lambda i: -sc[i])
                    if unit == "turn":
                        lst = [i for i in lst if sc[i] > 0]
                    lists.append(lst)
                if index in ("dense", "rrf"):
                    okk = set(adm)
                    lists.append([i for i in np.argsort(-(hx.vec(unit) @ qvec(qq))).tolist() if i in okk])
            d[key] = lists[0] if len(lists) == 1 else rrf(*lists)
            d["_dirty"] = True
        return d[key]

    def flush(self):
        for qid, d in self.mem.items():
            if d.pop("_dirty", False):
                cs.jsave(self._path(qid), d)
            d["_dirty"] = False


def store_context(hx, rk, tk, q, queries, store, cfg, budget):
    T, cut, dated = hx.T, q["cutoff"], cfg["time"] == "dated"
    chrono = cfg["order"] == "chronological"
    if store == "raw" and cfg["granularity"] == "turn":
        ranked = adjust(rk.get(hx, q, queries, "turn", "bm25", lambda i: T[i]["s"] <= cut), lambda i: T[i]["s"], cfg)
        w = cfg["window"]
        groups, used, total = [], set(), 0
        for i in ranked:
            g = [j for j in range(i - w, i + w + 1) if 0 <= j < len(T) and T[j]["s"] == T[i]["s"] and T[j]["s"] <= cut
                 and j not in used]
            cost = sum(T[j]["n"] + (14 if dated else 0) for j in g) + 4
            if not g or total + cost > budget:
                continue
            used.update(g)
            groups.append(g)
            total += cost
        if chrono:
            groups.sort(key=lambda g: g[0])
        return "\n---\n".join("\n".join(render_turn(T[j], dated) for j in g) for g in groups)
    if store == "raw":
        ranked = adjust(rk.get(hx, q, queries, "chunk", cfg["index"], lambda c: T[hx.C[c][0]]["s"] <= cut),
                        lambda c: T[hx.C[c][0]]["s"], cfg, SPREAD_CAP_CHUNK)
        sel = pack(ranked, lambda c: sum(T[i]["n"] for i in hx.C[c]) + (16 if dated else 8), budget)
        if chrono:
            sel = sorted(sel)
        return "\n\n".join(render_chunk(T, hx.C[c], dated) for c in sel)
    if store == "user":
        ranked = adjust(rk.get(hx, q, queries, "user", cfg["index"], lambda k: T[hx.U[k]]["s"] <= cut),
                        lambda k: T[hx.U[k]]["s"], cfg)
        sel = pack(ranked, lambda k: T[hx.U[k]]["n"] + (18 if dated else 4), budget)
        if chrono:
            sel = sorted(sel)
        return "\n".join(render_turn(T[hx.U[k]], dated) for k in sel)
    if store == "facts":
        if not any(f["s"] <= cut for f in hx.F):
            return NO_MEM
        ranked = adjust(rk.get(hx, q, queries, "facts", cfg["index"], lambda k: hx.F[k]["s"] <= cut),
                        lambda k: hx.F[k]["s"], cfg)
        sel = pack(ranked, lambda k: hx.fact_cost(k, dated, tk), budget)
        if chrono:
            sel = sorted(sel, key=lambda k: (hx.F[k]["s"], k))
        return "\n".join(("- [%s] %s" % (hx.F[k]["date"], hx.F[k]["text"])) if dated else ("- " + hx.F[k]["text"])
                         for k in sel)
    if store == "timeline":
        L = hx.L
        if not any(e["s"] <= cut for e in L):
            return NO_MEM
        ranked = adjust(rk.get(hx, q, queries, "timeline", cfg["index"], lambda k: L[k]["s"] <= cut),
                        lambda k: L[k]["s"], cfg)
        sel = pack(ranked, lambda k: hx.timeline_cost(k, dated, tk), budget)
        if chrono:
            sel = sorted(sel, key=lambda k: L[k]["pos"])
        return "\n".join(("- [%s] %s" % (L[k]["date"], L[k]["text"])) if dated else ("- " + L[k]["text"]) for k in sel)
    raise ValueError(store)


def build_memory(hx, rk, tk, q, cfg, subqueries, hopq=()):
    queries = [q["question"]] + (subqueries if cfg["query_plan"] == "decompose" else []) +         (list(hopq) if cfg.get("hops", 0) else [])
    if cfg["second"] == "none":
        return store_context(hx, rk, tk, q, queries, cfg["store"], cfg, cfg["budget"])
    b1 = int(cfg["budget"] * cfg["mix"])
    parts = [(cfg["store"], b1), (cfg["second"], cfg["budget"] - b1)]
    return "\n\n".join(f"[{LABEL[s]}]\n{store_context(hx, rk, tk, q, queries, s, cfg, b)}" for s, b in parts)


def build_prompt(hx, rk, tk, q, cfg, subqueries, hopq=()):
    mem = build_memory(hx, rk, tk, q, cfg, subqueries, hopq)
    return chat_ids(tk, ABSTAIN[cfg["abstain"]].format(memory=mem, qdate=q["qdate"], question=q["question"]) +
                    REASON[cfg.get("reason", "none")])


# typed decision groups (paper: representation/organization, access, assembly) used by complementary crossover
GROUPS = {"build": ["store", "second", "mix", "granularity", "window"], "access": ["index", "query_plan", "hops", "recency"],
          "assembly": ["time", "order", "budget", "spread"], "answer": ["abstain", "reason"], "policy": ["rules"]}


def space_groups(genes):
    """GROUPS restricted to the genes a search may change (base space: exactly the original groups)."""
    gs = {gr: [g for g in v if g in genes] for gr, v in GROUPS.items()}
    return {gr: v for gr, v in gs.items() if v}
GENE_DOC = {
    "store": "primary memory: raw = original dialogue; user = only what the user said; facts = LLM-extracted atomic facts "
             "with absolute dates; timeline = one LLM-written topic line per conversation segment, in conversation "
             "order (a compact overview of everything discussed)",
    "granularity": "unit of the raw store: turn (single turns, lexical retrieval only) or chunk (~1K-token dialogue spans)",
    "window": "for raw turns: also include +-1 neighbouring turns (1) or not (0)",
    "index": "ranking: bm25 (exact words), dense (semantic embedding), rrf (fusion of both)",
    "second": "optional second store sharing the evidence budget (none/raw/user/facts)",
    "mix": "share of the evidence budget given to the primary store when a second store is used (0.75 or 0.5)",
    "time": "show session dates on every record (dated) or not (none)",
    "order": "order evidence by relevance or chronologically",
    "budget": "evidence tokens: 4096, 8192 or 16384",
    "query_plan": "none, or decompose the question into up to 3 sub-queries fused by RRF",
    "abstain": "answering policy: standard, conservative (answer only with explicit support), eager (best guess from "
               "closest records)",
    "hops": "1 = one extra retrieval hop: an LLM reads the top records and writes queries for the missing bridge "
            "facts (people, places, items, events named there), fused with the question by RRF; 0 = off",
    "reason": "reader procedure: none (answer directly); enumerate (list every relevant record with its date, merge "
              "duplicates, count/compare, then 'Final answer:'); chrono (put relevant events on a dated timeline, "
              "resolve relative dates, compute differences step by step, then 'Final answer:')",
    "recency": "boost = fuse the top-60 candidates with a latest-session-first order (favours the newest version of "
               "changed information); none = off",
    "spread": "sessions = evidence from more conversation sessions: at most 1 dialogue chunk (or 2 smaller records) "
              "per session before any further one from the same session; none = off",
}
RULE_DOC = ("rules: a list of at most 6 conditional rules [feature, decision, value]. For questions whose kind is "
            "<feature>, <decision> takes <value> instead of the design's own value. Question kinds are a gold-free "
            "classification of the question text: " + ", ".join(f"{k} ({v})" for k, v in INTENTS.items()) +
            ", other. Decisions allowed in rules: " + ", ".join(RULE_GENES) + ". Example: "
            '[["aggregation", "reason", "enumerate"], ["temporal", "reason", "chrono"]]')



# ================================================================================================ dispatch
def night_ports():
    """Night reader instances (user 2026-11-22: idle GPUs between 00:00 and 08:00 may host extra readers).
    crossing/night_readers.py keeps the registry: 'ports' = every night port (local or tunnelled), 'drain' = ports
    that must get no new requests (shutting down or yielding). Missing/garbled registry = no night ports."""
    try:
        with open(NIGHT_REGISTRY) as f:
            reg = json.load(f)
        return [int(p) for p in reg.get("ports", [])], {int(p) for p in reg.get("drain", [])}
    except (OSError, ValueError, TypeError, AttributeError):
        return [], set()


NIGHT_REGISTRY = os.environ.get("MEMSPACE_NIGHT_REGISTRY",
                                "/home/cks/csemem_aec/crossing/night_readers/registry.json")
MAX_NIGHT = 8  # worker threads are sized for this many extra endpoints


def _conn_lost(exc):
    """the endpoint is gone (refused / reset / closed), as opposed to a slow or bad answer"""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    r = getattr(exc, "reason", exc)
    if isinstance(r, TimeoutError):
        return False
    return isinstance(r, (ConnectionError, http.client.RemoteDisconnected, http.client.IncompleteRead, OSError))


class Dispatcher:
    """Reader requests: per-endpoint concurrency limit, question-group affinity, group leader first.
    2026-11-22: endpoints are re-probed every PROBE seconds, so night readers that come up later are used (spill
    traffic: affinity stays on the base ports), drained or vanished endpoints get no new requests, and a request
    whose endpoint went away is retried on another one. Reader temperature is 0, so the endpoint never changes
    an answer's meaning; only where it is computed."""

    PROBE = 30

    def __init__(self, limit=None, timeout=None):
        # many concurrent searches share the readers: fewer requests in flight per process, and a long wait
        # instead of a client timeout (a timed-out cell leaves its design incomplete)
        self.limit = limit or int(os.environ.get("MEMSPACE_READER_LIMIT", "32"))
        self.timeout = timeout or int(os.environ.get("MEMSPACE_READER_TIMEOUT", "900"))
        self.cv = threading.Condition()
        self.eps = [{"port": p, "url": f"http://127.0.0.1:{p}", "inflight": 0, "limit": self.limit, "up": False}
                    for p in PORTS]
        self.nbase = len(self.eps)
        self._probe()
        if not any(e["up"] for e in self.eps):
            raise RuntimeError("no reader endpoint")
        threading.Thread(target=self._prober, daemon=True).start()

    def _alive(self, url):
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with op.open(url + "/v1/models", timeout=10) as r:
                return MODEL in {m["id"] for m in json.loads(r.read())["data"]}
        except Exception:  # noqa: BLE001
            return False

    def _probe(self):
        night, drain = night_ports()
        with self.cv:
            known = {e["port"]: e for e in self.eps}
        new = [p for p in night if p not in known and p not in EXCLUDED_PORTS][:MAX_NIGHT]
        ports = list(known) + new
        status = {p: p not in drain and self._alive(f"http://127.0.0.1:{p}") for p in ports}
        with self.cv:
            for p in new:
                self.eps.append({"port": p, "url": f"http://127.0.0.1:{p}", "inflight": 0, "limit": self.limit,
                                 "up": False})
            for e in self.eps:
                e["up"] = status.get(e["port"], False)
            self.cv.notify_all()

    def _prober(self):
        while True:
            time.sleep(self.PROBE)
            try:
                self._probe()
            except Exception:  # noqa: BLE001  (the prober must never die)
                pass

    def _down(self, e):
        with self.cv:
            e["up"] = False

    def _acquire(self, pref):
        with self.cv:
            while True:
                e = self.eps[pref % self.nbase]
                if e["up"] and e["inflight"] < e["limit"]:
                    e["inflight"] += 1
                    return e
                # spill only to lightly loaded ones (or anywhere up if the preferred endpoint is down)
                cap = SPILL if e["up"] else 1.0
                free = [x for x in self.eps if x["up"] and x["inflight"] < x["limit"] * cap]
                if free:
                    e = min(free, key=lambda x: x["inflight"])
                    e["inflight"] += 1
                    return e
                self.cv.wait(timeout=1)

    def _release(self, e):
        with self.cv:
            e["inflight"] -= 1
            self.cv.notify_all()

    def call(self, key, ids, max_tokens, meta, group, path=None):
        path = path or shard("reader", key)
        if os.path.exists(path):
            return "reused"
        body = {"model": MODEL, "prompt": [int(x) for x in ids], "max_tokens": max_tokens, "temperature": 0,
                "add_special_tokens": False}
        err = None
        tries = lost = 0
        while tries < 3 and lost < 20:
            e = self._acquire(int(h("aff", group), 16))
            t0 = time.time()
            try:
                op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(e["url"] + "/v1/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with op.open(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read())
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException,
                    ValueError) as exc:
                err = repr(exc)[:300]
                if _conn_lost(exc):  # endpoint went away (night reader stopped): retry elsewhere, not a failure
                    self._down(e)
                    lost += 1
                    time.sleep(1)
                else:
                    tries += 1
                continue
            finally:
                self._release(e)
            rec = {"key": key, "meta": meta, "endpoint": e["url"], "started": t0, "finished": time.time(),
                   "request": {k: v for k, v in body.items() if k != "prompt"}, "prompt_tokens_sent": len(body["prompt"]),
                   "response": resp}
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            os.replace(tmp, path)
            return "new"
        with open(path[:-5] + ".failed", "w") as f:
            f.write(err or "unknown")
        return "failed"

    def run(self, jobs, on_done=None, progress_every=500, out_sub="reader", flat=False):
        """jobs: list of (key, ids, max_tokens, meta, group). Leaders (first job of each group) go first;
        followers start after their leader finished, so the leader's KV blocks are in the prefix cache."""
        if flat:
            os.makedirs(os.path.join(CACHE, out_sub), exist_ok=True)
        where = (lambda k: os.path.join(CACHE, out_sub, k + ".json")) if flat else (lambda k: shard(out_sub, k))
        groups = collections.OrderedDict()
        for j in jobs:
            groups.setdefault(j[4], []).append(j)
        for g in groups.values():
            g.sort(key=lambda j: list(j[1][:4096]))  # adjacent prompts share the longest prefixes
        counts = collections.Counter()
        lock = threading.Lock()
        n_total = len(jobs)
        t0 = time.time()
        done_n = [0]
        events = {g: threading.Event() for g in groups}

        def one(j, leader):
            if not leader:
                events[j[4]].wait()
            try:
                r = self.call(*j, path=where(j[0]))
            finally:
                if leader:
                    events[j[4]].set()
            with lock:
                counts[r] += 1
                done_n[0] += 1
                if done_n[0] % progress_every == 0 or done_n[0] == n_total:
                    print(json.dumps({"reader_done": done_n[0], "of": n_total, **counts,
                                      "seconds": round(time.time() - t0)}), flush=True)
            if on_done:
                on_done(j)

        workers = self.limit * (self.nbase + MAX_NIGHT)  # threads for endpoints that may come up mid-run
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(one, g[0], True) for g in groups.values()]
            futs += [pool.submit(one, j, False) for g in groups.values() for j in g[1:]]
            for f in futs:
                f.result()
        return dict(counts)


def prefix_cache_counters():
    out = {}
    for p in PORTS:
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            txt = op.open(f"http://127.0.0.1:{p}/metrics", timeout=10).read().decode()
            q = float(re.search(r"^vllm:prefix_cache_queries_total\{[^}]*\} (\S+)", txt, re.M).group(1))
            hh = float(re.search(r"^vllm:prefix_cache_hits_total\{[^}]*\} (\S+)", txt, re.M).group(1))
            out[p] = (q, hh)
        except Exception:  # noqa: BLE001
            pass
    return out


# ================================================================================================ judge
def _norm(s):
    return " " + " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split()) + " "


def local_score(pool, q, resp):
    """gold-side metrics that need no LLM judge: multiple-choice letter (PersonaMem) and answer containment
    (MemoryAgentBench FactConsolidation, as its substring-exact-match). None = use the judge."""
    g = pool.gold[q["qid"]]
    m = g.get("metric")
    if m == "mc":
        t = resp.lower()
        x = re.search(r"\(([a-h])\)", t) or re.search(r"^\s*([a-h])\s*(?:[).:]|$)", t) or \
            re.search(r"\b(?:answer|option)(?: is)?[:\s]+\(?([a-h])\b", t)
        return float(bool(x) and x.group(1) == g["letter"])
    if m == "contains":
        r = _norm(resp)
        return float(any(_norm(a) in r for a in g["aliases"]))
    return None


def judge_requests(pool, q, resp):
    g = pool.gold[q["qid"]]
    out = []
    if g.get("metric") in ("mc", "contains"):
        return out
    if q["bench"] == "BEAM":
        for item in g["rubric"]:
            vals = {"question": q["question"], "rubric_item": str(item), "llm_response": resp}
            prompt = re.sub(r"<(question|rubric_item|llm_response)>", lambda x: vals[x[1]], cs.beam_template())
            out.append((prompt, 400))
    else:
        if "lme_task" in g:  # LongMemEval; LoCoMo (temporal questions use the temporal template)
            task, abst = g["lme_task"], g.get("abstention", False)
        else:
            task = {"Dynamic Update": "knowledge-update", "Memory Conflict": "knowledge-update"}.get(q["type"], "single-session-user")
            abst = q["type"] == "Memory Boundary"
        out.append((cs.lme_prompt(task, q["question"], g["answer"], resp, abst), 10))
    return out


class Judge:
    def __init__(self, workers=int(os.environ.get("MEMSPACE_JUDGE_WORKERS", "48"))):
        import aec.openai_runner as orun
        self.orun = orun
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futs = []
        self.counts = collections.Counter()
        self.lock = threading.Lock()

    def _one(self, key, body):
        path = shard("judge", key)
        if os.path.exists(path):
            return "reused"
        err, tries, garbled, t0, told = None, 0, 0, time.time(), 0.0
        while True:  # 2026-11-28 (user): a lost connection waits and re-judges; it is never skipped
            wait = False
            try:
                resp = self.orun._post(body, 120)
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}"
                if e.code not in (429, 500, 502, 503, 504):
                    break
                wait = True
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
                err, wait = repr(e)[:300], True
            except ValueError as e:  # truncated / garbled proxy response: bounded
                err, garbled = repr(e)[:300], garbled + 1
                if garbled >= 30:
                    break
                wait = True
            if wait:
                if time.time() - t0 - told >= 600:
                    told = time.time() - t0
                    print(json.dumps({"judge_waiting_seconds": round(told), "error": err[:120]}), flush=True)
                time.sleep(min(60, 3 * 2 ** min(tries, 5)))
                tries += 1
                continue
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"key": key, "request": body, "response": resp, "received_at": time.time()}, f, ensure_ascii=False)
            os.replace(tmp, path)
            return "new"
        with open(path[:-5] + ".failed", "w") as f:
            f.write(err or "unknown")
        return "failed"

    def submit(self, prompt, max_tokens):
        key = judge_key(prompt, max_tokens)
        with self.lock:
            if not hasattr(self, "inflight"):
                self.inflight = set()
            if key in self.inflight or os.path.exists(shard("judge", key)):  # identical prompt: never pay twice
                self.counts["reused"] += 1
                return key
            self.inflight.add(key)
        body = {"model": JUDGE_MODEL, "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]}

        def run():
            r = self._one(key, body)
            with self.lock:
                self.counts[r] += 1
        self.futs.append(self.pool.submit(run))
        return key

    def wait(self):
        for f in self.futs:
            f.result()
        self.futs = []
        return dict(self.counts)


def judge_score(key, bench):
    p = shard("judge", key)
    if not os.path.exists(p):
        return None
    return cs.grade(cs.jload(p)["response"]["choices"][0]["message"]["content"] or "", bench)


# ================================================================================================ evaluate
class Evaluator:
    def __init__(self, pool, qids):
        self.pool, self.qids = pool, qids
        self.tk = cs.tk()
        self.rk = Ranker(pool)
        self.build = lambda hx, q, cfg, subs, hops=(): build_prompt(hx, self.rk, self.tk, q, cfg, subs, hops)  # overridable
        self.by_hist = collections.defaultdict(list)
        for qid in qids:
            self.by_hist[pool.questions[qid]["history"]].append(qid)
        self.intents, self.hops, self.qfeats = None, None, None
        self.reason_keys = set()  # reader keys of reasoning prompts (graded on their final answer line)

    def answer_text(self, key):
        p = shard("reader", key)
        if not os.path.exists(p):
            return None
        t = resp_text(p)
        return final_answer(t) if key in self.reason_keys else t

    def prepare(self, designs, disp):
        """canonical configs + the per-question side inputs they need (all cached, shared by every design):
        intents (rules), sub-queries (decompose), hop queries (hops), timeline."""
        designs = {d: canon(c) for d, c in designs.items()}
        if any(c["rules"] or c["routes"] for c in designs.values()):
            if self.intents is None:
                self.intents = question_intents(self.pool, self.qids, disp)
            if self.qfeats is None:
                self.qfeats = {q: features_of(self.intents.get(q, "other"), self.pool.questions[q]["question"])
                               for q in self.qids}

        def uses(g, v):
            return any(c[g] == v or any(r[1] == g and r[2] == v for r in c["rules"]) or
                       any(t[g] == v for _, t in c["routes"]) for c in designs.values())
        subs = self.subqueries(disp) if uses("query_plan", "decompose") else {}
        if uses("hops", 1) and self.hops is None:
            self.hops = self.hopqueries(disp)
        if uses("store", "timeline"):
            ensure_timeline(self.pool, list(self.by_hist), disp)
        need_facts = uses("store", "facts") or uses("second", "facts")
        return designs, subs, need_facts

    def cells_of(self, hx, q, designs, subs):
        """(design id, effective cfg, prompt ids, max tokens) per design that can answer q on this history."""
        out = []
        feats = (self.qfeats or {}).get(q["qid"]) or frozenset({(self.intents or {}).get(q["qid"], "other")})
        for did, cfg in designs.items():
            e = effective(cfg, feats) if cfg["rules"] or cfg["routes"] else cfg
            if "facts" in (e["store"], e["second"]) and not hx.F:
                continue
            if e["store"] == "timeline" and not hx.L:
                continue
            ids = self.build(hx, q, e, subs.get(q["qid"], []), (self.hops or {}).get(q["qid"], [])) if e["hops"] \
                else self.build(hx, q, e, subs.get(q["qid"], []))  # 4-argument overrides (param search) still work
            out.append((did, e, ids, reader_tokens(e)))
        return out

    def hopqueries(self, disp):
        """one cached call per question: a design-independent probe (top raw chunks, rrf, dated) -> <= 2 queries."""
        probe = canon({"store": "raw", "granularity": "chunk", "index": "rrf", "time": "dated",
                       "order": "chronological"})
        jobs, keys = [], {}
        for hid, qids in self.by_hist.items():
            hx = HIndex(self.pool, hid, False)
            for qid in qids:
                q = self.pool.questions[qid]
                mem = store_context(hx, self.rk, self.tk, q, [q["question"]], "raw", probe, HOP_BUDGET) or NO_MEM
                ids = chat_ids(self.tk, HOP.format(memory=mem, question=q["question"]))
                k = reader_key(ids, HOP_MAX_TOKENS)
                keys[qid] = k
                if not os.path.exists(shard("reader", k)):
                    jobs.append((k, np.asarray(ids, np.int32), HOP_MAX_TOKENS, {"hop": qid}, "hop-" + qid))
            self.rk.flush()
        if jobs:
            print("hop calls", len(jobs), disp.run(jobs, progress_every=200), flush=True)
        out = {}
        for qid, k in keys.items():
            p = shard("reader", k)
            lines = resp_text(p).splitlines() if os.path.exists(p) else []
            subs = [re.sub(r"^[\-\*\d\.\)\s]+", "", x).strip() for x in lines]
            out[qid] = [x for x in subs if 3 <= len(x) <= 300 and x.upper().strip(". ") != "NONE"][:2]
        ensure_vectors([x for v in out.values() for x in v])
        return out

    def subqueries(self, disp):
        """one cached planning call per question (shared by all decompose designs)."""
        jobs, keys = [], {}
        for qid in self.qids:
            q = self.pool.questions[qid]
            ids = chat_ids(self.tk, PLAN.format(question=q["question"]))
            k = reader_key(ids, 96)
            keys[qid] = k
            if not os.path.exists(shard("reader", k)):
                jobs.append((k, np.asarray(ids, np.int32), 96, {"plan": qid}, "plan-" + qid))
        if jobs:
            print("planning calls", len(jobs), disp.run(jobs, progress_every=200), flush=True)
        out = {}
        for qid, k in keys.items():
            p = shard("reader", k)
            lines = resp_text(p).splitlines() if os.path.exists(p) else []
            subs = [re.sub(r"^[\-\*\d\.\)\s]+", "", x).strip() for x in lines]
            out[qid] = [s for s in subs if 3 <= len(s) <= 300][:3]
        ensure_vectors([s for v in out.values() for s in v])
        return out

    def evaluate(self, designs, disp, judge):
        """designs: {design_id: cfg}. Returns {design_id: {qid: score}} and token stats."""
        designs, subs, need_facts = self.prepare(designs, disp)
        jobs, cells = [], {}
        hits = 0
        t0 = time.time()
        for hid, qids in self.by_hist.items():
            hx = HIndex(self.pool, hid, need_facts)
            for qid in qids:
                q = self.pool.questions[qid]
                for did, e, ids, mt in self.cells_of(hx, q, designs, subs):
                    k = reader_key(ids, mt)
                    if mt != READER_MAX_TOKENS:
                        self.reason_keys.add(k)
                    cells[(did, qid)] = (k, len(ids))
                    if os.path.exists(shard("reader", k)):
                        hits += 1
                    else:
                        jobs.append((k, np.asarray(ids, np.int32), mt, {"qid": qid, "design": did}, qid))
            self.rk.flush()
        uniq = {j[0]: j for j in jobs}
        jobs = list(uniq.values())
        print(json.dumps({"cells": len(cells), "reader_cache_hits": hits, "new_reader_calls": len(jobs),
                          "assemble_seconds": round(time.time() - t0)}), flush=True)

        submitted = set()
        sub_lock = threading.Lock()

        def on_done(j):
            t = self.answer_text(j[0])
            if t is None:  # failed call: leave it unsubmitted so a retry can still be judged
                return
            with sub_lock:
                if j[0] in submitted:
                    return
                submitted.add(j[0])
            q = self.pool.questions[j[3]["qid"]]
            for prompt, mt in judge_requests(self.pool, q, t):
                judge.submit(prompt, mt)

        before = prefix_cache_counters()
        rstat = disp.run(jobs, on_done=on_done) if jobs else {}
        for rnd in range(1, 3):  # retry failed reader calls so designs stay complete
            miss = [j for j in jobs if not os.path.exists(shard("reader", j[0]))]
            if not miss:
                break
            print(json.dumps({"retry_round": rnd, "missing_reader_calls": len(miss)}), flush=True)
            rstat[f"retry{rnd}"] = disp.run(miss, on_done=on_done)
        after = prefix_cache_counters()
        dq = sum(after[p][0] - before.get(p, (0, 0))[0] for p in after)
        dh = sum(after[p][1] - before.get(p, (0, 0))[1] for p in after)
        # judge everything (cached cells included; their judgments are reused when present)
        for (did, qid), (k, n) in cells.items():
            if k in submitted:
                continue
            t = self.answer_text(k)
            if t is not None:
                submitted.add(k)
                for prompt, mt in judge_requests(self.pool, self.pool.questions[qid], t):
                    judge.submit(prompt, mt)
        jstat = judge.wait()
        scores = collections.defaultdict(dict)
        tokens = collections.defaultdict(list)
        for (did, qid), (k, n) in cells.items():
            t = self.answer_text(k)
            if t is None:
                continue
            q = self.pool.questions[qid]
            ls = local_score(self.pool, q, t)
            vals = [ls] if ls is not None else \
                [judge_score(judge_key(pr, mt), q["bench"]) for pr, mt in judge_requests(self.pool, q, t)]
            vals = [v for v in vals if v is not None]
            if vals:
                scores[did][qid] = float(np.mean(vals))
                tokens[did].append(n)
        stats = {"reader": rstat, "judge": jstat, "prefix_cache_hit_rate": round(dh / dq, 4) if dq else None,
                 "prefix_tokens_queried": dq, "seconds": round(time.time() - t0)}
        self.last_cells = cells
        return scores, {d: float(np.mean(v)) for d, v in tokens.items()}, stats

    def cell_keys(self, designs, disp=None):
        """(design, qid) -> reader cache key, rebuilt by re-assembly (no model calls when all prompts are cached)."""
        designs, subs, need_facts = self.prepare(designs, disp)
        out = {}
        for hid, qids in self.by_hist.items():
            hx = HIndex(self.pool, hid, need_facts)
            for qid in qids:
                for did, e, ids, mt in self.cells_of(hx, self.pool.questions[qid], designs, subs):
                    out[(did, qid)] = reader_key(ids, mt)
                    if mt != READER_MAX_TOKENS:
                        self.reason_keys.add(out[(did, qid)])
            self.rk.flush()
        return out


def summarise(pool, qids, sc, weights):
    by = collections.defaultdict(list)
    bt = collections.defaultdict(list)
    for qid in qids:
        if qid in sc:
            q = pool.questions[qid]
            by[q["bench"]].append(sc[qid])
            bt[f"{q['bench']}/{q['type']}"].append(sc[qid])
    bench = {b: round(float(np.mean(v)), 4) for b, v in by.items()}
    expected = collections.Counter(pool.questions[q]["bench"] for q in qids)
    complete = all(len(by[b]) == expected[b] for b in expected)
    w = {b: weights.get(b, 1.0) for b in expected}
    obj = sum(w[b] * bench.get(b, 0.0) for b in w) / sum(w.values()) if complete else None
    return {"objective": None if obj is None else round(obj, 4), "bench": bench,
            "n": {b: len(v) for b, v in by.items()}, "types": {t: round(float(np.mean(v)), 3) for t, v in bt.items()}}
