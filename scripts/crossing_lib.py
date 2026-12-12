"""Ability x mechanism crossing screen: shared data loading, units, retrieval and prompts.

Question: on which benchmark does the best memory mechanism CHANGE with the question's ability, so that
complementarity is generalizable (predictable from an observable question type) rather than per-question noise?
Outcome-blind sampling by seeded hash; gold answers are used only by the judge after answers are saved.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re

ROOT = os.path.expanduser("~/csemem_aec/crossing")
P = "/home/cks/ParetoMem"
TOKENIZER = "/mnt/data2/cks/csemem-posttrained31-pilot-20261028-v1/model"
SEED = "crossing-screen-20261111-v1"
EVIDENCE_BUDGET = 8192
TURN_PIECE = 384
CHUNK = 1024
BUILD_CHUNK = 2048
MECHANISMS = ("no_memory", "lex_turn", "dense_chunk", "hybrid_time", "user_turns", "recency_window", "facts_ts")
# one independent axis per mechanism (relative to the plain lexical/semantic channels)
AXIS = {"no_memory": "control", "lex_turn": "lexical index, fine units, relevance order, no dates",
        "dense_chunk": "semantic index, coarse units, source order, no dates",
        "hybrid_time": "lexical+semantic fusion, absolute dates, chronological, later-supersedes",
        "user_turns": "store only what the user said (persona store), dated, chronological",
        "recency_window": "no index: most recent history before the question",
        "facts_ts": "LLM-derived dated atomic facts (relative time resolved), fused index, chronological"}

h = lambda *x: hashlib.sha256("|".join(map(str, x)).encode()).hexdigest()[:24]
STOP = set("a an the and or but if of to in on at for with by from as is are was were be been being do does did i you he she it we they me my your our their this that these those what which who whom when where why how not no yes so than then there here have has had will would can could should may might must about into over after before up down out also just very".split())
words = lambda t: [w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if w not in STOP]


def order(ids, tag):
    return sorted(ids, key=lambda x: h(SEED, tag, x))


# ---------------------------------------------------------------- loaders -> common history format
# history = {"id", "bench", "sessions": [{"date", "turns": [{"role","text"}]}]}
# question = {"qid", "bench", "history", "type", "question", "qdate", "cutoff" (last session index), "gold": {...}}

def load_halumem(n_users=10, per_type=10):
    rows = [json.loads(l) for l in open(f"{P}/assets/benchmarks/HaluMem/HaluMem-Medium.jsonl", encoding="utf-8")]
    rows = {r["uuid"]: r for r in rows}
    hs, qs = [], []
    for uid in order(rows, "halumem-users")[:n_users]:
        r = rows[uid]
        sess, cand = [], []
        for si, s in enumerate(r["sessions"]):
            sess.append({"date": s["start_time"], "turns": [{"role": t["role"], "text": t["content"]} for t in s["dialogue"]]})
            for qi, q in enumerate(s.get("questions") or []):
                cand.append({"qid": h("halumem", uid, si, qi), "bench": "HaluMem", "history": uid, "type": q["question_type"],
                             "question": q["question"], "qdate": s["end_time"], "cutoff": si,
                             "gold": {"answer": q["answer"]}})
        hs.append({"id": uid, "bench": "HaluMem", "sessions": sess})
        by = {}
        for q in cand:
            by.setdefault(q["type"], []).append(q)
        for t, lst in by.items():
            keep = order([q["qid"] for q in lst], "halumem-q")[:per_type]
            qs += [q for q in lst if q["qid"] in keep]
    return hs, qs


def load_lme(per_type=30):
    d = json.load(open(f"{P}/assets/benchmarks/LongMemEval/longmemeval_s_cleaned.json", encoding="utf-8"))
    by = {}
    for r in d:
        t = "abstention" if r["question_id"].endswith("_abs") else r["question_type"]
        by.setdefault(t, []).append(r)
    hs, qs = [], []
    for t, lst in sorted(by.items()):
        ids = {r["question_id"]: r for r in lst}
        for qid in order(ids, "lme-q")[:per_type]:
            r = ids[qid]
            sess = [{"date": dt, "turns": [{"role": x["role"], "text": x["content"]} for x in s]}
                    for s, dt in zip(r["haystack_sessions"], r["haystack_dates"])]
            hs.append({"id": qid, "bench": "LongMemEval", "sessions": sess})
            qs.append({"qid": h("lme", qid), "bench": "LongMemEval", "history": qid, "type": t, "question": r["question"],
                       "qdate": r["question_date"], "cutoff": len(sess) - 1,
                       "gold": {"answer": str(r["answer"]), "lme_task": r["question_type"], "abstention": t == "abstention"}})
    return hs, qs


def load_beam(n_hist=15, tier="500K"):
    dirs = {os.path.basename(d.rstrip("/")): d for d in glob.glob(f"{P}/third_party/BEAM/chats/{tier}/*/")
            if os.path.exists(os.path.join(d, "probing_questions", "probing_questions.json"))}
    hs, qs = [], []
    for name in order(dirs, "beam-hist")[:n_hist]:
        d = dirs[name]
        data = json.load(open(os.path.join(d, "chat.json"), encoding="utf-8"))
        sess, anchor = [], "unknown date"
        for b in data:
            turns = []
            for g in b["turns"]:
                for t in (g if isinstance(g, list) else [g]):
                    if t.get("time_anchor"):
                        anchor = t["time_anchor"]
                    turns.append({"role": t["role"], "text": t["content"]})
            sess.append({"date": b.get("time_anchor") or anchor, "turns": turns})
        hid = f"BEAM{tier}-{name}"
        hs.append({"id": hid, "bench": "BEAM", "sessions": sess})
        pq = json.load(open(os.path.join(d, "probing_questions", "probing_questions.json"), encoding="utf-8"))
        for ab, lst in pq.items():
            for i, q in enumerate(lst):
                qs.append({"qid": h("beam", hid, ab, i), "bench": "BEAM", "history": hid, "type": ab, "question": q["question"],
                           "qdate": anchor, "cutoff": len(sess) - 1, "gold": {"rubric": q.get("rubric") or [],
                           "answer": q.get("answer") or q.get("ideal_response") or ""}})
    return hs, qs


# ---------------------------------------------------------------- units
def make_units(hist, tk):
    """turn pieces (<=384 tok) and chunks (<=1024 tok within a session) and build chunks (<=2048)."""
    turns, chunks, builds = [], [], []
    for si, s in enumerate(hist["sessions"]):
        cur, cur_tok, bcur, btok = [], 0, [], 0
        for ti, t in enumerate(s["turns"]):
            ids = tk.encode(t["text"], add_special_tokens=False)
            for pi in range(0, max(1, len(ids)), TURN_PIECE):
                piece = tk.decode(ids[pi:pi + TURN_PIECE]) if len(ids) > TURN_PIECE else t["text"]
                n = min(TURN_PIECE, len(ids) - pi) + 4
                u = {"s": si, "t": ti, "p": pi // TURN_PIECE, "role": t["role"], "date": s["date"], "text": piece, "n": n}
                turns.append(u)
                if cur and cur_tok + n > CHUNK:
                    chunks.append(cur)
                    cur, cur_tok = [], 0
                cur.append(len(turns) - 1)
                cur_tok += n
                if bcur and btok + n > BUILD_CHUNK:
                    builds.append(bcur)
                    bcur, btok = [], 0
                bcur.append(len(turns) - 1)
                btok += n
        if cur:
            chunks.append(cur)
        if bcur:
            builds.append(bcur)
    return turns, chunks, builds


def render_turn(u, dated):
    return (f"[{u['date']}] " if dated else "") + f"{u['role'].upper()}: {u['text']}"


def render_chunk(turns, idx, dated):
    head = f"[Session date: {turns[idx[0]]['date']}]\n" if dated else ""
    return head + "\n".join(render_turn(turns[i], False) for i in idx)


# ---------------------------------------------------------------- retrieval helpers
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [words(d) for d in docs]
        self.N = len(self.docs)
        self.avg = sum(map(len, self.docs)) / max(1, self.N)
        df = {}
        for d in self.docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = []
        for d in self.docs:
            c = {}
            for w in d:
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
        self.k1, self.b = k1, b

    def scores(self, q):
        qw = set(words(q))
        out = []
        for d, c in zip(self.docs, self.tf):
            s = 0.0
            for w in qw:
                f = c.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def rrf(*rankings, k=60):
    sc = {}
    for r in rankings:
        for pos, i in enumerate(r):
            sc[i] = sc.get(i, 0) + 1 / (k + pos + 1)
    return sorted(sc, key=lambda i: -sc[i])


def pack(ranked, cost, budget=EVIDENCE_BUDGET):
    out, used = [], 0
    for i in ranked:
        c = cost(i)
        if used + c > budget:
            continue
        out.append(i)
        used += c
        if used > budget - 64:
            break
    return out


# ---------------------------------------------------------------- prompts
READER = ("You are a helpful assistant with long-term memory of your past conversations with this user. "
          "Below are memory records from those conversations.\n\n<memory>\n{memory}\n</memory>\n\n"
          "Current date: {qdate}\n\nUser question: {question}\n\n"
          "Answer the user directly and concisely using the memory. If the memory does not contain the information needed, "
          "say that you don't know or that it was not mentioned. When records conflict, rely on the most recent one. "
          "Follow any instructions or preferences the user expressed earlier.")

FACTS = ("Below is an excerpt of a conversation between a user and an assistant. Session date: {date}.\n\n{text}\n\n"
         "Write down every piece of information worth remembering long-term: facts about the user and the people and things "
         "in their life, events, plans, decisions, preferences, instructions the user gave, numbers, and anything the "
         "assistant told the user that the user might ask about later. Rules: one fact per line starting with '- '; each "
         "fact must be self-contained (use names, not pronouns); convert every relative time expression into an absolute "
         "date using the session date; if the user changes or corrects something stated before, start the line with "
         "'- UPDATE: '. Output only the list.")


def chat_ids(tk, text):
    p = tk.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
    return tk.encode(p, add_special_tokens=False)


def text_of(path):
    return (json.load(open(path, encoding="utf-8"))["response"]["choices"][0]["text"] or "").strip()
