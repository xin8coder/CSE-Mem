"""Label-free history descriptors (no model call, no question, no answer).

  struct8  length (log2 records), sessions, records per session, words per record, fractions of document / system /
           assistant records, fraction of conversational records with a named speaker prefix
  flux12   the 12 conversation-level features of FluxMem (Lu et al. 2026, Table 5), computed locally: pages =
           sessions; entities = capitalised tokens; topics and semantic spread from the cached dense turn vectors;
           time features from session dates when they parse
Chosen by cross-fitted routing on S (feature_test.py): struct8+flux12 matched benchmark-label routing.
"""
import collections
import math
import re

import numpy as np

NAMED = re.compile(r"^[A-Z][\w.'-]{1,20}( [A-Z][\w.'-]{1,20})?: ")
CAPW = re.compile(r"(?<![.!?:]\s)(?<!^)\b[A-Z][a-z]{2,}\b")
REL = {"than", "compared", "compare", "because", "therefore", "since", "before", "after", "same", "different",
       "related", "relation", "both", "between", "versus", "vs", "whereas", "while", "depends", "depend", "refer",
       "refers", "mentioned", "similar", "unlike"}
COND = re.compile(r"\b(if|what if|should i|whether|in case)\b", re.I)
YEAR = re.compile(r"\b(19|20)\d\d\b")
STRUCT8_KEYS = ["turns_log2", "sessions", "turns_per_session", "words_per_turn", "frac_document", "frac_system",
                "frac_assistant", "frac_named_speaker"]
FLUX_KEYS = ["page_count", "avg_page_length", "entity_density", "relation_indicators", "topic_diversity",
             "topic_transitions", "qna_pattern", "decision_tree", "entity_centric", "time_span", "temporal_density",
             "semantic_complexity"]
VERSION = "hf-v1"


def parse_date(s):
    from dateutil import parser
    s = str(s)
    if not YEAR.search(s):
        return None
    s = re.sub(r"\(.*?\)", " ", s).replace(" on ", " ")
    try:
        return parser.parse(s)
    except Exception:  # noqa: BLE001
        return None


def struct8(t):
    n = max(1, len(t))
    roles = collections.Counter(x.get("role", "") for x in t)
    conv = [x for x in t if x.get("role") in ("user", "assistant")]
    sess = len({x.get("s") for x in t})
    return [math.log2(n), sess, n / max(1, sess), sum(len(str(x.get("text", "")).split()) for x in t) / n,
            roles["document"] / n, roles["system"] / n, roles["assistant"] / n,
            sum(1 for x in conv if NAMED.match(str(x.get("text", "")))) / max(1, len(conv))]


def flux12(t, load_vecs, seed=0):
    rng = np.random.default_rng(seed)
    pages = collections.OrderedDict()
    for x in t:
        pages.setdefault(x.get("s"), []).append(x)
    P = list(pages.values())
    words = [sum(len(str(x.get("text", "")).split()) for x in p) for p in P]
    ent_cnt, ent_all, rel, nw = [], collections.Counter(), 0, 0
    for p in P:
        txt = " ".join(str(x.get("text", "")) for x in p)
        e = CAPW.findall(txt)
        ent_cnt.append(len(e))
        ent_all.update(e)
        toks = re.findall(r"[a-z]+", txt.lower())
        rel += sum(1 for w in toks if w in REL)
        nw += len(toks)
    conv = [x for x in t if x.get("role") != "document"]
    qna = sum(1 for x in conv if str(x.get("text", "")).rstrip().endswith("?")) / max(1, len(conv))
    cond = sum(1 for x in conv if COND.search(str(x.get("text", "")))) / max(1, len(conv))
    tot = sum(ent_all.values())
    centric = sum(c for _, c in ent_all.most_common(5)) / tot if tot else 0.0
    dates = [d for d in (parse_date(p[0].get("date", "")) for p in P) if d is not None]
    span = (max(dates) - min(dates)).total_seconds() / 86400 if len(dates) >= 2 else 0.0
    sel = np.linspace(0, len(P) - 1, min(60, len(P))).round().astype(int) if P else []
    V = []
    for i in sorted(set(sel)):
        tx = [str(x.get("text", "")) for x in P[i] if str(x.get("text", ""))]
        if len(tx) > 6:
            tx = [tx[j] for j in sorted(rng.choice(len(tx), 6, replace=False))]
        try:
            v = load_vecs(tx).mean(0)
            V.append(v / (np.linalg.norm(v) + 1e-9))
        except FileNotFoundError:
            pass
    V = np.array(V)
    if len(V) >= 2:
        from scipy.cluster.hierarchy import fcluster, linkage
        c = V.mean(0)
        c /= np.linalg.norm(c) + 1e-9
        disp = float((1 - V @ c).mean())
        ntop = len(set(fcluster(linkage(V, method="average", metric="cosine"), 0.5, criterion="distance")))
        trans = float((1 - (V[1:] * V[:-1]).sum(1)).mean())
    else:
        disp, ntop, trans = 0.0, 1, 0.0
    mw = float(np.mean(words)) if words else 0.0
    return [math.log2(max(1, len(P))), math.log1p(mw), 100 * float(np.mean(ent_cnt)) / max(1.0, mw) if words else 0.0,
            100 * rel / max(1, nw), math.log2(ntop), trans, qna, cond, centric, math.log1p(span),
            math.log1p(len(P) / max(1.0, span)) if dates else 0.0, disp]


def describe(t, load_vecs, which):
    """feature vector and named values of one history (turn list)."""
    s8 = struct8(t)
    named = dict(zip(STRUCT8_KEYS, s8))
    if which == "struct8":
        return s8, named
    fx = flux12(t, load_vecs)
    named.update(zip(FLUX_KEYS, fx))
    return (fx if which == "flux12" else s8 + fx), named
