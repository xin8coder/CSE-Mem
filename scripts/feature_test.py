"""Which features define useful groups for routing? (S only; R and T are not read.)

Feature sets
  struct9     the 9 structural history descriptors used by cse3/cse4 (incl. the persona keyword)
  struct8     struct9 without the persona keyword
  flux12      the 12 conversation-level features of FluxMem (Lu et al. 2026, Table 5), computed locally:
              pages = sessions; entities = capitalised tokens; topics / semantics from the cached dense turn vectors
  struct8+flux12
  intent      LLM question intent (one cached local-reader call per question, 9 categories)   [question level]
  qemb        k-means on the cached dense question vectors                                   [question level]
  struct8xintent, flux12xintent   history type x question intent
  bench       benchmark label (reference only, uses labels)

Protocol: M random halves of the S histories (A = fit, B = test). On A: standardise, Ward clustering with k chosen by
silhouette (2..8), route every group to its best library program, gated (history-bootstrap LCB10 vs P0 > 0 on A,
else P0) and ungated (argmax on A). Unseen B histories join the nearest A centroid. Score on B: routed minus P0,
benchmark-balanced (the reporting metric; labels used only for scoring) and question mean.

  feature_test.py features            -> descriptor cache + silhouette/purity diagnostics on all of S
  feature_test.py run <libeval_exp>   -> cross-fitted routing gains
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memprog as mp  # noqa: E402
import memspace as ms  # noqa: E402

ROOT = "/home/cks/csemem_aec"
POOL = ROOT + "/pool-v2-20261113"
SQ = os.environ.get("FT_QIDS", ROOT + "/configs/memspace/v3-S-20261114.qids.json")
OUT = ROOT + "/crossing/feature_test_v3s"
EXP = "/mnt/data2/cks/csemem-memspace-experiments/"
NAMED = re.compile(r"^[A-Z][\w.'-]{1,20}( [A-Z][\w.'-]{1,20})?: ")
CAPW = re.compile(r"(?<![.!?:]\s)(?<!^)\b[A-Z][a-z]{2,}\b")
REL = {"than", "compared", "compare", "because", "therefore", "since", "before", "after", "same", "different",
       "related", "relation", "both", "between", "versus", "vs", "whereas", "while", "depends", "depend", "refer",
       "refers", "mentioned", "similar", "unlike"}
COND = re.compile(r"\b(if|what if|should i|whether|in case)\b", re.I)
YEAR = re.compile(r"\b(19|20)\d\d\b")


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


def struct9(t):
    n = max(1, len(t))
    roles = collections.Counter(x.get("role", "") for x in t)
    conv = [x for x in t if x.get("role") in ("user", "assistant")]
    sess = len({x.get("s") for x in t})
    first = " ".join(str(x.get("text", "")) for x in t[:3]).lower()
    return [math.log2(n), sess, n / max(1, sess), sum(len(str(x.get("text", "")).split()) for x in t) / n,
            roles["document"] / n, roles["system"] / n, roles["assistant"] / n,
            sum(1 for x in conv if NAMED.match(str(x.get("text", "")))) / max(1, len(conv)),
            float("persona" in first)]


def flux12(t, rng):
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
    # page embeddings: mean of up to 6 cached turn vectors, up to 60 pages
    sel = np.linspace(0, len(P) - 1, min(60, len(P))).round().astype(int) if P else []
    V = []
    for i in sorted(set(sel)):
        tx = [str(x.get("text", "")) for x in P[i] if str(x.get("text", ""))]
        if len(tx) > 6:
            tx = [tx[j] for j in sorted(rng.choice(len(tx), 6, replace=False))]
        try:
            v = ms.load_vecs(tx).mean(0)
            V.append(v / (np.linalg.norm(v) + 1e-9))
        except FileNotFoundError:
            pass
    V = np.array(V)
    if len(V) >= 2:
        cos_next = (V[1:] * V[:-1]).sum(1)
        c = V.mean(0)
        c /= np.linalg.norm(c) + 1e-9
        disp = float((1 - V @ c).mean())
        from scipy.cluster.hierarchy import fcluster, linkage
        ntop = len(set(fcluster(linkage(V, method="average", metric="cosine"), 0.5, criterion="distance")))
        trans = float((1 - cos_next).mean())
    else:
        disp, ntop, trans = 0.0, 1, 0.0
    return [math.log2(max(1, len(P))), math.log1p(np.mean(words) if words else 0), 100 * np.mean(ent_cnt) /
            max(1, np.mean(words)) if words else 0, 100 * rel / max(1, nw), math.log2(ntop), trans, qna, cond,
            centric, math.log1p(span), math.log1p(len(P) / max(1.0, span)) if dates else 0.0, disp]


FLUX_KEYS = ["page_count", "avg_page_length", "entity_density", "relation_indicators", "topic_diversity",
             "topic_transitions", "qna_pattern", "decision_tree", "entity_centric", "time_span", "temporal_density",
             "semantic_complexity"]
S9_KEYS = ["turns_log2", "sessions", "turns_per_session", "words_per_turn", "frac_document", "frac_system",
           "frac_assistant", "frac_named_speaker", "persona_preamble"]


def features():
    pool = ms.Pool(POOL)
    qids = json.load(open(SQ))
    hs = sorted({pool.questions[q]["history"] for q in qids})
    rng = np.random.default_rng(0)
    D = {}
    for i, h in enumerate(hs):
        t = pool.prep(h)["turns"]
        D[h] = {"struct9": struct9(t), "flux12": [float(v) for v in flux12(t, rng)]}
        if i % 50 == 0:
            print("features", i, len(hs), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(D, open(f"{OUT}/hist_features.json", "w"))
    bench = {pool.questions[q]["history"]: pool.questions[q]["bench"] for q in qids}
    diag = {}
    for name, f in feature_sets_hist().items():
        X = np.array([f(D[h]) for h in hs])
        lab, k, sil = ward_auto(X)
        diag[name] = {"k": k, "silhouette": sil, "nmi_vs_bench": nmi(lab, [bench[h] for h in hs]),
                      "groups": {int(g): dict(collections.Counter(bench[h] for h, l in zip(hs, lab) if l == g))
                                 for g in sorted(set(lab))}}
        print(json.dumps({name: diag[name]}), flush=True)
    means = {b: np.mean([D[h]["flux12"] for h in hs if bench[h] == b], 0).round(3).tolist() for b in sorted(set(bench.values()))}
    json.dump({"diag": diag, "flux_means_by_bench": means, "flux_keys": FLUX_KEYS}, open(f"{OUT}/diag.json", "w"),
              indent=1)
    print(json.dumps({"flux_means_by_bench": means, "keys": FLUX_KEYS}), flush=True)


def feature_sets_hist():
    return {"struct9": lambda d: d["struct9"], "struct8": lambda d: d["struct9"][:8], "flux12": lambda d: d["flux12"],
            "struct8+flux12": lambda d: d["struct9"][:8] + d["flux12"]}


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return round(float(normalized_mutual_info_score(list(map(str, a)), list(map(str, b)))), 3)


def ward_auto(X, kmax=8, Xfit=None):
    """fit on X (standardised on X); returns labels of X, k, silhouette."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    L = linkage(Z, method="ward")
    best = None
    for k in range(2, min(kmax, len(X) - 1) + 1):
        lab = fcluster(L, k, criterion="maxclust")
        if len(set(lab)) < 2:
            continue
        s = float(silhouette_score(Z, lab))
        if best is None or s > best[2] + 1e-9:
            best = (lab, k, round(s, 4))
    return best


def fit_assign(XA, XB, kmax=8):
    lab, k, sil = ward_auto(XA, kmax)
    mu, sd = XA.mean(0), XA.std(0) + 1e-9
    ZA, ZB = (XA - mu) / sd, (XB - mu) / sd
    gs = sorted(set(lab))
    C = np.array([ZA[lab == g].mean(0) for g in gs])
    lb = np.array(gs)[((ZB[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)]
    return lab, lb, k


def kmeans_assign(XA, XB, kmax=8, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = None
    for k in range(2, kmax + 1):
        km = KMeans(k, n_init=4, random_state=seed).fit(XA)
        s = silhouette_score(XA, km.labels_, sample_size=min(2000, len(XA)), random_state=seed)
        if best is None or s > best[0]:
            best = (s, km, k)
    return best[1].labels_, best[1].predict(XB), best[2]


def run(exp):
    pool = ms.Pool(POOL)
    qids = json.load(open(SQ))
    Q = [pool.questions[q] for q in qids]
    hist = np.array([q["history"] for q in Q])
    unit = np.array([f"{q['bench']}|{q.get('cluster', q['history'])}" for q in Q])
    bench = np.array([q["bench"] for q in Q])
    # library records
    names = json.load(open(EXP + exp + "/config.json"))["library"]
    pid = {mp.prog_id(mp.canon(mp.SEEDS[n])): n for n in names}
    U = {}
    for line in open(EXP + exp + "/per_question.jsonl"):
        r = json.loads(line)
        if r["id"] in pid and all(q in r["scores"] for q in qids):
            U[pid[r["id"]]] = np.array([r["scores"][q] for q in qids])
    lib = sorted(U)
    P0 = "rag_hybrid"
    assert P0 in U, "P0 missing"
    print(json.dumps({"library_complete": len(lib), "of": len(names)}), flush=True)
    D = json.load(open(f"{OUT}/hist_features.json"))
    intents = ms.question_intents(pool, qids, ms.Dispatcher())
    intent = np.array([intents.get(q, "other") for q in qids])
    qv = ms.load_vecs([q["question"] for q in Q])
    hsets = feature_sets_hist()
    units = sorted(set(unit))
    ub = {u: u.split("|")[0] for u in units}
    M = int(os.environ.get("FT_FOLDS", 100))
    res = collections.defaultdict(list)

    def balanced(mask, u):
        bs = sorted(set(bench[mask]))
        return float(np.mean([u[mask & (bench == b)].mean() for b in bs]))

    def route(groupA, groupB, A, B, gated):
        out = U[P0].copy()
        table = {}
        for g in sorted(set(groupA[A])):
            mA = A & (groupA == g)
            uA = sorted(set(unit[mA]))
            best, bv = P0, U[P0][mA].mean()
            for m in lib:
                v = U[m][mA].mean()
                if v <= bv + 1e-12:
                    continue
                if gated:
                    if len(uA) < 2:
                        continue
                    cl, inv = np.unique(unit[mA], return_inverse=True)
                    s = np.bincount(inv, weights=(U[m] - U[P0])[mA], minlength=len(cl))
                    n = np.bincount(inv, minlength=len(cl)).astype(float)
                    idx = np.random.default_rng(len(uA)).integers(0, len(cl), (300, len(cl)))
                    if np.percentile(s[idx].sum(1) / n[idx].sum(1), 10) <= 0:
                        continue
                best, bv = m, v
            table[g] = best
            mB = B & (groupB == g)
            out[mB] = U[best][mB]
            out[A & (groupA == g)] = U[best][A & (groupA == g)]
        return out, table

    for f in range(M):
        rng = np.random.default_rng(10_000 + f)
        take = set()
        for b in sorted(set(ub.values())):  # evaluation halves stratified by benchmark (protocol, not algorithm)
            us = [u for u in units if ub[u] == b]
            take |= set(rng.permutation(us)[: len(us) // 2])
        A = np.array([u in take for u in unit])
        B = ~A
        hA = sorted(set(hist[A]))
        hB = sorted(set(hist[B]))
        groupings = {}
        for name, fn in hsets.items():
            XA = np.array([fn(D[h]) for h in hA])
            XB = np.array([fn(D[h]) for h in hB])
            la, lb, k = fit_assign(XA, XB)
            m = {**dict(zip(hA, la)), **dict(zip(hB, lb))}
            groupings[name] = (np.array([f"{name}:{m[h]}" for h in hist]), k)
        groupings["intent"] = (intent, len(set(intent)))
        la, lb, k = kmeans_assign(qv[A], qv[B], seed=f)
        gq = np.empty(len(qids), object)
        gq[A], gq[B] = [f"q{x}" for x in la], [f"q{x}" for x in lb]
        groupings["qemb"] = (gq.astype(str), k)
        for hname in ("struct8", "flux12"):
            g0, k0 = groupings[hname]
            groupings[f"{hname}xintent"] = (np.char.add(np.char.add(g0.astype(str), "|"), intent.astype(str)), k0)
        groupings["bench (labels, reference)"] = (bench, len(set(bench)))
        groupings["none (P0)"] = (np.array(["all"] * len(qids)), 1)
        for name, (grp, k) in groupings.items():
            for gated in (True, False):
                u, table = route(grp, grp, A, B, gated)
                res[(name, gated)].append({
                    "dB": balanced(B, u) - balanced(B, U[P0]), "dA": balanced(A, u) - balanced(A, U[P0]),
                    "dBq": float(u[B].mean() - U[P0][B].mean()), "k": k, "groups": len(set(grp))})
        if f % 10 == 0:
            print("fold", f, flush=True)
    out = {}
    for (name, gated), rows in res.items():
        dB = np.array([r["dB"] for r in rows]) * 100
        out[f"{name}|{'gated' if gated else 'ungated'}"] = {
            "held_out_gain": round(float(dB.mean()), 2), "sd": round(float(dB.std()), 2),
            "p_gain_gt_0": round(float((dB > 0).mean()), 3),
            "fit_half_gain": round(float(np.mean([r["dA"] for r in rows]) * 100), 2),
            "held_out_gain_qmean": round(float(np.mean([r["dBq"] for r in rows]) * 100), 2),
            "k_mean": round(float(np.mean([r["k"] for r in rows])), 2),
            "groups_mean": round(float(np.mean([r["groups"] for r in rows])), 1)}
    json.dump(out, open(f"{OUT}/crossfit_{exp}.json", "w"), indent=1)
    for k in sorted(out, key=lambda x: -out[x]["held_out_gain"]):
        print(f"{k:42s} {json.dumps(out[k])}", flush=True)


if __name__ == "__main__":
    {"features": lambda: features(), "run": lambda: run(sys.argv[2])}[sys.argv[1]]()
