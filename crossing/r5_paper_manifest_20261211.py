"""Single read-only manifest of every MIN-LF (R5) number used in the paper.

Reads only archived frozen S/R receipts (R5 MIN-LF, R4 MIN, R2/R3 controls, archived library,
native baselines). No model calls, no T, no selection by R. Fails on any missing cell.
Output: /mnt/data2/cks/csemem-paper-r5-min-lf-20261208/paper-manifest-20261211.json
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, "/home/cks/csemem_aec/crossing")
sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import memprog as mp  # noqa: E402
import r2_readouts_20261202 as rr  # noqa: E402
import native_rows_resume_20261205 as native  # noqa: E402

A = Path("/home/cks/csemem_aec")
C = A / "configs/memspace"
R5 = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208")
R4 = Path("/mnt/data2/cks/csemem-paper-r4-razor-20261207")
R2 = Path("/mnt/data2/cks/csemem-paper-r2-20261202")
OUT = R5 / "paper-manifest-20261211.json"
SIZES = (84, 182, 378)
DRAWS = (1, 2, 3)
BENCHES = None  # taken from question metadata below
LIB = ["rag_hybrid", "rag_bm25_turn", "rag_dense", "recent_ctx", "mem0", "amem", "zep", "hipporag",
       "raptor", "readagent", "memgpt", "lme_recipe", "react_search", "cove", "hyde", "hop_enum"]
REFS = ["no_memory", "first_ctx"]

r_ids = rr.read(C / "v8-R-20261126.qids.json")
support = rr.read(C / "v8-S-20261126.qids.json")
scopes = {(n, d): rr.read(C / f"u{n}-d{d}-20261126.qids.json") for n in SIZES for d in DRAWS}
all_q = sorted(set(r_ids + support + sum(scopes.values(), [])))
meta = rr.selected_rows(A / "pool-v3-20261119/questions.json", all_q, keyed=False)
W = rr.weight_matrix(r_ids, meta, target=support, replicates=2000)
BENCHES = sorted({meta[q]["bench"] for q in r_ids})
assert len(BENCHES) == 7, BENCHES
P0 = rr.P0
OUTD = {"sources": {}}


def need(vals, what):
    miss = [q for q in r_ids if q not in vals]
    if miss:
        raise SystemExit(f"MISSING {len(miss)} R cells for {what}")
    return vals


def vec(v):
    return np.array([v[q] for q in r_ids], dtype=float)


def score(v):
    return float(W[0] @ vec(v))


def pair(a, b):
    diff = W @ (vec(a) - vec(b))
    lo, hi = np.percentile(diff[1:], [2.5, 97.5])
    return [round(float(diff[0]), 3), round(float(lo), 3), round(float(hi), 3), bool(lo > 0 or hi < 0)]


def pooled(la, lb):
    md = np.mean([W @ (vec(a) - vec(b)) for a, b in zip(la, lb)], axis=0)
    lo, hi = np.percentile(md[1:], [2.5, 97.5])
    return [round(float(md[0]), 3), round(float(lo), 3), round(float(hi), 3), bool(lo > 0 or hi < 0)]


def bench_means(vals):
    Wf = rr.weight_matrix(r_ids, meta, target=support, replicates=0)[0]
    out = {}
    for b in BENCHES:
        ix = [i for i, q in enumerate(r_ids) if meta[q]["bench"] == b]
        w = Wf[ix] / Wf[ix].sum()
        out[b] = round(100.0 * float(w @ np.array([vals[r_ids[i]] for i in ix])), 2)
    assert abs(sum(out.values())) > 0
    return out


def receipt(root):
    g = rr.read(root / "R-scores.json")
    OUTD["sources"][str(root)] = hashlib.sha256((root / "R-scores.json").read_bytes()).hexdigest()
    return need({q: g["scores"][pid][q] for q, pid in g["route"].items()}, root.name), rr.read(root / "frozen-S.json")


def s_value(n, d, f, root):
    s = scopes[(n, d)]
    ht = rr.read(rr.original(n, d, "cse4plain") / "htypes.json")["types"]
    known = defaultdict(dict)
    for pf in sorted(root.glob("niche-*/per_question.jsonl")):
        for pid, bank in rr.collect(pf, set(s)).items():
            known[pid].update(bank)
    route = {q: f["routes"].get(ht[meta[q]["history"]], f["p0"]) for q in s}
    sw = rr.weight_matrix(s, meta, replicates=0)[0]
    s_sys = float(sw @ np.array([known[route[q]][q] for q in s]))  # weight rows sum to 100
    lib = rr.library(n, d, s)
    s_p0 = float(sw @ np.array([lib[P0][q] for q in s]))
    return s_sys, s_p0, known, ht


# ---- load systems -------------------------------------------------------------------------
lf, lf_f, mn = {}, {}, {}
for n in SIZES:
    for d in DRAWS:
        lf[n, d], lf_f[n, d] = receipt(R5 / f"MINLF-u{n}-d{d}")
        mn[n, d], _ = receipt(R4 / f"MIN-u{n}-d{d}")
refs = rr.read(R5 / "reference-archive.json")["controls"]
ctl = {(n, d): {k: need(v, f"{k}-{n}-{d}") for k, v in refs[f"{n}-d{d}"].items()} for n in SIZES for d in DRAWS}
_er = rr.reference_archive({f"E-{n}-{d}": rr.rroute(n, d, "E", r_ids, meta) for n in SIZES for d in DRAWS})
ev = {(n, d): need(_er[f"E-{n}-{d}"], f"E-{n}-{d}") for n in SIZES for d in DRAWS}

rost = {nm: dict.fromkeys(r_ids, mp.prog_id(mp.canon(mp.SEEDS[nm]))) for nm in LIB + REFS}
arch = rr.reference_archive(rost)
for nm in LIB:
    need(arch[nm], nm)
REFS = [nm for nm in REFS if all(q in arch[nm] for q in r_ids)]  # incomplete reference rows are reported from the archived table

freeze = rr.read(native.PRIS / "frozen.json")
pris = {}
for path in (native.PRIS / "R/programs" / freeze["source_sha"] / "evaluations").glob("*.json"):
    for qid, row in rr.read(path).items():
        pris[qid] = row["score"]
natives = {"PrisMem": need(pris, "PrisMem"), "EvolveMem": need(rr.read(native.RAW / "R/scores.json"), "rawEvolveMem")}
mstar = None
for p in native.MSTAR.rglob("*.json"):
    d0 = rr.read(p)
    if isinstance(d0, dict) and len(d0) == 1194 and next(iter(d0)) in set(r_ids):
        mstar = d0
        break
if mstar is not None:  # M* receipt keeps only summary scores; its row is reported from finished.json
    natives["Mstar"] = need(mstar, "Mstar")

r2 = {}
for pre in ("D1", "E"):
    r2[pre] = [receipt(R2 / f"{pre}-u378-d{d}")[0] for d in DRAWS]

src = (A / "crossing/score_abl_u8.py").read_text().split("refs = [")[0]
abl = defaultdict(list)
for d in DRAWS:
    g = {"__name__": "pool"}
    sys.argv = ["score_abl_u8.py", "378", str(d)]
    exec(compile(src, "score_abl_u8.py", "exec"), g)
    assert list(g["R"]) == list(r_ids)
    for kind in ("cse4noroute", "cse4k2", "cse4k3", "cse4nocross", "cse4nocross4"):
        arr = g["U"].get(f"{kind}-u378-d{d}")
        if arr is None:
            raise SystemExit(f"MISSING ablation {kind} d{d}")
        abl[kind].append({q: float(v) for q, v in zip(r_ids, arr)})

# ---- 1. main table (u378-d1) --------------------------------------------------------------
m1 = lf[378, 1]
s1, p0s1, known1, ht1 = s_value(378, 1, lf_f[378, 1], R5 / "MINLF-u378-d1")
main = {"MINLF": {"S": round(s1, 2), "R": round(score(m1), 2), "bench": bench_means(m1),
                  "vsP0": pair(m1, ctl[378, 1]["P0"])}}
for nm in LIB + REFS:
    main[nm] = {"R": round(score(arch[nm]), 2), "vsP0": pair(arch[nm], ctl[378, 1]["P0"]), "vsOurs": pair(arch[nm], m1)}
for nm, v in natives.items():
    main["native_" + nm] = {"R": round(score(v), 2), "vsP0": pair(v, ctl[378, 1]["P0"]), "vsOurs": pair(v, m1)}
OUTD["main378d1"] = main

# ---- 2. ablation table (378, first draw + three draws; variant - MINLF) ------------------
ours3 = [lf[378, d] for d in DRAWS]
rows = {
    "P0": [ctl[378, d]["P0"] for d in DRAWS],
    "MIN_benchaware": [mn[378, d] for d in DRAWS],
    "D2_noanchor": [ctl[378, d]["D2"] for d in DRAWS],
    "library_route_archived": [ctl[378, d]["library"] for d in DRAWS],
    "E_UMSS": [ev[378, d] for d in DRAWS],
    "E_UMSS_half": r2["E"],
    "FullCSE": [ctl[378, d]["CSE"] for d in DRAWS],
    "FullCSE_noadmission_D1": r2["D1"],
    "FullCSE_nocrossover": abl["cse4nocross"],
    "FullCSE_nocrossover_4refl": abl["cse4nocross4"],
    "FullCSE_noroute": abl["cse4noroute"],
    "FullCSE_k2": abl["cse4k2"],
    "FullCSE_k3": abl["cse4k3"],
}
umss = {}
for name, tag in (("mstar", "b8u378ms"), ("prismem", "b8u378pm")):
    for pdir in [A / "crossing/r_small" / tag]:
        pf = pdir / "plan.json"
        if pf.is_file():
            pl = next(v for k, v in rr.read(pf).items() if not k.startswith("_"))
            if pl.get("kind") == "single":
                umss[f"{name}_{pdir.name}"] = dict.fromkeys(r_ids, pl["program"])
umss = rr.reference_archive(umss)
OUTD["umss_single_d1"] = {k: {"R": round(score(v), 2), "d1": pair(v, ours3[0])} for k, v in umss.items()
                          if all(q in v for q in r_ids)}
OUTD["ablation378"] = {k: {"R_d1": round(score(v[0]), 2), "d1": pair(v[0], ours3[0]), "3d": pooled(v, ours3)}
                       for k, v in rows.items()}

# ---- 3. ladder ----------------------------------------------------------------------------
lad = {}
for n in SIZES:
    o = [lf[n, d] for d in DRAWS]
    row = {"R": round(float(np.mean([score(x) for x in o])), 2)}
    for k, lst in (("P0", [ctl[n, d]["P0"] for d in DRAWS]), ("E_UMSS", [ev[n, d] for d in DRAWS]),
                   ("library", [ctl[n, d]["library"] for d in DRAWS]), ("D2", [ctl[n, d]["D2"] for d in DRAWS]),
                   ("FullCSE", [ctl[n, d]["CSE"] for d in DRAWS]), ("MIN", [mn[n, d] for d in DRAWS])):
        row["vs" + k] = pooled(o, lst)
    opt_abs, opt_gain, per = [], [], []
    for d in DRAWS:
        s_sys, s_p0, _, _ = s_value(n, d, lf_f[n, d], R5 / f"MINLF-u{n}-d{d}")
        r_sys, r_p0 = score(lf[n, d]), score(ctl[n, d]["P0"])
        opt_abs.append(s_sys - r_sys)
        opt_gain.append((s_sys - s_p0) - (r_sys - r_p0))
        per.append({"d": d, "S": round(s_sys, 2), "R": round(r_sys, 2), "S_P0": round(s_p0, 2),
                    "vsE": pair(lf[n, d], ev[n, d]), "vsLib": pair(lf[n, d], ctl[n, d]["library"]),
                    "vsCSE": pair(lf[n, d], ctl[n, d]["CSE"])})
    row.update(opt_abs=round(float(np.mean(opt_abs)), 2), opt_gain=round(float(np.mean(opt_gain)), 2), draws=per)
    lad[n] = row
all_o = [lf[n, d] for n in SIZES for d in DRAWS]
lad["all9"] = {k: pooled(all_o, lst) for k, lst in (
    ("vsP0", [ctl[n, d]["P0"] for n in SIZES for d in DRAWS]), ("vsE_UMSS", [ev[n, d] for n in SIZES for d in DRAWS]),
    ("vsLibrary", [ctl[n, d]["library"] for n in SIZES for d in DRAWS]), ("vsD2", [ctl[n, d]["D2"] for n in SIZES for d in DRAWS]),
    ("vsFullCSE", [ctl[n, d]["CSE"] for n in SIZES for d in DRAWS]), ("vsMIN", [mn[n, d] for n in SIZES for d in DRAWS]))}
lad["all9"]["wins_vs_E"] = sum(score(lf[n, d]) > score(ev[n, d]) for n in SIZES for d in DRAWS)
lad["all9"]["wins_vs_lib"] = sum(score(lf[n, d]) > score(ctl[n, d]["library"]) for n in SIZES for d in DRAWS)
lad["all9"]["opt_abs"] = round(float(np.mean([lad[n]["opt_abs"] for n in SIZES])), 2)
lad["all9"]["opt_gain"] = round(float(np.mean([lad[n]["opt_gain"] for n in SIZES])), 2)
OUTD["ladder"] = lad

# ---- 4. per-benchmark 9-draw breakdown ----------------------------------------------------
pb = {}
for b in BENCHES:
    def mb(get):
        return round(float(np.mean([bench_means(get(n, d))[b] for n in SIZES for d in DRAWS])), 1)
    wins = [0, 0, 0]
    for n in SIZES:
        for d in DRAWS:
            dm = bench_means(lf[n, d])[b] - bench_means(ctl[n, d]["library"])[b]
            wins[0 if dm > 1e-6 else (2 if dm < -1e-6 else 1)] += 1
    pb[b] = {"P0": mb(lambda n, d: ctl[n, d]["P0"]), "library": mb(lambda n, d: ctl[n, d]["library"]),
             "D2": mb(lambda n, d: ctl[n, d]["D2"]), "FullCSE": mb(lambda n, d: ctl[n, d]["CSE"]),
             "MIN": mb(lambda n, d: mn[n, d]), "MINLF": mb(lambda n, d: lf[n, d]), "wtl_vs_lib": wins}
OUTD["per_bench_9"] = pb

# ---- 5. niches: anchors, replacements, u378-d1 niche table --------------------------------
names = {mp.prog_id(mp.canon(mp.SEEDS[nm])): nm for nm in LIB}
rep, tot, rep_h0 = 0, 0, 0
for n in SIZES:
    for d in DRAWS:
        f = lf_f[n, d]
        for g_, a in f["anchors"].items():
            tot += 1
            ch = f["routes"][g_] != a["program"]
            rep += ch
            rep_h0 += ch and g_.endswith("h0")
niche = []
f = lf_f[378, 1]
for g_ in sorted(f["routes"]):
    a = f["anchors"][g_]
    s_q = [q for q in scopes[378, 1] if ht1[meta[q]["history"]] == g_]
    r_q = [q for q in r_ids if ht1[meta[q]["history"]] == g_]
    fin = f["routes"][g_]
    niche.append({"niche": g_, "nS": len(s_q), "nR": len(r_q), "anchor": names.get(a["program"], a["program"]),
                  "final": names.get(fin, "evolved"), "changed": fin != a["program"],
                  "S_P0": round(100 * np.mean([known1[P0][q] for q in s_q]), 1),
                  "S_anchor": round(100 * np.mean([known1[a["program"]][q] for q in s_q]), 1),
                  "S_final": round(100 * np.mean([known1[fin][q] for q in s_q]), 1),
                  "R_P0": round(100 * np.mean([ctl[378, 1]["P0"][q] for q in r_q]), 1),
                  "R_libroute": round(100 * np.mean([ctl[378, 1]["library"][q] for q in r_q]), 1),
                  "R_ours": round(100 * np.mean([m1[q] for q in r_q]), 1),
                  "bench_mix": dict(sorted({b: sum(meta[q]["bench"] == b for q in s_q) for b in BENCHES}.items()))})
OUTD["niches"] = {"total": tot, "replaced": rep, "replaced_h0": rep_h0, "u378d1": niche}

OUT.with_suffix(".tmp").write_text(json.dumps(OUTD, indent=1, ensure_ascii=False))
OUT.with_suffix(".tmp").replace(OUT)
print(json.dumps({k: v for k, v in OUTD.items() if k != "sources"}, ensure_ascii=False, indent=1))
