"""S-only calibration of admission gates (no model call; R / T not read).
For every type and every evaluated program vs P0: the split-stability pi (cse4), and a history-level t bound
(cluster means, t quantile with n_hist - 1 dof, Bonferroni over the m competing programs). Null calibration: the
history-level differences of each real program are sign-flipped at random (no effect, same spread, same number of
histories) and the admission rate of each gate is measured; a calibrated gate admits rarely under the null whatever
the number of histories.
  gate_calib.py <exp> [flips=100]"""
import json
import sys

import numpy as np
from scipy import stats

EXP = "/mnt/data2/cks/csemem-memspace-experiments/"


def main(exp, flips=100):
    E = EXP + exp + "/"
    c = json.load(open(E + "config.json"))
    qids = json.load(open(E + "qids.json"))
    sys.path.insert(0, "/home/cks/csemem_aec/scripts")
    import memprog as mp
    import memspace as ms
    pool = ms.Pool(c["pool"])
    Q = [pool.questions[x] for x in qids]
    ht = json.load(open(E + "htypes.json"))["types"]
    typ = np.array([ht[q["history"]] for q in Q])
    unit = np.array([str(q.get("cluster", q["history"])) for q in Q])
    U, order = {}, []
    for line in open(E + "per_question.jsonl"):
        r = json.loads(line)
        if all(x in r["scores"] for x in qids):
            U[r["id"]] = np.array([r["scores"][x] for x in qids])
    for line in open(E + "designs.jsonl"):
        d = json.loads(line)
        if d["id"] in U and d["id"] not in order:
            order.append(d["id"])
    p0 = mp.prog_id(mp.canon(mp.SEEDS[c.get("init", "rag_hybrid")]))
    K, nb, q0 = c.get("splits", 200), 300, 10
    m_all = len(order) - 1

    def splits(ib, cl):
        out = []
        for k in range(K):
            rng = np.random.default_rng(1000 + k)
            t = np.zeros(len(ib), bool)
            if len(cl) >= 4:
                take = set(rng.permutation(cl)[: len(cl) // 2])
                t[:] = [x in take for x in unit[ib]]
            else:
                t[rng.permutation(len(ib))[: len(ib) // 2]] = True
            out.append(t)
        return out

    def pi(diff, u, SP):
        ok = 0
        for k, t in enumerate(SP):
            if diff[~t].mean() < 0:
                continue
            cl, inv = np.unique(u[t], return_inverse=True)
            if len(cl) < 2:
                continue
            s = np.bincount(inv, weights=diff[t], minlength=len(cl))
            n = np.bincount(inv, minlength=len(cl)).astype(float)
            idx = np.random.default_rng(5000 + k).integers(0, len(cl), (nb, len(cl)))
            ok += float(np.percentile(s[idx].sum(1) / n[idx].sum(1), q0)) > 0
        return ok / K

    def tgate(diff, u, alpha):
        cl, inv = np.unique(u, return_inverse=True)
        n = np.bincount(inv).astype(float)
        mu = np.bincount(inv, weights=diff) / n
        w = n / n.sum()
        est = float(w @ mu)
        # ratio-estimator (cluster) standard error, n_hist - 1 dof
        G = len(cl)
        if G < 2:
            return est, -1.0
        se = float(np.sqrt(G / (G - 1) * np.sum((w * (mu - est)) ** 2)))
        return est, est - stats.t.ppf(1 - alpha, G - 1) * se

    out = {}
    for f in sorted(set(typ)):
        ib = np.where(typ == f)[0]
        u = unit[ib]
        cl = sorted(set(u))
        SP = splits(ib, cl)
        rows = []
        for d in order:
            if d == p0:
                continue
            diff = (U[d] - U[p0])[ib]
            if not diff.any():
                continue
            est, lcb = tgate(diff, u, 0.10 / m_all)
            rows.append({"prog": d, "d": round(est * 100, 1), "pi": pi(diff, u, SP), "t_lcb_bonf": round(lcb * 100, 2),
                         "t_admit": bool(lcb > 0)})
        # null calibration on the 3 programs with the largest |d|
        rng = np.random.default_rng(7)
        nul = {"pi_admit": [], "t10_admit": [], "t_bonf_admit": []}
        for r in sorted(rows, key=lambda r: -abs(r["d"]))[:3]:
            diff = (U[r["prog"]] - U[p0])[ib]
            ucl, inv = np.unique(u, return_inverse=True)
            for _ in range(flips if len(ucl) < 40 else max(10, flips // 5)):
                sg = rng.choice([-1.0, 1.0], len(ucl))[inv]
                dn = diff * sg
                nul["pi_admit"].append(pi(dn, u, SP) > .5)
                nul["t10_admit"].append(tgate(dn, u, 0.10)[1] > 0)
                nul["t_bonf_admit"].append(tgate(dn, u, 0.10 / m_all)[1] > 0)
        out[f] = {"histories": len(cl), "null_admission_rate": {k: round(float(np.mean(v)), 3) for k, v in nul.items()},
                  "programs": sorted(rows, key=lambda r: -r["d"])[:8]}
        print(f, json.dumps({k: v for k, v in out[f].items() if k != "programs"}), flush=True)
        for r in out[f]["programs"][:5]:
            print("   ", json.dumps(r), flush=True)
    json.dump(out, open(E + "gate_calib.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], *[int(x) for x in sys.argv[2:3]])
