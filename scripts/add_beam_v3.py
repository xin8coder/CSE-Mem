"""Pool v3, step 2 (user decision 2026-11-19: also add BEAM). The 15 BEAM-500K histories of pool-diverse-20261111
(prepared earlier; prep files symlinked, facts already cached) are appended to pool-v3 with their questions and
rubric gold unchanged. Split by history (hash order): 10 -> S, 5 -> R, none -> T. Judged questions: S one per
question type per history (10 x 10 = 100), R all 20 per history (100). BEAM is judged with its rubric (memspace).
Also writes configs/memspace/beam-{S,R}-20261119.qids.json and v7-{S,R}-20261119.qids.json
(= v6 + BEAM: v3-S / v5-R + MuSiQue + BEAM). pool-v2 and pool-diverse are not modified.
  add_beam_v3.py prepare | encode"""
import collections
import json
import os
import sys

sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import order  # noqa: E402

A = "/home/cks/csemem_aec/"
DIV = A + "pool-diverse-20261111"
ROOT = A + "pool-v3-20261119"
C = A + "configs/memspace/"
NS = 10


def prepare():
    Q3 = cs.jload(ROOT + "/questions.json")
    G3 = cs.jload(ROOT + "/gold-private.json")
    assert not any(q["bench"] == "BEAM" for q in Q3), "BEAM already added"
    QD = [q for q in cs.jload(DIV + "/questions.json") if q["bench"] == "BEAM"]
    GD = cs.jload(DIV + "/gold-private.json")
    hs = order(sorted({q["history"] for q in QD}), "v3-beam")
    split = {h: ("S" if i < NS else "R") for i, h in enumerate(hs)}
    for h in hs:
        dst = f"{ROOT}/prep/{h}.json"
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(f"{DIV}/prep/{h}.json"), dst)
    new = []
    for q in QD:
        assert q["qid"] not in G3, "qid clash"
        new.append({**q, "split": split[q["history"]], "cluster": q["history"]})
        G3[q["qid"]] = GD[q["qid"]]
    cs.jsave(ROOT + "/gold-private.json", G3)
    cs.jsave(ROOT + "/questions.json", Q3 + new)
    sel = {"S": [], "R": []}
    for h in hs:
        mine = [q for q in new if q["history"] == h]
        if split[h] == "S":
            byt = collections.defaultdict(list)
            for q in mine:
                byt[q["type"]].append(q["qid"])
            sel["S"] += [order(v, "v3-beam-pick")[0] for _, v in sorted(byt.items())]
        else:
            sel["R"] += [q["qid"] for q in mine]
    for sp in ("S", "R"):
        json.dump(sel[sp], open(f"{C}beam-{sp}-20261119.qids.json", "w"))
        json.dump(json.load(open(f"{C}v6-{sp}-20261119.qids.json")) + sel[sp], open(f"{C}v7-{sp}-20261119.qids.json", "w"))
    print(json.dumps({"S_histories": [h for h in hs if split[h] == "S"], "R_histories": [h for h in hs if split[h] == "R"],
                      "judged": {s: len(v) for s, v in sel.items()}}, indent=1))


def encode():
    pool = ms.Pool(ROOT)
    hs = sorted({q["history"] for q in pool.questions.values() if q["bench"] == "BEAM"})
    texts = [q["question"] for q in pool.questions.values() if q["bench"] == "BEAM"]
    for hid in hs:
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
        texts += [u["text"] for u in pr["turns"]]
    texts = list(dict.fromkeys(texts))
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}))


if __name__ == "__main__":
    {"prepare": prepare, "encode": encode}[sys.argv[1]]()
