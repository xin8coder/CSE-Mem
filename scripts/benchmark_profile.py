"""CPU-only structural profile of candidate memory benchmarks (no model calls, no labels used for anything but counting).

Token counts use the local Qwen tokenizer on a sample; question type counts come from each benchmark's own labels.
Never loads pickles.
"""
import collections
import glob
import json
import os
import statistics
import sys

from transformers import AutoTokenizer

TK = AutoTokenizer.from_pretrained("/mnt/data2/cks/csemem-posttrained31-pilot-20261028-v1/model", local_files_only=True)
P = "/home/cks/ParetoMem"
ntok = lambda s: len(TK.encode(s, add_special_tokens=False))


def summarize(name, hist_tokens, q_per_hist, types, notes):
    ht = sorted(hist_tokens)
    return {"benchmark": name, "histories": len(ht),
            "history_tokens_median": int(statistics.median(ht)) if ht else None,
            "history_tokens_range": [ht[0], ht[-1]] if ht else None,
            "questions": sum(q_per_hist), "questions_per_history_median": statistics.median(q_per_hist) if q_per_hist else None,
            "question_types": dict(collections.Counter(types).most_common()), "notes": notes}


out = []
# BEAM tiers
for tier in ("100K", "500K", "1M", "10M"):
    ht, qh, ty = [], [], []
    for d in sorted(glob.glob(f"{P}/third_party/BEAM/chats/{tier}/*/")):
        qp = os.path.join(d, "probing_questions", "probing_questions.json")
        if not os.path.exists(qp):
            continue
        q = json.load(open(qp))
        n = 0
        for ab, qs in q.items():
            ty += [ab] * len(qs)
            n += len(qs)
        qh.append(n)
        cp = os.path.join(d, "chat.json")
        if tier in ("100K", "500K") and os.path.exists(cp):
            data = json.load(open(cp))
            txt = []
            def walk(x):
                if isinstance(x, dict):
                    if "content" in x and "role" in x:
                        txt.append(x["content"])
                    else:
                        for v in x.values():
                            walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
            walk(data)
            ht.append(ntok("\n".join(txt)))
    out.append(summarize(f"BEAM-{tier}", ht or [int(tier.replace('K', '000').replace('M', '000000'))] * len(qh), qh, ty,
                         "rubric judge; 2 probes per ability per history" + ("" if ht else "; tokens = nominal tier")))

# LongMemEval-S
d = json.load(open(f"{P}/assets/benchmarks/LongMemEval/longmemeval_s_cleaned.json"))
ht = []
for r in d[:40]:
    ht.append(ntok("\n".join(t["content"] for s in r["haystack_sessions"] for t in s)))
ty = [("abstention" if r["question_id"].endswith("_abs") else r["question_type"]) for r in d]
out.append(summarize("LongMemEval-S", ht, [1] * len(d), ty, "one question per haystack (tokens sampled on 40); haystacks share background sessions"))

# HaluMem
for v in ("Medium", "Long"):
    rows = [json.loads(l) for l in open(f"{P}/assets/benchmarks/HaluMem/HaluMem-{v}.jsonl")]
    ht = [r["total_dialogue_token_length"] for r in rows]
    qh = [sum(len(s.get("questions") or []) for s in r["sessions"]) for r in rows]
    ty = [q["question_type"] for r in rows for s in r["sessions"] for q in (s.get("questions") or [])]
    upd = sum(1 for r in rows for s in r["sessions"] for m in s["memory_points"] if str(m["is_update"]) == "True")
    mp = sum(len(s["memory_points"]) for r in rows for s in r["sessions"])
    out.append(summarize(f"HaluMem-{v}", ht, qh, ty, f"tokens as reported by dataset; gold memory points {mp}, of which updates {upd}; questions attached to sessions (time cutoff)"))

# LoCoMo
loc = json.load(open(f"{P}/third_party/locomo/data/locomo10.json"))
ht, qh, ty = [], [], []
for c in loc:
    ht.append(ntok("\n".join(t.get("text", "") for k, v in c["conversation"].items() if k.startswith("session_") and isinstance(v, list) for t in v)))
    qh.append(len(c["qa"]))
    ty += [f"cat{q['category']}" for q in c["qa"]]
out.append(summarize("LoCoMo", ht, qh, ty, "cat1 multi-hop, cat2 temporal, cat3 open-domain, cat4 single-hop, cat5 adversarial"))

# MemoryAgentBench
try:
    import pandas as pd
    for f in sorted(glob.glob(f"{P}/assets/benchmarks/MemoryAgentBench/data/*.parquet")):
        df = pd.read_parquet(f)
        ht, qh, ty = [], [], []
        for _, r in df.iterrows():
            ht.append(len(str(r["context"])) // 4)
            qs = r["questions"]
            qh.append(len(qs))
            src = (r.get("metadata") or {}).get("source", "?") if isinstance(r.get("metadata"), dict) else "?"
            ty += [str(src)] * len(qs)
        out.append(summarize("MAB-" + os.path.basename(f).split("-")[0], ht, qh, ty, "tokens approx chars/4; type = source sub-dataset"))
except Exception as e:  # noqa: BLE001
    out.append({"benchmark": "MemoryAgentBench", "error": repr(e)})

# PersonaMem 32k/128k
import csv
for size in ("32k", "128k"):
    rows = list(csv.DictReader(open(f"{P}/assets/benchmarks/PersonaMem/questions_{size}.csv", encoding="utf-8")))
    ctx = collections.Counter(r.get("shared_context_id") for r in rows)
    out.append(summarize(f"PersonaMem-{size}", [int(size[:-1]) * 1000] * len(ctx), list(ctx.values()),
                         [r.get("question_type", "?") for r in rows], "multiple choice; tokens nominal"))

json.dump(out, open(sys.argv[1], "w"), indent=1)
for o in out:
    if "error" in o:
        print(o)
        continue
    print(f"{o['benchmark']:<22} hist {o['histories']:>4} | tokens med {o['history_tokens_median']} range {o['history_tokens_range']} | "
          f"Q {o['questions']:>5} ({o['questions_per_history_median']}/hist) | types {len(o['question_types'])}: "
          + ", ".join(f"{k}:{v}" for k, v in list(o["question_types"].items())[:12]))
