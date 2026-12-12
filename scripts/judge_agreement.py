"""Agreement of cheaper judges with the cached gpt-4o-mini judgments.

  judge_agreement.py run       re-judge a random sample of cached judge requests (resumable)
  judge_agreement.py report    agreement / kappa / mean shift / measured cost

Sample (seed 0, from the shared judge cache): 800 answer-check prompts (LME template, yes/no) and 600 BEAM rubric
prompts (JSON score 0 / 0.5 / 1). Variants:
  nano-minimal   gpt-5-nano, reasoning_effort=minimal, on the whole sample
  nano-low       gpt-5-nano, reasoning_effort=low, on the first 300 + 200
  4omini-rerun   gpt-4o-mini again (same request), on the first 300 + 200: the judge's own test-retest ceiling
Nothing is written to the judge cache; outputs go to EXP_ROOT/judge-agreement-20261112-v1/.
"""
import collections
import json
import os
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "/home/cks/csemem_aec")
sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import aec.openai_runner as orun  # noqa: E402
from crossing_screen import grade  # noqa: E402

CACHE = "/mnt/data2/cks/csemem-memspace-cache-20261111-v1/judge"
OUT = "/mnt/data2/cks/csemem-memspace-experiments/judge-agreement-20261112-v1"
N = {"ans": 800, "rubric": 600}
SUB = {"ans": 300, "rubric": 200}
PRICE = {"gpt-4o-mini": (0.15, 0.60), "gpt-5-nano": (0.05, 0.40)}  # USD / 1M tokens, standard tier


def kind(req):
    return "rubric" if "rubric" in req["messages"][0]["content"].lower() else "ans"


def sample():
    path = OUT + "/sample.json"
    if os.path.exists(path):
        return json.load(open(path))
    files = collections.defaultdict(list)
    for r, _, fs in os.walk(CACHE):
        for f in fs:
            if f.endswith(".json"):
                p = os.path.join(r, f)
                files[kind(json.load(open(p))["request"])].append(p)
    rng = np.random.default_rng(0)
    out = {k: sorted(rng.choice(sorted(v), N[k], replace=False).tolist(), key=lambda p: rng.random())
           for k, v in files.items()}
    out["population"] = {k: len(v) for k, v in files.items()}
    json.dump(out, open(path, "w"))
    return out


def body(req, variant):
    if variant == "4omini-rerun":
        return dict(req)
    effort = variant.split("-")[1]
    return {"model": "gpt-5-nano", "reasoning_effort": effort, "messages": req["messages"],
            "max_completion_tokens": (64 if req["max_tokens"] <= 10 else 1200) * (1 if effort == "minimal" else 32)}


def run():
    os.makedirs(OUT, exist_ok=True)
    S = sample()
    jobs = []
    for k in ("ans", "rubric"):
        for i, p in enumerate(S[k]):
            for v in ("nano-minimal", "nano-low", "4omini-rerun"):
                if v == "nano-minimal" or i < SUB[k]:
                    jobs.append((k, p, v))
    path = OUT + "/results.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["file"], r["variant"]))
    jobs = [j for j in jobs if (j[1], j[2]) not in done]
    print("jobs", len(jobs), "already", len(done), flush=True)
    lock = threading.Lock()
    fh = open(path, "a")
    cnt = collections.Counter()

    def one(job):
        k, p, v = job
        req = json.load(open(p))["request"]
        b = body(req, v)
        err = None
        for attempt in range(8):
            try:
                t0 = time.time()
                resp = orun._post(b, 180)
                rec = {"file": p, "kind": k, "variant": v, "content": resp["choices"][0]["message"]["content"],
                       "usage": resp.get("usage"), "latency": round(time.time() - t0, 2)}
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    cnt["ok"] += 1
                return
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code} {e.read()[:200]!r}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                break
            except Exception as e:  # noqa: BLE001  transient proxy errors
                err = repr(e)[:200]
                time.sleep(min(60, 3 * 2 ** attempt))
        with lock:
            cnt["failed"] += 1
            print("FAILED", v, err, flush=True)

    with ThreadPoolExecutor(16) as ex:
        for i, _ in enumerate(ex.map(one, jobs)):
            if i % 200 == 0:
                print(i, dict(cnt), flush=True)
    print("done", dict(cnt), flush=True)


def kappa(a, b, labels):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == x).mean() * (b == x).mean()) for x in labels)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def wkappa(a, b):
    """linear-weighted kappa on {0, 0.5, 1}."""
    a, b = np.asarray(a), np.asarray(b)
    L = [0.0, 0.5, 1.0]
    d = lambda x, y: abs(x - y)  # noqa: E731
    do = np.mean([d(x, y) for x, y in zip(a, b)])
    de = np.mean([d(x, y) for x in a for y in b])
    return round(1 - do / de, 3) if de > 0 else 1.0


def report():
    S = sample()
    res = collections.defaultdict(dict)
    for line in open(OUT + "/results.jsonl"):
        r = json.loads(line)
        res[r["variant"]][r["file"]] = r
    out = {"population": S["population"], "variants": {}}
    for v, R in sorted(res.items()):
        for k in ("ans", "rubric"):
            files = [p for p in S[k] if p in R]
            ref, new, use = [], [], []
            bad = 0
            for p in files:
                old = json.load(open(p))
                bench = "BEAM" if k == "rubric" else "other"
                g0 = grade(old["response"]["choices"][0]["message"]["content"] or "", bench)
                g1 = grade(R[p]["content"] or "", bench)
                u = R[p]["usage"] or {}
                use.append((u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                            (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0), R[p]["latency"]))
                if g0 is None or g1 is None:
                    bad += 1
                    continue
                ref.append(g0)
                new.append(g1)
            if not files:
                continue
            ref, new = np.array(ref), np.array(new)
            U = np.array(use, dtype=float)
            model = "gpt-4o-mini" if v == "4omini-rerun" else "gpt-5-nano"
            pin, pout = PRICE[model]
            per_call = (U[:, 0].mean() * pin + U[:, 1].mean() * pout) / 1e6
            ref_call = (U[:, 0].mean() * PRICE["gpt-4o-mini"][0]) / 1e6  # 4o-mini output added below from cache
            old_out = np.mean([(json.load(open(p))["response"].get("usage") or {}).get("completion_tokens", 0)
                               for p in files[:200]])
            ref_call += old_out * PRICE["gpt-4o-mini"][1] / 1e6
            x = {"n": len(files), "unparsed": bad, "agreement": round(float((ref == new).mean()), 3),
                 "mean_4omini": round(float(ref.mean()), 3), "mean_new": round(float(new.mean()), 3),
                 "prompt_tok": round(float(U[:, 0].mean())), "completion_tok": round(float(U[:, 1].mean()), 1),
                 "reasoning_tok": round(float(U[:, 2].mean()), 1), "latency_s": round(float(U[:, 3].mean()), 2),
                 "usd_per_1k_calls": round(per_call * 1000, 4), "usd_per_1k_calls_4omini": round(ref_call * 1000, 4)}
            if k == "ans":
                x["kappa"] = kappa(ref, new, [0.0, 1.0])
                x["confusion(old,new)"] = {f"{int(a)}{int(b)}": int(((ref == a) & (new == b)).sum())
                                           for a in (0, 1) for b in (0, 1)}
            else:
                x["kappa"] = kappa(ref, new, [0.0, 0.5, 1.0])
                x["weighted_kappa"] = wkappa(ref, new)
                x["within_0.5"] = round(float((np.abs(ref - new) <= 0.5).mean()), 3)
                x["confusion(old->new)"] = {f"{a}->{b}": int(((ref == a) & (new == b)).sum())
                                            for a in (0, 0.5, 1) for b in (0, 0.5, 1)}
            out["variants"].setdefault(v, {})[k] = x
    json.dump(out, open(OUT + "/report.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
