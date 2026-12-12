"""Bounded OpenAI chat runner: one atomic result file per request, never overwritten.

The key is read from the project's existing credential file and is never logged or stored.
Only transport/5xx/429 failures are retried (bounded, with backoff); a returned body is final.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

KEY_FILE = "/home/cks/.config/csemem/credentials/openai-api-key"
URL = "https://api.openai.com/v1/chat/completions"


def _post(body, timeout):
    key = open(KEY_FILE).read().strip()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # honours the machine's https_proxy
        return json.loads(r.read())


def run(jobs, out_dir, *, workers=16, timeout=120, retries=4, progress_every=200):
    """jobs: iterable of (key, body, meta)."""
    os.makedirs(out_dir, exist_ok=True)
    jobs = list(jobs)
    counts = {"new": 0, "reused": 0, "failed": 0}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    lock = threading.Lock()

    def one(key, body, meta):
        path = os.path.join(out_dir, key + ".json")
        if os.path.exists(path):
            return "reused"
        err = None
        for attempt in range(retries + 1):
            try:
                resp = _post(body, timeout)
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = repr(e)[:300]
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"key": key, "meta": meta, "request": body, "response": resp, "received_at": time.time(),
                           "attempts": attempt + 1}, f, ensure_ascii=False)
            os.replace(tmp, path)
            with lock:
                for k in usage:
                    usage[k] += (resp.get("usage") or {}).get(k, 0)
            return "new"
        with open(os.path.join(out_dir, key + ".failed"), "w") as f:
            f.write(err or "unknown")
        return "failed"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            counts[f.result()] += 1
            if n % progress_every == 0 or n == len(jobs):
                print(json.dumps({"done": n, "of": len(jobs), **counts, **usage, "seconds": round(time.time() - t0, 1)}), flush=True)
    return {**counts, **usage}
