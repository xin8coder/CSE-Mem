"""Lean request runner: bounded client-side concurrency, no queue database.

Why this exists: the SQLite dispatcher serialises every grant behind one global
file lock and a strict global FIFO, which kept each model instance at about one
in-flight request although vLLM batches up to 128. Here the server does the
batching. The runner only bounds concurrency per endpoint, picks the endpoint
with the fewest requests in flight, and writes each result once.

Durability and resume: one JSON file per request, written atomically
(temp file + rename). An existing result file is never overwritten or re-run.
Only transport failures (no response) are retried, a bounded number of times;
a returned response is final even if its content is malformed.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


class Endpoint:
    def __init__(self, base_url: str, model: str, limit: int):
        self.base_url, self.model, self.limit = base_url.rstrip("/"), model, limit
        self.inflight = 0

    def post(self, body: dict, timeout: float) -> dict:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(self.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    def serves(self) -> bool:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(self.base_url + "/v1/models", timeout=10) as r:
                return self.model in {m.get("id") for m in json.loads(r.read()).get("data", [])}
        except Exception:
            return False


class LeanRunner:
    def __init__(self, endpoints: list[Endpoint], out_dir: str, *, timeout: float = 900, transport_retries: int = 2):
        self.endpoints = [e for e in endpoints if e.serves()]
        if not self.endpoints:
            raise RuntimeError("no endpoint serves the requested model")
        self.out_dir, self.timeout, self.retries = out_dir, timeout, transport_retries
        os.makedirs(out_dir, exist_ok=True)
        self._cv = threading.Condition()

    def _acquire(self) -> Endpoint:
        with self._cv:
            while True:
                free = [e for e in self.endpoints if e.inflight < e.limit]
                if free:
                    e = min(free, key=lambda x: x.inflight / x.limit)
                    e.inflight += 1
                    return e
                self._cv.wait()

    def _release(self, e: Endpoint):
        with self._cv:
            e.inflight -= 1
            self._cv.notify()

    def _one(self, key: str, body: dict, meta: dict) -> str:
        path = os.path.join(self.out_dir, key + ".json")
        if os.path.exists(path):
            return "reused"
        error = None
        for attempt in range(self.retries + 1):
            e = self._acquire()
            started = time.time()
            try:
                response = e.post({**body, "model": e.model}, self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                error = repr(exc)[:300]
                continue
            finally:
                self._release(e)
            record = {"key": key, "meta": meta, "endpoint": e.base_url, "started": started, "finished": time.time(),
                      "transport_attempts": attempt + 1,
                      "request": {k: v for k, v in body.items() if k != "prompt"}, "prompt_tokens_sent": len(body["prompt"]),
                      "response": response}
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False)
            os.replace(tmp, path)
            return "new"
        with open(os.path.join(self.out_dir, key + ".transport-failed"), "w") as f:
            f.write(error or "unknown")
        return "failed"

    def run(self, jobs, progress_every: int = 100) -> dict:
        """jobs: iterable of (key, body, meta). Returns counts."""
        jobs = list(jobs)
        counts = {"new": 0, "reused": 0, "failed": 0}
        workers = sum(e.limit for e in self.endpoints)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._one, *j) for j in jobs]
            for n, fut in enumerate(as_completed(futures), 1):
                counts[fut.result()] += 1
                if n % progress_every == 0 or n == len(jobs):
                    print(json.dumps({"done": n, "of": len(jobs), **counts, "seconds": round(time.time() - t0, 1)}), flush=True)
        return {**counts, "seconds": time.time() - t0, "endpoints": [e.base_url for e in self.endpoints]}
