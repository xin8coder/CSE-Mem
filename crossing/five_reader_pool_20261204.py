"""One fair, bounded five-replica dispatcher; raw HTTP bodies are not rewritten."""
import collections
import contextlib
import ctypes
import fcntl
import http.client
import http.server
import json
import os
from pathlib import Path
import signal
import socketserver
import subprocess
import sys
import threading
import time

BASE = Path("/home/cks/mstar_repro_20261201")
sys.path.insert(0, str(BASE))
import repro_wire as wire
from repro_wire import Broker, Handler, WireServer, save

STATE = Path("/mnt/data2/cks/csemem-five-reader-pool-20261204")
PORTS = (18802, 18803, 18831, 18832, 18876)
HTTP_PORT = 18900
wire.PORTS = PORTS
LIMIT = 12
QUOTAS = {"PrisMem": 40, "MstarR": 5, "R2": 24, "EvolveMem": 8}
READY = threading.Event()
LOG_LOCK = threading.Lock()


def record(**row):
    with LOG_LOCK, (STATE / "routing.jsonl").open("ab", buffering=0) as f:
        f.write(wire.dump({"time": time.time(), **row}) + b"\n")


class Pool:
    def __init__(self):
        self.cv = threading.Condition()
        self.live = dict.fromkeys(PORTS, False)
        self.inflight = dict.fromkeys(PORTS, 0)
        self.by_task = collections.Counter()
        self.queues = collections.defaultdict(collections.deque)
        self.order = collections.deque()

    def probe(self):
        for p in PORTS:
            try:
                x = wire.http(p, "/v1/models", timeout=3)
                ok = wire.MODEL in {v["id"] for v in x["data"]}
            except Exception:
                ok = False
            with self.cv:
                self.live[p] = ok
                self.cv.notify_all()
        with self.cv:
            save(STATE / "state.json", {
                "time": time.time(), "ports": list(PORTS), "healthy": [p for p in PORTS if self.live[p]],
                "global_per_reader": LIMIT, "inflight": self.inflight,
                "task_inflight": dict(self.by_task), "queued": {k: len(v) for k, v in self.queues.items()},
                "task_global_caps": QUOTAS,
            })

    @contextlib.contextmanager
    def slot(self, task):
        ticket = object()
        started = time.monotonic()
        with self.cv:
            self.queues[task].append(ticket)
            if task not in self.order:
                self.order.append(task)
            while True:
                eligible = next((t for t in self.order if self.queues[t]
                                 and self.by_task[t] < QUOTAS[t]), None)
                free = [p for p in PORTS if self.live[p] and self.inflight[p] < LIMIT]
                if eligible == task and self.queues[task][0] is ticket and free:
                    port = min(free, key=lambda p: (self.inflight[p], PORTS.index(p)))
                    self.queues[task].popleft()
                    self.order.remove(task)
                    if self.queues[task]:
                        self.order.append(task)
                    self.inflight[port] += 1
                    self.by_task[task] += 1
                    self.cv.notify_all()
                    break
                self.cv.wait(1)
        try:
            yield port, time.monotonic() - started
        finally:
            with self.cv:
                self.inflight[port] -= 1
                self.by_task[task] -= 1
                self.cv.notify_all()


POOL = Pool()


class SharedBroker(Broker):
    def __init__(self, task, root):
        super().__init__(root)
        self.task = task
        self.reader_timeout = 1800 if task == "PrisMem" else 900
        if task == "MstarR":
            self.prior_cache = BASE / "execution-v1/mstar-v4-S349-codex53/native"
            self.additional_read_caches = (BASE / "execution-v1/native-formal-overlap", BASE / "execution-v1/native")

    @contextlib.contextmanager
    def slot(self, timeout):
        with POOL.slot(self.task) as (port, waiting):
            record(event="dispatch", task=self.task, port=port, admission_wait_s=waiting)
            yield port

    def handle(self, req):
        READY.wait()
        if self.task == "MstarR":
            if req.get("phase") != "mstar-v4-R" or req.get("role") == "propose":
                raise ValueError("outside fixed Mstar R scope")
            if req.get("program") not in ("769834a95d147d8f", "split"):
                raise ValueError("unexpected frozen program")
        elif not str(req.get("phase", "")).startswith("prismem-faithful-"):
            raise ValueError("outside original PrisMem scope")
        return super().handle(req)


class HTTP(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = wire.dump({"ports": PORTS, "ready": READY.is_set()})
        elif self.path == "/v1/models":
            body = wire.dump({"object": "list", "data": [{"id": wire.MODEL, "object": "model"}]})
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self.send_error(404)
            return
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            x = json.loads(raw)
            if x.get("model") != wire.MODEL or x.get("stream"):
                raise ValueError("unexpected model or streaming request")
            task = "EvolveMem" if self.path == "/v1/chat/completions" else "R2"
            READY.wait()
            with POOL.slot(task) as (port, wait):
                t0 = time.time()
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
                try:
                    conn.request("POST", self.path, raw, {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    result = response.read()
                    status = response.status
                finally:
                    conn.close()
                record(event="return", task=task, port=port, status=status,
                       latency_s=time.time()-t0, admission_wait_s=wait,
                       request_sha256=__import__("hashlib").sha256(raw).hexdigest())
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        except (BrokenPipeError, ConnectionResetError):
            record(event="client_gone", task=locals().get("task", "unknown"))
        except Exception as exc:
            record(event="error", task=locals().get("task", "unknown"), error=type(exc).__name__)
            self.send_error(502, type(exc).__name__)


def exchange(a, b):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2):
        raise OSError(ctypes.get_errno(), "atomic socket exchange failed")


def install(task, old_path, root, pid):
    archive = old_path.with_name(old_path.name + ".fivepool-retired-20261204")
    if archive.exists() or not old_path.is_socket():
        raise RuntimeError("unexpected socket takeover state")
    archive.parent.mkdir(parents=True, exist_ok=True)
    server = WireServer(str(archive), Handler)
    server.backend = SharedBroker(task, root)
    os.chmod(archive, 0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    exchange(old_path, archive)
    record(event="socket_exchanged", task=task, pid=pid, old_socket=str(archive))
    return server, root / "calls.jsonl"


def main():
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "owner.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        POOL.probe()
        if not all(POOL.live.values()):
            raise RuntimeError("all five identical-model replicas must be ready before publishing")
        server = http.server.ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), HTTP)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        targets = [
            ("MstarR", BASE / "wire-mstar-v4-R-20261203.sock",
             BASE / "execution-v1/mstar-v4-R", "csemem-mstar-v4-frozen-r-20261203.service"),
            ("PrisMem", BASE / "wire-prismem-faithful-speed-20261202.sock",
             BASE / "execution-prismem-faithful-20261202-v2",
             "csemem-repro-prismem-faithful-resume-20261202.service"),
        ]
        for _, path, _, _ in targets:
            if not path.is_socket() or path.with_name(path.name + ".fivepool-retired-20261204").exists():
                raise RuntimeError("original native sockets do not match the prepared cutover")
        installed = []
        pids = []
        for task, path, root, unit in targets:
            pid = int(subprocess.check_output(["systemctl", "--user", "show", unit,
                                              "-p", "MainPID", "--value"]))
            if pid < 2:
                raise RuntimeError("original controller not active")
            installed.append(install(task, path, root, pid))
            pids.append(pid)
        stable = 0
        prior = None
        end = time.monotonic() + 7200
        while stable < 4:
            if time.monotonic() > end:
                raise RuntimeError("old broker handlers did not drain")
            sockets = subprocess.check_output(["ss", "-Hntp"], text=True)
            active = any(f"pid={pid}," in line and any(f":{port}" in line for port in (*PORTS, 18892))
                         for line in sockets.splitlines() for pid in pids)
            size = [path.stat().st_size for _, path in installed]
            stable = stable + 1 if not active and size == prior else 0
            prior = size
            time.sleep(.5)
        save(STATE / "native-drained.json", {"time": time.time(), "original_pids": pids,
                                           "old_native_tcp": 0, "socket_exchange": True})
        READY.set()
        print("READY all five Readers; native brokers drained; original experiment PIDs unchanged", flush=True)
        while True:
            POOL.probe()
            time.sleep(5)


if __name__ == "__main__":
    main()
