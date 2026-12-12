"""Restart-safe shared dispatcher; dynamic admission is serving-only, not new experiments."""
import fcntl
import http.server
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import five_reader_pool_20261204 as original

PORTS = (18802, 18803, 18831, 18832, 18876, 18877)
CONTROL = original.STATE / "admission-20261205.json"
original.PORTS = PORTS
original.wire.PORTS = PORTS


class DynamicPool(original.Pool):
    def probe(self):
        try:
            admitted = set(json.loads(CONTROL.read_bytes())["admitted"])
        except FileNotFoundError:
            admitted = set()
        if not admitted <= set(PORTS):
            raise RuntimeError("unapproved reader port in admission file")
        for port in PORTS:
            ok = False
            if port in admitted:
                try:
                    reply = original.wire.http(port, "/v1/models", timeout=2)
                    ok = original.wire.MODEL in {x["id"] for x in reply["data"]}
                except Exception:
                    pass
            with self.cv:
                self.live[port] = ok
                self.cv.notify_all()
        with self.cv:
            original.save(original.STATE / "state.json", {
                "time": time.time(), "ports": list(PORTS), "admitted": sorted(admitted),
                "healthy": [p for p in PORTS if self.live[p]],
                "global_per_reader": original.LIMIT, "inflight": dict(self.inflight),
                "task_inflight": dict(self.by_task),
                "queued": {k: len(v) for k, v in self.queues.items()},
                "task_global_caps": original.QUOTAS, "restart_safe": True,
            })


def archive_stale(path):
    if not path.exists():
        return
    if not path.is_socket() or path.stat().st_uid != os.getuid():
        raise RuntimeError("refusing to replace non-owned socket")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(1)
        try:
            sock.connect(str(path))
        except ConnectionRefusedError:
            pass
        else:
            raise RuntimeError("native socket has a live owner")
    archive = path.with_name(path.name + ".stale-resume-" + str(time.time_ns()))
    os.rename(path, archive)
    original.record(event="stale_socket_archived", path=str(path), archive=str(archive))


def main():
    original.STATE.mkdir(parents=True, exist_ok=True)
    run = original.BASE / "execution-prismem-faithful-20261202-v2"
    path = original.BASE / "wire-prismem-faithful-speed-20261202.sock"
    with (original.STATE / "owner.lock").open("a+") as owner, (run / "wire.lock").open("a+") as wire_lock:
        for lock in (owner, wire_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = original.POOL = DynamicPool()
        archive_stale(path)
        native = original.WireServer(str(path), original.Handler)
        native.backend = original.SharedBroker("PrisMem", run)
        os.chmod(path, 0o600)
        gateway = http.server.ThreadingHTTPServer(("127.0.0.1", original.HTTP_PORT), original.HTTP)
        for server in (native, gateway):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        original.READY.set()
        print("Restart-safe gateway 18900 and existing PrisMem native cache attached; no Mstar owner started", flush=True)
        while True:
            pool.probe()
            time.sleep(3)


if __name__ == "__main__":
    main()
