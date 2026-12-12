"""User 2026-11-22: between 00:00 and 08:00 (server time) idle GPUs may host extra reader instances to speed up the
ladders: gpu222 GPU0 and GPU1 (other users' cards by day; 18801 stays excluded) and the idle cards of machine 38
(10.249.45.38, gpu-3090-03, 8x RTX 3090; user added gpu222's key 2026-11-23).

Slots (one reader instance each):
  gpu222 g0 / g1   one 4090-48G each, ports 18841 / 18842, same vLLM command as 18802 (FP8 online, util 0.80),
                   run as user systemd units csemem-night-reader-g{0,1}.
  38 m12 m34 m56 m07  two 3090s each (TP=2, as gpu31's 18831/18832: same env copied to the same path, its FP8 model
                   copy in /home/cks/night_reader/FP8, util 0.85), remote ports 18851-18854, started with setsid on 38
                   (no linger there) with a pid file; one ssh tunnel unit csemem-night-tunnel-38 forwards the four
                   ports to gpu222 while the window is open.
Per slot, every minute:
  start   00:00-07:15 only, instance not running, every card of the slot idle: free memory >= UTIL x total + 1.5 GiB
          and utilization <= 10 % in each of the last 5 samples. Other users' small resident processes are left alone.
  yield   a process of another user appears on one of the slot's cards after our start, or free memory < 400 MiB:
          drain, then stop; the slot waits 60 min before another start.
  drain   07:40: every night port goes into the registry's drain list (Dispatchers stop sending new requests within
          30 s); an instance stops once it has no running request, and at 07:55 at the latest (all gone by 08:00).
Registry (read by scripts/memspace.py Dispatcher and crossing/fill_slots.py): crossing/night_readers/registry.json
  {"ports": all night ports, "drain": ports getting no new requests, "up": ready and not draining, "updated": ts}.
All-day slots (user 2026-11-23 "将卡0也用上加速一下"): a slot whose flag file crossing/night_readers/<name>.allday
  exists (g0 = gpu222 GPU0) may start and stay up at any hour, with the same idle test and the same yield rule
  (any new process of another user, or free < 400 MiB -> drain, stop, 60 min cooldown); no 07:40 drain for it.
  Removing the flag drains it like the end of the night window.
v6 (user 2026-11-28 23:4x "现在将本机gpu0和1，以及191.102的gpu1-2加入夜间队列，其中除102的gpu1外有空闲显存都可以拉起
  实例，其中102的gpu一张卡可以加载两个实例最多，102需要等到完全没用户才可以在夜间加载"). Each slot has a rule:
  free    (gpu222 g0/g1; 191.102 GPU2 slots p2a/p2b): start when free memory >= UTIL x total + 1.5 GiB in each of the
          last 5 samples; other processes on the card are allowed; yield only when free memory < 400 MiB.
  nouser  (191.102 GPU1 slots p1a/p1b): start only after 5 samples with no process on the card except our own night
          instances (CNM jobs count as users); any other process appearing -> drain 30 s, stop, 60 min cooldown.
  idle    (old 38 slots, retired): the original idle + new-process-of-another-user test.
  191.102 cards hold two instances each (util 0.44, as 18875); at most one instance per card is starting at a time.
  They run as systemd --user units on 191.102 (csemem-night-reader-p*) with RuntimeMax up to 07:58, and one ssh
  tunnel unit csemem-night-tunnel-179 forwards ports 18876-18879 to gpu222 while the window is open.
Only our own instances are ever started or stopped. Usage: nice python -I crossing/night_readers.py"""
import json
import os
import shlex
import subprocess
import time
import urllib.request

A = "/home/cks/csemem_aec/"
D = A + "crossing/night_readers/"
REG = D + "registry.json"
NOTES = A + "crossing/logs/infra-notes.log"
SERVED = "csemem-coder390-FP8-20261104-v1"
# These two forwards are never auto-started by this gate. They only become
# routable while the explicit 105 lease exists and the model endpoint is ready.
GPU105_LEASE = D + "gpu105-lease-20261126.json"
GPU105_PORTS = (18861, 18862)
# User-authorized 191.102 GPU2 replicas, launched and guarded externally.
GPU179_PORTS = (18873, 18874)
GPU179_READY = D + "gpu179-gpu2-20261126-v1.ready.json"
GPU179_TUNNEL = "csemem-tunnel-gpu179-gpu2-20261126-v1.service"
GPU179_GPU0_PORTS = (18875,)
GPU179_GPU0_READY = D + "gpu179-gpu0-20261127-v5.ready.json"
GPU179_GPU0_TUNNEL = "csemem-tunnel-gpu179-gpu0-20261127-v5.service"
START = (0, 0)
LAST_START = (7, 15)
DRAIN = (7, 40)
HARD_STOP = (7, 55)
WINDOW_END = (8, 0)
COOLDOWN = 3600
READY_TIMEOUT = 1500
VARGS = ["--served-model-name", SERVED, "--host", "127.0.0.1", "--distributed-executor-backend", "mp",
         "--dtype", "bfloat16", "--quantization", "fp8", "--max-model-len", "131072", "--max-num-seqs", "128",
         "--max-num-batched-tokens", "4096", "--enable-prefix-caching", "--language-model-only",
         "--generation-config", "vllm", "--default-chat-template-kwargs", '{"enable_thinking":false}',
         "--logprobs-mode", "processed_logprobs",
         "--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48,64]}']  # user 2026-11-28: CUDA graphs

# ---- gpu222 (local)
VPY = "/mnt/data2/cks/paretomem-serving-vllm019-transfer-20260929/bin/python"
VLIB = "/mnt/data2/cks/paretomem-serving-vllm019-transfer-20260929/lib/python3.13/site-packages/"
LIBS = ["torch/lib"] + [f"nvidia/{x}/lib" for x in ("cublas", "cuda_cupti", "cuda_nvrtc", "cuda_runtime", "cudnn",
                                                     "cufft", "cufile", "curand", "cusolver", "cusparse",
                                                     "cusparselt", "nccl", "nvjitlink", "nvshmem", "nvtx")]
LOCAL_MODEL = "/mnt/data2/cks/csemem-posttrained31-pilot-20261028-v1/model"
# ---- machine 38 (remote)
R_SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", "8999", "cks@10.249.45.38"]
R_PY = "/home/cks/paretomem-serving-20260916/venv/bin/python"
R_MODEL = "/home/cks/night_reader/FP8"
R_RUN = "/home/cks/night_reader/run/"
TUNNEL = "csemem-night-tunnel-38"
# ---- 191.102 = gpu179 (remote, systemd --user with linger)
H_SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "gpu179"]
H_PY = "/home/cks/mem_llm/native-memory-routing/.judge-env312/bin/python"
H_DIR = "/home/cks/csemem-reader-coder390-20261117/"
H_MODEL = H_DIR + "model"
H_UTIL = 0.43995223  # same as 18875: two instances fit one 96 GB card
TUNNEL179 = "csemem-night-tunnel-179"
H_GPU1 = "GPU-71b82e3c-1c44-2b8a-ab07-1584f3c94b79"
H_GPU2 = "GPU-fa5f23c6-7762-34a6-dda7-c8d2ac7ccba3"

SLOTS = [{"name": "g0", "host": "local", "gpus": [0], "port": 18841, "util": 0.80, "rule": "free"},
         {"name": "g1", "host": "local", "gpus": [1], "port": 18842, "util": 0.80, "rule": "free"},
         {"name": "p1a", "host": "179", "uuids": [H_GPU1], "gpus": [1], "port": 18876, "util": H_UTIL, "rule": "nouser"},
         {"name": "p1b", "host": "179", "uuids": [H_GPU1], "gpus": [1], "port": 18877, "util": H_UTIL, "rule": "nouser"},
         {"name": "p2a", "host": "179", "uuids": [H_GPU2], "gpus": [2], "port": 18878, "util": H_UTIL, "rule": "free"},
         {"name": "p2b", "host": "179", "uuids": [H_GPU2], "gpus": [2], "port": 18879, "util": H_UTIL, "rule": "free"},
         # 38 slots are pinned by card UUID (user 2026-11-24: avoid the broken card). One card fell off the bus on
         # 2026-11-23 and the rest were renumbered 0-6; indices are resolved from the UUIDs every minute, and a slot
         # whose cards are not all present is treated as unknown (never started). GPU0 of 38 is another user's card.
         {"name": "m12", "host": "38", "uuids": ["GPU-a94b84af-8479-660e-9986-729382b152e6", "GPU-bcf9f3e1-cd04-3d33-ce78-060fea3a52ad"], "gpus": [1, 2], "port": 18851, "util": 0.85},
         {"name": "m34", "host": "38", "uuids": ["GPU-75e8cad7-3afc-c541-a1c2-3e3b47f7ada9", "GPU-67817221-8c77-4cf1-0428-45da49be65f7"], "gpus": [3, 4], "port": 18852, "util": 0.85},
         {"name": "m56", "host": "38", "uuids": ["GPU-9f6b61bd-b382-59f2-d286-4d3973a7883c", "GPU-7d0dc1d9-8ffb-9c4d-4b12-9663888318ed"], "gpus": [5, 6], "port": 18853, "util": 0.85}]
REMOTE = [s for s in SLOTS if s["host"] == "38"]
H179 = [s for s in SLOTS if s["host"] == "179"]
for _s in SLOTS:
    _s.setdefault("rule", "idle")


def note(msg):
    with open(NOTES, "a") as f:
        f.write(time.strftime("%F %T ") + "night readers: " + msg + "\n")


def sh(*a, timeout=60):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except subprocess.TimeoutExpired:
        return ""


def rsh(cmd, timeout=60):
    return sh(*R_SSH, cmd, timeout=timeout)


def hsh(cmd, timeout=60):
    return sh(*H_SSH, cmd, timeout=timeout)


def gpu1_available():
    """gpu179's own GPU1 watchdog gate (~/gpu1_yield/gpu1_gate.sh): exit 0 = our jobs may start on GPU1 now"""
    return hsh("sh ~/gpu1_yield/gpu1_gate.sh >/dev/null 2>&1 && echo ok", timeout=30) == "ok"


def hm():
    t = time.localtime()
    return (t.tm_hour, t.tm_min)


def unit(s):
    return f"csemem-night-reader-{s['name']}"


# ------------------------------------------------------------------------------------------------ GPU state
GPU_Q = ("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,uuid --format=csv,noheader,nounits; "
         "echo ===; nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=, read p u; do "
         "echo \"$p,$u,$(ps -o user= -p $p),$(ps -o uunit= -p $p)\"; done")


def parse_gpu(txt):
    """{index: (free MiB, total MiB, util %, foreign pids, other pids)} or {} when the query failed.
    foreign = processes of other users; other = every process not in one of our night-reader units."""
    if "===" not in txt:
        return {}
    a, b = txt.split("===", 1)
    users, units = {}, {}
    for line in b.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            users.setdefault(parts[1], {})[parts[0]] = parts[2] if len(parts) > 2 and parts[2] else "?"
            units.setdefault(parts[1], {})[parts[0]] = parts[3] if len(parts) > 3 else ""
    out = {}
    for line in a.strip().splitlines():
        try:
            i, used, tot, util, uuid = [x.strip() for x in line.split(",")]
            u = float(util) if util.replace(".", "").isdigit() else 100.0
            foreign = {p for p, who in users.get(uuid, {}).items() if who != "cks"}
            other = {p for p, un in units.get(uuid, {}).items() if not un.startswith("csemem-night-reader-")}
            out[int(i)] = (float(tot) - float(used), float(tot), u, foreign, other)
            out.setdefault("_uuid", {})[uuid] = int(i)
        except ValueError:
            continue
    return out


def resolve(s, g):
    """map a UUID-pinned slot to the current indices; False when any of its cards is missing or telemetry failed"""
    if "uuids" not in s:
        return True
    m = g.get("_uuid", {})
    if not all(u in m for u in s["uuids"]):
        return False
    s["gpus"] = [m[u] for u in s["uuids"]]
    return True


def gpu_state(remote179=True):
    return {"local": parse_gpu(sh("bash", "-c", GPU_Q)),
            "38": parse_gpu(rsh(GPU_Q)) if os.path.exists(D + "38.enabled") else {},
            "179": parse_gpu(hsh(GPU_Q)) if remote179 else {}}


def until_end():
    """seconds until today's 07:58 (remote instances' RuntimeMax), 0 outside the window"""
    t = time.localtime()
    end = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 7, 58, 0, 0, 0, -1))
    return max(0, int(end - time.time()))


# ------------------------------------------------------------------------------------------------ instances
def active(s):
    if s["host"] == "local":
        return sh("systemctl", "--user", "is-active", unit(s)) in ("active", "activating")
    if s["host"] == "179":
        return hsh(f"systemctl --user is-active {unit(s)}", timeout=30) in ("active", "activating")
    r = rsh(f"p=$(cat {R_RUN}{s['name']}.pid 2>/dev/null) && kill -0 $p 2>/dev/null && "
            f"grep -q vllm /proc/$p/cmdline && echo yes")
    return r == "yes"


def ready(s):
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(f"http://127.0.0.1:{s['port']}/v1/models", timeout=5) as r:
            return SERVED in {m["id"] for m in json.loads(r.read())["data"]}
    except Exception:  # noqa: BLE001
        return False


def running_requests(s):
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        txt = op.open(f"http://127.0.0.1:{s['port']}/metrics", timeout=5).read().decode()
        return sum(float(line.rsplit(" ", 1)[1]) for line in txt.splitlines()
                   if line.startswith("vllm:num_requests_running"))
    except Exception:  # noqa: BLE001
        return 0.0


def start(s):
    if s["host"] == "local":
        env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, s["gpus"])), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4",
               "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_PORT": str(s["port"] + 20000),
               "PYTHONDONTWRITEBYTECODE": "1", "LD_LIBRARY_PATH": ":".join(VLIB + x for x in LIBS),
               "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"}
        cmd = [VPY, "-m", "vllm.entrypoints.openai.api_server", "--model", LOCAL_MODEL, "--port", str(s["port"]),
               "--tensor-parallel-size", str(len(s["gpus"])), "--gpu-memory-utilization", str(s["util"])] + VARGS
        sh("systemctl", "--user", "reset-failed", unit(s))
        args = ["systemd-run", "--user", "--unit", unit(s), "--collect", "--property=KillMode=control-group",
                "--property=TimeoutStopSec=60", f"--property=StandardOutput=append:{D}{s['name']}.log",
                f"--property=StandardError=append:{D}{s['name']}.log"]
        args += [f"--setenv={k}={v}" for k, v in env.items()] + cmd
        return subprocess.run(args, capture_output=True, text=True).returncode == 0
    if s["host"] == "179":
        # all-day slot (p1a.allday, user 2026-11-29): 4 h RuntimeMax as a safety net, the gate restarts it afterwards
        left = 4 * 3600 if os.path.exists(D + s["name"] + ".allday") else until_end()
        if left < 600:
            return False
        env = {"CUDA_VISIBLE_DEVICES": s["uuids"][0], "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1", "VLLM_PORT": str(s["port"] + 10000),
               "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1"}
        cmd = [H_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", H_MODEL, "--port", str(s["port"]),
               "--tensor-parallel-size", "1", "--gpu-memory-utilization", str(s["util"])] + VARGS
        args = ["systemd-run", "--user", "--quiet", "--unit", unit(s), "--collect", "--property=KillMode=control-group",
                "--property=TimeoutStopSec=60", f"--property=RuntimeMaxSec={left}",
                f"--property=StandardOutput=append:{H_DIR}night-{s['name']}.log",
                f"--property=StandardError=append:{H_DIR}night-{s['name']}.log"]
        args += [f"--setenv={k}={v}" for k, v in env.items()] + cmd
        line = (f"systemctl --user reset-failed {unit(s)} 2>/dev/null; " + " ".join(shlex.quote(a) for a in args) +
                " && echo started")
        return hsh(line, timeout=60) == "started"
    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, s["gpus"])), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4",
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_PORT": str(s["port"] + 10000), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [R_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", R_MODEL, "--port", str(s["port"]),
           "--tensor-parallel-size", str(len(s["gpus"])), "--gpu-memory-utilization", str(s["util"])] + VARGS
    # separate statements: only the server goes to the background (an '&&' chain would background the whole list
    # and keep ssh's stdout open); without job control the backgrounded setsid does not fork, so $! is the server
    line = (f"mkdir -p {R_RUN}; cd {R_RUN} || exit 1; " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) +
            f" setsid nohup {' '.join(shlex.quote(c) for c in cmd)} >> {R_RUN}{s['name']}.log 2>&1 < /dev/null & "
            f"echo $! > {R_RUN}{s['name']}.pid; echo started")
    return rsh(line, timeout=30) == "started"


def stop(s):
    if s["host"] == "local":
        sh("systemctl", "--user", "stop", unit(s), timeout=120)
        return
    if s["host"] == "179":
        hsh(f"systemctl --user stop {unit(s)}", timeout=120)
        return
    # setsid made the vLLM server a process-group leader: TERM the group, KILL whatever is left after 40 s
    rsh(f"p=$(cat {R_RUN}{s['name']}.pid 2>/dev/null) && grep -q vllm /proc/$p/cmdline 2>/dev/null && "
        f"kill -TERM -- -$p; for i in $(seq 40); do kill -0 $p 2>/dev/null || break; sleep 1; done; "
        f"[ -n \"$p\" ] && grep -q vllm /proc/$p/cmdline 2>/dev/null && kill -KILL -- -$p; rm -f {R_RUN}{s['name']}.pid",
        timeout=120)


def tunnel(on):
    if on and not os.path.exists(D + "38.enabled"):  # user 2026-11-24: 45.38 retired (flag removed)
        on = False
    is_on = sh("systemctl", "--user", "is-active", TUNNEL) == "active"
    if on and not is_on:
        sh("systemctl", "--user", "reset-failed", TUNNEL)
        fw = []
        for s in REMOTE:
            fw += ["-L", f"127.0.0.1:{s['port']}:127.0.0.1:{s['port']}"]
        r = subprocess.run(["systemd-run", "--user", "--unit", TUNNEL, "--collect", "--property=Restart=always",
                            "--property=RestartSec=20"] + R_SSH[:1] +
                           ["-N", "-T", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=20",
                            "-o", "ServerAliveCountMax=3"] + R_SSH[1:] + fw, capture_output=True, text=True)
        note(f"tunnel to 38 {'started' if r.returncode == 0 else 'failed to start'} (ports {[s['port'] for s in REMOTE]})")
    elif not on and is_on:
        sh("systemctl", "--user", "stop", TUNNEL)
        note("tunnel to 38 stopped")


def tunnel179(on):
    is_on = sh("systemctl", "--user", "is-active", TUNNEL179) == "active"
    if on and not is_on:
        sh("systemctl", "--user", "reset-failed", TUNNEL179)
        fw = []
        for s in H179:
            fw += ["-L", f"127.0.0.1:{s['port']}:127.0.0.1:{s['port']}"]
        r = subprocess.run(["systemd-run", "--user", "--unit", TUNNEL179, "--collect", "--property=Restart=always",
                            "--property=RestartSec=20"] + H_SSH[:1] +
                           ["-N", "-T", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=20",
                            "-o", "ServerAliveCountMax=3"] + H_SSH[1:] + fw, capture_output=True, text=True)
        note(f"tunnel to 191.102 {'started' if r.returncode == 0 else 'failed to start'} (ports {[s['port'] for s in H179]})")
    elif not on and is_on:
        sh("systemctl", "--user", "stop", TUNNEL179)
        note("tunnel to 191.102 stopped")


def gpu105_registry(now=None):
    """Keep inactive or expired remote leases in drain, even for known ports."""
    now = time.time() if now is None else now
    enabled = set()
    try:
        with open(GPU105_LEASE) as fp:
            grant = json.load(fp)
        begin_drain, stop = grant["drain_after"], grant["stop_by"]
        allowed = set(grant["ports"])
        if (type(begin_drain) is int and type(stop) is int
                and allowed <= set(GPU105_PORTS) and now < begin_drain < stop
                and 0 < stop - begin_drain <= 600 and stop - now <= 24 * 3600):
            enabled = allowed
    except (OSError, TypeError, ValueError, KeyError):
        pass
    up = [p for p in GPU105_PORTS if p in enabled and ready({"port": p})]
    return list(GPU105_PORTS), [p for p in GPU105_PORTS if p not in up], up


def gpu179_registry(ports=GPU179_PORTS, ready_file=GPU179_READY, tunnel=GPU179_TUNNEL, expiring=False):
    """Publish only smoke-tested ports of this exact live SSH invocation."""
    up = []
    try:
        with open(ready_file) as fp:
            admitted = json.load(fp)
        if expiring and (type(admitted["drain_after"]) is not int or time.time() >= admitted["drain_after"]):
            return list(ports), list(ports), []
        state = dict(line.split("=", 1) for line in sh(
            "systemctl", "--user", "show", tunnel, "-p", "ActiveState", "-p", "InvocationID", timeout=5
        ).splitlines() if "=" in line)
        if (state.get("ActiveState") == "active" and state.get("InvocationID")
                and state["InvocationID"] == admitted["invocation_id"] and admitted["ports"] == list(ports)):
            up = [p for p in ports if ready({"port": p})]
    except (OSError, TypeError, ValueError, KeyError):
        pass
    return list(ports), [p for p in ports if p not in up], up


def write_reg(st):
    reg = {"ports": [s["port"] for s in SLOTS], "drain": [s["port"] for s in SLOTS if st[s["name"]]["mode"] != "up"],
           "up": [s["port"] for s in SLOTS if st[s["name"]]["mode"] == "up" and ready(s)],
           "updated": time.strftime("%F %T")}
    for ports, drain, up in (gpu105_registry(), gpu179_registry(),
                             gpu179_registry(GPU179_GPU0_PORTS, GPU179_GPU0_READY, GPU179_GPU0_TUNNEL, expiring=True)):
        reg["ports"].extend(ports)
        reg["drain"].extend(drain)
        reg["up"].extend(up)
    tmp = REG + ".tmp"
    with open(tmp, "w") as f:
        json.dump(reg, f)
    os.replace(tmp, REG)
    return reg


# ------------------------------------------------------------------------------------------------ main loop
def main():
    os.makedirs(D, exist_ok=True)
    st = {s["name"]: {"mode": "off", "since": 0.0, "base": set(), "samples": [], "cool": 0.0, "fast": False}
          for s in SLOTS}
    gs = gpu_state()
    for s in SLOTS:  # adopt instances that survived a restart of this gate
        resolve(s, gs[s["host"]])
        if active(s):
            x = st[s["name"]]
            x["mode"], x["since"] = ("up" if ready(s) else "starting"), time.time()
            x["base"] = set().union(*(gs[s["host"]].get(i, (0, 0, 0, set()))[3] for i in s["gpus"]))
            note(f"{s['name']}: adopted running instance ({x['mode']})")
    note(f"gate started: slots {[(s['name'], s['host'], s['gpus'], s['port']) for s in SLOTS]}; window {START}-"
         f"{WINDOW_END}, last start {LAST_START}, drain {DRAIN}, hard stop {HARD_STOP}")
    last_reg = None
    while True:
        now, t = hm(), time.time()
        in_window = START <= now < WINDOW_END
        if in_window and now < HARD_STOP:
            tunnel(True)
            tunnel179(True)
        day179 = any(os.path.exists(D + s["name"] + ".allday") for s in H179)
        if day179:
            tunnel179(True)
        gs = gpu_state(remote179=in_window or day179 or any(st[s["name"]]["mode"] != "off" for s in H179))
        starting_cards = {(s["host"], tuple(s.get("uuids", s["gpus"]))) for s in SLOTS
                          if st[s["name"]]["mode"] == "starting"}
        for s in SLOTS:
            x = st[s["name"]]
            # 2026-11-29 user "191.102卡1仍然可以在白天加载一个实例，有人时自动退出": p1a.allday (rule nouser) too
            allday = s["host"] in ("local", "179") and os.path.exists(D + s["name"] + ".allday")
            disabled = os.path.exists(D + s["name"] + ".disabled")  # user 2026-11-28: slot off
            g = gs[s["host"]]
            cards = [g.get(i) for i in s["gpus"]] if resolve(s, g) else [None]
            known = all(c is not None for c in cards)
            if known:
                x["samples"] = (x["samples"] + [[(c[0], c[1], c[2], len(c[4])) for c in cards]])[-5:]
                foreign = set().union(*(c[3] for c in cards))
                others = set().union(*(c[4] for c in cards))
            else:  # telemetry failed this minute: no start, no yield decision
                x["samples"] = []
                foreign = set(x["base"])
                others = set()
            on = active(s)
            if x["mode"] in ("starting", "up", "draining") and not on:
                note(f"{s['name']}: instance is no longer running (mode was {x['mode']})")
                x["mode"], x["cool"] = "off", t + (COOLDOWN if x["mode"] == "starting" else 0)
                continue
            if x["mode"] == "starting":
                if ready(s):
                    x["mode"], x["base"] = "up", x["base"] | foreign
                    note(f"{s['name']}: reader ready ({s['host']} GPU{s['gpus']}, port {s['port']})")
                elif t - x["since"] > READY_TIMEOUT:
                    note(f"{s['name']}: not ready after {READY_TIMEOUT}s; stopping, cooldown")
                    stop(s)
                    x["mode"], x["cool"] = "off", t + COOLDOWN
            if x["mode"] in ("starting", "up"):
                # free: coexist with anyone, yield only on memory pressure; nouser: anyone else on the card -> yield
                intruder = (foreign - x["base"]) if s["rule"] == "idle" else others if s["rule"] == "nouser" else set()
                low = known and min(c[0] for c in cards) < 400
                if intruder or low or disabled:
                    why = (f"other process(es) {sorted(intruder)} on the card" if intruder else
                           "free memory < 400 MiB" if low else "slot disabled by user")
                    note(f"{s['name']}: yielding {s['host']} GPU{s['gpus']} ({why}); draining")
                    x["mode"], x["since"], x["cool"] = "draining", t, t + COOLDOWN
                    x["fast"] = s["rule"] == "nouser" and bool(intruder)
                elif not allday and (now >= DRAIN or not in_window):
                    note(f"{s['name']}: {'night window over' if now >= DRAIN else 'outside window'}; draining")
                    x["mode"], x["since"], x["fast"] = "draining", t, False
            if x["mode"] == "draining":
                if (t - x["since"] > 60 and running_requests(s) == 0) or t - x["since"] > 900 or \
                        (x["fast"] and t - x["since"] >= 30) or \
                        (not allday and (now >= HARD_STOP or not in_window)):
                    stop(s)
                    note(f"{s['name']}: stopped instance ({s['host']} GPU{s['gpus']})")
                    x["mode"] = "off"
            enabled = (s["host"] in ("local", "179") or os.path.exists(D + "38.enabled")) and not disabled
            card = (s["host"], tuple(s.get("uuids", s["gpus"])))
            if x["mode"] == "off" and not on and (allday or (in_window and START <= now < LAST_START)) \
                    and t >= x["cool"] and enabled and card not in starting_cards:
                room = len(x["samples"]) == 5 and all(f >= s["util"] * tot + 1536 for sample in x["samples"]
                                                       for f, tot, u, n in sample)
                quiet = all(u <= 10 for sample in x["samples"] for f, tot, u, n in sample)
                alone = all(n == 0 for sample in x["samples"] for f, tot, u, n in sample)
                ok = room and (quiet if s["rule"] == "idle" else alone if s["rule"] == "nouser" else True)
                if ok and s["host"] == "179" and s["gpus"] == [1]:
                    # v8 (user 2026-11-29 "改，避免反复启停"): also gpu179's gpu1-yield watchdog (by day: nobody
                    # else on GPU1 for 30 min); otherwise the watchdog kills the reader when zzq returns
                    free1 = gpu1_available()
                    if not free1 and not x.get("g1wait"):
                        note(f"{s['name']}: waiting for gpu179 gpu1-yield watchdog (30 min without other users)")
                    x["g1wait"] = not free1
                    ok = free1
                if ok:
                    x["base"] = set(foreign)
                    if start(s):
                        x["mode"], x["since"] = "starting", t
                        starting_cards.add(card)
                        note(f"{s['name']}: {s['host']} GPU{s['gpus']} has room for 5 min (rule {s['rule']}; other "
                             f"users' pids {sorted(foreign)}); starting reader on port {s['port']}")
                    else:
                        note(f"{s['name']}: start failed; cooldown")
                        x["cool"] = t + COOLDOWN
        if not in_window or now >= HARD_STOP:
            if all(st[s["name"]]["mode"] == "off" for s in REMOTE):
                tunnel(False)
            if all(st[s["name"]]["mode"] == "off" for s in H179) and not day179:
                tunnel179(False)
        reg = write_reg(st)
        key = (tuple(reg["drain"]), tuple(reg["up"]))
        if key != last_reg:
            note(f"registry: up {reg['up']}, drain {reg['drain']}")
            last_reg = key
        time.sleep(60)


if __name__ == "__main__":
    main()
