"""User 2026-11-21 (speed-up of the redesigned ladders): keep the reader slots full.
crossing/ladder_queue2.sh runs two pairs at a time and a pair holds its slot until both searches are cut, so the
CSE-Mem slot idles while EvolveMem is still searching. This filler starts the next not-yet-started search of the queue
(same order, EvolveMem first) whenever fewer than K ladder processes are running; run_pair.sh adopts it later.
Cuts are applied here as in run_pair.sh, so an early search never runs past its cost (EvolveMem: iteration 15;
CSE-Mem: SIGSTOP once its cost passes 15 x N); run_pair.sh then reads the cut from the log as before.
New searches get MEMSPACE_READER_LIMIT=3 (was 2; reader temperature 0, so results are unchanged).
Slots: one per running ladder search, one per running memprog_eval process. Reporting only; T unread."""
import collections
import json
import os
import subprocess
import time

A = "/home/cks/csemem_aec/"
X = "/mnt/data2/cks/csemem-memspace-experiments/"
PY = "/home/cks/ParetoMem/.venv/bin/python"
K = 4
# 2026-11-22: night readers (crossing/night_readers.py) add one slot each while they are up, until 06:00 (a search
# started later would mostly run on the day readers); searches started from now on use them via the Dispatcher.
REG = A + "crossing/night_readers/registry.json"


def k_now():
    try:
        up = list(json.load(open(REG)).get("up", []))
    except (OSError, ValueError, AttributeError, TypeError):
        up = []
    if time.localtime().tm_hour < 6:
        return K + len(up)
    # user 2026-11-23: all-day slots (crossing/night_readers/<name>.allday; g0 = port 18841) count by day as well
    return K + len(set(up) & {p for nm, p in (("g0", 18841), ("g1", 18842))
                              if os.path.exists(A + f"crossing/night_readers/{nm}.allday")})


# user 2026-11-22: one draw first, d2 deferred; user 2026-11-23 08:43 "现在开跑 d2": d2 re-enabled (after the d1s)
# user 2026-11-24 "Yes, queue all": every size to 3 draws: the paused d2s, then 270-d3, then the new d3s
ORDER = [(480, 2), (130, 2), (270, 3), (130, 3), (182, 3), (378, 3), (480, 3)]
ALL = ORDER
ENV = {"MEMSPACE_SPILL": "1.0", "MEMSPACE_READER_LIMIT": "3", "MEMSPACE_EXTRA_PORTS": "18832",
       "MEMSPACE_EXCLUDE_PORTS": "18801,18871,18872", "https_proxy": "http://127.0.0.1:17897",
       "HTTPS_PROXY": "http://127.0.0.1:17897", "http_proxy": "http://127.0.0.1:17897",
       "HTTP_PROXY": "http://127.0.0.1:17897", "no_proxy": "localhost,127.0.0.1,::1",
       "NO_PROXY": "localhost,127.0.0.1,::1"}


def note(msg):
    with open(A + "crossing/logs/infra-notes.log", "a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")


def name(meth, n, d):
    return f"mpsearch-{meth}-small{n}-d{d}-20261118-v1"


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout.strip()


def log_exited(r):
    try:
        return any(line.startswith("exit=") for line in open(A + f"crossing/logs/{r}.log"))
    except OSError:
        return False


def state(r):
    """'run', 'stopped', 'done' or None (never started)."""
    if log_exited(r):
        return "done"
    if sh("systemctl", "--user", "is-active", "csemem-" + r) != "active":
        return None
    pid = sh("systemctl", "--user", "show", "-p", "MainPID", "--value", "csemem-" + r)
    st = sh("ps", "-o", "stat=", "--ppid", pid) if pid and pid != "0" else ""
    return "stopped" if st.startswith("T") else "run"


def stop(r):
    subprocess.run(["systemctl", "--user", "kill", "--signal=SIGSTOP", "csemem-" + r])


def ev_at15(r):
    try:
        return any('"iteration": 15, "candidate"' in line for line in open(X + r + "/search_log.jsonl"))
    except OSError:
        return False


def cse_over(r, n):
    d = X + r + "/"
    pool = A + ("pool-v2-20261113" if n in (130, 180, 270, 480, 500) else "pool-v3-20261119")
    try:
        rec = [json.loads(line, strict=False) for line in open(d + "search_log.jsonl")]
        ht = json.load(open(d + "htypes.json"))["types"]
        q = {x["qid"]: x for x in json.load(open(pool + "/questions.json"))}
        per = collections.Counter(ht[q[x]["history"]] for x in json.load(open(d + "qids.json")))
    except (OSError, ValueError, KeyError):
        return False
    cum, ev = 0, 16
    for r_ in rec:
        if r_.get("stage") == "screen":
            cum += len(r_["screened"]) * (per[r_["target"]] // 2)
        if "evaluated" in r_ and r_["evaluated"] > ev:
            cum += (r_["evaluated"] - ev) * n
            ev = r_["evaluated"]
        if cum > 15 * n:
            return True
    return False


def start(r):
    args = ["systemd-run", "--user", "--unit", "csemem-" + r, "--working-directory=" + A]
    args += [f"--setenv={k}={v}" for k, v in ENV.items()]
    args += ["/usr/bin/bash", "-c", f"{PY} scripts/memprog_search.py configs/memspace/{r}.json "
             f">> crossing/logs/{r}.log 2>&1; echo exit=$? >> crossing/logs/{r}.log"]
    subprocess.run(args, capture_output=True)
    note(f"slot filler: started {r} early (reader limit 3); run_pair.sh adopts it")


note(f"slot filler started (K={K} running ladder processes; queue order {ORDER})")
while True:
    runs = [(meth, n, name(meth, n, d)) for n, d in ALL for meth in ("evolvemem", "cse4plain")]
    st = {r: state(r) for _, _, r in runs}
    for meth, n, r in runs:  # cuts, exactly as run_pair.sh
        if st[r] == "run" and ((meth == "evolvemem" and ev_at15(r)) or (meth == "cse4plain" and cse_over(r, n))):
            stop(r)
            st[r] = "stopped"
            note(f"slot filler: {r} cut at its cost ({'iteration 15' if meth == 'evolvemem' else 'cap 15 x N'})")
    evals = sum(1 for line in sh("ps", "-u", "cks", "-o", "args=").splitlines()
                if "scripts/memprog_eval.py" in line and "bash -c" not in line)
    busy = sum(1 for v in st.values() if v == "run") + evals
    todo = [r for n, d in ORDER for r in (name("evolvemem", n, d), name("cse4plain", n, d)) if st[r] is None]
    while busy < k_now() and todo:
        start(todo.pop(0))
        busy += 1
    if not todo and not any(v == "run" for v in st.values()):
        note("slot filler: every ladder search started and cut or finished; exiting")
        break
    time.sleep(300)
