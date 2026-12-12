"""Fixed authorized R3 scope and atomic operational records; no paper edits."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

# Identical user-manager access from a systemd unit and an interactive audit.
# Missing bus configuration must never be misreported as eight dead services.
os.environ.setdefault('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')
os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS', f'unix:path=/run/user/{os.getuid()}/bus')

A = Path('/home/cks/csemem_aec')
HAND = A / 'claude_handoff'
ROOT = Path('/mnt/data2/cks/csemem-paper-r3-small-20261205')
SERVE = ROOT / 'serving'
SCRIPTS = A / 'crossing'
JOBS = tuple((k, n, d) for n in (84, 182) for d in (1, 2, 3) for k in ('D1', 'D2'))
SPECS = {'GPU-31873cba-2614-303b-a0fb-aff86678d19a': 18832,
         'GPU-2fe173eb-caf3-e8de-70ba-a046fc62a4f4': 18802,
         'GPU-00ba6f86-cc7a-b979-d611-98c31968c420': 18803,
         'GPU-89fec0c0-6a4f-23d1-8718-16246a6afc69': 18831}
PORTS = tuple(sorted(SPECS.values()))
UNITS = {'queue': 'csemem-r3-small-queue-20261205.service',
         'pool': 'csemem-r3-small-pool-20261205.service',
         'gate': 'csemem-r3-small-gate-20261205.service',
         'encoder': 'csemem-r3-encoder-18892-20261205.service',
         'finalizer': 'csemem-r3-small-finalize-20261205.service',
         'hourly': 'csemem-r3-small-hourly-20261205.timer'}


def reader_unit(port):
    if port not in PORTS:
        raise ValueError('unauthorized R3 reader')
    return f'csemem-r3-reader-{port}-20261205.service'


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def status(**fields):
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = HAND / 'STATUS.json'
        old = read(path, {})
        old.update(fields, time=time.time())
        save(path, old)


def incident(line, reason, requires_user=False):
    with (ROOT / 'incidents.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = read(ROOT / 'incidents.json', [])
        records.append({'time': time.time(), 'line': line, 'reason': reason, 'requires_user': requires_user})
        save(ROOT / 'incidents.json', records)
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = HAND / 'STATUS.json'; state = read(path, {})
        state.setdefault('blocked_lines', {})[line] = {'time': time.time(), 'reason': reason}
        save(path, {**state, 'time': time.time()})


def initialize():
    ROOT.mkdir(parents=True, exist_ok=True); SERVE.mkdir(exist_ok=True)
    plan = {'jobs': [list(j) for j in JOBS], 'cap_multiplier': 15, 'seed_charged': False,
            'screen_charged': True, 'R_questions': 1194, 'R_passes_per_frozen_system': 1,
            'reader_ports': list(PORTS), 'remote_authorized': False, 'paper_edits': False,
            'source': str(HAND / 'HANDOFF_R3_SMALL_20261205.md')}
    previous = read(ROOT / 'plan.json')
    if previous is not None and previous != plan:
        raise RuntimeError('existing R3 plan differs; do not change admitted scope')
    if previous is None:
        save(ROOT / 'plan.json', plan)
        paper = A / 'paper_v6_20261202'
        files = [p for p in paper.rglob('*') if p.is_file()]
        save(ROOT / 'paper-before.json', {str(p.relative_to(paper)): sha(p) for p in files})
        sources = [SCRIPTS / n for n in ('r2_queue_20261202.py', 'r2_parallel_20261204.py')]
        save(ROOT / 'R2-sources-before.json', {str(p): sha(p) for p in sources})
        save(ROOT / 'STATUS-before.json', read(HAND / 'STATUS.json'))
    status(phase='R3_RUNNING', owner='Codex(supervised by Claude)', expected=12, completed=0,
           scope='HANDOFF_R3_SMALL_20261205.md', output_root=str(ROOT), blocked_lines={},
           automatic_resume=True, hourly_timer_disabled=False, paper_edits=False,
           progress_report=str(HAND / 'PROGRESS_HOURLY.md'),
           results_report=str(HAND / 'RESULTS_R3_SMALL_20261205.md'),
           active_experiment_units=[UNITS['queue']],
           pending=[f'{k}-u{n}-d{d}' for k, n, d in JOBS])


if __name__ == '__main__':
    initialize()
