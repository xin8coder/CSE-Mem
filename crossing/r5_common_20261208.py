"""Fixed R5 (end-to-end label-free MIN) authorization, isolated outputs and atomic operational records."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')
os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS', f'unix:path=/run/user/{os.getuid()}/bus')
A = Path('/home/cks/csemem_aec')
HAND = A / 'claude_handoff'
ROOT = Path('/mnt/data2/cks/csemem-paper-r5-min-lf-20261208')
SERVE = ROOT / 'serving'
SCRIPTS = A / 'crossing'
PYTHON = '/home/cks/ParetoMem/.venv/bin/python'
JOBS = tuple(('MINLF', n, d) for n in (84, 182, 378) for d in (1, 2, 3))
SPECS = {'GPU-31873cba-2614-303b-a0fb-aff86678d19a': 18832,
         'GPU-2fe173eb-caf3-e8de-70ba-a046fc62a4f4': 18802,
         'GPU-00ba6f86-cc7a-b979-d611-98c31968c420': 18803,
         'GPU-89fec0c0-6a4f-23d1-8718-16246a6afc69': 18831}
PORTS = tuple(sorted(SPECS.values()))
UNITS = {k: f'csemem-r5-minlf-{v}-20261208.service' for k, v in
         [('queue', 'queue'), ('pool', 'pool'), ('gate', 'gate'), ('encoder', 'encoder'), ('finalizer', 'finalize')]}
WATCH = 'csemem-r5-minlf-watch-20261208.timer'


def reader_unit(port):
    if port not in PORTS:
        raise ValueError('unauthorized R5 port')
    return f'csemem-r5-reader-{port}-20261208.service'


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def status(**fields):
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read(HAND / 'STATUS.json', {})
        old.update(fields, time=time.time())
        save(HAND / 'STATUS.json', old)


def incident(line, reason, requires_user=False):
    prior = read(HAND / 'STATUS.json', {}).get('blocked_lines', {}).get(line, {})
    if prior.get('reason') == reason:
        return
    with (ROOT / 'incidents.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = read(ROOT / 'incidents.json', [])
        entries.append({'time': time.time(), 'line': line, 'reason': reason, 'requires_user': requires_user})
        save(ROOT / 'incidents.json', entries)
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(HAND / 'STATUS.json', {})
        state.setdefault('blocked_lines', {})[line] = {'time': time.time(), 'reason': reason}
        save(HAND / 'STATUS.json', {**state, 'time': time.time()})


def initialize():
    ROOT.mkdir(parents=True, exist_ok=True)
    SERVE.mkdir(exist_ok=True)
    for path in (ROOT / 'tmp', ROOT / 'cache'):
        path.mkdir(exist_ok=True)
    plan = {
        'jobs': [list(j) for j in JOBS],
        'method': 'MIN-LF = end-to-end label-free D2 + per-niche library anchor',
        'label_free_override': 'self.bench=self.htype.copy(); self.group_label="history type"; self.cluster=history_only',
        'library_origin': 'library',
        'library_charged': False,
        'cap_multiplier': 15,
        'tie_rule': 'original best_of: rounded mean(6), lower complexity, library; stable library order',
        'original_D2_loop_unchanged_except_label_free': True,
        'screening': False,
        'crossover': False,
        'cross_niche_admission': False,
        'evidence_feedback': False,
        'R_questions': 1194,
        'R_passes_per_frozen_system': 1,
        'reader_ports': list(PORTS),
        'remote_used': False,
        'owner': 'Antigravity (user-authorized Option B end-to-end label-free MIN rerun 2026-12-08)',
    }
    before = read(ROOT / 'plan.json')
    if before is not None and before != plan:
        raise RuntimeError('R5 admitted plan differs')
    if before is None:
        save(ROOT / 'plan.json', plan)
        save(ROOT / 'STATUS-before.json', read(HAND / 'STATUS.json'))
        files = ['r2_queue_20261202.py', 'r2_parallel_20261204.py', 'r3_serving_20261205.py']
        save(ROOT / 'original-sources-before.json', {str(SCRIPTS / p): sha(SCRIPTS / p) for p in files})
        save(ROOT / 'control-terminals-before.json', {
            str(p): sha(p) for p in (
                Path('/mnt/data2/cks/csemem-paper-r2-20261202/queue-state.json'),
                Path('/mnt/data2/cks/csemem-paper-r3-small-20261205/terminal.json'),
                Path('/mnt/data2/cks/csemem-paper-r4-razor-20261207/terminal.json'),
            )
        })
    status(
        phase='R5_RUNNING',
        owner='Antigravity (Codex paused/read-only per user directive 2026-12-08)',
        codex_state='PAUSED_ANTIGRAVITY_TAKEOVER',
        expected=9,
        completed=0,
        blocked_lines={},
        pending=[f'{k}-u{n}-d{d}' for k, n, d in JOBS],
        automatic_resume=True,
        active_experiment_units=[UNITS['queue']],
        hourly_timer_disabled=True,
        gpu_release_verified=False,
        output_root=str(ROOT),
        results_report=str(HAND / 'RESULTS_R5_MINLF_20261208.md'),
        queue_state=str(ROOT / 'queue-state.json'),
        queue_unit=UNITS['queue'],
        active_experiment_sizes=[84, 182, 378],
        remote_used=False,
        remote_authorized=False,
        reason='User-authorized Option B: end-to-end label-free MIN (bench->htype override), 9 systems, local GPU3-6 only',
        local_reader_shutdown='Release all R5 services automatically after nine verified complete systems',
        gpu_release_report=str(HAND / 'RESULTS_R5_MINLF_20261208.md'),
        gpu_release_json=str(ROOT / 'release-verified.json'),
    )


if __name__ == '__main__':
    initialize()
