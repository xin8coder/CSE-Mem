"""Operational quota fence: unavailable grading never becomes an incorrect answer."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error

HAND = Path('/home/cks/csemem_aec/claude_handoff')
ROOT = Path('/mnt/data2/cks/csemem-resume-20261205')


class JudgeUnavailable(RuntimeError):
    pass


def resumed(line, resolution='serving-only import-order/configuration correction; no scientific calls before failure'):
    from shared_pool_resume_20261205 import original
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = HAND / 'STATUS.json'
        status = json.loads(path.read_bytes())
        previous = status.setdefault('blocked_lines', {}).pop(line, None)
        if previous:
            status.setdefault('resolved_resume_issues', []).append({'line': line, **previous,
                'resolved_at': time.time(), 'resolution': resolution})
        if not status['blocked_lines']:
            status['phase'] = 'RESUMED_20261205'
        status.update(time=time.time(), codex_state='continuing_existing_experiments', hourly_timer_disabled=False,
            gpu_release_verified=False,
            resume_authorization=str(HAND / 'HANDOFF_RESUME_20261205.md'),
            progress_report=str(HAND / 'PROGRESS_HOURLY.md'),
            resume_runtime_inventory='/mnt/data2/cks/csemem-resume-20261205/runtime-inventory.json',
            judge_outage_audit=str(HAND / 'JUDGE_OUTAGE_AUDIT_20261205.md'),
            resume_entries={'R2': '/home/cks/csemem_aec/crossing/resume_r2_20261205.py',
              'PrisMem_R_only': '/home/cks/csemem_aec/crossing/resume_prismem_R_20261205.py',
              'EvolveMem_raw': '/home/cks/csemem_aec/crossing/resume_raw_20261205.py',
              'finalizer': '/home/cks/csemem_aec/crossing/finalize_resume_20261205.py',
              'GPU_gate': '/home/cks/csemem_aec/crossing/gpu_gate_resume_20261205.py'},
            active_experiment_units=['csemem-paper-r2-queue-20261202.service',
              'csemem-evolvemem-raw-u378-fivepool-20261204.service',
              'csemem-repro-prismem-faithful-resume-20261202.service'])
        status['pending'] = [s for s in status.get('pending', []) if not s.startswith('Claude: restore judge')]
        for marker, terminal, unit, prefix in (
            (Path('/mnt/data2/cks/csemem-evolvemem-raw-u378-20261204/terminal.json'), 'EVOLVEMEM_RAW_DONE',
             'csemem-evolvemem-raw-u378-fivepool-20261204.service', 'EvolveMem raw'),
            (Path('/home/cks/mstar_repro_20261201/execution-prismem-faithful-20261202-v2/terminal.json'), 'REPRO_DONE',
             'csemem-repro-prismem-faithful-resume-20261202.service', 'PrisMem existing'),
        ):
            if marker.is_file() and json.loads(marker.read_bytes()).get('status') == terminal:
                status['active_experiment_units'] = [s for s in status['active_experiment_units'] if s != unit]
                status['pending'] = [s for s in status['pending'] if not s.startswith(prefix)]
        original.save(path, status)


def blocked(line, reason, *, requires_user=False):
    from shared_pool_resume_20261205 import original
    HAND.mkdir(exist_ok=True)
    with (HAND / 'resume-status.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = HAND / 'STATUS.json'
        status = json.loads(path.read_bytes())
        status.setdefault('blocked_lines', {})[line] = {'time': time.time(), 'reason': reason}
        status.update(phase='R2_BLOCKED: ' + line + ': ' + reason, time=time.time())
        original.save(path, status)
        # Technical incidents are evidence for autonomous diagnosis, not an
        # automatic request for a human decision (latest supervisory ruling).
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / 'blocking-incidents.jsonl').open('a') as log:
            log.write(json.dumps({'time': time.time(), 'line': line,
                                  'reason': reason, 'requires_user': requires_user}) + '\n')
        if requires_user:
            q = HAND / 'QUESTIONS.md'
            old = q.read_text() if q.exists() else '# Questions\n'
            tmp = q.with_name(q.name + f'.{os.getpid()}.tmp')
            tmp.write_text(old.rstrip() + f'\n\n- {line}: R2_BLOCKED: {reason}. Other authorized lines may continue.\n')
            os.replace(tmp, q)


def install(line):
    sys.path[:0] = ['/home/cks/csemem_aec/scripts', '/home/cks/csemem_aec']
    os.environ.setdefault('https_proxy', 'http://127.0.0.1:17897')
    os.environ.setdefault('no_proxy', 'localhost,127.0.0.1,::1')
    import memspace as ms
    import aec.openai_runner as api
    if ms.JUDGE_MODEL != 'gpt-4o-mini':
        raise RuntimeError('judge model changed')
    ROOT.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    real_post = api._post
    real_judge = ms.Judge
    log_lock = threading.Lock()

    def record(row):
        with log_lock, (ROOT / f'judge-transport-{line}.jsonl').open('a') as log:
            log.write(json.dumps({'time': time.time(), 'pid': os.getpid(), **row}) + '\n')

    def post(body, timeout):
        if stopped.is_set():
            raise JudgeUnavailable('this line is fenced after judge outage')
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        try:
            value = real_post(body, timeout)
        except urllib.error.HTTPError as exc:
            record({'event': 'HTTP_error', 'status': exc.code, 'request_sha256': key,
                    'usage_unknown': True})
            if exc.code == 429:
                stopped.set()
                blocked(line, 'judge HTTP 429; same-score continuation paused, no zero grade')
                raise JudgeUnavailable('judge HTTP 429; affected line paused') from exc
            raise
        if not isinstance(value.get('choices'), list) or not value['choices']:
            raise JudgeUnavailable('judge did not return a complete grading receipt')
        record({'event': 'return', 'request_sha256': key, 'usage': value.get('usage'),
                'usage_unknown': not isinstance(value.get('usage'), dict)})
        return value

    class ReceiptJudge(real_judge):
        def __init__(self, *args, **kwargs):
            if not args and 'workers' not in kwargs:
                kwargs['workers'] = int(os.environ.get('MEMSPACE_JUDGE_WORKERS', '8'))
            super().__init__(*args, **kwargs)
            self.required_receipts = set()

        def submit(self, prompt, max_tokens):
            key = super().submit(prompt, max_tokens)
            with self.lock:
                self.required_receipts.add(key)
            return key

        def wait(self):
            counts = super().wait()
            for key in self.required_receipts:
                path = Path(ms.shard('judge', key))
                if not path.is_file():
                    raise JudgeUnavailable('missing original judge receipt; not a wrong answer')
                response = json.loads(path.read_bytes()).get('response', {})
                if response.get('error') or not response.get('choices'):
                    raise JudgeUnavailable('invalid original judge receipt; no selection permitted')
            return counts

    api._post, ms.Judge = post, ReceiptJudge
    return ms
