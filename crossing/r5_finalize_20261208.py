"""Validate all R5 (label-free MIN) receipts and immutable controls, publish, release only owned GPUs."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_common_20261208 import A, HAND, ROOT, SERVE, JOBS, SPECS, PORTS, UNITS, WATCH, PYTHON, reader_unit, read, save, sha, status, incident
import r5_report_20261208 as report
import r5_runner_20261208 as runner
from r2_report_20261202 import atomic


def unit_active(unit):
    p = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True)
    state = p.stdout.strip()
    if p.returncode not in (0, 3, 4) or state not in ('active','activating','deactivating','reloading','inactive','failed','unknown'):
        raise RuntimeError(f'cannot verify user unit {unit}: {state!r}')
    return state in ('active', 'activating', 'deactivating', 'reloading')


def released_devices():
    """Check only the four authorized devices. Never signal unidentified compute."""
    expected = {port: idx for idx,port in enumerate((18832,18802,18803,18831), start=3)}
    selected = []
    for uid, port in SPECS.items():
        def query(option):
            return subprocess.check_output(['nvidia-smi','-i',uid,'--query-'+option,
                '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
        line = query('gpu=index,uuid,memory.used')
        index, actual, mib = [s.strip() for s in line.split(',')]
        if (int(index),actual)!=(expected[port],uid):
            raise RuntimeError('GPU release identity does not match admitted UUID')
        apps = query('compute-apps=gpu_uuid,pid,used_memory')
        selected.append(line)
        if apps or int(mib)>64:
            raise RuntimeError(f'GPU {index}: not at display-only baseline ({mib} MiB); inspect ownership without signalling')
    if len(selected)!=4:
        raise RuntimeError('release check requires exactly four physical devices')
    return selected


def check_ledger(path, pool, expected, known=None):
    q = runner.q
    records = {}
    for row in q.lines(path):
        for x in row['cells']:
            records[x['program'], x['qid']] = x
    for (pid, i), value in expected.items():
        row = records.get((pid, i))
        if row is None:
            if known is not None and known.get(pid, {}).get(i) == value:
                continue
            raise RuntimeError('missing request-bound R5 score provenance')
        key = row['reader_key']
        native = read(Path(q.ms.shard('reader', key)))
        if not native or native.get('response', {}).get('error') or not native.get('response', {}).get('choices'):
            raise RuntimeError('missing complete original Reader response')
        answer = q.ms.resp_text(q.ms.shard('reader', key))
        if row['reasoning']:
            answer = q.ms.final_answer(answer)
        question = pool.questions[i]
        requests = q.ms.judge_requests(pool, question, answer)
        keys = [q.ms.judge_key(pr, mt) for pr, mt in requests]
        if keys != row['judge_keys']:
            raise RuntimeError('R5 judge request binding changed')
        local = q.ms.local_score(pool, question, answer)
        if local is not None:
            grade = local
        else:
            values = []
            for (prompt, mt), k in zip(requests, keys):
                raw = read(Path(q.ms.shard('judge', k)))
                request = raw.get('request', {}) if raw else {}
                response = raw.get('response', {}) if raw else {}
                if (request.get('model') != q.ms.JUDGE_MODEL or request.get('max_tokens') != mt
                        or request.get('messages') != [{'role': 'user', 'content': prompt}]
                        or response.get('error') or not response.get('choices')):
                    raise RuntimeError('missing or mismatched judge receipt')
                values.append(q.ms.judge_score(k, question['bench']))
            if not values or any(v is None for v in values):
                raise RuntimeError('partial R5 rubric grading')
            grade = sum(values) / len(values)
        if abs(grade - value) > 1e-12 or abs(row['score'] - value) > 1e-12:
            raise RuntimeError('score differs from original bound response')


def verify_provenance():
    q = runner.q
    count = 0
    for _, n, d in JOBS:
        root = ROOT / f'MINLF-u{n}-d{d}'
        for path in sorted(root.glob('niche-*')):
            ids = read(path / 'qids.json')
            expected = {(row['id'], i): v for row in q.lines(path / 'per_question.jsonl') for i, v in row['scores'].items()}
            check_ledger(path / 'evaluation-receipts.jsonl', q.ScopedPool(q.conf(n, d)['pool'], ids), expected)
            count += len(expected)
        grades = read(root / 'R-scores.json')
        expected = {(pid, i): grades['scores'][pid][i] for i, pid in grades['route'].items()}
        known = read(root / 'R-known-cache.json', {}).get('scores', {})
        check_ledger(root / 'R-evaluation-receipts.jsonl', q.ScopedPool(q.conf(n, d)['pool'], q.read(q.RPATH)), expected, known)
        count += len(expected)
    save(ROOT / 'score-provenance-verified.json', {'passed': True, 'positions': count, 'time': time.time(), 'audit_new_calls': 0})


def finish():
    runner.configure()
    receipts = [runner.verify_complete(f'{k}-u{n}-d{d}') for k, n, d in JOBS]
    verify_provenance()
    results = report._publish()
    if results['new_systems_complete'] != 9 or len(results['pooled']) != 15:
        raise RuntimeError('nine systems/five matched controls not complete')
    for record in ('original-sources-before.json', 'control-terminals-before.json'):
        for p, h in read(ROOT / record).items():
            if sha(Path(p)) != h:
                raise RuntimeError(f'original scientific/control artifact changed: {p}')
    for p, h in read(ROOT / 'reference-archive.json')['source_hashes'].items():
        if sha(Path(p)) != h:
            raise RuntimeError(f'archived comparison source changed: {p}')
    save(ROOT / 'release-request.json', {'time': time.time(), 'reason': 'all nine R5 complete frozen R and provenance verified'})
    units = [UNITS['gate'], UNITS['pool'], UNITS['encoder'], *[reader_unit(p) for p in PORTS], UNITS['queue']]
    live = [u for u in units if unit_active(u)]
    if live:
        subprocess.run(['systemctl', '--user', 'stop', '--no-block', *live], check=True)
    until = time.monotonic() + 120
    while time.monotonic() < until:
        busy = [u for u in units if unit_active(u)]
        if not busy:
            break
        time.sleep(2)
    if busy:
        raise RuntimeError('R5 owned service did not stop: ' + str(busy))
    until = time.monotonic() + 90
    while True:
        try:
            selected = released_devices()
            break
        except RuntimeError:
            if time.monotonic()>=until:
                raise
            time.sleep(3)
    subprocess.run(['systemctl', '--user', 'disable', '--now', WATCH], check=True)
    if unit_active(WATCH):
        raise RuntimeError('R5 watchdog timer is still active')
    release = {
        'time': time.time(),
        'local_GPU3_to_6': selected,
        'remaining_compute_apps_on_these_GPUs': [],
        'watch_timer_stopped': True,
        'all_exact_owned_units_stopped': True,
        'other_projects_never_signalled': True,
        'remote_used': False,
        'outputs_or_cache_deleted': False,
    }
    save(ROOT / 'release-verified.json', release)
    md = report.markdown(results) + '\n## R5_DONE\n\n九个冻结系统及五组同抽样对照（R4 MIN、CSE、D2、已归档库路由、P0）已完整核验。所有本轮 GPU 服务、队列、门控与守卫定时器已停止；缓存和输出保留，未使用远端。GPU 编号、UUID、显存 MiB：\n\n```\n' + '\n'.join(selected) + '\n```\n'
    atomic(HAND / 'RESULTS_R5_MINLF_20261208.md', md)
    save(ROOT / 'terminal.json', {
        'status': 'R5_DONE',
        'time': time.time(),
        'systems': 9,
        'complete_receipts': receipts,
        'results_sha256': sha(ROOT / 'results.json'),
        'GPU_release_sha256': sha(ROOT / 'release-verified.json'),
        'score_provenance_sha256': sha(ROOT / 'score-provenance-verified.json'),
        'label_free_search_verified': True,
        'remote_used': False,
    })
    status(
        phase='R5_DONE',
        completed=9,
        expected=9,
        pending=[],
        blocked_lines={},
        automatic_resume=False,
        active_experiment_units=[],
        hourly_timer_disabled=True,
        gpu_release_verified=True,
        gpu_release_report=str(HAND / 'RESULTS_R5_MINLF_20261208.md'),
        R5_terminal_sha256=sha(ROOT / 'terminal.json'),
    )
    from r5_hourly_experiment_20261208 import write_hour
    write_hour(results, terminal=True)


def main():
    with (ROOT / 'finalizer-owner.lock').open('a+') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while read(ROOT / 'queue-state.json', {}).get('phase') != 'queue_completed':
            time.sleep(30)
        try:
            with (ROOT / 'report-owner.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                finish()
        except Exception as e:
            incident('R5_finalization', type(e).__name__ + ': ' + str(e)[:500])
            raise


if __name__ == '__main__':
    main()
