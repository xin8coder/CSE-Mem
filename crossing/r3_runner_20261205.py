"""R3: unchanged R2 D1/D2, fixed new scopes/output, bounded parallel recovery."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ['MEMSPACE_CACHE'] = '/mnt/data2/cks/csemem-memspace-cache-20261111-v1'
import r2_parallel_20261204 as parallel
q = parallel.q
from r3_common_20261205 import A, HAND, ROOT, SERVE, JOBS, UNITS, read, save, sha, status, incident

BASE_EVALUATOR = q.mp.ProgEvaluator


def trace_affected_evaluator(label):
    """Provenance only: keep exact Reader/judge keys for the authorized retest."""
    if label not in ('D2-u182-d2-3', 'D2-u182-d2-R'):
        return
    destination = ROOT / 'D2-u182-d2'
    destination = destination / 'niche-3' if label.endswith('-3') else destination
    ledger = destination / ('S-evaluation-receipts.jsonl' if label.endswith('-3') else 'R-evaluation-receipts.jsonl')

    class LedgerEvaluator(BASE_EVALUATOR):
        def evaluate(self, programs, disp, judge):
            result = super().evaluate(programs, disp, judge)
            scores = result[0]
            cells = []
            for pid, values in scores.items():
                for qid, score in values.items():
                    key = self.last_cells[pid, qid][0]
                    answer = self.answer_text(key)
                    question = self.pool.questions[qid]
                    requests = q.ms.judge_requests(self.pool, question, answer)
                    cells.append({'program': pid, 'qid': qid, 'score': score, 'reader_key': key,
                                  'reasoning': key in self.reason_keys,
                                  'judge_keys': [q.ms.judge_key(pr, mt) for pr, mt in requests]})
            q.append(ledger, {'time': time.time(), 'label': label, 'cells': cells,
                              'changes_to_requests_or_scores': False})
            return result

    q.mp.ProgEvaluator = LedgerEvaluator


class D1ResumeSearch(parallel.ResumeSearch):
    """Same R2 deterministic replay; fence every committed D1 screen/proposal."""
    def __init__(self, root, n, d, kind, qids=None, scope_name='all'):
        prior = list(q.lines(root / 'search_log.jsonl'))
        real_dispatch, real_judge = q.ms.Dispatcher, q.ms.Judge
        if prior:
            q.ms.Dispatcher = lambda: parallel.CacheOnlyDispatcher(real_dispatch())
            q.ms.Judge = lambda: parallel.CacheOnlyJudge(real_judge())
        try:
            super().__init__(root, n, d, kind, qids, scope_name)
        finally:
            q.ms.Dispatcher, q.ms.Judge = real_dispatch, real_judge
        self.actual_exp = self.exp
        self.in_prefix = bool(prior)
        if prior:
            replay = ROOT / 'replay'; replay.mkdir(exist_ok=True)
            self.exp = tempfile.mkdtemp(prefix=root.name + '-', dir=replay)

    def record(self, it, **kwargs):
        result = super().record(it, **kwargs)
        if self.in_prefix and self.round_position == len(self.saved_rounds):
            # Original screen writes population.jsonl before recording. Its
            # replay went to an audit directory, never appended to live history.
            self.exp = self.actual_exp
            self.disp, self.judge = self.disp.delegate, self.judge.delegate
            self.in_prefix = False
        return result


def configure(label=None):
    q.ROOT = parallel.ROOT = ROOT
    q.JOBS = JOBS
    q.FOLLOWUP_SIZES = (84, 182)
    q.DRAWS = (1, 2, 3)
    q.Search = D1ResumeSearch
    q.ms.NIGHT_REGISTRY = str(SERVE / 'registry.json')
    if label is not None:
        import judge_guard_resume_20261205 as guard
        guard.ROOT = ROOT / 'judge-usage'
        guard.blocked = incident
        guard.install(label)
        trace_affected_evaluator(label)
    if tuple(q.ms.PORTS) != q.PROXYPORTS:
        raise RuntimeError('original R2 endpoint protocol changed')


def ready():
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    until = time.monotonic() + 1800
    while time.monotonic() < until:
        try:
            pool = read(SERVE / 'state.json', {})
            with opener.open('http://127.0.0.1:18892/qwen/health', timeout=3) as reply:
                encoder = json.load(reply)
            if len(pool.get('healthy', [])) == 4 and encoder['checkpoint_sha256'] == '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd':
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(5)
    raise RuntimeError('R3 local serving not ready within 30 minutes')


def continue_same_R(root, final):
    """Continue only a previously admitted frozen pass, preserving started.json."""
    started = read(root / 'R-started.json')
    if started['freeze_sha'] != sha(root / 'frozen-S.json'):
        raise RuntimeError('frozen R changed before continuation')
    ids = q.read(q.RPATH)
    pool = q.ScopedPool(q.conf(final['n'], final['draw'])['pool'], ids)
    ht = q.read(q.source(final['n'], final['draw']) / 'htypes.json')['types']
    route = {i: final['routes'].get('all') or final['routes'].get(ht[pool.questions[i]['history']], final['p0']) for i in ids}
    if route != started['route']:
        raise RuntimeError('R route changed; no reselection allowed')
    needs = defaultdict(list)
    for i, pid in route.items():
        needs[pid].append(i)
    known = q.r_known(needs)
    disp, judge = q.ms.Dispatcher(), q.ms.Judge()
    output = {}
    try:
        for pid, wanted in needs.items():
            published = root / f'R-published-{pid}.json'
            output[pid] = dict(known[pid])
            for i, value in read(published, {}).items():
                if i not in wanted or (i in output[pid] and output[pid][i] != value):
                    raise RuntimeError('conflicting published frozen R score')
                output[pid][i] = value
            missing = [i for i in wanted if i not in output[pid]]
            if missing:
                evaluator = q.mp.ProgEvaluator(pool, missing)
                values, _, _ = evaluator.evaluate({pid: final['programs'][pid]}, disp, judge)
                output[pid].update(values.get(pid, {}))
            if set(output[pid]) != set(wanted):
                raise RuntimeError('unfinished R grade; never substitute zero')
            q.save(published, output[pid])
    finally:
        judge.pool.shutdown(wait=True)
    q.save(root / 'R-scores.json', {'n': 1194, 'scores': output, 'route': route,
                                 'freeze_sha': started['freeze_sha']})


def worker(task):
    kind, n, draw, part, detail = task
    tag = f'{kind}-u{n}-d{draw}'
    label = tag + '-' + str(part)
    configure(label)
    ready()
    root = ROOT / tag
    logs = ROOT / 'logs'; logs.mkdir(exist_ok=True)
    with (logs / (label + '.log')).open('a', buffering=1) as output:
        with redirect_stdout(output), redirect_stderr(output):
            try:
                if part == 'S':
                    with (root / 'S-owner.lock').open('a+') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        q.search_job(root, n, draw, kind)
                elif part == 'R':
                    if (root / 'R-started.json').is_file() and not (root / 'R-scores.json').is_file():
                        continue_same_R(root, read(root / 'frozen-S.json'))
                    parallel.r_worker(tag)
                else:
                    group, scope = detail
                    parallel.niche_worker(tag, n, draw, part, group, scope)
                return tag, part
            except Exception as exc:
                traceback.print_exc()
                save(ROOT / 'errors' / (label + '.json'), {'time': time.time(), 'task': task,
                      'error': type(exc).__name__ + ': ' + str(exc)[:500], 'same_scope_cache_preserved': True})
                incident(label, type(exc).__name__ + ': ' + str(exc)[:240])
                raise


def verify_complete(tag):
    root = ROOT / tag
    receipt = read(root / 'complete.json')
    if receipt['search_sha'] != sha(root / 'frozen-S.json') or receipt['r_sha'] != sha(root / 'R-scores.json'):
        raise RuntimeError('unbound R3 receipt: ' + tag)
    scores = read(root / 'R-scores.json')
    ids = set(read(q.RPATH))
    if scores['n'] != 1194 or set(scores['route']) != ids:
        raise RuntimeError('R3 R roster changed')
    values = {i: scores['scores'][pid][i] for i, pid in scores['route'].items()}
    if any(not 0 <= value <= 1 for value in values.values()):
        raise RuntimeError('invalid R3 frozen grade')
    return receipt


def run():
    configure()
    if read(ROOT / 'plan.json')['jobs'] != [list(j) for j in JOBS]:
        raise RuntimeError('R3 plan outside authorization')
    save(SERVE / 'registry.json', {'ports': [18900], 'drain': [18802, 18803, 18831, 18832],
                                  'remote_allowed': False, 'R3_gateway_only': True})
    ready(); q.preflight()
    with (ROOT / 'queue-owner.lock').open('a+') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending, states, roster, r_scheduled = [], {}, {}, set()
        for kind, n, draw in JOBS:
            tag = f'{kind}-u{n}-d{draw}'
            root = ROOT / tag; root.mkdir(exist_ok=True)
            if (root / 'complete.json').is_file():
                verify_complete(tag); states[tag] = {'phase': 'complete'}; continue
            if not (root / 'started.json').is_file():
                save(root / 'started.json', {'time': time.time(), 'kind': kind, 'n': n, 'draw': draw,
                                             'cap': 15 * n, 'R3_admission': True})
            states[tag] = {'phase': 'search', 'n': n, 'draw': draw, 'kind': kind}
            if (root / 'frozen-S.json').is_file():
                states[tag]['phase'] = 'R queued'
                pending.insert(0, (kind, n, draw, 'R', None))
                r_scheduled.add(tag)
            elif kind == 'D1':
                pending.append((kind, n, draw, 'S', None))
            else:
                roster[tag] = parallel.groups(n, draw)
                for j, group, scope in roster[tag]:
                    if (root / f'niche-{j}/final.json').is_file():
                        parallel.validate_niche(root / f'niche-{j}', scope)
                    else:
                        pending.append((kind, n, draw, j, (group, scope)))
                if all((root / f'niche-{j}/final.json').is_file() for j, _, _ in roster[tag]):
                    parallel.freeze_job(tag, n, draw, roster[tag])
                    pending.insert(0, (kind, n, draw, 'R', None))
                    r_scheduled.add(tag)
        active, failed = {}, []
        def publish():
            save(ROOT / 'queue-state.json', {'phase': 'running', 'time': time.time(), 'pid': os.getpid(),
                 'tasks': states, 'active': [list(t) for t in active.values()],
                 'pending': [list(t) for t in pending], 'failed': failed, 'max_workers': 4,
                 'R2_algorithms_unchanged': True})
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                                 max_tasks_per_child=1) as pool:
            while pending or active:
                while pending and len(active) < 4:
                    task = pending.pop(0)
                    active[pool.submit(worker, task)] = task
                    states[f'{task[0]}-u{task[1]}-d{task[2]}']['phase'] = 'R' if task[3] == 'R' else 'search'
                publish()
                finished, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                for future in finished:
                    task = active.pop(future)
                    kind, n, draw, part, _ = task; tag = f'{kind}-u{n}-d{draw}'
                    try:
                        future.result()
                    except Exception as exc:
                        failed.append({'task': list(task), 'reason': str(exc)[:240]})
                        states[tag]['phase'] = 'blocked'; continue
                    root = ROOT / tag
                    if part == 'R':
                        verify_complete(tag); states[tag]['phase'] = 'complete'
                    elif tag not in r_scheduled and (part == 'S' or all((root / f'niche-{j}/final.json').is_file() for j, _, _ in roster[tag])):
                        if part != 'S' and not (root / 'frozen-S.json').is_file():
                            parallel.freeze_job(tag, n, draw, roster[tag])
                        pending.insert(0, (kind, n, draw, 'R', None))
                        r_scheduled.add(tag)
                        states[tag]['phase'] = 'R queued'
                publish()
        if failed:
            save(ROOT / 'queue-state.json', {'phase': 'needs_recovery', 'failed': failed, 'tasks': states, 'time': time.time()})
            raise RuntimeError('only failed exact scopes need cache-preserving recovery; other systems retained')
        receipts = [verify_complete(f'{k}-u{n}-d{d}') for k, n, d in JOBS]
        save(ROOT / 'queue-state.json', {'phase': 'queue_completed', 'time': time.time(),
             'expected': 12, 'complete': [r['tag'] for r in receipts]})


if __name__ == '__main__':
    run()
