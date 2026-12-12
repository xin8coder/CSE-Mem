"""MIN-LF: end-to-end label-free D2 loop + per-niche library anchor.

Exact mirror of R4 MINSearch plus the two label-free lines from run_cse4():
    self.bench = self.htype.copy()
    self.group_label = 'history type'
    self.cluster = history-only (no bench prefix)
with hard runtime assertions guaranteeing zero benchmark names in reflection feedback.
"""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ['MEMSPACE_CACHE'] = '/mnt/data2/cks/csemem-memspace-cache-20261111-v1'
os.environ.setdefault('http_proxy', 'http://127.0.0.1:17897')
os.environ.setdefault('https_proxy', 'http://127.0.0.1:17897')
os.environ.setdefault('HTTP_PROXY', 'http://127.0.0.1:17897')
os.environ.setdefault('HTTPS_PROXY', 'http://127.0.0.1:17897')
os.environ.setdefault('no_proxy', 'localhost,127.0.0.1,::1,10.249.191.222')
import r2_parallel_20261204 as parallel
q = parallel.q
BASE_EVALUATOR = q.mp.ProgEvaluator
BASE_R_KNOWN = q.r_known
from r5_common_20261208 import ROOT, SERVE, HAND, JOBS, PORTS, read, save, sha, status, incident

FORBIDDEN_BENCH_NAMES = ('2Wiki', 'MuSiQue', 'HaluMem', 'LoCoMo', 'LongMemEval', 'PersonaMem', 'BEAM')


def anchor_name(names, pid):
    return next(name for name in names if q.mp.prog_id(q.mp.canon(q.mp.SEEDS[name])) == pid)


class MINLFSearch(parallel.ResumeSearch):
    def run_min_lf(self):
        # 1. End-to-end label-free override (exact mirror of run_cse4 lines 1309-1312)
        self.htype = q.np.array([self.scope_name] * self.dim)
        self.bench = self.htype.copy()
        self.group_label = 'history type'
        q_rows = [self.pool.questions[qid] for qid in self.qids]
        self.cluster = q.np.array([str(x.get('cluster', x['history'])) for x in q_rows])
        self.train = self.split(self.c.get('split_seed', 0))

        # 2. Evaluate 16-mechanism library once (cached; zero charged search budget)
        names = q.conf(self.n, self.d)['library']
        library = self.evaluate([q.mp.SEEDS[name] for name in names], 'library')
        if len(library) != len({q.mp.prog_id(q.mp.canon(q.mp.SEEDS[name])) for name in names}):
            raise RuntimeError('incomplete initial library; no anchor selection allowed')
        self.LIB = set(library)
        winner = self.best_of(library, self.scope_name)
        chosen = anchor_name(names, winner)
        self.c['init'] = chosen

        # 3. Hard runtime assertion: zero benchmark names in self.bench or scores_line
        if set(self.bench.tolist()) != {self.scope_name}:
            raise RuntimeError(f'label leak in self.bench: {set(self.bench.tolist())}')
        sline = self.scores_line(winner, 'all')
        for bname in FORBIDDEN_BENCH_NAMES:
            if bname in sline:
                raise RuntimeError(f'benchmark name {bname!r} leaked into scores_line: {sline}')

        binding = {
            'program': winner,
            'seed_name': chosen,
            'scope': self.scope_name,
            'n': self.dim,
            'mean_score_0_1': float(self.U[winner].mean()),
            'complexity': self.complexity(winner),
            'library': names,
            'library_programs': library,
            'library_score_positions': self.dim * len(library),
            'charged_budget': 0,
            'qids_sha256': sha(self.root / 'qids.json'),
            'rule': 'original best_of(full niche, rounded mean 6 decimals, lower complexity)',
            'label_free_search_verified': True,
            'scores_line_anchor': sline,
            'config': self.progs[winner],
        }
        old = read(self.root / 'anchor.json')
        if old is not None and old != binding:
            raise RuntimeError('saved S-selected anchor changed')
        save(self.root / 'anchor.json', binding)

        # 4. Run original run_evolvemem() strictly label-free on this niche
        self.run_evolvemem()


def configure(label=None):
    def disk_20g():
        if shutil.disk_usage('/').free < 20 * 1024**3:
            raise RuntimeError('root free space below 20 GiB')
    q.disk = disk_20g
    q.ROOT = parallel.ROOT = ROOT
    q.FOLLOWUP_SIZES = (84, 182, 378)
    q.DRAWS = (1, 2, 3)
    q.ms.NIGHT_REGISTRY = str(SERVE / 'registry.json')
    if label is not None:
        import judge_guard_resume_20261205 as guard
        guard.ROOT = ROOT / 'judge-usage'
        guard.blocked = incident
        guard.install(label)
        folder = ROOT / label.split(':')[0]
        ledger = (folder / f'niche-{label.split(":")[1]}' / 'evaluation-receipts.jsonl'
                  if label.split(':')[1] != 'R' else folder / 'R-evaluation-receipts.jsonl')

        class LedgerEvaluator(BASE_EVALUATOR):
            def evaluate(self, programs, disp, judge):
                result = super().evaluate(programs, disp, judge)
                cells = []
                for pid, values in result[0].items():
                    for qid, score in values.items():
                        key = self.last_cells[pid, qid][0]
                        answer = self.answer_text(key)
                        requests = q.ms.judge_requests(self.pool, self.pool.questions[qid], answer)
                        cells.append({
                            'program': pid,
                            'qid': qid,
                            'score': score,
                            'reader_key': key,
                            'reasoning': key in self.reason_keys,
                            'judge_keys': [q.ms.judge_key(pr, mt) for pr, mt in requests],
                        })
                q.append(ledger, {'time': time.time(), 'cells': cells, 'requests_and_scores_unchanged': True})
                return result

        q.mp.ProgEvaluator = LedgerEvaluator
        if label.endswith(':R'):
            def known_R(needs):
                values = BASE_R_KNOWN(needs)
                save(folder / 'R-known-cache.json', {
                    'time': time.time(),
                    'scores': values,
                    'policy': 'original r_known exact R program/question pairs; conflicts rejected',
                    'new_inference': 0,
                })
                return values

            q.r_known = known_R


def ready():
    import urllib.request
    import json
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    until = time.monotonic() + 3600
    while time.monotonic() < until:
        if (ROOT / 'disk-pause.json').is_file():
            raise RuntimeError('R5 paused at root disk safety threshold')
        try:
            pool = read(SERVE / 'state.json', {})
            with op.open('http://127.0.0.1:18892/qwen/health', timeout=3) as r:
                e = json.load(r)
            if len(pool.get('healthy', [])) == 4 and e['checkpoint_sha256'] == '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd':
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(5)
    raise RuntimeError('waiting for four authorized physical readers/encoder; inspect gate')


def freeze(tag, n, d, groups):
    root = ROOT / tag
    routes, programs, anchors, rounds = {}, {}, {}, {}
    spent = 0
    for j, group, scope in groups:
        path = root / f'niche-{j}'
        final, cost = parallel.validate_niche(path, scope)
        anchor = read(path / 'anchor.json')
        if not anchor.get('label_free_search_verified'):
            raise RuntimeError(f'{tag} niche-{j} missing label_free_search_verified receipt')
        routes[group] = final['selected']
        programs[final['selected']] = final['program']
        programs[anchor['program']] = anchor['config']
        anchors[group] = anchor
        spent += cost
        rounds[group] = max(x.get('iteration', 0) for x in q.lines(path / 'search_log.jsonl'))
    p0 = q.mp.prog_id(q.mp.canon(q.mp.SEEDS['rag_hybrid']))
    programs.setdefault(p0, q.mp.canon(q.mp.SEEDS['rag_hybrid']))
    if spent > 15 * n:
        raise RuntimeError('MIN-LF budget exceeded')
    save(root / 'frozen-S.json', {
        'kind': 'MINLF',
        'n': n,
        'draw': d,
        'p0': p0,
        'routes': routes,
        'programs': programs,
        'anchors': anchors,
        'spent': spent,
        'cap': 15 * n,
        'rounds': rounds,
        'label_free_search_verified': True,
        'time': time.time(),
        's_ids_sha': q.digest(q.C / f'{q.identifier(n, d)}-20261126.qids.json'),
        'ward_sha': q.digest(q.source(n, d) / 'htypes.json'),
    })


def continue_R(root, final):
    from r3_runner_20261205 import continue_same_R
    continue_same_R(root, final)


def worker(task):
    n, d, part, detail = task
    tag = f'MINLF-u{n}-d{d}'
    configure(tag + ':' + str(part))
    ready()
    root = ROOT / tag
    log = ROOT / 'logs' / f'{tag}-{part}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('a', buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            if part == 'R':
                with (root / 'R-owner.lock').open('a+') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    final = read(root / 'frozen-S.json')
                    if (root / 'R-started.json').is_file() and not (root / 'R-scores.json').is_file():
                        continue_R(root, final)
                    q.final_R(root, final)
                    verify_R(root)
                    save(root / 'complete.json', {
                        'tag': tag,
                        'time': time.time(),
                        'search_sha': sha(root / 'frozen-S.json'),
                        'r_sha': sha(root / 'R-scores.json'),
                    })
            else:
                group, scope = detail
                path = root / f'niche-{part}'
                path.mkdir(parents=True, exist_ok=True)
                with (path / 'niche-owner.lock').open('a+') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if not (path / 'final.json').is_file():
                        search = MINLFSearch(path, n, d, 'D2', scope, group)
                        try:
                            search.run_min_lf()
                        finally:
                            search.judge.pool.shutdown(wait=True)
                            search.log.close()
                    parallel.validate_niche(path, scope)
            return tag, part
        except Exception as exc:
            traceback.print_exc()
            save(ROOT / 'errors' / f'{tag}-{part}.json', {'task': task, 'time': time.time(), 'error': repr(exc)[:800]})
            incident(tag + ':' + str(part), type(exc).__name__ + ': ' + str(exc)[:400])
            raise


def verify_R(root):
    grades = read(root / 'R-scores.json')
    ids = set(q.read(q.RPATH))
    if len(ids) != 1194 or grades['n'] != 1194 or set(grades['route']) != ids or grades['freeze_sha'] != sha(root / 'frozen-S.json'):
        raise RuntimeError('R5 frozen R binding/coverage mismatch')
    if any(not 0 <= grades['scores'][pid][i] <= 1 for i, pid in grades['route'].items()):
        raise RuntimeError('invalid grade')
    return grades


def verify_complete(tag):
    root = ROOT / tag
    row = read(root / 'complete.json')
    verify_R(root)
    if row['search_sha'] != sha(root / 'frozen-S.json') or row['r_sha'] != sha(root / 'R-scores.json'):
        raise RuntimeError('R5 receipt changed')
    return row


def run():
    configure()
    ready()
    q.preflight()
    if read(ROOT / 'plan.json')['jobs'] != [list(x) for x in JOBS]:
        raise RuntimeError('outside nine authorized systems')
    save(SERVE / 'registry.json', {'ports': [18900], 'drain': list(PORTS), 'remote_allowed': False, 'R5_gateway_only': True})
    with (ROOT / 'queue-owner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending, rosters, states, r_scheduled = [], {}, {}, set()
        for _, n, d in JOBS:
            tag = f'MINLF-u{n}-d{d}'
            root = ROOT / tag
            root.mkdir(exist_ok=True)
            if (root / 'complete.json').is_file():
                verify_complete(tag)
                states[tag] = {'phase': 'complete'}
                continue
            states[tag] = {'phase': 'search'}
            rosters[tag] = parallel.groups(n, d)
            if (root / 'frozen-S.json').is_file():
                pending.insert(0, (n, d, 'R', None))
                r_scheduled.add(tag)
                continue
            for j, group, scope in rosters[tag]:
                path = root / f'niche-{j}'
                if (path / 'final.json').is_file():
                    parallel.validate_niche(path, scope)
                else:
                    pending.append((n, d, j, (group, scope)))
            if all((root / f'niche-{j}/final.json').is_file() for j, _, _ in rosters[tag]):
                freeze(tag, n, d, rosters[tag])
                pending.insert(0, (n, d, 'R', None))
                r_scheduled.add(tag)
        active = {}
        failed = []

        def publish():
            save(ROOT / 'queue-state.json', {
                'phase': 'running',
                'pid': os.getpid(),
                'time': time.time(),
                'tasks': states,
                'active': [list(x) for x in active.values()],
                'pending': [list(x) for x in pending],
                'failed': failed,
                'max_workers': 4,
            })

        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=1) as pool:
            while pending or active:
                while pending and len(active) < 4:
                    task = pending.pop(0)
                    active[pool.submit(worker, task)] = task
                    states[f'MINLF-u{task[0]}-d{task[1]}']['phase'] = 'R' if task[2] == 'R' else 'search'
                publish()
                done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    task = active.pop(future)
                    n, d, part, _ = task
                    tag = f'MINLF-u{n}-d{d}'
                    root = ROOT / tag
                    try:
                        future.result()
                    except Exception as e:
                        failed.append({'task': task, 'error': str(e)[:400]})
                        states[tag]['phase'] = 'blocked'
                        continue
                    if part == 'R':
                        verify_complete(tag)
                        states[tag]['phase'] = 'complete'
                    elif tag not in r_scheduled and all((root / f'niche-{j}/final.json').is_file() for j, _, _ in rosters[tag]):
                        freeze(tag, n, d, rosters[tag])
                        pending.insert(0, (n, d, 'R', None))
                        r_scheduled.add(tag)
                        states[tag]['phase'] = 'R queued'
                publish()
        if failed:
            raise RuntimeError('R5 exact scopes need cache-preserving recovery; inspect errors')
        rows = [verify_complete(f'{k}-u{n}-d{d}') for k, n, d in JOBS]
        save(ROOT / 'queue-state.json', {'phase': 'queue_completed', 'time': time.time(), 'complete': [x['tag'] for x in rows]})


if __name__ == '__main__':
    run()
