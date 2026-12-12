"""Continue exactly the already-admitted frozen PrisMem R; never replay S."""
import fcntl
from collections import Counter
import os
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/cks/mstar_repro_20261201']
import repro_prismem_speed as sp
from judge_guard_resume_20261205 import install, blocked, resumed
from prismem_native.runner import save


def main():
    run, base = sp.RUN, sp.base
    with (run / 'owner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / 'terminal.json').exists():
            if sp.READ(run / 'terminal.json').get('status') == 'REPRO_DONE':
                return
            raise RuntimeError('existing non-complete terminal requires audit')
        start = sp.READ(run / 'R/started.json')
        freeze = sp.READ(run / 'frozen.json')
        if start['freeze'] != freeze['source_sha']:
            raise RuntimeError('frozen R source changed')
        os.environ['MEMSPACE_CACHE'] = str(run / 'judge-private')
        install('PrisMem')
        profile = base.model_profile()
        if base.sha(profile) != sp.READ(run / 'setup.json')['model_profile_sha']:
            raise RuntimeError('approved model profile differs')
        base.FaithfulEvaluator, base.SOCK = sp.FastEvaluator, sp.SOCK
        t0 = time.time()
        save(run / 'resume-R-20261205.json', {'time': t0, 'pid': os.getpid(),
             'freeze': start['freeze'], 'reuse_existing_R_started': True, 'S_replayed': False})
        r = base.heldout(profile)
        if r.get('n') != 1194 or r.get('freeze_source') != freeze['source_sha']:
            raise RuntimeError('full frozen R coverage missing')
        from native_rows_resume_20261205 import verify_prismem_receipt, digest
        verified = verify_prismem_receipt()
        speed_start = sp.READ(run / 'prismem-speed-started.json')
        after = sp.measure(speed_start['time'], time.time())
        counts = sp.cache_counts()
        if not (run / 'speed-measured.json').is_file():
            save(run / 'speed-measured.json', {'before': speed_start['before'], 'after': after,
                 'extraction_cache': counts, 'resumption': '20261205',
                 'window_note': 'original speed-start through final R; includes the quota pause'}, immutable=True)
        if not (run / 'actual-cost.json').is_file():
            save(run / 'actual-cost.json', base.cost(), immutable=True)
        from native_rows_resume_20261205 import rr
        repairs = {}
        for stage in ('smoke', 'S', 'R'):
            observed = Counter((row['role'], row['kind']) for row in rr.lines(run / stage / 'structured-repairs.jsonl'))
            repairs[stage] = {role: {kind: n for (r, kind), n in observed.items() if r == role}
                              for role in sorted({r for r, _ in observed})}
        save(run / 'repair-accounting-final-20261205.json', repairs, immutable=True)
        save(run / 'terminal.json', {'status': 'REPRO_DONE', 'time': time.time(),
             'scope': 'PrisMem frozen R only; original S retained', 'freeze': freeze['source_sha'],
             'n': 1194, 'result_sha256': digest(run / 'R/finished.json'),
             'verified_receipt_sha256': digest(run / 'R/receipt-verified-20261205.json'),
             'reference_sha256': verified['reference_sha256'],
             'actual_cost_sha256': digest(run / 'actual-cost.json'),
             'repair_accounting_sha256': digest(run / 'repair-accounting-final-20261205.json')}, immutable=True)
        resumed('PrisMem', 'Reused all 1194 cached frozen R grades; original archive resolver and Mstar-bound CSE reference digest verified. No CSE reassessment or R selection.')
        print('PRISMEM_R_DONE', {k: r[k] for k in ('n', 'R', 'CSE', 'delta', 'ci95')}, flush=True)


if __name__ == '__main__':
    try:
        from resume_ready_20261205 import wait
        wait()
        main()
    except Exception as exc:
        blocked('PrisMem', type(exc).__name__ + ': ' + str(exc)[:240])
        raise
