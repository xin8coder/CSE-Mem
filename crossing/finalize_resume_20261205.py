"""Complete only after all admitted R receipts and the final ACL PDF pass validation."""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_report_20261202 as report
import native_rows_resume_20261205 as native
from judge_guard_resume_20261205 import blocked

OUT = native.OUT
HAND = report.H


def ready():
    paths = [(native.PRIS, 'REPRO_DONE'), (native.RAW, 'EVOLVEMEM_RAW_DONE')]
    for root, status in paths:
        if not (root / 'terminal.json').is_file() or report.read(root / 'terminal.json')['status'] != status:
            return False
    return report.read(report.ROOT / 'queue-state.json', {}).get('phase') == 'queue_completed'


def finish():
    if not report.read(OUT / 'judge-outage-audit.json', {}).get('passed'):
        raise RuntimeError('judge outage audit not complete')
    native_results = native.main()
    x = report.compute(queue=True)
    if len(x['DE']) != 9 or any(v['vsCSE']['n'] != 1194 for v in x['DE']):
        raise RuntimeError('not all nine full frozen R2 systems are available')
    x['native_R_complete'] = native_results
    report.atomic(OUT / 'R2-frozen-readouts.json', json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    # Only the controlled paper copy is changed; existing AGY styles and manifest remain.
    pages = report.pdf(x)
    log = (report.BUILD / 'main_acl.log').read_text(errors='replace')
    if re.search(r'There were undefined references|Citation .* undefined|Reference .* undefined', log):
        raise RuntimeError('undefined final references or citations')
    table = (report.P / 'tables/v8/main378.tex').read_text()
    if any(r'\PendCell' in line for line in table.splitlines() if line.startswith(r'\rowcolor{RowSingle}')):
        raise RuntimeError('pending native score cells remain')
    report.changes()
    state = report.read(report.ROOT / 'queue-state.json')
    md = report.markdown(state, x)
    md += '\n## Complete native R — same 1,194-question holdout\n\n'
    for name in ('Mstar', 'PrisMem', 'EvolveMem'):
        row = native_results[name]
        pc, pp = row['vsCSE'], row['vsP0']
        md += f"- {name}: R={row['R']:.6f}; vs P0={pp['delta']:+.6f} {pp['ci95']}; vs CSE={pc['delta']:+.6f} {pc['ci95']}.\n"
    md += '\nEvolveMem uses the user-authorized raw-fragment representation; old structured results are excluded.\n'
    md += '\nJudge outage audit passed; no unavailable grade counted as a wrong answer.\n\nR2_DONE\n'
    report.atomic(report.RESULTS, md)
    digest = hashlib.sha256((report.P / 'main_acl.pdf').read_bytes()).hexdigest()
    report.status('R2_DONE', owner='Codex(supervised by Claude)', completed=9, expected=9,
        main_pages=pages, pending=[], blocked_lines={}, codex_state='all_authorized_receipts_and_PDF_complete',
        main_float_pages=report.read(report.BUILD / 'main-float-pages.json'),
        active_experiment_units=[], automatic_resume=False,
        pdf_sha256=digest, native_R_receipts=native_results['receipt_sha256'],
        judge_outage_audit=str(HAND / 'JUDGE_OUTAGE_AUDIT_20261205.md'))
    print('R2_DONE', pages, digest, flush=True)
    __import__('subprocess').run(['systemctl', '--user', 'start',
                                 'csemem-resume-hourly-20261205.service'], check=False)


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT / 'finalizer.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not ready():
            time.sleep(30)
        try:
            with (report.ROOT / 'report-owner.lock').open('a+') as paper_lock:
                fcntl.flock(paper_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finish()
        except Exception as exc:
            blocked('paper_finalization', type(exc).__name__ + ': ' + str(exc)[:250])
            raise


if __name__ == '__main__':
    main()
