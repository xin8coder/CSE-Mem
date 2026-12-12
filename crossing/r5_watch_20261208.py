"""R5 liveness and root disk safety threshold guard (>= 20 GiB)."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_common_20261208 import ROOT, SERVE, HAND, UNITS, PYTHON, read, save, status, incident, reader_unit


def active(unit):
    return subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True).stdout.strip()


def check():
    state = read(HAND / 'STATUS.json', {})
    if state.get('phase') == 'R5_DONE':
        return
    free = shutil.disk_usage('/').free
    save(ROOT / 'disk-latest.json', {'time': time.time(), 'free_GiB': free / 1024**3, 'hard_min_GiB': 20, 'pause_threshold_GiB': 20.25})
    if free < 20.25 * 1024**3 and not (ROOT / 'disk-pause.json').is_file():
        for unit in (UNITS['queue'], UNITS['gate']):
            if active(unit) in ('active', 'activating'):
                subprocess.run(['systemctl', '--user', 'kill', '--kill-who=all', '--signal=STOP', unit], check=True)
        save(ROOT / 'disk-pause.json', {'time': time.time(), 'free_GiB': free / 1024**3, 'outputs_preserved': True, 'requires_human_disk_decision': True})
        reason = f'根盘剩余{free/1024**3:.3f} GiB，已暂停本轮队列及新GPU准入；未删除任何内容。请决定如何恢复\u226520 GiB安全余量。'
        incident('R5_root_disk', reason, requires_user=True)
        status(phase='R5_DISK_PAUSED')
    if free < 30 * 1024**3:
        from r2_report_20261202 import atomic
        key = '[R5_MINLF_DISK_30G_20261208]'
        with (HAND/'r5-questions.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            out = HAND/'QUESTIONS.md'
            old = out.read_text() if out.exists() else ''
            if key not in old:
                atomic(out, old.rstrip()+f'\n\n{key} R5 根盘剩余 {free/1024**3:.2f} GiB，低于 30 GiB。原约 20 GiB 保护线不变；不自动删除数据。请决定是否扩容。\n')
    if not (ROOT / 'disk-pause.json').is_file() and not (ROOT / 'release-request.json').exists():
        queue = read(ROOT / 'queue-state.json', {})
        if queue.get('phase') != 'queue_completed':
            for unit in (UNITS['queue'], UNITS['pool'], UNITS['gate']):
                if active(unit) not in ('active', 'activating'):
                    incident('unit:' + unit, 'R5 owned unit not active; inspect exact unit/logs')
            for port in read(SERVE / 'admission.json', {}).get('admitted', []):
                if active(reader_unit(port)) not in ('active', 'activating'):
                    incident('reader:' + str(port), 'admitted R5 reader stopped unexpectedly')
    final_state = active(UNITS['finalizer'])
    if final_state not in ('active','activating','deactivating') and not (ROOT/'terminal.json').exists():
        incident('R5_finalizer', 'no active finalizer or terminal; inspect receipt audit/release log')
    if active(UNITS['queue']) == 'failed' and not (ROOT/'release-request.json').exists():
        from r5_recover_transport_20261208 import recover
        recover()
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d%H')
    if ((not (ROOT/'release-request.json').exists() or final_state not in ('active','activating'))
            and read(ROOT/'experiment-progress-last.json', {}).get('hour') != stamp):
        try:
            subprocess.run(['/usr/bin/nice','-n','10',PYTHON,'-I','-B',
                            str(Path(__file__).with_name('r5_hourly_experiment_20261208.py'))],
                           env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},check=True)
        except subprocess.CalledProcessError:
            incident('R5_hourly', 'experiment-only progress validation failed; see watchdog journal')
            raise


if __name__ == '__main__':
    check()
