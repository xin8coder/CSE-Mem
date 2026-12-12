"""Retire only captured descendants of these exact two CSE lease launchers."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/home/cks/csemem-resume-20261205')
CAPTURE = ROOT / 'owned-before-release.json'
LAUNCHERS = {str(ROOT / name) for name in ('remote_lease_20261205.py', 'encoder_lease_20261205.py')}


def process(pid):
    try:
        path = Path('/proc') / str(pid)
        stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'parent': int(stat[1]), 'start': stat[19], 'state': stat[0], 'uid': path.stat().st_uid,
                'args': (path / 'cmdline').read_bytes().decode(errors='replace').split('\0')}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def save(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as out:
        json.dump(value, out); out.flush(); os.fsync(out.fileno())
    os.replace(tmp, path)


def capture():
    processes = {int(p.name): process(p.name) for p in Path('/proc').iterdir() if p.name.isdigit()}
    owners = {pid for pid, p in processes.items() if p and p['uid'] == os.getuid() and LAUNCHERS.intersection(p['args'])}
    roots = sorted(owners)
    while True:
        children = {pid for pid, p in processes.items() if p and p['uid'] == os.getuid() and p['parent'] in owners}
        if children <= owners:
            break
        owners.update(children)
    value = {'time': time.time(), 'lease_roots': roots, 'owned': [processes[pid] for pid in sorted(owners)]}
    save(CAPTURE, value)
    print(json.dumps({'captured_lease_roots': roots, 'owned_processes': len(owners)}))


def same_process(saved):
    current = process(saved['pid'])
    return current is not None and current['state'] != 'Z' and current['uid'] == saved['uid'] == os.getuid() and current['start'] == saved['start']


def release():
    saved = json.loads(CAPTURE.read_bytes())['owned']
    # Main lease shutdown normally cleans everything. This fallback never uses
    # a process title/username alone and cannot signal a reused PID.
    for row in saved:
        if same_process(row):
            try:
                os.kill(row['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
    until = time.monotonic() + 8
    while time.monotonic() < until and any(same_process(row) for row in saved):
        time.sleep(.2)
    for row in saved:
        if same_process(row):
            try:
                os.kill(row['pid'], signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(1)
    gpu = subprocess.check_output(['nvidia-smi', '-i', '3', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader'], text=True)
    apps = subprocess.check_output(['nvidia-smi', '-i', '3', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader'], text=True)
    result = {'time': time.time(), 'server_time': subprocess.check_output(['date', '-Is'], text=True).strip(),
              'GPU3': gpu.strip(), 'remaining_compute_apps': apps.strip(),
              'captured_CSE_PIDs_still_present': [row['pid'] for row in saved if same_process(row)],
              'other_projects_never_signalled': True}
    save(ROOT / 'release-verified.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    {'--capture': capture, '--release': release}[sys.argv[1]]()
