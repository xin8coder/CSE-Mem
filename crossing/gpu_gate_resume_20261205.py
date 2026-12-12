"""Admit compute-idle approved local GPUs; ignore G-only display background per user ruling."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_pool_resume_20261205 import CONTROL
from five_reader_pool_20261204 import STATE, save

SPECS = {
    'GPU-31873cba-2614-303b-a0fb-aff86678d19a': 18832,
    'GPU-2fe173eb-caf3-e8de-70ba-a046fc62a4f4': 18802,
    'GPU-00ba6f86-cc7a-b979-d611-98c31968c420': 18803,
    'GPU-89fec0c0-6a4f-23d1-8718-16246a6afc69': 18831,
}
HAND = Path('/home/cks/csemem_aec/claude_handoff')
DRAIN = datetime.datetime(2026, 12, 5, 7, 45).timestamp()
STOP = datetime.datetime(2026, 12, 5, 7, 56).timestamp()
SCRIPT = '/home/cks/csemem_aec/crossing/reader_graph_resume_20261205.sh'
UNITS = ('csemem-paper-r2-queue-20261202.service',
         'csemem-evolvemem-raw-u378-fivepool-20261204.service',
         'csemem-repro-prismem-faithful-resume-20261202.service')
REMOTE_OFFSET = 0.0


def remote_now():
    return time.time() + REMOTE_OFFSET


def run(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def start(unit, args, env=()):
    cmd = ['systemd-run', '--user', '--unit=' + unit, '--property=Restart=no',
           '--property=StandardOutput=append:' + str(STATE / (unit + '.log')),
           '--property=StandardError=inherit']
    cmd += ['--setenv=' + item for item in env]
    run(cmd + ['/usr/bin/nice', '-n', '5', *args])


def write_admission(ports, reason):
    save(CONTROL, {'time': time.time(), 'admitted': sorted(ports), 'reason': reason,
                   'drain_remote_at': DRAIN, 'stop_remote_before': STOP})


def admission_blocked(xml):
    root = ET.fromstring(xml)
    used = root.findtext('.//gpu/fb_memory_usage/used') or ''
    match = re.fullmatch(r'\s*(\d+)\s+MiB\s*', used)
    if match is None or int(match[1]) >= 1024:
        return True
    return any('C' in (proc.findtext('type') or 'C').upper()
               for proc in root.findall('.//process_info'))


def physical_blocked(uuid):
    return admission_blocked(subprocess.check_output(
        ['nvidia-smi', '-i', uuid, '-q', '-x'], text=True))


def main():
    global REMOTE_OFFSET
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'gpu-gate-owner-20261205.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = STATE / 'gpu-gate-20261205.json'
        old = json.loads(prior.read_bytes()) if prior.exists() else {}
        started = old.get('started', {})
        remote_released = old.get('remote_released', False)
        frozen = old.get('frozen_clients', [])
        REMOTE_OFFSET = float(subprocess.check_output(['ssh', '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=10', 'gpu179', 'date +%s'], text=True).strip()) - time.time()
        while True:
            done = json.loads((HAND / 'STATUS.json').read_bytes()).get('phase') == 'R2_DONE'
            admitted = set(started.values())
            if remote_now() < DRAIN:
                admitted.update((18876, 18877))
            write_admission(admitted, 'only admitted physical GPUs; remote removed at 07:45')
            rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                            '--format=csv,noheader,nounits'], text=True)
            proc_rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                                 '--format=csv,noheader,nounits'], text=True)
            occupied = {line.split(',')[0].strip() for line in proc_rows.splitlines() if line.strip()}
            observed = []
            for line in rows.splitlines():
                index, uuid, used = [v.strip() for v in line.split(',')]
                if uuid not in SPECS:
                    continue
                row = {'index': int(index), 'uuid': uuid, 'used_MiB': int(used), 'has_process': uuid in occupied}
                observed.append(row)
                if done or uuid in started or uuid in occupied or int(used) >= 1024:
                    continue
                if physical_blocked(uuid):
                    row['blocked'] = 'compute process or >=1 GiB memory present'
                    continue
                if __import__('shutil').disk_usage('/').free < 50 * 1024**3:
                    row['blocked'] = 'root below 50 GiB'; continue
                # Recheck at admission; no attempt is made to signal another owner.
                fleet = run([os.environ.get('GPU_FLEET_CLI', '/home/cks/bin/gpu-fleet'),
                    'recommend', '--gpus', '1', '--min-free-memory-mb', '44000'], capture_output=True)
                save(STATE / f'fleet-admission-{SPECS[uuid]}-20261205.json',
                     {'time': time.time(), 'selected_human_approved_uuid': uuid,
                      'recommendation': json.loads(fleet.stdout)})
                if physical_blocked(uuid):
                    continue
                port = SPECS[uuid]
                start(f'csemem-resume-reader-{port}-20261205',
                      ['/usr/bin/bash', SCRIPT, index, str(port), str(port + 20000), '0.81'])
                started[uuid] = port
                write_admission(set(started.values()) | ({18876, 18877} if remote_now() < DRAIN else set()),
                                'local card physically idle at admission')
            if remote_now() >= DRAIN and not remote_released:
                # Fence only our exact clients while the finite serving lease drains.
                # Preserve their PIDs/locks/state rather than start another R pass.
                if not frozen:
                    for unit in UNITS:
                        marker = (HAND / 'STATUS.json') if unit == UNITS[0] else None
                        terminal = (Path('/mnt/data2/cks/csemem-evolvemem-raw-u378-20261204/terminal.json')
                                    if unit == UNITS[1] else Path('/home/cks/mstar_repro_20261201/execution-prismem-faithful-20261202-v2/terminal.json'))
                        if unit == UNITS[0] and json.loads((Path('/mnt/data2/cks/csemem-paper-r2-20261202/queue-state.json')).read_bytes()).get('phase') == 'queue_completed':
                            continue
                        if unit != UNITS[0] and terminal.exists():
                            continue
                        active = subprocess.run(['systemctl', '--user', 'is-active', unit],
                                                capture_output=True, text=True).stdout.strip()
                        if active == 'active':
                            run(['systemctl', '--user', 'kill', '--kill-who=all', '--signal=STOP', unit])
                            frozen.append(unit)
                pool = json.loads((STATE / 'state.json').read_bytes()) if (STATE / 'state.json').exists() else {}
                remote_inflight = sum(pool.get('inflight', {}).get(str(p), 0) for p in (18876, 18877))
                enc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'gpu179',
                    "ss -Htn state established '( sport = :18892 )'"], capture_output=True, text=True)
                encoder_busy = bool(enc.stdout.strip()) or enc.returncode != 0
                if (not remote_inflight and not encoder_busy) or remote_now() >= STOP:
                    run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'gpu179',
                         '/usr/bin/python3 -I -B /home/cks/csemem-resume-20261205/remote_cleanup_resume_20261205.py --capture'])
                    for unit in ('csemem-resume-remote-gpu3-20261205.service',
                                 'csemem-resume-encoder-remote-20261205.service'):
                        run(['systemctl', '--user', 'stop', unit])
                    result = run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'gpu179',
                                  '/usr/bin/python3 -I -B /home/cks/csemem-resume-20261205/remote_cleanup_resume_20261205.py --release'],
                                 capture_output=True).stdout
                    text = '# 191.102 GPU3 release — 20261205\n\n07:45 removed both replicas from admission; exact lease units stopped.\n\n'
                    text += f'Remote Reader requests at stop: {remote_inflight}; encoder busy: {encoder_busy}; hard-deadline stop: {remote_now() >= STOP}. Interrupted request costs, if any, remain unknown; no missing grade is zero.\n\n```\n' + result + '```\n'
                    target = HAND / 'GPU_RELEASE_191102_20261205.md'
                    tmp = target.with_name(target.name + f'.{os.getpid()}.tmp')
                    tmp.write_text(text); os.replace(tmp, target)
                    remote_released = True
            if remote_released and started and frozen and not done:
                local_encoder = 'csemem-resume-encoder-local-20261205.service'
                active = subprocess.run(['systemctl', '--user', 'is-active', local_encoder],
                                        capture_output=True, text=True).stdout.strip()
                if active not in ('active', 'activating'):
                    uuid = next(iter(started))
                    start(local_encoder.removesuffix('.service'),
                          ['/home/cks/ParetoMem/.venv/bin/python', '-I', '-B', '-u',
                           '/home/cks/csemem_aec/crossing/encoder_resume_20261205.py'],
                          [f'CUDA_VISIBLE_DEVICES={uuid}', 'CUDA_DEVICE_ORDER=PCI_BUS_ID'])
                try:
                    import urllib.request
                    with urllib.request.urlopen('http://127.0.0.1:18892/qwen/health', timeout=3):
                        pass
                    for unit in frozen:
                        run(['systemctl', '--user', 'kill', '--kill-who=all', '--signal=CONT', unit])
                    frozen = []
                    from judge_guard_resume_20261205 import resumed
                    resumed('serving')
                except OSError:
                    pass
            save(prior, {'time': time.time(), 'started': started, 'observed': observed,
                         'remote_removed': remote_now() >= DRAIN, 'remote_released': remote_released,
                         'remote_server_clock_offset_s': REMOTE_OFFSET, 'frozen_clients': frozen,
                         'local_admission_rule': 'no type C or C+G process and memory_used < 1024 MiB; type G background ignored by user ruling',
                         'check_interval_seconds': 120})
            if done and remote_released:
                return
            delay = 20 if remote_now() >= DRAIN and not remote_released else 120
            if remote_now() < DRAIN:
                delay = min(delay, max(1, DRAIN - remote_now()))
            time.sleep(delay)


if __name__ == '__main__':
    main()
