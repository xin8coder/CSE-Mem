"""R3 local-only serving: four admitted GPUs, original Reader and FP32 encoder."""
import fcntl
import http.server
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_common_20261205 import ROOT, SERVE, SPECS, PORTS, UNITS, SCRIPTS, reader_unit, read, save, sha, incident


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def start(unit, args, env=()):
    flags = ['systemd-run', '--user', '--unit=' + unit.removesuffix('.service'), '--property=Restart=no',
             '--property=StandardOutput=append:' + str(SERVE / (unit + '.log')), '--property=StandardError=inherit']
    command(flags + ['--setenv=' + x for x in env] + ['/usr/bin/nice', '-n', '5', *args])


def healthy(port):
    import urllib.request
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/v1/models', timeout=2) as reply:
            return 'csemem-coder390-FP8-20261104-v1' in {v['id'] for v in json.load(reply)['data']}
    except Exception:
        return False


def gate():
    from gpu_gate_resume_20261205 import admission_blocked
    with (SERVE / 'gate-owner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = read(SERVE / 'gate-state.json', {}).get('started', {})
        while not (ROOT / 'release-request.json').exists():
            if read(ROOT / 'queue-state.json', {}).get('phase') == 'queue_completed':
                break
            observations = []
            for uuid, port in SPECS.items():
                if uuid in started:
                    continue
                xml = subprocess.check_output(['nvidia-smi', '-i', uuid, '-q', '-x'], text=True)
                row = {'uuid': uuid, 'port': port, 'blocked_by_compute_or_memory': admission_blocked(xml)}
                observations.append(row)
                if row['blocked_by_compute_or_memory'] or shutil.disk_usage('/').free < 50 * (1 << 30):
                    continue
                fleet = command([os.environ.get('GPU_FLEET_CLI', '/home/cks/bin/gpu-fleet'), 'recommend',
                                 '--gpus', '1', '--min-free-memory-mb', '44000'], capture_output=True)
                save(SERVE / f'fleet-admission-{port}.json', {'selected_human_uuid': uuid,
                       'time': time.time(), 'recommendation': json.loads(fleet.stdout)})
                if admission_blocked(subprocess.check_output(['nvidia-smi', '-i', uuid, '-q', '-x'], text=True)):
                    continue
                index = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=index',
                                                '--format=csv,noheader,nounits'], text=True).strip()
                start(reader_unit(port), ['/usr/bin/bash', str(SCRIPTS / 'reader_graph_resume_20261205.sh'),
                                        index, str(port), str(port + 20000), '0.81'])
                started[uuid] = port
                save(SERVE / 'admission.json', {'admitted': sorted(started.values()), 'remote_allowed': False})
            save(SERVE / 'gate-state.json', {'time': time.time(), 'started': started, 'observed': observations,
                                             'remote_allowed': False, 'local_only': True})
            # Load encoders only after GPU3 reader profiling/graphs have completed.
            encoder_state = subprocess.run(['systemctl', '--user', 'is-active', UNITS['encoder']], capture_output=True, text=True).stdout.strip()
            if healthy(18832) and encoder_state not in ('active', 'activating') and not (SERVE / 'encoder-admitted.json').is_file():
                uuid = next(u for u, p in SPECS.items() if p == 18832)
                start(UNITS['encoder'], ['/home/cks/ParetoMem/.venv/bin/python', '-I', '-B', '-u',
                                       str(SCRIPTS / 'r3_serving_20261205.py'), 'encoder'],
                      [f'CUDA_VISIBLE_DEVICES={uuid}', 'CUDA_DEVICE_ORDER=PCI_BUS_ID'])
                save(SERVE / 'encoder-admitted.json', {'time': time.time(), 'uuid': uuid, 'port': 18892})
            time.sleep(30 if len(started) == 4 else 120)


def pool():
    import shared_pool_resume_20261205 as shared
    original = shared.original
    shared.PORTS = original.PORTS = original.wire.PORTS = PORTS
    shared.CONTROL = SERVE / 'admission.json'
    original.STATE = SERVE
    original.QUOTAS = {'R2': 24}  # Reused transport label; all tasks belong to R3.
    with (SERVE / 'pool-owner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.POOL = shared.DynamicPool()
        class R3HTTP(original.HTTP):
            def do_POST(self):
                if self.path != '/v1/completions':
                    self.send_error(403, 'only authorized R3 memprog completion transport')
                    return
                return super().do_POST()
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 18900), R3HTTP)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        original.READY.set()
        while True:
            original.POOL.probe(); time.sleep(3)


def encoder():
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    if uuid not in SPECS:
        raise RuntimeError('R3 encoder must remain on one of local GPUs3–6')
    from encoder_resume_20261205 import save as original_save, sha as original_sha
    source = Path('/home/cks/ParetoMem/scripts/serve_csemem_original_encoders_local2_20261130_v2.py')
    root = SERVE / 'encoder-output'
    shared = types.ModuleType('csemem_four_resident_pool_20261028_v1')
    shared.CAPACITY = root / 'capacity'
    shared.read = shared.state = shared.validate_ready = shared.READY = None
    sys.modules[shared.__name__] = shared
    helper = types.ModuleType('train_covermem_paired_evidence_sft_v1')
    helper.save, helper.sha = original_save, original_sha
    sys.modules[helper.__name__] = helper
    spec = importlib.util.spec_from_file_location('r3_original_encoder_body', source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.UUID, module.ROOT = uuid, root
    expected = {'qwen': '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd',
                'minilm': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'}
    for name, (path, _, _) in module.SPECS.items():
        if sha(Path(path) / 'model.safetensors') != expected[name]:
            raise RuntimeError('original encoder checkpoint differs')
    module.main()


if __name__ == '__main__':
    {'gate': gate, 'pool': pool, 'encoder': encoder}[sys.argv[1]]()
