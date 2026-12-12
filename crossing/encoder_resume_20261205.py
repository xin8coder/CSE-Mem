"""Run the unchanged original FP32 encoder body on an explicitly admitted card."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types

REMOTE = Path('/home/cks/csemem-resume-20261205')
UUIDS = {
    'GPU-fa5f23c6-7762-34a6-dda7-c8d2ac7ccba3',
    'GPU-31873cba-2614-303b-a0fb-aff86678d19a',
    'GPU-2fe173eb-caf3-e8de-70ba-a046fc62a4f4',
    'GPU-00ba6f86-cc7a-b979-d611-98c31968c420',
    'GPU-89fec0c0-6a4f-23d1-8718-16246a6afc69',
}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(path):
    out = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            out.update(block)
    return out.hexdigest()


def main():
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    if uuid not in UUIDS:
        raise RuntimeError('encoder outside approved physical cards')
    remote = uuid.startswith('GPU-fa5f23c6')
    if remote:
        sys.path.insert(0, str(REMOTE / 'encoder-packages'))
        source = REMOTE / 'serve_csemem_original_encoders_local2_20261130_v2.py'
        root = REMOTE / 'encoder-output'
    else:
        source = Path('/home/cks/ParetoMem/scripts/serve_csemem_original_encoders_local2_20261130_v2.py')
        root = Path('/mnt/data2/cks/csemem-original-encoders-local2-20261130-v2')
    shared = types.ModuleType('csemem_four_resident_pool_20261028_v1')
    shared.CAPACITY = root / 'capacity'
    shared.read = shared.state = shared.validate_ready = None
    shared.READY = None
    sys.modules[shared.__name__] = shared
    helper = types.ModuleType('train_covermem_paired_evidence_sft_v1')
    helper.save, helper.sha = save, sha
    sys.modules[helper.__name__] = helper
    spec = importlib.util.spec_from_file_location('original_encoder_unchanged', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.UUID, module.ROOT = uuid, root
    if remote:
        for name, (path, namespace, dimension) in list(module.SPECS.items()):
            module.SPECS[name] = (str(REMOTE / 'models' / Path(path).name), namespace, dimension)
    expected = {'qwen': '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd',
                'minilm': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'}
    for name, (path, _, _) in module.SPECS.items():
        if sha(Path(path) / 'model.safetensors') != expected[name]:
            raise RuntimeError('original encoder checkpoint SHA changed')
    ready = root / 'ready.json'
    if ready.exists():
        os.rename(ready, ready.with_name(ready.name + '.prior-' + str(time.time_ns())))
    module.main()


if __name__ == '__main__':
    main()
