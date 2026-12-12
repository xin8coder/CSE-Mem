"""Reuse R3 local physical admission/serving, isolated to R5 exact units and data disk."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r3_serving_20261205 as base
from r5_common_20261208 import ROOT, SERVE, SPECS, PORTS, UNITS, SCRIPTS, reader_unit, read, save, sha, incident


def configure():
    for name in ('ROOT', 'SERVE', 'SPECS', 'PORTS', 'UNITS', 'SCRIPTS', 'reader_unit', 'read', 'save', 'sha', 'incident'):
        setattr(base, name, globals()[name])
    original_start = base.start

    def start(unit, args, env=()):
        args = [str(SCRIPTS / 'r5_serving_20261208.py') if x == str(SCRIPTS / 'r3_serving_20261205.py') else x for x in args]
        cache_env = [f'{k}={v}' for k, v in cache_environment().items()]
        return original_start(unit, args, [*env, *cache_env])

    base.start = start


def cache_environment():
    return {
        'TMPDIR': str(ROOT / 'tmp'),
        'XDG_CACHE_HOME': str(ROOT / 'cache'),
        'TORCHINDUCTOR_CACHE_DIR': str(ROOT / 'cache/torchinductor'),
        'TRITON_CACHE_DIR': str(ROOT / 'cache/triton'),
        'VLLM_CACHE_ROOT': str(ROOT / 'cache/vllm'),
        'CUDA_CACHE_PATH': str(ROOT / 'cache/cuda'),
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
    }


if __name__ == '__main__':
    configure()
    {'gate': base.gate, 'pool': base.pool, 'encoder': base.encoder}[sys.argv[1]]()
