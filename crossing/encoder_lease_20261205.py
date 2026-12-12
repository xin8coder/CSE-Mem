"""EOF/deadline-limited remote FP32 encoder, using only the approved GPU3."""
import datetime
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

ROOT = Path('/home/cks/csemem-resume-20261205')
DEADLINE = datetime.datetime(2026, 12, 5, 7, 57).timestamp()


def main():
    if time.time() >= DEADLINE:
        raise RuntimeError('remote authorization expired')
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES='GPU-fa5f23c6-7762-34a6-dda7-c8d2ac7ccba3',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    log = (ROOT / 'encoder.log').open('ab', buffering=0)
    proc = subprocess.Popen(['/usr/bin/nice', '-n', '5',
        '/home/cks/mem_llm/native-memory-routing/.judge-env312/bin/python', '-I', '-B', '-u',
        str(ROOT / 'encoder_resume_20261205.py')], env=env, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    try:
        while proc.poll() is None and time.time() < DEADLINE:
            ready, _, _ = select.select([sys.stdin.buffer], [], [], 20)
            if not ready or not sys.stdin.buffer.readline():
                break
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    if proc.returncode not in (0, -15):
        raise RuntimeError('encoder failed: see owned encoder.log')


if __name__ == '__main__':
    main()
