"""Same raw-fragment program and state; add only a missing-judge-receipt fence."""
import os
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parent), '/home/cks/evolvemem_repro_20261203']
os.environ['MEMSPACE_CACHE'] = '/mnt/data2/cks/csemem-evolvemem-raw-u378-20261204/judge_cache'
from judge_guard_resume_20261205 import install, blocked
install('EvolveMem')
import run_raw_fragments_20261204 as original

if __name__ == '__main__':
    try:
        from resume_ready_20261205 import wait
        wait()
        raise SystemExit(original.main())
    except Exception as exc:
        blocked('EvolveMem', type(exc).__name__ + ': ' + str(exc)[:240])
        raise
