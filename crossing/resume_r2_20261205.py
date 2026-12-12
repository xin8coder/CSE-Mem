"""Original parallel admitted D2 continuation with operational judge quota fencing."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_parallel_20261204 as original
from judge_guard_resume_20261205 import install, blocked, resumed
install('R2')

if __name__ == '__main__':
    try:
        from resume_ready_20261205 import wait
        wait()
        resumed('R2')
        original.run()
    except Exception as exc:
        blocked('R2', type(exc).__name__ + ': ' + str(exc)[:240])
        raise
