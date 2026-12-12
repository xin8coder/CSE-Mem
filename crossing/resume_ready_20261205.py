"""Read-only serving readiness fence, no inference probes."""
import json
from pathlib import Path
import time
import urllib.request


def wait():
    end = time.monotonic() + 1800
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < end:
        try:
            state = json.loads(Path('/mnt/data2/cks/csemem-five-reader-pool-20261204/state.json').read_bytes())
            with opener.open('http://127.0.0.1:18892/qwen/health', timeout=3) as reply:
                encoder = json.load(reply)
            if state['healthy'] and encoder['checkpoint_sha256'] == '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd':
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(5)
    raise RuntimeError('authorized serving was not ready within 30 minutes')
