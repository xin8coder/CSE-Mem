"""One cache-preserving resume after a demonstrated transient judge outage.

Called by the existing watchdog. Never interrupts a running queue. No restart for
an unknown failure, quota/disk stop, changed frozen receipt, or absent recovery evidence.
"""
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_common_20261208 import HAND, ROOT, SERVE, JOBS, PORTS, UNITS, read, save, sha
from r2_readouts_20261202 import lines


def recover():
    s = read(HAND/'STATUS.json', {})
    if (s.get('phase')!='R5_RUNNING' or not s.get('owner','').startswith('Codex (Claude supervising)')
            or (ROOT/'release-request.json').exists() or (ROOT/'terminal.json').exists()
            or (ROOT/'disk-pause.json').exists() or shutil.disk_usage('/').free < 30*1024**3):
        return
    props = subprocess.run(['systemctl','--user','show',UNITS['queue'],'-p','ActiveState','-p','MainPID',
                            '-p','Result','-p','ExecStart','-p','LoadState'],capture_output=True,text=True,check=True)
    p = dict(x.split('=',1) for x in props.stdout.splitlines() if '=' in x)
    if (p.get('ActiveState')!='failed' or p.get('Result')!='exit-code' or p.get('MainPID')!='0'
            or p.get('LoadState')!='loaded' or '/crossing/r5_runner_20261208.py' not in p.get('ExecStart','')):
        return
    q = read(ROOT/'queue-state.json', {})
    if q.get('phase')!='running' or q.get('active') or q.get('pending') or not q.get('failed'):
        return
    evidence = []
    for fail in q['failed']:
        n,d,part,_ = fail['task']
        if ('MINLF',n,d) not in JOBS or not (part=='R' or type(part) is int and 0<=part<8):
            return
        f = ROOT/'errors'/f'MINLF-u{n}-d{d}-{part}.json'
        err = read(f,{})
        if err.get('task')!=fail['task']:
            return
        msg = (err.get('error','')+' '+fail.get('error','')).lower()
        if ('quota' in msg or '429' in msg or not
                any(x in msg for x in ('missing original judge receipt','invalid original judge receipt',
                                       'judge did not return a complete grading receipt'))):
            return
        evidence.append((str(f),sha(f),err['time']))
    if not any(r.get('event')=='return' and float(r.get('time',0))>max(e[2] for e in evidence)
               for f in (ROOT/'judge-usage').glob('judge-transport-*.jsonl') for r in lines(f)):
        return
    pool = read(SERVE/'state.json',{})
    if sorted(pool.get('healthy',[]))!=list(PORTS) or time.time()-pool.get('time',0)>90:
        return
    from r5_report_20261208 import frozen_scores
    ids = read(ROOT/'reference-archive.json')['R_ids']
    with (ROOT/'queue-owner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        marker = ROOT/'verified-transport-resume.json'
        if marker.exists():
            return
        for _,n,d in JOBS:
            folder=ROOT/f'MINLF-u{n}-d{d}'
            if (folder/'complete.json').exists():
                frozen_scores(folder,ids)
            if (folder/'R-started.json').exists():
                admission=read(folder/'R-started.json')
                if set(admission['route'])!=set(ids) or admission['freeze_sha']!=sha(folder/'frozen-S.json'):
                    return
        save(marker,{'failed_receipts':evidence,'time':time.time(),'policy':'once only; unchanged queue; replay verified prefixes and continue the admitted R pass'})
    subprocess.run(['systemctl','--user','restart',UNITS['queue']],check=True,timeout=60)
