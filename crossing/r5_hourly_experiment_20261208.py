"""Experiment-only local progress. The existing R5 watch wakes this once per CST hour."""
import fcntl
import hashlib
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_common_20261208 import HAND, ROOT, JOBS, read, save
from r2_report_20261202 import atomic

TZ = ZoneInfo('Asia/Shanghai')


def write_hour(data, *, terminal=False):
    now = datetime.now(TZ)
    with (ROOT/'experiment-progress.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read(ROOT/'experiment-progress-last.json', {})
        if previous.get('terminal') and not terminal:
            return
        q = read(ROOT/'queue-state.json', {})
        s = read(HAND/'STATUS.json', {})
        p = read(ROOT/'serving/state.json', {})
        active = [(int(x[0]),int(x[1]),str(x[2])) for x in q.get('active', [])]
        done = len(data['complete'])
        title = now.strftime('%Y-%m-%d %H:%M CST')
        text = [f'# R5 MIN-LF 实验进度｜{title}', '', '## 正在跑', '',
                f"- {'R5_DONE' if terminal else s['phase']}；完整冻结 R 回执 {done}/9；仅 gpu222 GPU3–6。"]
        stopped = s.get('sab_stopped_20261209')
        if stopped:
            text.append(f"- S-only 消融已按用户指令停止：{stopped['pairs']}/{stopped['total']} 对已完成，已有数据保留，不写消融报告。")
        if terminal:
            release = read(ROOT/'release-verified.json')
            text += ['- 队列、门控、共享池、编码器、Reader 和守卫定时器均已停止；GPU 核验（编号、UUID、MiB）：'
                     + '；'.join(release['local_GPU3_to_6'])+'。']
        else:
            text += [f"- 健康 Reader {p.get('healthy', [])}；采样在途 {sum(p.get('inflight', {}).values())} 个请求（不是评分题数）。"]
            for n, d in sorted({x[:2] for x in active}):
                tag = f'MINLF-u{n}-d{d}'
                folder = ROOT/tag
                if (folder/'complete.json').exists():
                    continue
                if (folder/'R-started.json').exists():
                    route = read(folder/'R-started.json')['route']
                    published = set()
                    for pid in set(route.values()):
                        published.update(i for i in read(folder/f'R-published-{pid}.json', {})
                                         if route.get(i) == pid)
                    text.append(f'- {tag}：冻结 R，已发布 {len(published)}/1,194 题；尚无正式结果。')
                else:
                    rounds = []
                    for nd in sorted(folder.glob('niche-*')):
                        from r2_readouts_20261202 import lines
                        r = max((x['iteration'] for x in lines(nd/'search_log.jsonl')), default=0)
                        rounds.append(f"{nd.name[6:]}:r{r}" + ('（冻结）' if (nd/'final.json').exists() else ''))
                    text.append(f'- {tag}：S 搜索；各 niche 已提交轮次 '+ '、'.join(rounds)+'。')
        text += ['', '## 已出的配对差', '', '仅纳入有完整 1,194 题冻结回执的系统。差值为 MIN-LF 减同抽样对照，单位百分点；方括号为 95% history-bootstrap 区间。','']
        for row in data['complete']:
            pairs = '；'.join(f"{k} {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k,v in row['pairs'].items())
            text.append(f"- {row['tag']}：S {row['S']:.3f}%，R {row['R']:.3f}%；{pairs}。")
        if not data['complete']:
            text.append('- 尚无正式 R。')
        for n in sorted({a['n'] for a in data['pooled']}):
            rows = [x for x in data['pooled'] if x['n']==n]
            text.append(f"- u{n}（3/3），R 均值 {rows[0]['R_mean']:.3f}%；" + '；'.join(
                f"{a['reference']} {a['delta']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}]" for a in rows)+'。')
        failures = sorted(set(s.get('blocked_lines', {})) |
                          {f"u{x['task'][0]}-d{x['task'][1]}:{x['task'][2]}" for x in q.get('failed', [])})
        free = shutil.disk_usage('/').free / 1024**3
        text += ['', '## 阻塞', '', '- '+('、'.join(failures) if failures else '无已记录阻塞')+f'；根盘可用 {free:.1f} GiB。']
        if free < 30:
            text.append('- 低于 30 GiB 提醒线，见 QUESTIONS.md；未删除文件，原保护阈值不变。')
        out = '\n'.join(text)+'\n'
        archive = ROOT/'experiment-hourly'
        archive.mkdir(exist_ok=True)
        stamp = now.strftime('%Y%m%d-%H%M%S-%f')
        atomic(archive/(stamp+'.md'),out)
        atomic(HAND/'PROGRESS_HOURLY.md',out)
        save(ROOT/'experiment-progress-last.json', {'hour': now.strftime('%Y%m%d%H'),'terminal':terminal,
             'complete':done,'time':time.time(),'sha256':hashlib.sha256(out.encode()).hexdigest()})
        with (HAND/'resume-status.lock').open('a+') as state_lock:
            fcntl.flock(state_lock, fcntl.LOCK_EX)
            current = read(HAND/'STATUS.json', {})
            if current.get('phase')=='R5_RUNNING' and not terminal:
                completed = {x['tag'] for x in data['complete']}
                current.update(completed=len(completed),
                               pending=[f'{k}-u{n}-d{d}' for k,n,d in JOBS if f'{k}-u{n}-d{d}' not in completed],
                               progress_report=str(HAND/'PROGRESS_HOURLY.md'), time=time.time())
                save(HAND/'STATUS.json', current)


if __name__ == '__main__':
    from r5_report_20261208 import publish
    write_hour(publish(), terminal=read(ROOT/'terminal.json',{}).get('status')=='R5_DONE')
