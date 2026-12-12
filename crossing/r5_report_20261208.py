"""R5 experiment-only readouts: five same-draw controls, complete frozen R only."""
from collections import defaultdict
import fcntl
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_readouts_20261202 as rr
from r5_common_20261208 import A, HAND, ROOT, JOBS, read, save, sha
from r2_report_20261202 import atomic

CONTROL_NAMES = ('MIN (R4)', 'CSE', 'D2', 'library', 'P0')
R2 = Path('/mnt/data2/cks/csemem-paper-r2-20261202')
R3 = Path('/mnt/data2/cks/csemem-paper-r3-small-20261205')
R4 = Path('/mnt/data2/cks/csemem-paper-r4-razor-20261207')


def prepare():
    target = ROOT / 'reference-archive.json'
    if target.is_file():
        if read(target)['R_manifest_sha256'] != sha(rr.CFG / 'v8-R-20261126.qids.json'):
            raise RuntimeError('R manifest changed')
        return read(target)
    # Reuse R4's verified reference-archive controls directly (exact same 1194 R questions and 4 archived baselines)
    r4_ref = read(R4 / 'reference-archive.json')
    if r4_ref is None or r4_ref.get('R_manifest_sha256') != sha(rr.CFG / 'v8-R-20261126.qids.json'):
        raise RuntimeError('R4 reference-archive.json missing or mismatched')
    save(target, r4_ref)
    return r4_ref


def anchors(folder):
    out = []
    for path in sorted(folder.glob('niche-*')):
        a = read(path / 'anchor.json')
        if not a:
            continue
        f = read(path / 'final.json')
        logs = list(rr.lines(path / 'search_log.jsonl'))
        out.append({
            'niche': path.name,
            'group': a['scope'],
            'questions': a['n'],
            'anchor': a['program'],
            'anchor_seed_name': a['seed_name'],
            'anchor_score_percent': 100.0 * a['mean_score_0_1'],
            'round': max((x.get('iteration', 0) for x in logs), default=0),
            'final_program': f['selected'] if f else None,
            'changed_anchor': bool(f and f['selected'] != a['program']),
            'label_free_verified': bool(a.get('label_free_search_verified')),
        })
    return out


def frozen_scores(folder, ids, expected=None):
    row = read(folder / 'complete.json')
    fs, rs = folder / 'frozen-S.json', folder / 'R-scores.json'
    if not row or (expected is not None and row != expected) or row['tag'] != folder.name:
        raise RuntimeError(f'{folder.name}: complete receipt identity')
    if row['search_sha'] != sha(fs) or row['r_sha'] != sha(rs):
        raise RuntimeError(f'{folder.name}: frozen receipt digest mismatch')
    f, g = read(fs), read(rs)
    if g['freeze_sha'] != row['search_sha'] or g['n'] != 1194 or set(g['route']) != set(ids) or len(ids) != 1194:
        raise RuntimeError(f'{folder.name}: common R coverage')
    v = {i: g['scores'][pid][i] for i, pid in g['route'].items()}
    if any(not 0 <= x <= 1 for x in v.values()):
        raise RuntimeError(f'{folder.name}: invalid grade')
    return f, v


def r4_receipts():
    target = R4 / 'terminal.json'
    expected = read(ROOT / 'control-terminals-before.json')[str(target)]
    if sha(target) != expected:
        raise RuntimeError('R4 terminal differs from pre-R5 seal')
    terminal = read(target)
    receipts = {r['tag']: r for r in terminal['complete_receipts']}
    if terminal['status'] != 'R4_DONE' or set(receipts) != {f'MIN-u{n}-d{d}' for _, n, d in JOBS}:
        raise RuntimeError('R4 control roster incomplete')
    return receipts


def compute():
    refs = prepare()
    r = read(rr.CFG / 'v8-R-20261126.qids.json')
    support = read(rr.CFG / 'v8-S-20261126.qids.json')
    scopes = {(n, d): read(rr.CFG / f'u{n}-d{d}-20261126.qids.json') for _, n, d in JOBS}
    seals = r4_receipts()
    if r != refs['R_ids'] or support != refs['support_ids']:
        raise RuntimeError('reference and analysis panels differ')
    meta = rr.selected_rows(A / 'pool-v3-20261119/questions.json', sorted(set(r + support + sum(scopes.values(), []))), keyed=False)
    W = rr.weight_matrix(r, meta, support)
    complete = []
    replicates = defaultdict(list)
    for _, n, d in JOBS:
        tag = f'MINLF-u{n}-d{d}'
        folder = ROOT / tag
        if not (folder / 'complete.json').is_file():
            continue
        f, vals = frozen_scores(folder, r)
        if not f.get('label_free_search_verified') or f['spent'] > 15 * n:
            raise RuntimeError('invalid scores/budget')
        verified_anchors = anchors(folder)
        if ({x['group'] for x in verified_anchors} != set(f['routes'])
                or len(verified_anchors) != len(f['routes'])
                or any(not x['label_free_verified'] or x['final_program'] != f['routes'][x['group']]
                       or x['anchor'] != f['anchors'][x['group']]['program'] for x in verified_anchors)):
            raise RuntimeError(f'{tag}: incomplete or inconsistent anchor / label-free record')
        sq = scopes[n, d]
        known = defaultdict(dict)
        for file in folder.glob('niche-*/per_question.jsonl'):
            for pid, bank in rr.collect(file, set(sq)).items():
                known[pid].update(bank)
        ht = read(rr.original(n, d, 'cse4plain') / 'htypes.json')['types']
        svals = {i: known[f['routes'][ht[meta[i]['history']]]][i] for i in sq}
        sw = rr.weight_matrix(sq, meta, replicates=0)[0]

        ctrl_map = dict(refs['controls'][f'{n}-d{d}'])
        tag4 = f'MIN-u{n}-d{d}'
        f4, ctrl_map['MIN (R4)'] = frozen_scores(R4/tag4, r, seals[tag4])
        if (f['s_ids_sha'] != f4['s_ids_sha'] or f['ward_sha'] != f4['ward_sha']
                or f['s_ids_sha'] != sha(rr.CFG / f'u{n}-d{d}-20261126.qids.json')
                or f['ward_sha'] != sha(rr.original(n, d, 'cse4plain') / 'htypes.json')):
            raise RuntimeError(f'{tag}: unmatched draw or Ward routing')
        if any(set(ctrl_map[k]) != set(r) or any(not 0 <= x <= 1 for x in ctrl_map[k].values())
               for k in CONTROL_NAMES):
            raise RuntimeError(f'{tag}: partial or invalid reference')
        pairs = {k: rr.pair(W, r, vals, ctrl_map[k]) for k in CONTROL_NAMES}
        if any(x is None for x in pairs.values()):
            raise RuntimeError('incomplete matched R pairing')
        complete.append({
            'tag': tag,
            'n': n,
            'draw': d,
            'S': float(sw @ rr.np.array([svals[i] for i in sq])),
            'R': pairs['CSE']['score'],
            'pairs': pairs,
            'budget_used': f['spent'],
            'cap': 15 * n,
            'anchors': verified_anchors,
            'receipt_sha256': sha(folder / 'complete.json'),
            'R4_reference_r_sha256': seals[tag4]['r_sha'],
        })
        for k in CONTROL_NAMES:
            ref = ctrl_map[k]
            replicates[n, k].append(W @ rr.np.array([vals[i] - ref[i] for i in r]))
    pooled = []
    for (n, k), banks in sorted(replicates.items()):
        if len(banks) != 3:
            continue
        diff = rr.np.mean(banks, axis=0)
        rows = [x for x in complete if x['n'] == n]
        pooled.append({
            'n': n,
            'reference': k,
            'draws': 3,
            'R_mean': sum(x['R'] for x in rows) / 3,
            'reference_mean': sum(x['pairs'][k]['reference'] for x in rows) / 3,
            'delta': float(diff[0]),
            'ci95': rr.np.percentile(diff[1:], [2.5, 97.5]).tolist(),
        })
    return {'time': time.time(), 'complete': complete, 'new_systems_complete': len(complete), 'pooled': pooled}


def markdown(data):
    text = '# R5 MIN-LF (End-to-End Label-Free) validation\n\n'
    text += f"完整系统：{data['new_systems_complete']}/9。MIN-LF = 端到端无 benchmark 标签（self.bench=self.htype, group_label='history type'）+ 原 D2 循环 + 本 niche 16-库锚点。\n\n"
    text += '每份 R 回执含同一 1,194 题；配对差为 MIN-LF 减同抽样对照（百分点），95% 区间按 benchmark 内 history bootstrap 2,000 次，跨 draw 共用权重。库路由为已归档系统，不是本次锚点。百分数不重复换算。\n\n'
    text += '## 完整系统\n\n| 系统 | S (%) | MIN-LF R (%) | 对照 | 对照 R (%) | 差值 (pp) | 95% history-bootstrap CI | 搜索预算 |\n|---|---:|---:|---|---:|---:|---|---:|\n'
    for row in data['complete']:
        for name in CONTROL_NAMES:
            p = row['pairs'][name]
            text += f"| {row['tag']} | {row['S']:.3f} | {row['R']:.3f} | {name} | {p['reference']:.3f} | {p['delta']:+.3f} | [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] | {row['budget_used']}/{row['cap']} |\n"
    text += '\n## 每规模三抽样汇总（只发布3/3）\n\n| S规模 | 对照 | MIN-LF R均值 (%) | 对照均值 (%) | 配对差 (pp) | 95% CI |\n|---:|---|---:|---:|---:|---|\n'
    for row in data['pooled']:
        text += f"| {row['n']} | {row['reference']} | {row['R_mean']:.3f} | {row['reference_mean']:.3f} | {row['delta']:+.3f} | [{row['ci95'][0]:+.3f},{row['ci95'][1]:+.3f}] |\n"
    text += '\n## 各niche锚点与替换\n\n| 系统 | niche | 题数 | 库锚点 | 锚点S (%) | 最后轮次 | 最终程序 | 换掉锚点 | 无标签核验 |\n|---|---|---:|---|---:|---:|---|---|---|\n'
    for _, n, d in JOBS:
        tag = f'MINLF-u{n}-d{d}'
        for row in anchors(ROOT / tag):
            text += f"| {tag} | {row['niche']} ({row['group']}) | {row['questions']} | {row['anchor_seed_name']} ({row['anchor']}) | {row['anchor_score_percent']:.3f} | {row['round']} | {row['final_program'] or '--'} | {row['changed_anchor'] if row['final_program'] else '--'} | {row['label_free_verified']} |\n"
    return text


def _publish():
    end = read(ROOT / 'terminal.json', {})
    if end.get('status') == 'R5_DONE':
        if sha(ROOT / 'results.json') != end['results_sha256']:
            raise RuntimeError('final R5 results changed')
        return read(ROOT / 'results.json')
    data = compute()
    save(ROOT / 'results.json', data)
    atomic(HAND / 'RESULTS_R5_MINLF_20261208.md', markdown(data))
    return data


def publish():
    with (ROOT / 'report-owner.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _publish()


if __name__ == '__main__':
    prepare() if '--prepare' in sys.argv else publish()
