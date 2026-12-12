"""Aggregate existing complete native R receipts for Table 1; no model calls."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_readouts_20261202 as rr

PRIS = Path('/home/cks/mstar_repro_20261201/execution-prismem-faithful-20261202-v2')
RAW = Path('/mnt/data2/cks/csemem-evolvemem-raw-u378-20261204')
MSTAR = Path('/home/cks/mstar_repro_20261201/execution-v1/mstar-v4-R')
PAPER = Path('/home/cks/csemem_aec/paper_v6_20261202')
OUT = Path('/mnt/data2/cks/csemem-resume-20261205')
BENCHES = ('2Wiki', 'MuSiQue', 'HaluMem', 'LoCoMo', 'LongMemEval', 'PersonaMem', 'BEAM')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_prismem_receipt():
    """Validate the same frozen R from saved original judge receipts only."""
    import os
    from u378_grade import TrustedScorer, original_memspace
    ids = rr.read(rr.CFG / 'v8-R-20261126.qids.json')
    freeze = rr.read(PRIS / 'frozen.json')
    started = rr.read(PRIS / 'R/started.json')
    finished = rr.read(PRIS / 'R/finished.json')
    if (len(ids) != 1194 or len(set(ids)) != 1194
            or started['freeze'] != freeze['source_sha']
            or finished['freeze_source'] != freeze['source_sha'] or finished['n'] != 1194):
        raise RuntimeError('PrisMem R is not bound to its original admission/frozen program')
    files = sorted((PRIS / 'R/programs' / freeze['source_sha'] / 'evaluations').glob('*.json'))
    fingerprints = {p.name: digest(p) for p in files}
    source = {'finished_sha256': digest(PRIS / 'R/finished.json'),
              'frozen_sha256': digest(PRIS / 'frozen.json'),
              'evaluation_files_sha256': hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()}
    marker = PRIS / 'R/receipt-verified-20261205.json'
    if rr.read(marker, {}).get('source') == source:
        return rr.read(marker)
    records = {}
    for path in files:
        for q, record in rr.read(path).items():
            if q in records and records[q] != record:
                raise RuntimeError('conflicting frozen PrisMem R records')
            records[q] = record
    if set(records) != set(ids):
        raise RuntimeError('frozen PrisMem R coverage is not exactly 1194')
    rows = rr.selected_rows(rr.A / 'pool-v3-20261119/questions.json', ids, keyed=False)
    gold = rr.selected_rows(rr.A / 'pool-v3-20261119/gold-private.json', ids, keyed=True)
    answers = {q: re.split(r'(?i)\bfinal answer\s*:', row['answer'])[-1].strip()
               for q, row in records.items()}
    os.environ['MEMSPACE_CACHE'] = str(PRIS / 'judge-private')
    api = original_memspace()
    old_cache = api.CACHE
    api.CACHE = str(PRIS / 'judge-private')
    try:
        grades, _ = TrustedScorer(gold, rows, api).score(answers, allow_submit=False)
    finally:
        api.CACHE = old_cache
    for q in ids:
        grade = grades[q]
        rr.verify_native_grade(records[q]['grade'], records[q]['score'])
        if (grade['score'] is None or abs(grade['score'] - records[q]['score']) > 1e-12
                or grade['keys'] != records[q]['grade']['keys']):
            raise RuntimeError('PrisMem R has an unscored/mismatched original judge receipt')
    from repro_holdout import cse_reference
    cse = cse_reference(rows)
    support = rr.read(rr.CFG / 'v8-S-20261126.qids.json')
    meta = rr.selected_rows(rr.A / 'pool-v3-20261119/questions.json', ids + support, keyed=False)
    weights = rr.weight_matrix(ids, meta, support, replicates=0)
    values = rr.np.array([records[q]['score'] for q in ids])
    reference = rr.np.array([cse[q] for q in ids])
    if (abs(float(weights[0] @ values) - finished['R']) > 1e-9
            or abs(float(weights[0] @ reference) - finished['CSE']) > 1e-9):
        raise RuntimeError('PrisMem full R does not reproduce the common post-stratified metric')
    result = {'source': source, 'n': 1194, 'parsed_grades_verified': True,
              'reference_sha256': rr.read(MSTAR / 'freeze.json')['reference_sha256'],
              'new_reader_or_judge_calls': 0}
    from r2_report_20261202 import atomic
    atomic(marker, json.dumps(result, indent=2) + '\n')
    return result


def verify_raw_receipt():
    """CPU/cache only: an unparseable/missing judge grade must not become zero."""
    import os
    from u378_grade import TrustedScorer, original_memspace
    marker = RAW / 'R/receipt-verified-20261205.json'
    fingerprint = {'finished_sha256': digest(RAW / 'R/finished.json'),
                   'scores_sha256': digest(RAW / 'R/scores.json')}
    if rr.read(marker, {}).get('source') == fingerprint:
        return
    ids = rr.read(rr.CFG / 'v8-R-20261126.qids.json')
    rows = rr.selected_rows(rr.A / 'pool-v3-20261119/questions.json', ids, keyed=False)
    gold = rr.selected_rows(rr.A / 'pool-v3-20261119/gold-private.json', ids, keyed=True)
    answers = {r['qid']: r['prediction'] for r in rr.lines(RAW / 'R/answers.jsonl')}
    if set(answers) != set(ids):
        raise RuntimeError('raw R answer coverage incomplete')
    os.environ['MEMSPACE_CACHE'] = str(RAW / 'judge_cache')
    api = original_memspace()
    old_cache = api.CACHE
    api.CACHE = str(RAW / 'judge_cache')
    try:
        grades, _ = TrustedScorer(gold, rows, api).score(answers, allow_submit=False)
    finally:
        api.CACHE = old_cache
    saved = rr.read(RAW / 'R/scores.json')
    if any(grades[q]['score'] is None or abs(grades[q]['score'] - saved[q]) > 1e-12 for q in ids):
        raise RuntimeError('raw R has an unscored/mismatched judge fragment; no zero substitution')
    from r2_report_20261202 import atomic
    atomic(marker, json.dumps({'source': fingerprint, 'n': len(ids), 'parsed_grades_verified': True,
                               'new_reader_or_judge_calls': 0}, indent=2) + '\n')


def native_readouts():
    verify_raw_receipt()
    verify_prismem_receipt()
    ids = rr.read(rr.CFG / 'v8-R-20261126.qids.json')
    s_ids = rr.read(rr.CFG / 'v8-S-20261126.qids.json')
    if len(ids) != 1194 or set(ids) & set(s_ids):
        raise RuntimeError('common R roster changed')
    meta = rr.selected_rows(rr.A / 'pool-v3-20261119/questions.json', ids + s_ids, keyed=False)
    refs = rr.reference_archive({'P0': dict.fromkeys(ids, rr.P0),
                                'CSE': rr.rroute(378, 1, 'CSE', ids, meta)})
    weights = rr.weight_matrix(ids, meta, s_ids)
    freeze = rr.read(PRIS / 'frozen.json')
    values = {}
    for path in (PRIS / 'R/programs' / freeze['source_sha'] / 'evaluations').glob('*.json'):
        for qid, row in rr.read(path).items():
            if qid in values and values[qid] != row['score']:
                raise RuntimeError('conflicting published PrisMem grade')
            values[qid] = row['score']
    prs = rr.read(PRIS / 'R/finished.json')
    if set(values) != set(ids) or prs['n'] != 1194 or prs['freeze_source'] != freeze['source_sha']:
        raise RuntimeError('PrisMem R is not a complete frozen pass')
    pc = rr.pair(weights, ids, values, refs['CSE'])
    if abs(pc['score'] - prs['R']) > 1e-9 or abs(pc['delta'] - prs['delta']) > 1e-9:
        raise RuntimeError('same metric does not reproduce PrisMem frozen R')
    vec = rr.np.array([values[q] for q in ids])
    benchmark = {}
    for b in BENCHES:
        mask = rr.np.array([meta[q]['bench'] == b for q in ids])
        benchmark[b] = float(weights[0, mask] @ vec[mask] / weights[0, mask].sum() * 100)
    # Retain the original heldout function's actual 2,000-history CI, not a new
    # selection run or an undocumented replacement bootstrap random stream.
    pc.update(ci95=prs['ci95'])
    result = {'Mstar': rr.read(MSTAR / 'finished.json'),
              'PrisMem': {**prs, 'benchmark': benchmark, 'vsCSE': pc,
                          'vsP0': rr.pair(weights, ids, values, refs['P0'])},
              'EvolveMem': rr.read(RAW / 'R/finished.json')}
    raw_s = rr.read(RAW / 'S/finished.json')
    raw_r = result['EvolveMem']
    raw_values = rr.read(RAW / 'R/scores.json')
    if (raw_r['best_config_sha256'] != raw_s['best_config_sha256']
            or set(raw_values) != set(ids)
            or abs(rr.pair(weights, ids, raw_values, refs['CSE'])['score'] - raw_r['R']) > 1e-9
            or raw_s.get('memory_representation') != 'raw-source-fragments-v1-20261204'):
        raise RuntimeError('raw EvolveMem complete R is not bound to its frozen S representation/program')
    mt = rr.read(MSTAR / 'terminal.json')
    if mt['status'] != 'R_DONE' or mt['result_sha256'] != digest(MSTAR / 'finished.json'):
        raise RuntimeError('Mstar frozen terminal digest mismatch')
    binding = rr.read(MSTAR / 'freeze.json')
    stable = json.dumps(binding, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    if result['Mstar']['freeze_sha'] != hashlib.sha256(stable).hexdigest() or result['Mstar']['program'] != '769834a95d147d8f':
        raise RuntimeError('Mstar completed R program/freeze binding differs')
    for name, root, terminal in [('PrisMem', PRIS, 'REPRO_DONE'), ('EvolveMem', RAW, 'EVOLVEMEM_RAW_DONE')]:
        if rr.read(root / 'terminal.json')['status'] != terminal or result[name]['n'] != 1194:
            raise RuntimeError('native terminal is not complete')
    pt = rr.read(PRIS / 'terminal.json')
    for key, file in [('result_sha256', PRIS / 'R/finished.json'),
                      ('verified_receipt_sha256', PRIS / 'R/receipt-verified-20261205.json'),
                      ('actual_cost_sha256', PRIS / 'actual-cost.json'),
                      ('repair_accounting_sha256', PRIS / 'repair-accounting-final-20261205.json')]:
        if pt.get(key) != digest(file):
            raise RuntimeError('PrisMem verified terminal digest differs: ' + key)
    result['receipt_sha256'] = {'Mstar': digest(MSTAR / 'finished.json'),
                                'PrisMem': digest(PRIS / 'R/finished.json'),
                                'EvolveMem': digest(RAW / 'R/finished.json')}
    return result


def fill_table(result):
    path = PAPER / 'tables/v8/main378.tex'
    text = path.read_text()
    def diff(pair):
        lo, hi = pair['ci95']
        value = f"{pair['delta']:+.1f}".replace('-', '$-$')
        return value + (r'$^\dagger$' if lo > 0 or hi < 0 else '')
    for key, label in [('EvolveMem', 'EvolveMem'), ('Mstar', r'M$^\star$'), ('PrisMem', 'PrisMem')]:
        if key not in result:
            continue
        row = result[key]
        s = '--'
        if key == 'EvolveMem':
            s = f"{row['S']:.1f}"
        elif key == 'PrisMem':
            source = rr.read(PRIS / 'frozen.json')['source_sha']
            scores = rr.pris_cells(PRIS / 'S/programs' / source, set(rr.read(rr.CFG / 'u378-d1-20261126.qids.json')))
            ids = rr.read(rr.CFG / 'u378-d1-20261126.qids.json')
            meta = rr.selected_rows(rr.A / 'pool-v3-20261119/questions.json', ids, keyed=False)
            if set(scores) != set(ids):
                raise RuntimeError('full common PrisMem S scores missing')
            s = f"{rr.weight_matrix(ids, meta, replicates=0)[0] @ rr.np.array([scores[q] for q in ids]):.1f}"
        cells = [s, f"{row['R']:.1f}", *[f"{row['benchmark'][b]:.0f}" for b in BENCHES],
                 diff(row['vsP0']), diff(row['vsCSE'])]
        prefix = r'\rowcolor{RowSingle}' + label + ' & '
        found = [line for line in text.splitlines() if line.startswith(prefix)]
        if len(found) != 1:
            raise RuntimeError('main-table native row missing or duplicated')
        text = text.replace(found[0], prefix + ' & '.join(cells) + r' \\')
    from r2_report_20261202 import atomic
    atomic(path, text)


def main():
    from r2_report_20261202 import atomic
    result = native_readouts()
    repairs = {}
    for stage in ('smoke', 'S', 'R'):
        counts = Counter((row['role'], row['kind']) for row in rr.lines(PRIS / stage / 'structured-repairs.jsonl'))
        repairs[stage] = {role: {kind: count for (r, kind), count in counts.items() if r == role}
                          for role in sorted({r for r, _ in counts})}
    repair_path = PRIS / 'repair-accounting-final-20261205.json'
    if repair_path.is_file():
        if rr.read(repair_path) != repairs:
            raise RuntimeError('final repair accounting differs from the verified terminal')
    else:
        atomic(repair_path, json.dumps(repairs, ensure_ascii=False, indent=2) + '\n')
    atomic(OUT / 'native-final-readouts.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    fill_table(result)
    return result


if __name__ == '__main__':
    main()
