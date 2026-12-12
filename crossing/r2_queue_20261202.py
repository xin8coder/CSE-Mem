"""R2-only ordered search and frozen routed R evaluation. Never imports a T manifest."""
from __future__ import annotations

from collections import Counter, defaultdict
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import textwrap
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_scope_20261202 import DRAWS, FOLLOWUP_SIZES, FOLLOWUPS

A=Path('/home/cks/csemem_aec')
C=A/'configs/memspace'
X=Path('/mnt/data2/cks/csemem-memspace-experiments')
ROOT=Path('/mnt/data2/cks/csemem-paper-r2-20261202')
HAND=A/'claude_handoff'
sys.path[:0]=[str(A/'scripts'),'/home/cks/mstar_repro_20261201']
os.environ.setdefault('MEMPROG_BLAS_THREADS','2')
os.environ['MEMSPACE_READER_LIMIT']='8'
os.environ['MEMSPACE_JUDGE_WORKERS']='8'
os.environ['MEMSPACE_SPILL']='1.0'
os.environ['MEMSPACE_EXTRA_PORTS']=''
os.environ['MEMSPACE_EXCLUDE_PORTS']='18801,18867,19845'
os.environ.setdefault('https_proxy','http://127.0.0.1:17897')
os.environ.setdefault('no_proxy','localhost,127.0.0.1,::1')
os.environ.setdefault('HF_HUB_OFFLINE','1')
from u378_adapter import selected_rows
import memprog_search as old
from memprog_search import mp,ms,np
from crossing_lib import chat_ids

BASEPOOL=ms.Pool
PROXYPORTS=(18802,18803,18831)
RPATH=C/'v8-R-20261126.qids.json'
JOBS=FOLLOWUPS


def read(f):return json.loads(f.read_bytes())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    p=f.with_name(f.name+f'.{os.getpid()}.tmp')
    with p.open('w',encoding='utf8') as h:
        json.dump(x,h,ensure_ascii=False,allow_nan=False,indent=1);h.write('\n');h.flush();os.fsync(h.fileno())
    os.replace(p,f)
def append(f,x):
    with f.open('a',encoding='utf8') as h:
        h.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');h.flush();os.fsync(h.fileno())
def lines(f):
    if f.is_file():
        with f.open('rb') as h:
            for line in h:
                if not line.endswith(b'\n'):break
                yield json.loads(line,strict=False)
def disk():
    if shutil.disk_usage('/').free<50*1024**3:raise RuntimeError('root free space below 50 GiB')
def identifier(n,d):return f'u{n}-d{d}'
def source(n,d):return X/f'mpsearch-cse4plain-{identifier(n,d)}-20261118-v1'
def ids(n,d):return read(C/f'{identifier(n,d)}-20261126.qids.json')
def conf(n,d,method='cse4plain'):
    return read(C/f'mpsearch-{method}-{identifier(n,d)}-20261118-v1.json')


class ScopedPool(BASEPOOL):
    def __init__(self,root,scope):
        self.root=root;self.name=ms.h('pool',os.path.realpath(root))[:8]
        self.scope=tuple(scope);self.questions=selected_rows(Path(root)/'questions.json',self.scope,keyed=False)
        self._gold=None;self.histories={q['history'] for q in self.questions.values()}
    @property
    def gold(self):
        if self._gold is None:self._gold=selected_rows(Path(self.root)/'gold-private.json',self.scope,keyed=True)
        return self._gold
    def prep(self,hid):
        if hid not in self.histories:raise ValueError('unapproved history')
        return super().prep(hid)


class Search(old.Search):
    def __init__(self,root,n,d,kind,qids=None,scope_name='all'):
        disk();self.root=root;self.n=n;self.d=d;self.kind=kind
        self.ward=read(source(n,d)/'htypes.json')
        self.cap_cells=15*(len(qids) if qids is not None else n);self.spent=0
        self.scope_name=scope_name;self.all_qids=ids(n,d)
        scope=self.all_qids if qids is None else qids
        if not scope or not set(scope)<=set(self.all_qids):raise ValueError('not the authorized draw')
        self.dim=len(scope);self.screened_ids=set()
        base=conf(n,d) if kind=='D1' else conf(n,d,'evolvemem')
        self.jobcfg={**base,'name':str(root),'eval_retries':1,'propose_repairs':1,'screen_strict':True,
                     'assign_qids':[],'evidence_feedback':False if kind in ('E','D2') else bool(base.get('evidence_feedback'))}
        save(root/'inputs-S.json',scope)
        self.jobcfg['qids_file']=str(root/'inputs-S.json')
        save(root/'r2-config.json',self.jobcfg)
        fn=ms.Pool;ms.Pool=lambda p:ScopedPool(p,scope)
        try:super().__init__(str(root/'r2-config.json'))
        finally:ms.Pool=fn
        self.ward_labels=np.array([self.ward['types'][self.pool.questions[q]['history']] for q in self.qids])

    def history_types(self):
        save(self.root/'htype-s-binding.json',{'from':str(source(self.n,self.d)/'htypes.json'),
             'sha':digest(source(self.n,self.d)/'htypes.json'),'assignment':dict(zip(self.qids,self.ward_labels.tolist()))})
        self.k_choice=self.ward.get('k_choice')
        return self.ward_labels.copy(),self.ward['summary']

    def reserve(self,qty,stage,programs):
        disk()
        if self.spent+qty>self.cap_cells:raise RuntimeError('budget attempt exceeded cap')
        self.spent+=qty
        append(self.root/'budget.jsonl',{'time':time.time(),'stage':stage,'qty':qty,'subtotal':self.spent,
                                        'limit':self.cap_cells,'programs':programs})

    def evaluate(self,programs,origin):
        if origin not in ('seed','library'):
            new=list(dict.fromkeys(mp.prog_id(mp.canon(p)) for p in programs if mp.prog_id(mp.canon(p)) not in self.U))
            if new:
                cost=len(new)*self.dim
                if self.spent+cost>self.cap_cells:return []
                self.reserve(cost,'full-S',new)
        return super().evaluate(programs,origin)

    def screen(self,cands,s,f,it):
        if f=='gen':m=self.gen_mask
        else:m=(self.htype==f)&self.train
        unit=int(m.sum());space=max(0,self.cap_cells-self.spent-self.dim)
        if not unit or space<unit:return []
        cands=cands[:space//unit]
        if not cands:return []
        self.reserve(len(cands)*unit,'screen',[mp.prog_id(mp.canon(x[1])) for x in cands])
        return super().screen(cands,s,f,it)

    def has_room(self):
        smallest=min((int(((self.htype==f)&self.train).sum()) for f in set(self.htype)),default=1)
        return self.cap_cells-self.spent>=self.dim+max(1,smallest)

    def propose_e(self,champ,m,it,calls):
        """Reflective variants on one lineage. A call may request two independent edits."""
        from json_repair import repair_json
        val=self.U[champ][m]
        failures=self.failures(champ,m,8)
        s=self.reference_screen_counts
        target=s[(it-1)%len(s)]
        requested=max(1,min(6,target))
        emitted=max(requested,calls)
        schedule=[int(emitted//calls+(i<emitted%calls)) for i in range(calls)]
        todo={}
        for j,k in enumerate(schedule):
            if not k:continue
            prompt=(f'You revise a single long-term memory program. Propose {k} alternative reflective edits of the '
                    'same parent. Each must diagnose failures below, be independently executable, and differ from the parent and each other.\n'
                    +old.PROG_DOC+'\nParent JSON: '+json.dumps(self.progs[champ])
                    +f'\nParent credit-half mean: {float(val.mean()):.6f}\nFailure records:\n'
                    +'\n'.join(failures)+f'\nVariation slot {j+1} of {len(schedule)}. Use a distinct repair idea. Return only '
                    +f'JSON {{"candidates": [{{"diagnosis":"<=60 words", "program":<complete program>}}]}} with exactly {k} entries.')
            ii=chat_ids(self.ev.tk,prompt);key=ms.reader_key(ii,old.PROPOSE_MT)
            self.disp.run([(key,np.asarray(ii,np.int32),old.PROPOSE_MT,{'propose':champ},'propose|'+key)],progress_every=1)
            f=Path(ms.shard('reader',key));valid_n=0
            if f.is_file():
                try:
                    z=(ms.resp_text(str(f)) or '').strip();objs=json.loads(repair_json(z))['candidates']
                    if type(objs) is not list or len(objs)!=k:raise ValueError('wrong requested roster size')
                    for obr in objs:
                        try:
                            q=mp.canon(obr['program']);pid=mp.prog_id(q)
                        except (KeyError,TypeError,ValueError):continue
                        if pid not in self.U and pid not in self.screened_ids and pid not in todo:
                            todo[pid]=q;valid_n+=1
                except (KeyError,ValueError,TypeError):pass
            append(self.root/'proposals.jsonl',{'iteration':it,'call':j+1,'requested':k,'valid_new':valid_n,'key':key})
        return dict(list(todo.items())[:requested])

    def run_e(self):
        # Exact original CSE credit mask, not the old EvolveMem feedback set.
        bench,cluster=self.bench,self.cluster
        self.bench=self.ward_labels
        self.cluster=np.array([str(self.pool.questions[q].get('cluster',self.pool.questions[q]['history'])) for q in self.qids])
        self.train=self.split(self.c.get('split_seed',0));self.bench,self.cluster=bench,cluster
        qs=[q for q,use in zip(self.qids,self.train,strict=True) if use]
        if not qs:raise ValueError('empty credit half')
        self.htype=np.array(['all']*self.dim)
        credit=mp.ProgEvaluator(self.pool,qs)
        archived=read(A/'crossing/r_small'/f'u{self.n}d{self.d}cse'/'plan.json')
        cut=archived[f'cse4plain-{identifier(self.n,self.d)}']['snapshot_iteration']
        self.reference_screen_counts=[len(r['screened']) for r in lines(source(self.n,self.d)/'search_log.jsonl') if
                                      r.get('stage')=='screen' and r['iteration']<=cut]
        save(self.root/'E-credit-and-proposals.json',{'credit':qs,'reference_cut':cut,'usable_screen_count_schedule':
             self.reference_screen_counts,'llm_logical_ceiling_per_round':4,'full_eval_cap_per_round':1,
             'notes':'Match original CSE observed unique-screen roster where valid; request up to two independent reflective proposals per call to match its four-design-call protocol; returned duplicates/invalids are not replaced.'})
        cur=best=self.evaluate([mp.SEEDS['rag_hybrid']],'seed')[0]
        prev=self.quality(cur)
        for it in range(1,conf(self.n,self.d)['max_rounds']+1):
            room=self.cap_cells-self.spent-self.dim
            if room<len(qs):break
            todo=self.propose_e(cur,self.train,it,4)
            todo=dict(list(todo.items())[:room//len(qs)])
            if not todo:
                self.record(it,parent=cur,best=best,screened=0,budget_used=self.spent);continue
            self.reserve(len(todo)*len(qs),'screen',list(todo))
            self.screened_ids.update(todo)
            scores,_,_=credit.evaluate(todo,self.disp,self.judge)
            base=float(self.U[cur][self.train].mean())
            full={pid:float(np.mean([scores[pid][q] for q in qs])) for pid in todo if set(qs)<=scores.get(pid,{}).keys()}
            keep=[pid for pid,v in full.items() if v>base+1e-9]
            winner=max(keep,key=full.get) if keep else None
            append(self.root/'screen-scores.jsonl',{'iteration':it,'scores':full,'parent':base,'kept':winner,'N':len(qs)})
            got=self.evaluate([todo[winner]],f'e-screen@{it}') if winner else []
            if got:
                q=self.quality(got[0]);b=self.quality(best)
                if q>b:best=got[0]
                cur=best if q<b-.01 else got[0];prev=q
            self.record(it,parent=cur,best=best,q_best=self.quality(best),screened=len(todo),
                        winner=winner,evaluated=got,budget_used=self.spent)
        self.finish(best,'EvolveMem (shared 16-mechanism space) with CSE credit-half screening')


def base_no_admission():
    src=textwrap.dedent(inspect.getsource(old.Search.run_cse3))
    a='types_adm = types';b='while eligible and len(self.progs) < budget and it < max_rounds:'
    if src.count(a)!=1 or src.count(b)!=1:raise RuntimeError('CSE ablation anchors changed')
    src=src.replace(a,'types_adm = [f]').replace(b,b[:-1]+' and self.has_room():')
    ns={};exec(compile(src,'R2-D1-only-target-admission','exec'),vars(old),ns)
    return ns['run_cse3']


def search_job(root,n,d,kind):
    if (kind,n,d) not in JOBS:raise ValueError('search outside the current R2 scope')
    if kind in ('E','D1'):
        s=Search(root,n,d,kind)
        if kind=='E':
            s.run_e()
            fin=read(root/'final.json');routes={'all':fin['selected']};programs={fin['selected']:fin['program']}
        else:
            s.run_cse3=base_no_admission().__get__(s)
            if s.c['gate']!='plain' or s.c.get('generalist'):raise ValueError('unexpected original CSE admission gate')
            s.run_cse4()
            z=read(root/'routes.json');routes=z['routes']
            programs={pid:s.progs[pid] for pid in set(routes.values())|{s.learner}}
        cap=s.spent;rounds=max((l.get('iteration',0) for l in lines(root/'search_log.jsonl')),default=0)
    else:
        base=conf(n,d);q=ids(n,d);pool=ScopedPool(base['pool'],q)
        by=defaultdict(list)
        ht=read(source(n,d)/'htypes.json')['types']
        for i in q:by[ht[pool.questions[i]['history']]].append(i)
        routes={};programs={};cap=0;rounds={}
        for j,group in enumerate(sorted(by)):
            disk();f=root/f'niche-{j}'
            s=Search(f,n,d,kind,by[group],group)
            s.run_evolvemem()
            x=read(f/'final.json');routes[group]=x['selected'];programs[x['selected']]=x['program']
            cap+=s.spent;rounds[group]=max((x.get('iteration',0) for x in lines(f/'search_log.jsonl')),default=0)
    if not programs:raise RuntimeError('empty frozen program roster')
    p0=mp.prog_id(mp.canon(mp.SEEDS['rag_hybrid']))
    programs.setdefault(p0,mp.canon(mp.SEEDS['rag_hybrid']))
    final={'kind':kind,'n':n,'draw':d,'p0':p0,'routes':routes,'programs':programs,'spent':cap,'cap':15*n,
           'rounds':rounds,'s_ids_sha':digest(C/f'{identifier(n,d)}-20261126.qids.json'),
           'ward_sha':digest(source(n,d)/'htypes.json'),'time':time.time()}
    if cap>15*n:raise ValueError('budget overrun')
    save(root/'frozen-S.json',final);return final


def r_known(needs):
    """Only archived R result files and exact (program, question) targets; no synthetic scores."""
    hit=defaultdict(dict)
    for pid,wanted in needs.items():
        files=list(X.glob(f'r-small-{pid}-*/per_question.jsonl'))+list(ROOT.glob('*/R-scores.json'))
        for f in files:
            rows=lines(f) if f.suffix=='.jsonl' else ({'id':k,'scores':v} for k,v in read(f)['scores'].items())
            for r in rows:
                if r['id']!=pid:continue
                for q,v in r['scores'].items():
                    if q not in wanted:continue
                    if q in hit[pid] and hit[pid][q]!=v:raise RuntimeError('conflicting archived R grades')
                    hit[pid][q]=v
    return hit


def final_R(root,final):
    disk()
    if (root/'R-scores.json').is_file():return
    if (root/'R-started.json').is_file():raise RuntimeError('R already admitted; no automatic duplicate evaluation')
    n,d=final['n'],final['draw'];roster=read(RPATH)
    if len(roster)!=1194 or len(set(roster))!=1194:raise ValueError('unexpected R roster')
    pool=ScopedPool(conf(n,d)['pool'],roster);ht=read(source(n,d)/'htypes.json')['types']
    route={q:final['routes'].get('all') or final['routes'].get(ht[pool.questions[q]['history']],final['p0']) for q in roster}
    need=defaultdict(list)
    for q,pid in route.items():need[pid].append(q)
    prior=r_known(need)
    save(root/'R-started.json',{'time':time.time(),'freeze_sha':digest(root/'frozen-S.json'),'route':route,
                             'needed':{p:len(v) for p,v in need.items()},'reused':sum(map(len,prior.values()))})
    disp=ms.Dispatcher();judge=ms.Judge()
    out={}
    for pid,rows in need.items():
        disk();out[pid]=dict(prior[pid]);miss=[q for q in rows if q not in out[pid]]
        if miss:
            ev=mp.ProgEvaluator(pool,miss);vals,_,_=ev.evaluate({pid:final['programs'][pid]},disp,judge)
            out[pid].update(vals.get(pid,{}))
            if set(out[pid])!=set(rows):raise RuntimeError(f'incomplete routed R for {pid}: {len(out[pid])}/{len(rows)}')
        save(root/f'R-published-{pid}.json',out[pid])
    if sum(map(len,out.values()))!=1194:raise ValueError('incomplete R')
    save(root/'R-scores.json',{'n':1194,'scores':out,'route':route,'freeze_sha':digest(root/'frozen-S.json')})


def preflight():
    disk()
    if tuple(ms.PORTS)!=PROXYPORTS:raise RuntimeError('not the three existing authorized endpoints')
    for n in FOLLOWUP_SIZES:
        for d in DRAWS:
            scope=ids(n,d);q=ScopedPool(conf(n,d)['pool'],scope)
            ht=read(source(n,d)/'htypes.json')['types']
            if len(scope)!=n or not q.histories<=ht.keys():raise ValueError('draw / Ward scope mismatch')
            ch=[r for r in lines(source(n,d)/'search_log.jsonl') if r.get('stage')=='screen']
            if not ch:raise ValueError('original CSE screening trace missing')
            print(identifier(n,d),n,len(q.histories),len(set(ht[h] for h in q.histories)),flush=True)
    base_no_admission()


def run():
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (ROOT/'queue-owner.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        for kind,n,d in JOBS:
            tag=f'{kind}-{identifier(n,d)}';root=ROOT/tag
            if (root/'complete.json').is_file():continue
            disk()
            try:
                if (root/'started.json').is_file():raise RuntimeError('existing incomplete search: retain it; no duplicate owner')
                save(root/'started.json',{'time':time.time(),'kind':kind,'n':n,'draw':d,'pid':os.getpid()})
                save(ROOT/'queue-state.json',{'phase':'search','tag':tag,'time':time.time(),'pid':os.getpid()})
                final=search_job(root,n,d,kind)
                save(ROOT/'queue-state.json',{'phase':'R','tag':tag,'time':time.time(),'pid':os.getpid()})
                final_R(root,final)
                save(root/'complete.json',{'tag':tag,'time':time.time(),'search_sha':digest(root/'frozen-S.json'),
                                           'r_sha':digest(root/'R-scores.json')})
            except Exception as exc:
                save(ROOT/'queue-state.json',{'phase':'R2_BLOCKED','tag':tag,'time':time.time(),'reason':str(exc)[:500]})
                raise
        save(ROOT/'queue-state.json',{'phase':'queue_completed','time':time.time(),'expected':len(JOBS)})

if __name__=='__main__':
    if sys.argv[1:]==['--preflight']:preflight()
    elif not sys.argv[1:]:run()
    else:raise SystemExit('unknown invocation')
