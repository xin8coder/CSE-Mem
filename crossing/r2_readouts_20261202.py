"""CPU report of complete, frozen S/R records. No inference or T admission."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_scope_20261202 import DRAWS, FOLLOWUP_SIZES, MAIN_SIZES

A = Path("/home/cks/csemem_aec")
X = Path("/mnt/data2/cks/csemem-memspace-experiments")
ROOT = Path("/mnt/data2/cks/csemem-paper-r2-20261202")
CFG = A / "configs/memspace"
REPRO = Path("/home/cks/mstar_repro_20261201")
P0 = "p502e46ee3a1"
N = MAIN_SIZES
sys.path.insert(0, str(REPRO))
from u378_adapter import selected_rows


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def lines(path):
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line, strict=False)


def collect(path, qids):
    data = defaultdict(dict)
    for row in lines(path):
        data[row["id"]].update((q, v) for q, v in row["scores"].items() if q in qids)
    return data


def idmap():
    return {(n,d): read(CFG / f"u{n}-d{d}-20261126.qids.json") for n in N for d in DRAWS}


def weight_matrix(ids, meta, target=(), replicates=2000):
    """Bench-balanced estimates, optionally with within-benchmark type post-strata."""
    qix = defaultdict(lambda: defaultdict(list))
    grouped = defaultdict(lambda: defaultdict(list))
    w = defaultdict(Counter)
    for i,q in enumerate(ids):
        row = meta[q]
        b = row["bench"]
        qix[b][row["type"] if target else "all"].append(i)
        grouped[b][str(row.get("cluster", row["history"]))].append(i)
    for q in target or ids:
        row = meta[q]
        w[row["bench"]][row["type"] if target else "all"] += 1
    rng = np.random.default_rng(0)
    mm = np.zeros((replicates + 1, len(ids)))
    for b in sorted(grouped):
        groups = np.array(sorted(grouped[b]))
        picks = rng.multinomial(len(groups), np.repeat(1/len(groups),len(groups)), size=replicates)
        ct = np.ones_like(mm)
        for j,key in enumerate(groups):
            ct[1:, grouped[b][key]] = picks[:,j,None]
        den = np.zeros(len(mm))
        for t, ix in qix[b].items():
            n = ct[:,ix].sum(axis=1)
            valid = n > 0
            wt = w[b][t]
            mm[:,ix] = wt * ct[:,ix] / np.maximum(n,1)[:,None]
            den += valid*wt
        bx = sorted(i for ix in qix[b].values() for i in ix)
        mm[:,bx] /= (np.maximum(den,1)*len(grouped))[:,None]
    if not np.allclose(mm.sum(axis=1),1):
        raise ValueError("bootstrap sample absent from target strata")
    return mm*100


def pair(W, ids, a, b):
    if any(q not in a or q not in b for q in ids):
        return None
    av = np.array([a[q] for q in ids])
    bv = np.array([b[q] for q in ids])
    gap = W @ (av-bv)
    return {"n":len(ids), "score":float(W[0]@av), "reference":float(W[0]@bv),
            "delta":float(gap[0]),"se":float(np.std(gap[1:],ddof=1)),
            "ci95":np.percentile(gap[1:],[2.5,97.5]).tolist()}


def original(n,d,kind):
    return X / f"mpsearch-{kind}-u{n}-d{d}-20261118-v1"


def plan(n,d,kind):
    code = {"E":"ev","CSE":"cse","library":"lo"}[kind]
    obj = read(A / f"crossing/r_small/u{n}d{d}{code}/plan.json")
    return next(v for k,v in obj.items() if not k.startswith("_"))


def rroute(n,d,kind,r,meta):
    p = plan(n,d,kind)
    if p["kind"] == "single":
        route = dict.fromkeys(r,p["program"])
    else:
        ht = read(original(n,d,"cse4plain")/"htypes.json")["types"]
        route = {q:p["routes"].get(ht[meta[q]["history"]],P0) for q in r}
    return route


def reference_archive(rosters):
    """Original v8 precedence, with only exact R question score pairs parsed.

    Some reported R scores were reused from an older S split. Deserializing
    entire pool files is not necessary to recover those archived grade pairs.
    """
    need=defaultdict(set)
    for route in rosters.values():
        for q,p in route.items():
            need[p].add(q)
    rr=re.compile(rb'"([0-9a-f]{24})"\s*:\s*(0(?:\.\d+)?|1(?:\.0+)?)(?=\s*[,}])')
    start=re.compile(rb'^\{\s*"id":\s*"(p[0-9a-f]{11})",\s*"scores":\s*\{')
    keep=lambda n: n.startswith(("mpsearch-","r-small-","memprog-seeds-","routed-evolved-v5R-",
                                  "baseline-finals-","formal-R-","cse-finals-")) or n=="cse4v2-consistency-v4new-20261115-v1"
    acc=defaultdict(dict)
    for d in sorted(x for x in X.iterdir() if keep(x.name)):
        f=d/"per_question.jsonl"
        if f.is_file():
            with f.open("rb") as h:
                for line in h:
                    m=start.match(line)
                    if not m or not line.endswith(b"\n"):
                        continue
                    pid=m[1].decode("ascii")
                    if pid not in need:
                        continue
                    allowed=need[pid]
                    for hit in rr.finditer(line,m.end()):
                        q=hit[1].decode("ascii")
                        if q in allowed:
                            acc[pid][q]=float(hit[2])
    return {k:{q:acc[p][q] for q,p in z.items() if q in acc[p]} for k,z in rosters.items()}


def library(n,d,qs):
    p = original(n,d,"cse4plain")
    roster = {x["id"] for x in lines(p/"designs.jsonl") if x["origin"]=="library"}
    if len(roster)!=16:
        raise ValueError(f"unexpected library roster at {n}/{d}: {len(roster)}")
    data = collect(p/"per_question.jsonl",set(qs))
    if any(set(data[pid])!=set(qs) for pid in roster):
        raise ValueError(f"incomplete archived library at {n}/{d}")
    return {p:data[p] for p in roster}


def verify_native_grade(grade, value):
    source=grade.get("source") if grade else None
    if (source not in ("original-local","original-judge") or grade.get("score")!=value
            or bool(grade.get("keys"))!=(source=="original-judge")):
        raise ValueError("saved native score does not have original memspace grade provenance")


def pris_cells(folder, wanted):
    values={}
    for f in (folder/"evaluations").glob("*.json"):
        for q,v in read(f).items():
            if q not in wanted:
                continue
            value=float(v["score"])
            verify_native_grade(v["grade"],value)
            if q in values and values[q]!=value:
                raise RuntimeError("conflicting PrisMem grades for a single program")
            values[q]=value
    return values


def native_evidence(library_data, s, meta):
    home = REPRO / "execution-v1"
    full = read(home / "mstar-fullS-rescore-claude-20261202.json", {})
    seeds = ["0d466b24dad30a23","84ac54fb743b1517","b51bed57fd695ec6"]
    rows = {}
    for name in ("mstar-v3-S","mstar-v3-codex53-S","mstar-v4-S349-codex53"):
        root = home/name
        curve = read(root/"curve.json",[])
        if not curve:
            continue
        hist = [x for x in curve if x["iteration"]>0]
        complete = [x for x in hist if x["proposal"]=="new" and x.get("child_hash")]
        full_children = [100*full[x["child_hash"]]["fullS"] for x in complete if x["child_hash"] in full]
        full_seed = max(100*full[k]["fullS"] for k in seeds if k in full)
        changes = sum(x["best_hash"]!=y["best_hash"] for x,y in zip(curve[1:],curve))
        winner = curve[-1]["best_hash"]
        row = {"rounds":len(hist),"outcomes":dict(Counter(x["proposal"] for x in hist)),
               "formats":dict(Counter(x.get("proposal_format") or "none" for x in hist)),
               "winner":winner,"winner_changes":changes, "fullS_seed":full_seed,
               "fullS_child_minmax":[min(full_children),max(full_children)] if full_children else None,
               "fullS_winner":100*full[winner]["fullS"] if winner in full and name!="mstar-v4-S349-codex53" else None,
               "seed":100*next(v for k,v in curve[0].items() if k.startswith("best_static_")),
               "best":100*next(v for k,v in curve[-1].items() if k.startswith("best_static_")),
               "finished":(root/"finished.json").is_file(),
               "paired":None}
        # v4 has complete fixed-349 scores per program. Ignore unpaired rotating
        # questions, even where shared banks happen to expose extra scores.
        final = read(root/"finished.json")
        v4=name=="mstar-v4-S349-codex53"
        if final and v4 and final["best_hash"]!=winner:
            raise ValueError("v4 S winner does not match the final receipt")
        program_root = root if v4 else home/"mstar-v3-codex53-S"
        if not v4 or (program_root/"programs"/winner/"complete.json").is_file():
            prog_path = program_root/"programs"/winner
            panel = read(prog_path/"complete.json")["static_ids"] if v4 else list(s)
            if (len(panel)!=(349 if v4 else 378) or len(set(panel))!=len(panel)
                    or not set(panel)<=set(s) or (v4 and panel!=read(root/"split.json")["static"])):
                raise ValueError("unexpected native fixed S panel")
            scope_by_group = defaultdict(set)
            full_by_group = defaultdict(set)
            for q in s:
                m=meta[q]
                g=(m["bench"],m["history"],m["cutoff"])
                full_by_group[g].add(q)
                if q in panel:
                    scope_by_group[g].add(q)
            bank, conflicts = {}, set()
            for f in (prog_path/"banks").glob("*.json"):
                x=read(f)
                g=tuple(x["group"])
                # The legacy full-S rescore stored full group artifacts
                # alongside static/rotation artifacts. Never substitute a
                # partial group; ensure any repeats agree before comparing.
                scores=x["scores"]
                if (g not in scope_by_group or not scope_by_group[g]<=scores.keys() or
                    (not v4 and scores.keys()!=full_by_group[g])):
                    continue
                for q in scope_by_group[g]:
                    if q in x["grades"]:
                        verify_native_grade(x["grades"][q],scores[q])
                    elif q not in x["penalties"] or scores[q]!=0:
                        raise ValueError("native M* score has neither a judge receipt nor an explicit penalty")
                    if q in bank and bank[q]!=scores[q]:
                        conflicts.add(q)
                    bank[q]=scores[q]
            for q in conflicts:
                del bank[q]
            row["pairing_coverage"]=len(bank)
            target_score=row["best"] if v4 else row["fullS_winner"]
            if len(bank)==len(panel) and abs(np.mean(list(bank.values()))*100-target_score)>1e-6:
                row["pairing_mismatch"]=True
                bank={}
            W=weight_matrix(panel,meta)
            lib=max(sorted(library_data),key=lambda p:W[0]@np.array([library_data[p][q] for q in panel]))
            row["paired"]=pair(W,panel,bank,library_data[lib])
            if row["paired"]:
                row["paired"].update(library=lib, program=winner,
                                     status="in progress" if v4 and not final else "selected")
        if final and name=="mstar-v4-S349-codex53":
            row["evals"]=final["evaluations_new"]
        rows[name]=row
    root=REPRO/"execution-prismem-faithful-20261202-v2"
    cp = read(root/"S/checkpoint.json",[])
    repairs=defaultdict(Counter)
    for x in lines(root/"S/structured-repairs.jsonl"):
        repairs[x["role"]][x["kind"]]+=1
    end = read(root/"S/finished.json")
    best = read(root/"frozen.json")
    prs={"rounds":len(cp),"committed":sum(x.get("outcome")=="evaluated" for x in cp),
         "seed_valid":100*float(cp[0]["parent_valid"]) if cp else None,
         "first_child_valid":100*float(cp[0]["child_valid"]) if cp and cp[0].get("child_valid") is not None else None,
         "invalid_diag_archives":len(list((root/"S").glob("checkpoint.invalid-diag*.json"))),
         "diagnosis_extra_keys":sum(1 for _ in lines(root/"S/diagnosis-extra-keys.jsonl")),
         "labels":dict(Counter(x["kind"] for x in lines(root/"S/label-repairs.jsonl"))),
         "repairs":{k:dict(v) for k,v in repairs.items()},
         "finished":bool(end),"R":read(root/"R/finished.json"),"terminal":read(root/"terminal.json")}
    if cp:
        split=read(root/"split.json")
        train,valid=split["train"],split["valid"]
        if (len(train)!=187 or len(valid)!=191 or len(set(train+valid))!=378 or set(train+valid)!=set(s)):
            raise ValueError("unexpected PrisMem search roster")
        winner=None
        values={}
        if end and best and best["source_sha"]==end["source_sha"]:
            winner=end["source_sha"]
            values=pris_cells(root/"S/programs"/winner,set(s))
            if not set(valid)<=values.keys() or abs(np.mean([values[q] for q in valid])-end["validation"])>1e-9:
                raise ValueError("completed PrisMem replay does not reproduce its frozen S_valid")
        elif not end:
            # The active checkpoint has tags but no source SHA. Recover the
            # committed incumbent only if both saved scores uniquely identify it
            # among fully scored source artifacts; status stays in progress.
            k=cp[-1]["best"]
            x=next((x for x in reversed(cp) if x.get("child")==k and x.get("outcome")=="evaluated"),None)
            if x and x.get("child_train") is not None and x.get("child_valid") is not None:
                hits=[]
                for f in sorted((root/"S/programs").iterdir()):
                    z=pris_cells(f,set(s))
                    if (set(z)==set(s) and abs(np.mean([z[q] for q in train])-x["child_train"])<1e-9
                            and abs(np.mean([z[q] for q in valid])-x["child_valid"])<1e-9):
                        hits.append((f.name,z))
                if len(hits)==1:
                    winner,values=hits[0]
        panel=s
        if len(values)<len(s):
            panel=valid
        if winner:
            W=weight_matrix(panel,meta)
            lib=max(sorted(library_data),key=lambda p:W[0]@np.array([library_data[p][q] for q in panel]))
            prs["paired"]=pair(W,panel,values,library_data[lib])
            if prs["paired"]:
                prs["paired"].update(library=lib,program=winner,status="selected" if end else "in progress")
        if end:
            prs.update(valid=100*end["validation"], grade_count=end["graded_program_question_pairs"],
                       formats=end["proposal_formats"],checks=end["candidate_checks"])
    return {"mstar":rows,"prismem":prs}


def compute(queue=False):
    ids=idmap()
    r=read(CFG/"v8-R-20261126.qids.json") if queue else []
    sv=read(CFG/"v8-S-20261126.qids.json")
    meta=selected_rows(A/"pool-v3-20261119/questions.json", sorted(set(sv+r)),keyed=False)
    s=ids[378,1]
    result={"C":native_evidence(library(378,1,s),s,meta),"DE":[]}
    if queue:
        W=weight_matrix(r,meta,sv)
        ref=reference_archive({(n,d,k):rroute(n,d,k,r,meta) for n,d in ids for k in ("E","CSE","library")})
        pooled=defaultdict(list)
        result["R_dispersions"]={}
        for n in N:
            P=defaultdict(list)
            for d in (1,2,3):
                cse=ref[n,d,"CSE"]
                for k in ("E","library"):
                    a=ref[n,d,k]
                    v=pair(W,r,cse,a)
                    if v is not None:
                        P[k].append(v["delta"])
            result["R_dispersions"][str(n)]={k:{"draws":len(v),"deltas":v,"positive":sum(x>0 for x in v),
                                              "sd":float(np.std(v,ddof=1)) if len(v)>1 else None}
                                             for k,v in P.items()}
        for n in FOLLOWUP_SIZES:
            for d in (1,2,3):
                roots={k:ROOT/f"{k}-u{n}-d{d}" for k in ("E","D1","D2")}
                available={k:p for k,p in roots.items() if (p/"complete.json").is_file()}
                if not available:
                    continue
                orig={k:ref[n,d,k] for k in ("CSE","E","library")}
                for k,p in available.items():
                    f=read(p/"frozen-S.json")
                    a=read(p/"R-scores.json")
                    verified=read(p/"complete.json")
                    if (a["freeze_sha"]!=verified["search_sha"] or
                        a["freeze_sha"]!=hashlib.sha256((p/"frozen-S.json").read_bytes()).hexdigest() or
                        verified["r_sha"]!=hashlib.sha256((p/"R-scores.json").read_bytes()).hexdigest() or
                        set(a["route"])!=set(r)):
                        raise RuntimeError(f"unbound R score {p}")
                    vec={q:a["scores"][pid][q] for q,pid in a["route"].items()}
                    s=ids[n,d]
                    ht=read(original(n,d,"cse4plain")/"htypes.json")["types"]
                    counts=defaultdict(dict)
                    for sf in ([p/"per_question.jsonl"] if k!="D2" else sorted(p.glob("niche-*/per_question.jsonl"))):
                        for pid,values in collect(sf,set(s)).items():
                            counts[pid].update(values)
                    sr={q:f["routes"].get("all") or f["routes"].get(ht[meta[q]["history"]],f["p0"]) for q in s}
                    svs={q:counts[pid][q] for q,pid in sr.items() if q in counts[pid]}
                    if len(svs)!=len(s):
                        raise ValueError(f"incomplete frozen search score for {p}")
                    sw=weight_matrix(s,meta,replicates=0)[0]
                    row={"method":k,"n":n,"draw":d,"spent":f["spent"],"rounds":f["rounds"],
                         "S":float(sw@np.array([svs[q] for q in s])),
                         "vsCSE":pair(W,r,vec,orig["CSE"]),"vsE":pair(W,r,vec,orig["E"]),
                         "vsLibrary":pair(W,r,vec,orig["library"])}
                    if any(row[field] is None for field in ("vsCSE","vsE","vsLibrary")):
                        raise ValueError(f"incomplete archived R comparator for {p}")
                    result["DE"].append(row)
                    for name in ("CSE","E","library"):
                        dif=np.array([vec[q]-orig[name][q] for q in r])
                        pooled[n,k,name].append(W@dif)
        result["DE_pooled"]=[]
        for (n,k,name),arrays in sorted(pooled.items()):
            diff=np.mean(arrays,axis=0)
            pts=[float(x[0]) for x in arrays]
            result["DE_pooled"].append({"n":n,"method":k,"ref":name,"draws":len(pts),
                                        "mean":float(diff[0]),"ci95":np.percentile(diff[1:],[2.5,97.5]).tolist(),
                                        "draw_deltas":pts})
    return result


if __name__=="__main__":
    print(json.dumps(compute(queue="--queue" in sys.argv),indent=1,allow_nan=False))
