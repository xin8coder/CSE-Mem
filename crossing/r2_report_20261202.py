"""Publish only digest-bound R2 results. CPU-only, no experiment controls."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from r2_readouts_20261202 import A, ROOT, compute, lines, read
from r2_scope_20261202 import FOLLOWUPS, MAIN_SIZES, retained_queue_state

H=A/"claude_handoff"
P=A/"paper_v6_20261202"
TEMPLATE=Path("/home/cks/csemem_fig_redesign/paper_v4_20261114")
QUEUE_UNIT="csemem-paper-r2-queue-20261202.service"
BUILD=ROOT/"paper-build"
RESULTS=H/"RESULTS_R2_20261202.md"
PROGRESS=H/"PROGRESS_HOURLY.md"
CHANGED=H/"CHANGED_FILES_R2_20261202.txt"
STATUS=H/"STATUS.json"
Q=H/"QUESTIONS.md"
M=[("mstar-v3-S","M* + local reflection (60 fixed)"),
   ("mstar-v3-codex53-S","M* + GPT-5.3-Codex (60 fixed)"),
   ("mstar-v4-S349-codex53","M* + GPT-5.3-Codex (349 fixed)")]
EXPECTED=set(FOLLOWUPS)


def atomic(p,value):
    b=value.encode() if isinstance(value,str) else value
    if p.exists() and p.read_bytes()==b:return
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix="."+p.name+".")
    with os.fdopen(fd,"wb") as out:
        out.write(b);out.flush();os.fsync(out.fileno())
    os.chmod(tmp,0o644);os.replace(tmp,p)


def status(phase,**fields):
    old=read(STATUS,{})
    if "main_pages" in fields:
        old.pop("report_error",None)
    obj={**old,**fields,"phase":phase,"time":time.time()}
    atomic(STATUS,json.dumps(obj,ensure_ascii=False,indent=2)+"\n")


def note(p,s):
    atomic(p,p.read_text().rstrip()+"\n\n"+s+"\n")


def effect(r):
    lo,hi=r["ci95"]
    return f"{r['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def B_rows(x):
    for m,r in [(l,x["C"]["mstar"][k]) for k,l in M]+[
            ("PrisMem",x["C"]["prismem"])]:
        s=r.get("paired")
        if s:
            yield [m,str(s["n"]),s["status"],f"{s['score']:.2f}",f"{s['reference']:.2f}",f"{s['delta']:+.2f}"]
        else:
            yield [m,"--","no matched score","--","--","--"]


def C_rows(x,final_only):
    for k,l in M:
        r=x["C"]["mstar"][k];f=r["outcomes"]
        if k==M[-1][0] and not r["finished"] and final_only:continue
        yield [l,str(r["rounds"]),str(f.get("new",0)),str(f.get("duplicate",0)),str(f.get("invalid",0)),
               str(r["winner_changes"]),f"{r['seed']:.2f}",f"{r['best']:.2f}"]


def DE_rows(x):
    for r in x["DE"]:
        yield [r["method"],f"{r['n']}/d{r['draw']}",str(r["spent"]),f"{r['S']:.2f}",
               f"{r['vsCSE']['score']:.2f}",effect(r["vsCSE"]),effect(r["vsE"])]


def md(cols,rows):
    return "\n".join("| "+" | ".join(v)+" |" for v in [cols,["---"]*len(cols),*rows])+"\n"


def primary(x):
    native=[x["C"]["mstar"][k] for k,_ in M]+[x["C"]["prismem"]]
    scored=[z["paired"] for z in native if z.get("paired")]
    if not scored:
        return "No matched open-code comparison is ready."
    passes=sum(z["delta"]>0 for z in scored)
    provisional=sum(z["status"]=="in progress" for z in scored)
    progress=(f" ({provisional} still in progress)" if provisional else "")
    out=(f"On matched search questions, {passes} of {len(scored)} available open-code "
         f"programs{progress} surpass the strongest human design. ")
    if passes==0:
        budget_scope="in the programs evaluated so far" if provisional else "within these search budgets"
        out+=("Even on the questions available to search, these runs did not recover the "
              f"starting quality of the human-designed library {budget_scope}. We initialize with "
              "the library and use a library-only control to measure the additional value of evolution.")
    else:
        out+=("The matched searches do not support attributing a performance limit to the library.")
    return out


def b_main(x):
    pairs=[x["C"]["mstar"][k].get("paired") for k,_ in M]+[x["C"]["prismem"].get("paired")]
    if all(pairs) and all(r["delta"]<=0 for r in pairs):
        qualifier=("available " if any(r["status"]=="in progress" for r in pairs) else "")
        return (r"On matched S, none of the "+qualifier+"open-code programs surpasses the best human "
                r"design. This motivates library initialization; the library-only control separates its "
                r"contribution from evolution (Appendix~\ref{app:results}).")
    return r"Appendix~\ref{app:results} compares open-code search with the human library on matched S."


def fragility(x):
    p=x["C"]["prismem"];a=x["C"]["mstar"]["mstar-v3-S"];b=x["C"]["mstar"]["mstar-v3-codex53-S"]
    s=("The strict local M* attempt applied none of 12 patches in the first eight rounds and stopped "
       "on a ninth-round timeout. The completed round counts below refer to the separate fallback-enabled trials. "
       f"After fallback, M* improved by {a['best']-a['seed']:.2f} points on its fixed 60; its selected program "
       f"rescored {a['fullS_winner']:.2f} on all 378 vs. the strongest original seed at {a['fullS_seed']:.2f}. "
       f"The 60-question Codex trial generated ten new children, scoring {b['fullS_child_minmax'][0]:.2f}"
       f"–{b['fullS_child_minmax'][1]:.2f} on the 378, all below that seed. "
       f"PrisMem archived {p['invalid_diag_archives']} interrupted diagnosis checkpoints. "
       "After structured-output repair its first full candidate scored "
       f"{p['first_child_valid']:.2f} vs. P0 {p['seed_valid']:.2f} on its own 191-item validation panel. "
       "These protocol-specific failures establish fragility, not inability of local 27B models to self-evolve.")
    return s


BCOLS=["Open-code method","S items","Status","Program S","Best library S","Diff."]
CCOLS=["M* run","Rounds","New","Duplicate","Invalid","Best changes","Seed","Best"]
DCOLS=["Variant","S / draw","Cells","S","R","vs CSE (95% CI)","vs E (95% CI)"]


def markdown(state,x):
    p=x["C"]["prismem"];m=x["C"]["mstar"][M[-1][0]]
    return "\n".join([
        "# R2 — results",f"Queue receipt: **{state.get('phase')}**. {len(x['DE'])}/{len(EXPECTED)} full R2 receipts.",
        "\n## B — human library versus open-code search on S",primary(x),
        "Only repository-level M* and paper-space PrisMem enter B. The shared JSON-space "
              "EvolveMem adaptation is a separate controlled comparison. Each row reuses saved grades, "
              "with the same questions, local Reader checkpoint, original memspace grader and "
              "benchmark-balanced aggregation for both programs. Instructions and program structure can "
              "differ. A search-selected incumbent can have an optimistic S score. The two 60-question finalists "
              "were selected on a smaller panel then rescored on all 378 S questions; "
              "the larger-panel Codex run uses 349 fixed questions (no mixing rotation draws). PrisMem uses all 378 when complete, "
              "otherwise its fixed validation split. B does not use R or launch a new evaluation.\n",
        md(BCOLS,list(B_rows(x))),
        "\n## C — native-code reflection reliability",fragility(x), "",
        md(CCOLS,list(C_rows(x,False))),
        f"PrisMem: {p['rounds']} committed rounds, {p['committed']} fully evaluated; "
        f"extra-key diagnosis events {p['diagnosis_extra_keys']}; capability labels {p['labels']}; structured repairs {p['repairs']}.",
        "Native PrisMem R: "+(json.dumps({k:p["R"][k] for k in ("n","R","CSE","delta","ci95")},ensure_ascii=False)
                              if p["R"] else "not yet complete."),
        "M* R is not automatically started. No 60/349/191 panel is called an R score.",
        "\n## D/E — additional comparisons",
        "E: credit-half screened EvolveMem16; D1: target-only archive admission; D2: independent, "
        "budget-proportional per-niche EvolveMem. Costs include screening and exclude shared seeds. "
        "EvolveMem16 starts from one Hybrid RAG program in the 16-library mechanism space.\n",
        md(DCOLS,list(DE_rows(x))),
        "Paired R intervals condition on searches. R never selects a program; T was not evaluated. "
        "Sources: frozen plans and score rows in the original archive, native-run receipts, and the R2 S/R receipts."])+"\n"


def tex(s):
    return (s.replace("&",r"\&").replace("_",r"\_").replace("%",r"\%")
             .replace("*",r"$^\star$").replace("EvolveMem16",r"\evolveshared{}").replace("–","--"))


def table(cols,rows,form,caption,label):
    single=label=="tab:r2-spread"
    env="table" if single else "table*"
    if single:
        cols=["Size",r"\method{} $-$ \evolveshared{}",r"\method{} $-$ lib. routing"]
    return "\n".join([r"\begin{"+env+"}[htbp]" if single else r"\begin{table*}[tbp]",
        r"\centering\small",r"\PaperTableStyle",
        r"\resizebox{\columnwidth}{!}{%" if single else "",
        r"\begin{tabular}{"+form+"}",r"\toprule",
        r"\rowcolor{PaperHeader} "+" & ".join(r"\textbf{"+tex(c)+"}" for c in cols)+r" \\",r"\midrule",
        *(r"\rowcolor{RowSingle} "+" & ".join(map(tex,row))+r" \\" for row in rows),r"\bottomrule",
        r"\end{tabular}"+("}" if single else ""),r"\caption{"+caption+"}",r"\label{"+label+"}",r"\end{"+env+"}",""])


def latex_results(x):
    out=[r"\paragraph{Open-code search against the human library.} "+tex(primary(x)),
        table(BCOLS,list(B_rows(x)),"lrlrrr",
              "Free-program baselines and the strongest of 16 human designs, compared within the "
              "same S questions using the same reader checkpoint, grader and benchmark-balanced "
              "accuracy (\\%). Both 60-question finalists were rescored on all 378 questions after selection. "
              "The larger-panel Codex run uses 349 fixed questions. We use the whole panel for PrisMem when "
              "complete, otherwise its fixed validation split. In-progress rows contain a "
              "fully scored incumbent, not a frozen final result. This comparison makes no R claim.","tab:r2-library"),
        r"\paragraph{Local reflection.} "+tex(fragility(x)),
        table(CCOLS,list(C_rows(x,True)),"lrrrrrrr",
              "Recorded M$^\\star$ rounds with full-program fallback enabled. Seed and best are on "
              "each run's own selection panel, not directly comparable across runs.","tab:r2-native")]
    prs=x["C"]["prismem"]["R"]
    if prs:
        out.append(tex(f"On the once-scored R panel ({prs['n']} questions), native PrisMem reaches {prs['R']:.2f} "
                       f"versus {prs['CSE']:.2f} for CSE-Mem, delta {prs['delta']:+.2f} points "
                       f"(95% CI [{prs['ci95'][0]:+.2f}, {prs['ci95'][1]:+.2f}])."))
    spread=[]
    for n,w in x["R_dispersions"].items():
        if all(w.get(m,{}).get("draws")==3 for m in ("E","library")):
            spread.append([n,*[f"{w[k]['positive']}/3; {w[k]['sd']:.2f}" for k in ("E","library")]])
    if spread:
        out.append(table(["Size","CSE-Mem minus EvolveMem16","CSE-Mem minus library routing"],spread,"lrr",
                         "Number of positive draw-wise paired R differences and their sample SD in points. "
                         "This spread differs from the conditional history-bootstrap interval.","tab:r2-spread"))
    if x["DE"]:
        out.append(table(DCOLS,list(DE_rows(x)),"llrrrrr",
                         "Budgeted follow-ups. E adds the same credit-half screening; D1 changes only the "
                         "eligible admission niche; D2 evolves independent lineages with budgets proportional "
                         "to the number of search questions. All differences use the same draw.","tab:r2-paired"))
    if x.get("native_R_complete"):
        rows=[]
        for name,label in (("Mstar","M*"),("PrisMem","PrisMem"),("EvolveMem","EvolveMem (raw fragments)")):
            r=x["native_R_complete"][name]
            rows.append([label,"1194",f"{r['R']:.2f}",effect(r["vsP0"]),effect(r["vsCSE"])])
        out.append(table(["Native method","R items","R", "vs P0 (95% CI)", "vs CSE-Mem (95% CI)"],
            rows,"lrrcc", "Complete once-scored frozen programs on the common R; differences are in percentage points. "
            "EvolveMem uses the user-specified raw-fragment representation instead of generated facts. "
            "Its earlier structured-extraction run is not pooled with these results.","tab:native-final-r"))
    return "\n\n".join(out)+"\n"


def ablation_rows(x):
    out=[]
    methods={"D1":"AblTargetOnlyCells","D2":"AblIndependentCells","E":"AblHalfCreditCells"}
    def cell(delta,ci):
        lo,hi=ci
        name="AblSigDiff" if lo>0 or hi<0 else "AblDiff"
        return f"\\{name}{{{delta:+.2f}}}{{{lo:+.2f}}}{{{hi:+.2f}}}"
    for kind,name in methods.items():
        z=next((r for r in x["DE"] if (r["n"],r["draw"],r["method"])==(378,1,kind)),None)
        v=next((o for o in x["DE_pooled"] if (o["n"],o["method"],o["ref"],o["draws"])==
                (378,kind,"CSE",3)),None)
        cells=["--"]*4
        if z:
            r=z["vsCSE"]
            cells[:3]=[f"{z['S']:.1f}",f"{r['score']:.1f}",cell(r["delta"],r["ci95"])]
        if v:
            cells[3]=cell(v["mean"],v["ci95"])
        out.append(f"\\def\\{name}{{"+" & ".join(cells)+"}")
    return "\n".join(out)+"\n"


def pdf(x):
    BUILD.mkdir(exist_ok=True)
    if shutil.disk_usage("/").free<50*(1<<30):raise RuntimeError("root below 50 GiB")
    for f in ("acl.sty","acl_natbib.bst","stfloats.sty"):
        if not (BUILD/f).exists():shutil.copy2(TEMPLATE/f,BUILD/f)
    atomic(P/"tables/v8/r2_diagnostics.tex",latex_results(x))
    atomic(P/"sections/r2_b_summary.tex",b_main(x)+"\n")
    atomic(P/"tables/v8/r2_ablation378_rows.tex",ablation_rows(x))
    ee=[v for v in x["DE_pooled"] if v["method"]=="E" and v["ref"]=="E" and v["draws"]==3]
    caption=""
    if ee:
        caption=r"Adding credit-half screening changes \evolveshared{} on R by "
        caption+=" and ".join(f"{r['mean']:+.1f} points at {r['n']}" for r in ee)+"."
    cells=["\\def\\RtwoECompare{"+caption+"}"]
    for r in x["DE"]:
        if r["method"]=="E":
            cells.append("\\expandafter\\def\\csname RtwoCell"+str(r["n"])+"d"+str(r["draw"])+
                         "\\endcsname{"+f"{r['vsE']['score']:.1f}"+"}")
    atomic(P/"tables/v8/r2_e_cells.tex","\n".join(cells)+"\n")
    env={**os.environ,"PATH":"/home/cks/bin:"+os.environ.get("PATH",os.defpath),
         "TEXINPUTS":f".:{BUILD}:","BSTINPUTS":f".:{BUILD}:"}
    proc=subprocess.run(["/home/cks/bin/latexmk","-g","-pdf","-interaction=nonstopmode","-halt-on-error",
                         f"-outdir={BUILD}","./main_acl.tex"],cwd=P,env=env,capture_output=True,timeout=180)
    atomic(BUILD/"latexmk.log",proc.stdout+b"\n"+proc.stderr)
    if proc.returncode:raise RuntimeError(f"latexmk failed; see {BUILD/'latexmk.log'}")
    aux=(BUILD/"main_acl.aux").read_text()
    body=re.search(r"\\newlabel\{end:main\}\{\{[^}]+\}\{(\d+)\}",aux)
    if not body or not 1<=int(body[1])<=8:raise RuntimeError("main text exceeds 8 pages or marker missing")
    log=(BUILD/"main_acl.log").read_text(errors="replace")
    if re.search(r"There were undefined references|Citation .* undefined|Reference .* undefined",log):
        raise RuntimeError("undefined references or citations; official PDF not replaced")
    seen=set()
    def expand(source):
        def include(match):
            file=P/(match[1]+("" if match[1].endswith(".tex") else ".tex"))
            if file in seen or not file.is_file():return ""
            seen.add(file)
            return expand(file.read_text())
        return re.sub(r"\\input\{([^}]+)\}",include,source)
    main=(P/"main_acl.tex").read_text().split(r"\label{end:main}",1)[0]
    expanded=expand(main)
    floats={}
    for match in re.finditer(r"\\begin\{(?P<env>figure\*?|table\*?)\}.*?\\end\{(?P=env)\}",expanded,re.S):
        for label in re.findall(r"\\label\{([^}]+)\}",match[0]):
            page=re.search(r"\\newlabel\{"+re.escape(label)+r"\}\{\{[^}]*\}\{(\d+)\}",aux)
            if not page or not 1<=int(page[1])<=8:
                raise RuntimeError("main figure/table outside pages 1--8: "+label)
            floats[label]=int(page[1])
    atomic(BUILD/"main-float-pages.json",json.dumps(floats,sort_keys=True,indent=2)+"\n")
    out=(BUILD/"main_acl.pdf").read_bytes()
    if not out.startswith(b"%PDF-"):raise RuntimeError("not a PDF")
    atomic(P/"main_acl.pdf",out);return int(body[1])


def changes():
    out=["main_acl.tex","main_acl.pdf","references.bib","tools/r2_figures.py"]
    for d,fs in [("sections",("abstract","algorithm_appendix","conclusion","diagnosis","diagnosis_appendix",
                    "experiments","limitations","method","overview_figure","prompts_appendix","results_appendix",
                    "protocol_appendix","search_space_appendix","statements","teaser","traces_appendix","types_appendix",
                    "r2_b_summary")),
                ("tables/v8",("ablation378","ladder","main378","small","types","r2_diagnostics","r2_ablation378_rows","r2_e_cells"))]:
        out.extend(f"{d}/{f}.tex" for f in fs if (P/d/(f+".tex")).exists())
    out.extend(f"figures/v6/{f}_r2.pdf" for f in ("fig1_teaser","fig2_framework","fig_coverage"))
    out.extend(("tools/build_scope_84_378.py", "figures/v6/fig1_teaser_84_378.pdf", "figures/v6/fig_evolution_84_378.pdf",
                "figures/v6/fig3_diag_84_378.pdf"))
    retained=set(CHANGED.read_text().splitlines()) if CHANGED.is_file() else set()
    retained.update(f"{P.name}/{f}" for f in out)
    retained.add(f"{P.name}/sections/introduction.tex")
    retained={f for f in retained if not any(x in f for x in ('fig1_teaser_r3_umss','fig2_framework_r3_umss'))}
    atomic(CHANGED,"".join(f+"\n" for f in sorted(retained)))


def progress(state,x,missing):
    phase=state.get("phase")
    root=ROOT/state.get("tag","")
    if phase=="search":
        sub=sorted(root.glob("niche-*"))
        src=sub[-1] if sub else root
        records=list(lines(src/"search_log.jsonl"));log=list(lines(src/"budget.jsonl"))
        count,rounds=(log[-1]["subtotal"] if log else 0),max((r.get("iteration",0) for r in records),default=0)
        text=f"{state.get('tag')} S: last logged round {rounds}, {count} budgeted positions admitted in the current scope."
    elif phase=="R":
        n=sum(len(read(f,{})) for f in root.glob("R-published-*.json"))
        text=f"{state.get('tag')} frozen; {n}/1194 routed R scores published."
    else:text=f"Queue: {phase}."
    m=x["C"]["mstar"][M[-1][0]];p=x["C"]["prismem"]
    stamp=datetime.now().astimezone().isoformat(timespec="seconds")
    note(PROGRESS,f"## R2 — {stamp}\n\n{text} {len(x['DE'])}/{len(EXPECTED)} complete R2 systems. "
         f"M* v4 round {m['rounds']}, fixed-349 best {m['best']:.2f}%; PrisMem {p['rounds']} rounds, "
         f"R {'complete' if p['R'] else 'not complete'}. Pending: {', '.join(missing) or 'none'}.")


def refresh(build=False):
    state=read(ROOT/"queue-state.json",{})
    if state.get("phase") in ("search","R"):
        exe=subprocess.run(["systemctl","--user","show",QUEUE_UNIT,"--property=ActiveState","--value"],
                           capture_output=True,text=True,timeout=10)
        if exe.returncode==0 and exe.stdout.strip() in ("failed","inactive"):
            state={**state,"phase":"R2_BLOCKED","reason":"ordered queue exited without a complete receipt"}
    x=compute(queue=True)
    key={(r["method"],r["n"],r["draw"]) for r in x["DE"]}
    state=retained_queue_state(state,key)
    atomic(ROOT/"readouts.json",json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    msg=markdown(state,x);atomic(RESULTS,msg)
    m=x["C"]["mstar"][M[-1][0]];p=x["C"]["prismem"]
    missing=[]
    if key!=EXPECTED or state.get("phase")!="queue_completed":missing.append("R2 paired R")
    if not m["finished"] or not m["paired"]:missing.append("M* v4 frozen S")
    if not p["finished"] or not p.get("paired") or p["paired"]["status"]!="selected":
        missing.append("PrisMem frozen S")
    progress(state,x,missing)
    if state.get("phase")=="R2_BLOCKED":
        reason=f"{state.get('tag')}: {state.get('reason')}"
        note(Q,f"## R2 queue exception\n\n{reason}")
        atomic(RESULTS,msg+f"\nR2_BLOCKED: {reason}\n")
        status("R2_BLOCKED",reason=reason,completed=len(key))
        return True
    if ("PrisMem frozen S" in missing and not any(k[:2]=="R2" for k in missing)
            and (p.get("terminal") or {}).get("status")=="REPRO_BLOCKED"):
        reason="PrisMem: "+str(p["terminal"].get("reason","native run exited"))
        note(Q,f"## R2 outstanding native result\n\n{reason}")
        atomic(RESULTS,msg+f"\nR2_BLOCKED: {reason}\n")
        status("R2_BLOCKED",reason=reason,completed=len(key))
        return True
    if build or not missing:
        pages=pdf(x);changes()
        status("R2_RUNNING" if missing else "R2_DONE",completed=len(key),expected=len(EXPECTED),
               main_sizes=MAIN_SIZES,main_pages=pages,pending=missing)
        if not missing:atomic(RESULTS,msg+"\nR2_DONE\n");return True
    return False


def run():
    with (ROOT/"report-owner.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--once" in sys.argv:refresh(build=True);return
        scope_changed=tuple(read(STATUS,{}).get("main_sizes", ()))!=MAIN_SIZES
        while True:
            state=read(ROOT/"queue-state.json",{})
            p=ROOT/"readouts.json"
            t=p.stat().st_mtime if p.exists() else 0
            due=time.time()-t>=3600 or (state.get("phase") in ("R2_BLOCKED","queue_completed") and state.get("time",0)>t)
            if due or scope_changed:
                try:
                    if refresh(build=scope_changed):return
                    scope_changed=False
                except Exception as exc:
                    status("R2_RUNNING",report_error=str(exc)[:300])
                    print("R2 report:",type(exc).__name__,exc,flush=True)
                    time.sleep(60)
            time.sleep(30)


if __name__=="__main__":
    run()
