"""Paired token-budget analysis for the 76 new identities. No GPU imports in plan/report."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS
import zipfile

import pilot
import auto_pilot as auto
import thinking_pilot as tp
import notation_audit as audit
import export_dataset
import extension

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CAPS = (4096, 8192, 16384, 32768)
N = 2
IDS = list(range(25,101))
SPECFILE = ROOT/"baseline_config.json"
LOG = ROOT/"baseline_attempts.jsonl"
OLDHASH = "0eb6e7fa2a6e1327d3a8fade3c7d8d2c7fd0515aaf9028fd6aa5ed180edcf3eb"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p,text):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(text,encoding="utf-8",newline="\n")
    tmp.replace(p)


def savecsv(name,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(OUT/name,s.getvalue())


def check(condition,msg):
    if not condition:
        raise ValueError(msg)


def setup():
    pilot.selftest()
    cfg=read(SPECFILE)
    protocol=cfg["protocol"]
    spec=protocol["baseline_spec"]
    check(auto.digest(LOG)==OLDHASH,"Different 8192 baseline")
    check(auto.digest(extension.FILE)==protocol["dataset"],"Different dataset")
    for field,name in [("checker","pilot"),("runner","auto_pilot"),("script","thinking_pilot")]:
        check(auto.digest(ROOT/(name+".py"))==spec[field],"Changed "+name)
    items=read(extension.FILE)
    extension.validate(items)
    pilot.ITEMS.extend((r["rule"],r["lhs"],r["rhs"],r["steps"],r["pair_id"]-1) for r in items)
    base=auto.read_log(LOG,dict(ids=IDS,k=1))
    plan=list(base)
    check(len(plan)==228,"Missing baseline rows")
    for (i,a,n),r in base.items():
        check(r["seed"]==spec["seed"]+3*i+("ROUTE","P","D").index(a),"Seed mismatch")
    digest=hashlib.sha256(auto.dump([(k,base[k]["messages"],base[k]["seed"]) for k in plan]).encode()).hexdigest()
    check(digest==protocol["plan_sha256"],"Different prompts or seeds")
    def selected(k):
        i,a,_=k
        truth="P" if pilot.ITEMS[i-1][3] else "D"
        return a==truth and base[k]["finish"]=="length"
    first=[k for k in plan if selected(k)]
    check(Counter(k[1] for k in first)=={"P":29,"D":7},"Unexpected cohort")
    check(all(base[k]["output_tokens"]==8192 and not base[k]["closed"] for k in first),"Bad baseline cap")
    # Requests are copied verbatim. The label determines cohort membership only.
    order=first+[k for k in plan if k not in first]
    return base,order


def protocol():
    return dict(baseline=OLDHASH,caps=list(CAPS),batch=N,
                files={f.name:auto.digest(f) for f in sorted(ROOT.glob("*.py")) if not f.name.startswith("test")},
                dataset=auto.digest(extension.FILE),config=auto.digest(SPECFILE))


def load(base,order):
    cfg=OUT/"config.json"
    log=OUT/"attempts.jsonl"
    if cfg.exists():
        check(read(cfg)["protocol"]==protocol(),"Changed code or protocol. Keep the previous results separate.")
    rows={}
    if not log.exists():
        return rows
    check(cfg.exists(),"Missing run config")
    for j,line in enumerate(log.read_text(encoding="utf-8").splitlines()):
        k=order[j]
        r=json.loads(line)
        check(r["key"]==list(k) and r["seed"]==base[k]["seed"] and r["messages"]==base[k]["messages"],
              f"Unexpected request {j+1}")
        check(r["input_tokens"]>0 and 0<r["total"]<=max(CAPS),"Invalid usage")
        for cap in CAPS:
            v=r["views"][str(cap)]
            check(v["output_tokens"]==min(cap,r["total"]),"Wrong prefix length")
            check(v["closed"] or not v["raw"],"Answer without closing marker")
            check(all(v[a]==b for a,b in auto.grade(k,v["raw"]).items()),"Invalid regrade")
            check(v["finish"]==("length" if r["total"]>cap else r["finish"]),"Bad finish reason")
        rows[k]=r
    return rows


def score_request(k,baseline,request,tok):
    answer=request.outputs[0]
    ids=list(answer.token_ids)
    check(len(ids)<=max(CAPS) and answer.finish_reason in ("stop","length"),"Unexpected vLLM finish")
    views={}
    for cap in CAPS:
        prefix=ids[:cap]
        finish="length" if len(ids)>cap else answer.finish_reason
        # Never evaluate provisional JSON in the reasoning portion.
        end=len(prefix)-prefix[::-1].index(tp.END) if tp.END in prefix else None
        raw=tok.decode(prefix[end:],skip_special_tokens=True).strip() if end is not None else ""
        views[str(cap)]=dict(raw=raw,output_tokens=len(prefix),finish=finish,closed=end is not None,
                             tokens_through_end=end,**auto.grade(k,raw))
    return dict(key=list(k),seed=baseline["seed"],messages=baseline["messages"],
                total=len(ids),input_tokens=len(request.prompt_token_ids),
                finish=answer.finish_reason,views=views)


def engine():
    saved=read(SPECFILE)
    spec=dict(saved["protocol"]["baseline_spec"],limit=max(CAPS))
    weights=tp.check_weights()
    sizes=lambda m:{k:v[0] for k,v in m.items()}
    check(sizes(weights)==sizes(saved["environment"]["weights"]),"Model files differ in size or name")
    check(str(tp.MODEL)==spec["model"],"Different model directory")
    tp.BATCH=N
    llm,tok,env=tp.make_engine(spec)
    env["weights"]=sizes(weights)
    from vllm import SamplingParams
    def generate(batch,base):
        msgs=[base[k]["messages"] for k in batch]
        check(all(len(tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True))<=1024 for m in msgs),
              "Prompt too long")
        params=[SamplingParams(**spec["sampling"],max_tokens=max(CAPS),seed=base[k]["seed"]) for k in batch]
        out=llm.chat(msgs,sampling_params=params,use_tqdm=False)
        return [score_request(k,base[k],req,tok) for k,req in zip(batch,out,strict=True)]
    return env,generate


def collect(base,order,rows,target,batches):
    if len(rows)>=target:
        print("Requested scope already complete.")
        return
    env,generate=engine()
    cfg=OUT/"config.json"
    config=dict(protocol=protocol(),environment=env,max_model_len=max(CAPS)+1024,
                original_spec=read(SPECFILE)["protocol"]["baseline_spec"])
    if cfg.exists():
        check(read(cfg)==config,"Run environment changed")
    else:
        write(cfg,auto.dump(config)+"\n")
    count=0
    while len(rows)<target:
        batch=order[len(rows):min(target,len(rows)+N)]
        print("Starting",[(i,a) for i,a,_ in batch],flush=True)
        t=time.perf_counter()
        results=generate(batch,base)
        for k,r in zip(batch,results,strict=True):
            rows[k]=r
        write(OUT/"attempts.jsonl","".join(auto.dump(x)+"\n" for x in rows.values()))
        print(f"Saved {len(rows)}/{target} in {time.perf_counter()-t:.1f}s",flush=True)
        for k in batch:
            print(k[:2],rows[k]["total"],"tokens",
                  [str(c)+":"+rows[k]["views"][str(c)]["category"] for c in CAPS],flush=True)
        count+=1
        if batches and count>=batches:
            break


def report(base,order,rows):
    if not rows:
        print("No new requests yet.")
        return
    selected=order[:min(36,len(rows))]
    views={"original8192":{k:base[k] for k in rows}}
    for cap in CAPS:
        views["prefix"+str(cap)]={k:r["views"][str(cap)] for k,r in rows.items()}
    control=views["prefix8192"]
    detail=[]
    summary=[]
    policies=[]
    print("Originally truncated correct branches only. Different budgets share one new decode.")
    for label,data in views.items():
        norm=audit.regrade(data)[0]
        for k,v in data.items():
            detail.append(dict(id=k[0],action=k[1],cohort="selected36" if k in selected else "additional",
                source=label,seed=base[k]["seed"],tokens=v["output_tokens"],finish=v["finish"],
                closed=v["closed"],strict=v["category"],normalized=norm[k]["category"],
                choice=v["choice"],correct_route=(v["choice"]==("P" if pilot.ITEMS[k[0]-1][3] else "D"))
                if k[1]=="ROUTE" else ""))
        for action in ("all","P","D"):
            keys=[k for k in selected if action=="all" or k[1]==action]
            if not keys:
                continue
            n=len(keys)
            ok=sum(data[k]["valid"] for k in keys)
            trunc=sum(data[k]["finish"]=="length" for k in keys)
            summary.append(dict(source=label,action=action,observed=n,strict=ok,
               strict_pct=round(100*ok/n,2),normalized=sum(norm[k]["valid"] for k in keys),
               length=trunc,no_think_end=sum(not data[k]["closed"] for k in keys),
               mean_output=round(sum(data[k]["output_tokens"] for k in keys)/n,1),
               gained_vs_prefix8192=" ".join(str(k[0]) for k in keys if data[k]["valid"] and not control[k]["valid"]),
               lost_vs_prefix8192=" ".join(str(k[0]) for k in keys if not data[k]["valid"] and control[k]["valid"])))
            if action=="all":
                print(f"{label:15} strict {ok}/{n} | reached limit {trunc}/{n}")
        if len(rows)==228:
            for grading,pool in [("strict",data),("normalized",norm)]:
                for policy in ("P","D","PD","DP","route"):
                    paths=[auto.path_for(i,policy,1,pool)[:1 if policy in ("P","D") else 2] for i in IDS]
                    solved=[i for i,seq in zip(IDS,paths) if any(x["valid"] for x in seq)]
                    policies.append(dict(source=label,grading=grading,policy=policy,n=76,solved=len(solved),
                        calls=sum(map(len,paths)),output_tokens=sum(v["output_tokens"] for seq in paths for v in seq),
                        length=sum(v["finish"]=="length" for seq in paths for v in seq),
                        solved_ids=" ".join(map(str,solved))))
    savecsv("selected36.csv",summary)
    savecsv("by_request.csv",detail)
    if policies:
        savecsv("all76_policies.csv",policies)
    status="full" if len(rows)==228 else ("targeted" if len(rows)==36 else "partial")
    manifest=dict(status=status,completed=len(rows),selected_completed=len(selected),
                  recorded_generation_tokens=sum(v["total"] for v in rows.values()),
                  method="One new generation per request, graded on nested prefixes. Historical run separate.")
    write(OUT/"status.json",auto.dump(manifest)+"\n")
    archive=ROOT/("budget-"+status+".zip")
    tmp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("*")):
            if f.is_file() and f.suffix in (".json",".jsonl",".csv"):
                z.write(f,"results/"+f.name)
    tmp.replace(archive)
    print("Saved",archive)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["plan","run","report"])
    parser.add_argument("--full",action="store_true",help="Expand to all 228 new requests on Q25-100")
    parser.add_argument("--max-batches",type=int)
    args=parser.parse_args()
    if args.max_batches is not None and args.max_batches<1:
        parser.error("--max-batches must be positive")
    base,order=setup()
    rows=load(base,order)
    target=228 if args.full else 36
    print("Baseline verified: 228 requests. Selected: 29 proof + 7 disproof.")
    print("Prefix budgets:",CAPS,"| batch",N,"| context",max(CAPS)+1024)
    print(f"Completed {min(len(rows),target)}/{target}. Pending {max(target-len(rows),0)}.",flush=True)
    if args.command=="plan":
        return
    if args.command=="run":
        collect(base,order,rows,target,args.max_batches)
        rows=load(base,order)
    report(base,order,rows)


if __name__=="__main__":
    main()
