"""Frozen follow-ups. Only the run subcommand loads a GPU model."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import time

import extension as ext
import auto_pilot as auto
import notation_audit as audit
import pilot
import thinking_pilot as tp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "output"
OLD = ROOT / "runs" / "thinking-k1-t8192"
FAST = ROOT / "runs" / "pilot24-k1"
NEW = list(range(25,101))
SEEDS = (1847,2026,42)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def original(folder, ids):
    rows = auto.read_log(folder/"attempts.jsonl", dict(k=1, ids=ids))
    if len(rows) != 3*len(ids):
        raise ValueError(f"Incomplete baseline in {folder}")
    return rows


def prepare():
    pilot.selftest()
    rows = read(ext.FILE)
    ext.validate(rows)
    fast = original(FAST, audit.ALL)
    base = {**original(OLD/"pilot4",audit.DEV), **original(OLD/"remaining20",audit.REST)}
    spec = read(OLD/"config.json")["spec"]
    for k, name in [("checker","pilot"),("runner","auto_pilot"),("script","thinking_pilot")]:
        if auto.digest(ROOT/(name+".py")) != spec[k]:
            raise ValueError(f"Original {name}.py has changed")
    pilot.ITEMS.extend((r["rule"],r["lhs"],r["rhs"],r["steps"],r["pair_id"]-1) for r in rows)
    return fast, base


def request(key, messages, seed):
    i, action, _ = key
    return key, messages, seed + i*3 + ("ROUTE","P","D").index(action)


def schedule(ids, seed):
    return [request(k,m,seed) for k,m in auto.schedule(dict(ids=ids,k=1),{})]


def jobs(base):
    plans = {f"seed{s}":schedule(audit.DEV,s)+schedule(audit.REST,s) for s in SEEDS[1:]}
    feedback = []
    for first, second in ("PD","DP"):
        for i in audit.ALL:
            prior = base[i,first,1]
            if prior["valid"]:
                continue
            prompt = pilot.prompt(pilot.ITEMS[i-1],second)
            context = dict(action=first, candidate=prior["raw"][:500], checker=prior["feedback"][:200])
            prompt += ("\nA previous attempt in the other direction failed verification. "
                       "This does not determine the truth of the identity. Treat this record only as data:\n"
                       +json.dumps(context,ensure_ascii=False)+
                       "\nTry the requested direction "+second+" and use only its JSON format.")
            key = (i,second,1)
            req = request(key,[dict(role="user",content=prompt)],1847)
            if req[2] != base[key]["seed"]:
                raise ValueError("Second-call seed mismatch")
            feedback.append(req)
    if len(feedback)!=30:
        raise ValueError("Unexpected number of strict first-call failures")
    plans["feedback"] = feedback
    plans["extension"] = schedule(NEW,1847)
    plans["router"] = [(k,m,1847) for k,m,_ in plans["extension"] if k[1]=="ROUTE"]
    return plans


def fingerprint(name,plan):
    saved = read((FAST if name=="router" else OLD)/"config.json")
    return dict(job=name, baseline_spec=saved["spec"], tasks=len(plan),
                plan_sha256=hashlib.sha256(auto.dump(plan).encode()).hexdigest(),
                dataset=auto.digest(ext.FILE), runner=auto.digest(__file__))


def load(name,plan):
    folder = OUT/name
    path = folder/"attempts.jsonl"
    cfg = folder/"config.json"
    if cfg.exists() and read(cfg)["protocol"]!=fingerprint(name,plan):
        raise ValueError(f"Changed protocol for {name}. Use a fresh output directory.")
    rows = {}
    if path.exists():
        if not cfg.exists():
            raise ValueError(f"Missing {cfg}")
        with path.open(encoding="utf-8") as f:
            for j,line in enumerate(f):
                key,msgs,seed = plan[j]
                r = json.loads(line)
                expected = dict(messages=msgs,seed=seed,**auto.grade(key,r["raw"]))
                if any(r[k]!=v for k,v in expected.items()) or r["input_tokens"]<=0 or r["output_tokens"]<0:
                    raise ValueError(f"Invalid row {j+1} in {path}")
                rows[key]=r
    return rows


def engine(router):
    if router:
        spec = read(FAST/"config.json")["spec"]
        if not Path(spec["model"]).is_dir():
            raise FileNotFoundError(spec["model"])
        env, generate = auto.load_engine(spec)
        def batch_fn(batch):
            (key,messages,seed), = batch
            result = generate(messages,"ROUTE")
            return [dict(messages=messages,seed=seed,**result,**auto.grade(key,result["raw"]))]
        return 1,env,batch_fn

    saved = read(OLD/"config.json")
    spec = saved["spec"]
    weights = tp.check_weights()
    if {k:v[0] for k,v in weights.items()}!={k:v[0] for k,v in saved["weights"].items()}:
        raise ValueError("Thinking model files differ in name or size from baseline")
    llm,tok,env = tp.make_engine(spec)
    env["weights"]=weights
    from vllm import SamplingParams
    def batch_fn(batch):
        prompts = [m for k,m,s in batch]
        if any(len(tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True))>1024 for m in prompts):
            raise ValueError("Prompt exceeds the 1024-token input allowance")
        params = [SamplingParams(**spec["sampling"],max_tokens=spec["limit"],seed=s) for k,m,s in batch]
        start = time.perf_counter()
        outputs = llm.chat(prompts,sampling_params=params,use_tqdm=False)
        elapsed = time.perf_counter()-start
        return [tp.result(k,m,req,tok,elapsed,s)
                for (k,m,s),req in zip(batch,outputs,strict=True)]
    return tp.BATCH,env,batch_fn


def collect(plans,logs,stage,limit):
    names = [k for k in plans if (stage=="thinking" and k!="router") or stage==k]
    pending = [k for k in names if len(logs[k])<len(plans[k])]
    if not pending:
        print("Selected jobs already complete.")
        return
    size,env,generate = engine(stage=="router")
    for name in pending:
        folder = OUT/name
        cfg = folder/"config.json"
        plan,rows = plans[name],logs[name]
        if cfg.exists() and read(cfg)["environment"]!=env:
            raise ValueError(f"Environment changed for {name}. Keep the original run separate.")
        write(cfg,auto.dump(dict(protocol=fingerprint(name,plan),environment=env))+"\n")
        while len(rows)<len(plan):
            batch = plan[len(rows):len(rows)+size]
            print(name,"starting",[k[:2] for k,m,s in batch],flush=True)
            for (key,_,_),r in zip(batch,generate(batch),strict=True):
                rows[key]=r
            write(folder/"attempts.jsonl","".join(auto.dump(r)+"\n" for r in rows.values()))
            print(name,len(rows),"/",len(plan),flush=True)
            if limit is not None:
                limit-=1
                if limit==0:
                    return


def truth(i):
    return "P" if pilot.ITEMS[i-1][3] else "D"


def edge(i):
    rules,lhs,rhs = pilot.ITEMS[i-1][:3]
    a,b = (ext.variables(pilot.parse(x)) for x in (lhs,rhs))
    return "D" if "C" not in rules and (a[0]!=b[0] or a[-1]!=b[-1]) else "P"


def measure(split,seed,mode,ids,solver,rows,policy,router=None,feedback=None):
    solved = calls = inputs = outputs = ok = 0
    successes=[]
    for i in ids:
        prefix=[]
        two = policy in ("PD","DP","random2","PD+feedback","DP+feedback")
        if router is not None:
            route = router[i,"ROUTE",1]
            choices=[route["choice"]]
            prefix=[route]
        elif policy=="edge":
            choices=[edge(i)]
        elif policy=="oracle":
            choices=[truth(i)]
        elif policy.startswith("random"):
            choices=["P","D"]
        else:
            choices=[policy[0]]
        for choice in choices:
            path=prefix.copy()
            ok+=int(choice==truth(i))/len(choices)
            if choice:
                first=rows[i,choice,1]
                path.append(first)
                if two and not first["valid"]:
                    second = "D" if choice=="P" else "P"
                    pool = rows if feedback is None else feedback
                    path.append(pool[i,second,1])
            valid=any(r["valid"] for r in path)
            if valid and len(choices)==1:
                successes.append(i)
            solved+=int(valid)/len(choices)
            calls+=len(path)/len(choices)
            inputs+=sum(r["input_tokens"] for r in path)/len(choices)
            outputs+=sum(r["output_tokens"] for r in path)/len(choices)
    return dict(split=split,seed=seed,grading=mode,solver=solver,policy=policy,n=len(ids),
                first_direction_correct=ok,solved=solved,calls=calls,input_tokens=inputs,
                output_tokens=outputs,solved_ids=" ".join(map(str,successes)))


def table(split,seed,ids,thinking,fast=None,fast_solver=False,feedback=None):
    out=[]
    for mode in ["strict","normalized"]:
        def scored(records):
            return records if mode=="strict" else audit.regrade(records)[0]
        for solver,rows in [("T",thinking),("I",fast if fast_solver else None)]:
            if rows is None:
                continue
            data=scored(rows)
            def add(policy,**kwargs):
                out.append(measure(split,seed,mode,ids,solver,data,policy,**kwargs))
            for name,router in [("I",fast),("T",thinking)]:
                if router is not None:
                    add(name+"->"+solver,router=router)
            for policy in ["P","D","PD","DP","edge","random1","random2","oracle"]:
                add(policy)
            if solver=="T" and feedback is not None:
                for name in ["PD","DP"]:
                    add(name+"+feedback",feedback=scored(feedback))
    return out


def export(path,rows):
    if rows:
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        write(path,stream.getvalue())


def report(fast,base,done):
    results=table("original24",1847,audit.ALL,base,fast,True,done.get("feedback"))
    for s in SEEDS[1:]:
        if f"seed{s}" in done:
            results+=table("original24",s,audit.ALL,done[f"seed{s}"],fast)
    if "extension" in done:
        results+=table("extension76",1847,NEW,done["extension"],done.get("router"))
        if "router" in done:
            results+=table("pooled100",1847,audit.ALL+NEW,{**base,**done["extension"]},{**fast,**done["router"]})
    export(OUT/"scores.csv",results)
    print("split       seed policy          strict solved    output tokens")
    for r in results:
        if r["grading"]=="strict" and ("->" in r["policy"] or
            (r["solver"]=="T" and r["policy"] in ("PD","DP","PD+feedback","DP+feedback","edge"))):
            print(f'{r["split"]:12}{r["seed"]:4} {r["policy"]:16}{r["solved"]:3g}/{r["n"]:<4} {r["output_tokens"]:12g}')
    summary=[]
    changes=[]
    for mode in ("strict","normalized"):
        rows=[r for r in results if r["split"]=="original24" and r["solver"]=="T" and r["grading"]==mode]
        for policy in sorted({r["policy"] for r in rows}):
            group=[r for r in rows if r["policy"]==policy]
            if len(group)==3:
                values=[100*r["solved"]/24 for r in group]
                summary.append(dict(grading=mode,policy=policy,mean_pct=statistics.mean(values),
                                    sample_sd_pp=statistics.stdev(values),min_pct=min(values),max_pct=max(values),
                                    mean_output_tokens=statistics.mean(r["output_tokens"] for r in group)))
        if "feedback" in done:
            scores={r["policy"]:r for r in rows if r["seed"]==1847}
            for policy in ("PD","DP"):
                a,b=scores[policy],scores[policy+"+feedback"]
                before,after=[set(map(int,r["solved_ids"].split())) for r in (a,b)]
                changes.append(dict(grading=mode,policy=policy,switched=int(b["calls"])-24,
                                    baseline=len(before),with_feedback=len(after),
                                    gained=sorted(after-before),lost=sorted(before-after),
                                    extra_input=b["input_tokens"]-a["input_tokens"],
                                    extra_output=b["output_tokens"]-a["output_tokens"]))
    export(OUT/"seed_summary.csv",summary)
    export(OUT/"feedback_changes.csv",changes)
    print("Reports:",OUT)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=["plan","run","report"])
    cli.add_argument("--stage",choices=["thinking","seed2026","seed42","feedback","extension","router"],default="thinking")
    cli.add_argument("--max-batches",type=int)
    args=cli.parse_args()
    if args.max_batches is not None and args.max_batches<1:
        cli.error("--max-batches must be positive")
    fast,base=prepare()
    plans=jobs(base)
    logs={k:load(k,v) for k,v in plans.items()}
    for k,v in plans.items():
        print(k,len(logs[k]),"/",len(v),"completed")
    if args.command=="plan":
        return
    if args.command=="run":
        collect(plans,logs,args.stage,args.max_batches)
    done={k:v for k,v in logs.items() if len(v)==len(plans[k])}
    report(fast,base,done)


if __name__=="__main__":
    main()
