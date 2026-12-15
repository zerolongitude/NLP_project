"""Two additional 4B-Thinking router seeds, with frozen certificates."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys
import time
import zipfile

HOME = Path(__file__).resolve().parent
FROZEN = HOME/"frozen14"
sys.path.insert(0, str(FROZEN))
import seeds
from seeds import auto, cross, require, read, write, SEEDS
from cross import tp

OUT = HOME/"results"
LOG = OUT/"attempts.jsonl"
CFG = OUT/"config.json"
HASHES = {
    "seeds.py":"60ab74f560ba8ae45c6d6ea2b7944b8bc8ea76732e609e79a20523d8b05945ad",
    "frozen/baseline_config.json":"d6044d7a1235fe8e9ff43d2611df72718495062a3cec44bbe1e3e8fda164a4fb",
    "results/config.json":"2e6393a42037d48dfe348a392054424b9eeb8d86aaf74be1b5cde0e958a59471",
    "results/attempts.jsonl":"af7c0e8072cafcb33d4a5170c6c0c12b2524eb7b8afc293f8ecca25df093eb72",
}


def prepare():
    for name, digest in HASHES.items():
        require(auto.digest(FROZEN/name) == digest, "Changed input " + name)
    four, old, previous, protocol = seeds.prepare()
    saved = seeds.load(previous, protocol)
    require(len(saved)==600, "Expected the full 14B seed experiment")
    large = {1847:old, 2026:{}, 42:{}}
    for r in saved:
        large[r["base_seed"]][r["id"],r["action"],1] = r
    config = read(cross.ROOT/"baseline_config.json")
    spec = config["protocol"]["baseline_spec"]
    require(str(tp.MODEL)==str(Path(spec["model"])) and spec["seed"]==1847 and
            spec["limit"]==8192 and spec["sampling"]==protocol["engine"]["sampling"],
            "Unexpected 4B settings")
    plan = []
    for n, batch in previous:
        if all(i in cross.NEW and a=="ROUTE" for i,a,_ in batch):
            for key, req in batch.items():
                require(req==seeds.request(four[1847],key,n), "Prompt mismatch")
                require(req["seed"]==n+key[0]*3, "Sampling seed mismatch")
            plan.append((n,batch))
    require([(n,k) for n,batch in plan for k in batch] ==
            [(n,(i,"ROUTE",1)) for n in SEEDS[1:] for i in cross.NEW], "Incorrect schedule")
    protocol = dict(inputs=HASHES,runner=auto.digest(__file__),spec=spec,
                    seeds=list(SEEDS),tasks=152,batch=tp.BATCH)
    return four,large,plan,dict(protocol=protocol,environment=config["environment"])


def load(plan, cfg):
    if CFG.exists():
        stored = read(CFG)
        require(stored["protocol"]==cfg["protocol"], "Changed experiment settings")
        check_env(stored["environment"],cfg["environment"])
    if not LOG.exists():
        return []
    require(CFG.exists(),"Missing results/config.json")
    rows=[json.loads(line) for line in LOG.read_text(encoding="utf8").splitlines()]
    require(len(rows)<=152 and len(rows)%4==0, "Unexpected log length")
    for j,r in enumerate(rows):
        n,batch=plan[j//4]
        key=list(batch)[j%4]
        require(r["base_seed"]==n,"Mismatched base seed")
        seeds.verify(r,key,batch[key],cfg["protocol"]["spec"])
    return rows


def sizes(weights):
    return {name:info[0] for name,info in weights.items()}


def check_env(actual,expected):
    require(all(actual[k]==v for k,v in expected.items() if k!="weights"),
            "Runtime differs from the original 4B run. Use the original nlp-fast environment and RTX 4090.")
    require(sizes(actual["weights"])==sizes(expected["weights"]), "Changed model files")


def check_model(cfg):
    weights=tp.check_weights()
    require(sizes(weights)==sizes(cfg["environment"]["weights"]), "Model file names or sizes differ")
    return weights


def engine(cfg):
    spec=cfg["protocol"]["spec"]
    weights=check_model(cfg)
    llm,tok,env=tp.make_engine(spec)
    env["weights"]=weights
    check_env(env,cfg["environment"])
    from vllm import SamplingParams

    def generate(batch):
        messages=[v["messages"] for v in batch.values()]
        require(all(len(tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True))<=1024
                    for m in messages),"Prompt exceeds context allowance")
        params=[SamplingParams(**spec["sampling"],seed=v["seed"],max_tokens=spec["limit"])
                for v in batch.values()]
        start=time.perf_counter()
        answers=llm.chat(messages,sampling_params=params,use_tqdm=False)
        elapsed=time.perf_counter()-start
        return [tp.result(k,batch[k]["messages"],ans,tok,elapsed,batch[k]["seed"])
                for k,ans in zip(batch,answers,strict=True)]
    return env,generate


def collect(plan,cfg,rows,target):
    if len(rows)>=target:
        print("Requested stage already complete.")
        return
    env,generate=engine(cfg)
    if not CFG.exists():
        write(CFG,auto.dump(dict(protocol=cfg["protocol"],environment=env))+"\n")
    else:
        require(env==read(CFG)["environment"],"Model or runtime changed during this run")
    for j in range(len(rows)//4,target//4):
        seed,batch=plan[j]
        print(f"Batch {j+1}/{target//4} | 4B ROUTE | seed {seed} | items",
              [k[0] for k in batch],flush=True)
        new=generate(batch)
        if all(not r["closed"] and r["finish"]=="stop" for r in new):
            raise RuntimeError("No closing markers. Check model and template.")
        for key,row in zip(batch,new,strict=True):
            row["base_seed"]=seed
            seeds.verify(row,key,batch[key],cfg["protocol"]["spec"])
        rows.extend(new)
        write(LOG,"".join(auto.dump(r)+"\n" for r in rows))
        print(f"Saved {len(rows)}/152",[(r["choice"] or "invalid",r["output_tokens"])
                                      for r in new],flush=True)


def save(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write(OUT/name,buf.getvalue())


def analyse(four,large,rows):
    small={n:dict(pool) for n,pool in four.items()}
    for r in rows:
        small[r["base_seed"]][r["id"],"ROUTE",1]=r
    directions,grid,paired,details=[],[],[],[]
    for split,ids in [("extension76",cross.NEW),("original24",seeds.audit.ALL),("pooled100",seeds.ALL)]:
        for n in SEEDS:
            routers={"4B":small[n],"14B":large[n]}
            for name,router in routers.items():
                rr=[router[i,"ROUTE",1] for i in ids]
                correct=[x for x in rr if x["choice"]==cross.truth(x["id"])]
                directions.append(dict(split=split,router=name,seed=n,n=len(ids),correct=len(correct),
                    correct_P=sum(x["choice"]=="P" for x in correct),
                    correct_D=sum(x["choice"]=="D" for x in correct),
                    invalid=sum(not x["choice"] for x in rr),at_limit=sum(x["finish"]=="length" for x in rr),
                    output_tokens=sum(x["output_tokens"] for x in rr)))
            for i in ids:
                details.append(dict(split=split,id=i,seed=n,reference=cross.truth(i),
                    route4=small[n][i,"ROUTE",1]["choice"] or "invalid",
                    route14=large[n][i,"ROUTE",1]["choice"] or "invalid",
                    valid14_P=int(large[n][i,"P",1]["valid"]),valid14_D=int(large[n][i,"D",1]["valid"])))
            # Three independent 14B solver pools and the one complete 4B pool.
            pools=[("14B",s,large[s]) for s in SEEDS]+[("4B",1847,small[1847])]
            for model,s,pool in pools:
                wins={}
                meta=dict(split=split,n=len(ids),solver=model,solver_seed=s,router_seed=n)
                dp={i for i in ids if pool[i,cross.truth(i),1]["valid"]}
                for name,router in routers.items():
                    paths={i:cross.path(pool,router,i,"route") for i in ids}
                    ok={i for i,path in paths.items() if any(r["valid"] for r in path)}
                    require(ok<=dp,"Routed answers must be available to DP")
                    wins[name]=ok
                    calls=[x for seq in paths.values() for x in seq]
                    grid.append(dict(**meta,router=name,solved=len(ok),available=len(dp),
                                     proofs=sum(cross.truth(i)=="P" for i in ok),
                                     disproofs=sum(cross.truth(i)=="D" for i in ok),
                                     calls=len(calls),input_tokens=sum(x["input_tokens"] for x in calls),
                                     output_tokens=sum(x["output_tokens"] for x in calls),
                                     solved_ids=seeds.ids_text(ok),missed_ids=seeds.ids_text(dp-ok)))
                a,b=wins["4B"],wins["14B"]
                paired.append(dict(**meta,solved4=len(a),solved14=len(b),delta14_minus_4=len(b)-len(a),
                                   gained=seeds.ids_text(b-a),lost=seeds.ids_text(a-b)))
    for r in paired:
        if r["split"]=="extension76" and r["solver"]=="14B" and r["router_seed"]==r["solver_seed"]:
            print("Matched seed",r["router_seed"],"4B and 14B router solves out of 76:",
                  r["solved4"],r["solved14"])
    for name,table in [("directions.csv",directions),("grid.csv",grid),("paired.csv",paired),("items.csv",details)]:
        save(name,table)


def report(four,large,rows):
    if len(rows)<152:
        print("Partial run. Resume with python -u router.py run")
        return
    analyse(four,large,rows)
    status=dict(new_calls=len(rows),log_sha256=auto.digest(LOG),
                input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows))
    write(OUT/"status.json",auto.dump(status)+"\n")
    dst=HOME/"router4b-results.zip"
    tmp=dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ["config.json","attempts.jsonl","directions.csv","grid.csv","paired.csv","items.csv","status.json"]:
            z.write(OUT/name,"results/"+name)
        for name in ["router.py","README.md"]:
            z.write(HOME/name,name)
    tmp.replace(dst)
    print("Saved",dst)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["plan","check","pilot","run","report"])
    args=p.parse_args()
    four,large,plan,cfg=prepare()
    rows=load(plan,cfg)
    print("Verified 444 prior 4B calls and 900 prior 14B calls.")
    print("4B ROUTE only | Q25-100 | 2026 and 42 | 38 batches | saved",len(rows),"/ 152",flush=True)
    if args.command=="plan":
        return
    if args.command=="check":
        check_model(cfg)
        print("4B model files match the original names and sizes:",tp.MODEL)
        return
    if args.command in ("pilot","run"):
        collect(plan,cfg,rows,4 if args.command=="pilot" else 152)
        rows=load(plan,cfg)
    report(four,large,rows)


if __name__=="__main__":
    main()
