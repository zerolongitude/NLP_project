"""Qwen3-14B-AWQ vs the recorded 4B-Thinking-2507 run. No model needed to plan or report."""
import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import time
import zipfile

import pilot
import auto_pilot as auto
import thinking_pilot as tp
import notation_audit as audit
import export_dataset
import extension

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output14"
NAME = "Qwen/Qwen3-14B-AWQ"
MODEL = Path("/root/autodl-tmp/models/Qwen3-14B-AWQ")
BATCH = 4
NEW = list(range(25,101))
GROUPS = [("pilot4",audit.DEV),("remaining20",audit.REST),("extension76",NEW)]
HASHES = ["3dd4a2fdab09d3563dedfab9787d13eada92cf450b8dec64b2d7902d36929149",
          "386b7cfb0ece1e673741e6c6749462d5096a9aef6622903c6319b87b8be5195e",
          "0eb6e7fa2a6e1327d3a8fade3c7d8d2c7fd0515aaf9028fd6aa5ed180edcf3eb"]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def write(f,text):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(f.suffix+".tmp")
    tmp.write_text(text,encoding="utf8",newline="\n")
    tmp.replace(f)


def save_csv(filename,rows):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(OUT/filename,stream.getvalue())


def prepare():
    src=read(ROOT/"baseline_config.json")["protocol"]
    orig=src["baseline_spec"]
    for k,name in [("checker","pilot"),("runner","auto_pilot"),("script","thinking_pilot")]:
        require(auto.digest(ROOT/(name+".py"))==orig[k],"Verifier or runner changed")
    require(auto.digest(extension.FILE)==src["dataset"],"Different test set")
    pilot.selftest()
    data=read(extension.FILE)
    extension.validate(data)
    pilot.ITEMS.extend((x["rule"],x["lhs"],x["rhs"],x["steps"],x["pair_id"]-1) for x in data)
    rows={}
    for (name,ids),checksum in zip(GROUPS,HASHES,strict=True):
        file=ROOT/(name+".jsonl")
        require(auto.digest(file)==checksum,"Unexpected 4B log: "+name)
        part=auto.read_log(file,dict(ids=ids,k=1))
        require(len(part)==3*len(ids),"Incomplete "+name)
        rows.update(part)
    require(len(rows)==300,"Expected 300 baseline responses")
    for (i,a,_),r in rows.items():
        require(r["seed"]==orig["seed"]+3*i+("ROUTE","P","D").index(a),"Baseline seed mismatch")
    require(orig["limit"]==8192,"Unexpected output cap")
    spec=dict(model=NAME,seed=orig["seed"],sampling=orig["sampling"],limit=orig["limit"],
              batch=BATCH,context=orig["limit"]+1024,enable_thinking=True,dtype="half",
              gpu_memory_utilization=.85,baseline=HASHES,dataset=src["dataset"],
              scripts={f.name:auto.digest(f) for f in ROOT.glob("*.py") if not f.name.startswith("test")})
    return rows,spec


def load(base,spec):
    cfg=OUT/"config.json"
    file=OUT/"attempts.jsonl"
    if cfg.exists():
        require(read(cfg)["protocol"]==spec,"Run settings changed. Keep this output separate.")
    rows={}
    if not file.exists():
        return rows
    require(cfg.exists(),"Missing output14/config.json")
    order=list(base)
    for j,line in enumerate(file.read_text(encoding="utf8").splitlines()):
        key=order[j]
        row=json.loads(line)
        expected=dict(messages=base[key]["messages"],seed=base[key]["seed"],**auto.grade(key,row["raw"]))
        require(all(row[k]==v for k,v in expected.items()),f"Changed response or task {j+1}")
        require(0<row["input_tokens"]<=1024 and 0<row["output_tokens"]<=spec["limit"],"Bad usage")
        require(row["closed"] or not row["raw"],"Final answer without closing marker")
        rows[key]=row
    return rows


def check_files():
    config=read(MODEL/"config.json")
    q=config.get("quantization_config",{})
    require(config.get("model_type")=="qwen3" and config.get("hidden_size")==5120
            and config.get("num_hidden_layers")==40 and q.get("bits")==4
            and q.get("quant_method")=="awq","Expected Qwen3-14B-AWQ model configuration")
    names=sorted(set(read(MODEL/"model.safetensors.index.json")["weight_map"].values()))
    require(len(names)>0 and all(Path(n).name==n for n in names),"Invalid model index")
    for f in names:
        # Verify shard completeness without loading tensors.
        with (MODEL/f).open("rb") as stream:
            n=int.from_bytes(stream.read(8),"little")
            require(0<n<100_000_000,"Bad safetensors header")
            metadata=json.loads(stream.read(n))
            size=max(v["data_offsets"][1] for k,v in metadata.items() if k!="__metadata__")
            require((MODEL/f).stat().st_size==8+n+size,"Incomplete model shard "+f)
    files=["config.json","model.safetensors.index.json","tokenizer_config.json","tokenizer.json"]
    return dict(metadata={n:auto.digest(MODEL/n) for n in files},
                shards={n:(MODEL/n).stat().st_size for n in names})


def weights():
    try:
        return check_files()
    except (FileNotFoundError,ValueError,KeyError):
        if (OUT/"config.json").exists():
            raise RuntimeError("Restore the original model files before resuming.")
        if (MODEL/"config.json").exists() and read(MODEL/"config.json").get("hidden_size")!=5120:
            raise RuntimeError("Different model in "+str(MODEL))
        MODEL.parent.mkdir(parents=True,exist_ok=True)
        free=shutil.disk_usage(MODEL.parent).free
        existing=sum(f.stat().st_size for f in MODEL.glob("model-*.safetensors") if f.is_file())
        if free+min(existing,10_000_000_000)<12_000_000_000:
            raise SystemExit("Please provide 12 GB of space under "+str(MODEL.parent))
        print("Downloading",NAME,"from ModelScope to",MODEL,flush=True)
        from modelscope import snapshot_download
        snapshot_download(NAME,local_dir=str(MODEL))
        return check_files()


def engine(spec):
    import torch
    import transformers
    import vllm
    import sys
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use the nlp-fast environment on your GPU node.")
    identity=weights()
    env=dict(gpu=torch.cuda.get_device_name(0),python=sys.version.split()[0],torch=str(torch.__version__),
             transformers=transformers.__version__,vllm=vllm.__version__,weights=identity)
    cfg=OUT/"config.json"
    if cfg.exists():
        require(read(cfg)["environment"]==env,"Runtime or model changed since the last completed batch")
    llm=vllm.LLM(model=str(MODEL),dtype=spec["dtype"],seed=spec["seed"],
                 gpu_memory_utilization=spec["gpu_memory_utilization"],max_model_len=spec["context"],
                 max_num_seqs=spec["batch"],generation_config="vllm")
    tok=llm.get_tokenizer()
    require(tok.encode("</think>",add_special_tokens=False)==[tp.END],"Unexpected tokenizer")
    def generate(batch,base):
        msgs=[base[k]["messages"] for k in batch]
        require(all(len(tok.apply_chat_template(m,tokenize=True,enable_thinking=True,
                    add_generation_prompt=True))<=1024 for m in msgs),"Long prompt")
        params=[vllm.SamplingParams(**spec["sampling"],max_tokens=spec["limit"],
                                    seed=base[k]["seed"]) for k in batch]
        begin=time.perf_counter()
        requests=llm.chat(msgs,sampling_params=params,use_tqdm=False,
                          chat_template_kwargs={"enable_thinking":True})
        seconds=time.perf_counter()-begin
        return [tp.result(k,base[k]["messages"],req,tok,seconds,base[k]["seed"])
                for k,req in zip(batch,requests,strict=True)]
    return env,generate


def collect(base,spec,rows,target):
    if len(rows)>=target:
        print("Requested stage already complete.")
        return
    env,generate=engine(spec)
    write(OUT/"config.json",auto.dump(dict(protocol=spec,environment=env))+"\n")
    order=list(base)
    while len(rows)<target:
        batch=order[len(rows):min(len(rows)+BATCH,target)]
        print("Starting",[(i,a) for i,a,_ in batch], flush=True)
        new=generate(batch,base)
        if all(not r["closed"] and r["finish"]=="stop" for r in new):
            raise RuntimeError("No closing markers on any normally stopped answer in batch. Check template before continuing.")
        for k,r in zip(batch,new,strict=True):
            rows[k]=r
        write(OUT/"attempts.jsonl","".join(auto.dump(x)+"\n" for x in rows.values()))
        print("Saved",len(rows),"/",target,[(r["choice"] or r["category"],r["output_tokens"],r["finish"])
              for r in new],flush=True)


def truth(i):
    return "P" if pilot.ITEMS[i-1][3] else "D"


def path(pool,router,i,p):
    if p=="route":
        r=router[i,"ROUTE",1]
        return [r,pool[i,r["choice"],1]] if r["choice"] else [r]
    r=pool[i,p[0],1]
    return [r,pool[i,p[1],1]] if len(p)==2 and not r["valid"] else [r]


def compare(base,rows):
    groups=[("pilot4",audit.DEV),("original24",audit.ALL),("extension76",NEW),("pooled100",audit.ALL+NEW)]
    models={"4B":base,"14B":rows}
    scores,paired,branches,detail=[],[],[],[]
    for i in audit.ALL+NEW:
        a=truth(i)
        if any((i,b,1) not in rows for b in ["ROUTE","P","D"]):
            continue
        item=pilot.ITEMS[i-1]
        d=dict(id=i,pair=item[4]+1,family=item[0],reference=a,proof_steps=len(item[3])-1 if item[3] else "")
        for name,log in models.items():
            r=log[i,a,1]
            d[name+"_route"]=log[i,"ROUTE",1]["choice"]
            d[name+"_eligible_grade"]=r["category"]
            d[name+"_eligible_finish"]=r["finish"]
            d[name+"_eligible_tokens"]=r["output_tokens"]
        detail.append(d)
    for split,ids in groups:
        if any((i,a,1) not in rows for i in ids for a in ["ROUTE","P","D"]):
            continue
        for name,log in models.items():
            for a in ("P","D","ROUTE"):
                eligible=[i for i in ids if a=="ROUTE" or truth(i)==a]
                rr=[log[i,a,1] for i in eligible]
                ok=sum(r["choice"]==truth(r["id"]) if a=="ROUTE" else r["valid"] for r in rr)
                branches.append(dict(split=split,model=name,branch=a,eligible=len(rr),strict=ok,
                    length=sum(r["finish"]=="length" for r in rr),no_end=sum(not r["closed"] for r in rr),
                    mean_output=round(sum(r["output_tokens"] for r in rr)/len(rr),1)))
                print(split,name,a,f"{ok}/{len(rr)}", "at limit",branches[-1]["length"])
        for grade in ["strict","normalized"]:
            winners={}
            for name,log in models.items():
                pool=log if grade=="strict" else audit.regrade(log)[0]
                for p,router in [(p,None) for p in ("P","D","PD","DP")]+[("route",r) for r in models]:
                    paths={i:path(pool,models.get(router),i,p) for i in ids}
                    solved={i for i,seq in paths.items() if any(x["valid"] for x in seq)}
                    if router in (None,name):
                        winners[name,p]=solved
                    seq=[r for v in paths.values() for r in v]
                    scores.append(dict(split=split,grading=grade,solver=name,policy=p,router=router or "",
                        n=len(ids),solved=len(solved),solved_pct=round(100*len(solved)/len(ids),2),
                        calls=len(seq),input_tokens=sum(r["input_tokens"] for r in seq),
                        output_tokens=sum(r["output_tokens"] for r in seq),
                        solved_ids=" ".join(map(str,sorted(solved)))))
            for p in ["P","D","DP","PD","route"]:
                before=winners["4B",p]
                after=winners["14B",p]
                paired.append(dict(split=split,grading=grade,policy=p,n=len(ids),solved_4B=len(before),
                    solved_14B=len(after),gained=sorted(after-before),lost=sorted(before-after),
                    delta_pp=round(100*(len(after)-len(before))/len(ids),2)))
    return [("scores.csv",scores),("paired_changes.csv",paired),("branch_scores.csv",branches),("items.csv",detail)]


def report(base,rows):
    if not rows:
        print("No new GPU results.")
        return
    tables=compare(base,rows)
    for name,data in tables:
        if data:
            save_csv(name,data)
    stage={12:"pilot4",72:"original24",300:"full"}.get(len(rows),"partial")
    write(OUT/"status.json",auto.dump(dict(stage=stage,completed=len(rows),
            output_tokens=sum(r["output_tokens"] for r in rows.values())))+"\n")
    file=ROOT/("comparison-"+stage+".zip")
    tmp=file.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for n in ["status.json","config.json","attempts.jsonl"]+[name for name,data in tables if data]:
            z.write(OUT/n,"output14/"+n)
    tmp.replace(file)
    print("Saved",file,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    targets={"pilot":12,"original":72,"full":300}
    cli.add_argument("command",choices=["plan","download","report",*targets])
    args=cli.parse_args()
    base,spec=prepare()
    rows=load(base,spec)
    print("Verified 300 baseline requests. 14B completed:",len(rows),"/ 300")
    print("pilot: 12, original: 72, full: 300 (cumulative). Model:",MODEL,flush=True)
    if args.command=="plan":
        return
    if args.command=="download":
        print("Model verified",weights())
        return
    if args.command in targets:
        collect(base,spec,rows,targets[args.command])
        rows=load(base,spec)
    report(base,rows)


if __name__=="__main__":
    main()
