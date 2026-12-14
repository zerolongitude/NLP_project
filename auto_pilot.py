"""GPU pilot: run with vLLM, resume from JSONL, or recheck offline."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import pilot

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def prepare(args):
    ids = list(pilot.STAGE_IDS) if args.size == 4 else list(range(1, 25))
    spec = dict(model=args.model, revision=args.revision, ids=ids, k=args.k,
                seed=1847, temperature=0.0, max_tokens={"ROUTE": 32, "P": 512, "D": 512},
                runner_sha256=digest(__file__), checker_sha256=digest(pilot.__file__),
                max_model_len=4096, gpu_memory_utilization=args.gpu_memory)
    return spec


def load_engine(spec):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available():
        raise RuntimeError("No visible GPU. Run on your assigned compute node.")
    model = spec["model"]
    revision = spec["revision"]
    if Path(model).is_dir():
        model = str(Path(model).resolve())
        # A local path can be reused for different weights; retain file metadata.
        identity = {str(f.relative_to(model)): [f.stat().st_size, f.stat().st_mtime_ns]
                    for f in Path(model).rglob("*") if f.is_file() and f.suffix in (".safetensors", ".bin", ".json")}
        revision = "local-" + hashlib.sha256(dump(identity).encode()).hexdigest()
    else:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(repo_id=model, revision=revision,
                     allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.jinja","*.tiktoken"]))
        model, revision = str(local), local.name
    info = dict(resolved_revision=revision, gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), cuda=torch.version.cuda, vllm=vllm.__version__,
                python=sys.version.split()[0], transformers=importlib.metadata.version("transformers"))
    engine = LLM(model=model, dtype="auto", max_model_len=spec["max_model_len"],
                 gpu_memory_utilization=spec["gpu_memory_utilization"], seed=spec["seed"],
                 generation_config="vllm")
    def generate(messages, action):
        params = SamplingParams(temperature=spec["temperature"], max_tokens=spec["max_tokens"][action],
                                seed=spec["seed"], n=1)
        before = time.perf_counter()
        request = engine.chat(messages, sampling_params=params, use_tqdm=False)[0]
        elapsed = time.perf_counter() - before
        answer = request.outputs[0]
        return dict(raw=answer.text, input_tokens=len(request.prompt_token_ids),
                    output_tokens=len(answer.token_ids), elapsed_s=elapsed, finish=answer.finish_reason)
    return info, generate


def schedule(spec, records):
    for i in spec["ids"]:
        yield (i,"ROUTE",1), [{"role":"user","content":pilot.prompt(pilot.ITEMS[i-1],"ROUTE")}]
    for n in range(1,spec["k"]+1):
        for j,i in enumerate(spec["ids"]):
            for a in (("P","D") if j%2==0 else ("D","P")):
                msgs = [{"role":"user","content":pilot.prompt(pilot.ITEMS[i-1],a)}]
                if n > 1:
                    prev = records.get((i,a,n-1))
                    if prev is None or prev["valid"]:
                        continue
                    msgs += [{"role":"assistant","content":prev["raw"]},
                             {"role":"user","content":"Checker feedback: "+prev["feedback"]+
                              "\nTry the same task again. Return only the required JSON."}]
                yield (i,a,n), msgs


def grade(key, raw):
    i,a,n = key
    ok,kind,msg = pilot.grade(pilot.ITEMS[i-1],a,raw)
    if a != "ROUTE" and ok and (a=="P") != bool(pilot.ITEMS[i-1][3]):
        raise RuntimeError(f"Checker disagrees with reference on {key}")
    return dict(id=i, action=a, attempt=n, valid=None if a=="ROUTE" else ok, category=kind,
                feedback=msg, choice=pilot.route_choice(raw) if a=="ROUTE" else None)


def read_log(path, spec):
    records = {}
    if not path.exists():
        return records
    tasks = schedule(spec, records)
    with path.open(encoding="utf-8") as stream:
        for line_no,line in enumerate(stream,1):
            if not line.endswith("\n"):
                raise ValueError(f"Incomplete line {line_no}; back up the log and repair the last line first.")
            row = json.loads(line)
            step = next(tasks,None)
            if step is None:
                raise ValueError(f"Extra log row {line_no}")
            key,msgs = step
            expected = grade(key,row["raw"])
            if row["messages"] != msgs or any(row[k]!=v for k,v in expected.items()):
                raise ValueError(f"Log mismatch at line {line_no}")
            if row["input_tokens"]<=0 or row["output_tokens"]<0 or row["elapsed_s"]<0:
                raise ValueError(f"Invalid usage at line {line_no}")
            records[key] = row
    return records


def collect(path, spec, records, generate):
    with path.open("a",encoding="utf-8") as stream:
        for key,msgs in schedule(spec,records):
            if key in records:
                continue
            response = generate(msgs,key[1])
            row = dict(messages=msgs, **response, **grade(key,response["raw"]))
            stream.write(dump(row)+"\n")
            stream.flush()
            records[key] = row
            print(key, row["category"], row["output_tokens"], "output tokens",flush=True)


def path_for(i,policy,k,records):
    order = []
    if policy == "route":
        route = records[i,"ROUTE",1]
        order.append(route)
        start = route["choice"]
        if not start:
            return order
    else:
        start = policy[0]
    other = "D" if start=="P" else "P"
    if policy in ("PD","DP"):
        steps = [(a,n) for n in range(1,k+1) for a in (start,other)]
    else:
        steps = [(a,n) for a in (start,other) for n in range(1,k+1)]
    for a,n in steps:
        row=records[i,a,n]
        order.append(row)
        if row["valid"]:
            break
    return order


def metrics(rows):
    return {"solved":int(any(r["valid"] for r in rows)), "calls":len(rows),
            **{key:sum(r[key] for r in rows) for key in ("input_tokens","output_tokens","elapsed_s")}}


def report(spec, records):
    ids,k = spec["ids"],spec["k"]
    if any(key not in records for key,_ in schedule(spec,records)):
        raise ValueError("Run incomplete. Resume with the same run command before reporting.")
    paths={(i,p):path_for(i,p,k,records) for i in ids for p in ("P","D","PD","DP","route")}
    result={"n":len(ids),"logged_calls":len(records),
            "categories":dict(Counter(r["category"] for r in records.values())),
            "truncated":sum(r["finish"]=="length" for r in records.values()),
            "correct_routes":sum(records[i,"ROUTE",1]["choice"]==("P" if pilot.ITEMS[i-1][3] else "D") for i in ids),
            "bad_routes":sum(records[i,"ROUTE",1]["choice"] is None for i in ids),
            "first_attempt":{}, "budgets":{}}
    for a in ("P","D"):
        relevant=[records[i,a,1] for i in ids if bool(pilot.ITEMS[i-1][3])==(a=="P")]
        result["first_attempt"][a]={"solved":sum(r["valid"] for r in relevant),"eligible":len(relevant)}
    for b in range(1,2*k+2):
        totals={}
        for policy in ("P","D","PD","DP","route"):
            rows=[metrics(paths[i,policy][:b]) for i in ids]
            totals[policy]={key:sum(r[key] for r in rows) for key in rows[0]}
        totals["random_expected"]={key:(totals["P"][key]+totals["D"][key])/2 for key in totals["P"]}
        result["budgets"][str(b)]=totals
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run","report","plan"])
    parser.add_argument("--size",type=int,choices=(4,24),default=4)
    parser.add_argument("--k",type=int,choices=(1,2,3,4),default=1,help="attempts per branch")
    parser.add_argument("--model",default=DEFAULT_MODEL)
    parser.add_argument("--revision",default=None)
    parser.add_argument("--gpu-memory",type=float,default=0.85)
    parser.add_argument("--name",default=None,help="unique directory under runs/")
    args=parser.parse_args()
    name=args.name or f"pilot{args.size}-k{args.k}"
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        parser.error("Use letters, digits, - and _ only for the run name.")
    if not 0 < args.gpu_memory <= 1:
        parser.error("Invalid GPU memory fraction.")
    folder=ROOT/"runs"/name
    config=folder/"config.json"
    log=folder/"attempts.jsonl"
    spec=prepare(args)
    pilot.selftest()
    if args.mode=="plan":
        print(f"IDs: {spec['ids']}; up to {args.size*(1+2*args.k)} recorded calls. No model loaded.")
        print("First request:",pilot.prompt(pilot.ITEMS[spec["ids"][0]-1],"ROUTE"))
        return
    saved=json.loads(config.read_text(encoding="utf-8")) if config.exists() else None
    if args.mode=="report":
        if not saved:
            parser.error(f"No config found in {folder}. Specify --name with an existing run.")
        if spec["checker_sha256"]!=saved["spec"]["checker_sha256"]:
            parser.error("Checker has changed. Use the pilot.py version used during collection.")
        spec=saved["spec"]
    elif saved and saved["spec"]!=spec:
        parser.error("Settings or code changed; select a fresh --name.")
    if log.exists() and not saved:
        parser.error("Existing log without config. Choose a new --name.")
    records=read_log(log,spec)
    if args.mode=="run" and any(key not in records for key,_ in schedule(spec,records)):
        folder.mkdir(parents=True,exist_ok=True)
        effective=dict(spec)
        if saved and not Path(spec["model"]).is_dir():
            effective["revision"]=saved["environment"]["resolved_revision"]
        env,generate=load_engine(effective)
        if saved and saved["environment"]!=env:
            parser.error("Runtime, hardware or weights changed. Choose another --name.")
        if not saved:
            config.write_text(dump({"spec":spec,"environment":env})+"\n",encoding="utf-8")
        generate([{"role":"user","content":"Reply with OK."}],"ROUTE")
        collect(log,spec,records,generate)
        records=read_log(log,spec)
    data=report(spec,records)
    target=folder/"summary.json"
    target.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {data['logged_calls']} calls, routes correct {data['correct_routes']}/{data['n']}.")
    print("First attempts:",data["first_attempt"],"Categories:",data["categories"])
    print("B  policy           solved    calls    input     output   sum_seconds")
    for b,policies in data["budgets"].items():
        for policy,v in policies.items():
            print(f"{b}  {policy:16} {v['solved']:g}/{data['n']}  {v['calls']:8g}  "
                  f"{v['input_tokens']:8g}  {v['output_tokens']:8g}  {v['elapsed_s']:9.3f}")
    print(target)


if __name__=="__main__":
    main()
