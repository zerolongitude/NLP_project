"""Compare four follow-ups to the existing four-item GPU pilot.

Place beside pilot.py and auto_pilot.py, then run python compare_prompts.py run.
The original pilot4-k1 directory is read-only. No fresh routing calls are made.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import auto_pilot as auto
import pilot

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "runs" / "pilot4-k1"
OUT = ROOT / "runs" / "pilot4-prompts-v1"
VARIANTS = ("retry", "feedback", "guided", "fewshot")
EXAMPLES = {
    "P": [
        ("A", "((w*x)*(y*z))", "(w*((x*y)*z))",
         {"steps":["((w*x)*(y*z))", "(w*(x*(y*z)))", "(w*((x*y)*z))"]}),
        ("I", "((w*w)*z)", "(w*(z*z))",
         {"steps":["((w*w)*z)", "(w*z)", "(w*(z*z))"]}),
    ],
    "D": [
        ("A", "(x*x)", "x", {"table":[[0,1],[1,0]]}),
        ("I", "(x*y)", "x", {"table":[[0,0],[0,1]]}),
    ],
}


def examples(action):
    parts = []
    for law, left, right, obj in EXAMPLES[action]:
        item = (law, left, right)
        if not pilot.check(item, action, obj)[0]:
            raise ValueError(f"Invalid demonstration: {item}")
        for i in pilot.STAGE_IDS:
            target = pilot.ITEMS[i-1]
            if item == target[:3] or pilot.check(target, action, obj)[0]:
                raise ValueError(f"A demonstration would solve item {i}.")
        parts.append(f"Example: given {pilot.RULES[law]}, target {left} = {right}.\n"
                     + auto.dump(obj))
    return "Examples with separate premises and targets:\n" + "\n".join(parts) + "\n\n"


def guidance(item, a):
    _, left, right = item[:3]
    if a == "P":
        return (f'The first expression must be exactly "{left}". '
                f'The last must be exactly "{right}". '
                "Check each adjacent pair. Change just one matching subtree, keeping the rest intact. "
                "A rule variable can match a whole subtree. Repeated occurrences must match the same subtree. "
                "Both directions of the given law are allowed. Never rename a variable or copy an unchanged step.")
    return ("Consider a binary table [[a,b],[c,d]] with each entry 0 or 1. "
            "The entries represent 0*0, 0*1, 1*0, 1*1 in that order. "
            "Consider candidate tables before giving up. For a valid table the given law must hold for ALL "
            "inputs and the two sides of the target must differ for at least ONE input assignment. "
            "Only output the table in the requested JSON or the permitted unknown response.")


def feedback(item, a, row):
    category = row["category"]
    if category == "endpoints":
        return f"Your chain must start at {item[1]} and end at {item[2]}. Recheck both endpoints."
    if category == "rewrite":
        steps = json.loads(row["raw"])["steps"]
        for j, (x,y) in enumerate(zip(steps,steps[1:]), 1):
            if pilot.parse(y) not in pilot.rewrites(pilot.parse(x), item[0]):
                return f"Transition {j} from {x} to {y} is not one legal rewrite. Fix this transition."
    if category == "unknown":
        return ("No candidate was supplied, so no mathematical constraint could be checked. "
                "Try constructing a candidate and check it against the task.")
    return row["feedback"]


def tasks(baseline):
    # No model sees any other branch, the router, reference labels or hidden solutions.
    for variant in VARIANTS:
        for (i,a,n), row in baseline.items():
            if a == "ROUTE":
                continue
            item = pilot.ITEMS[i-1]
            if variant in ("retry","feedback"):
                if row["valid"]:
                    continue
                retry = "Try the same task again. Return only the required JSON."
                if variant == "feedback":
                    retry = "Checker feedback: " + feedback(item, a, row) + "\n" + retry
                msgs = row["messages"] + [{"role":"assistant","content":row["raw"]},
                                          {"role":"user","content":retry}]
            else:
                prefix = examples(a) if variant == "fewshot" else ""
                content = prefix + "Current task:\n" + pilot.prompt(item,a) + "\n" + guidance(item,a)
                msgs = [{"role":"user","content":content}]
            yield (variant,i,a),msgs


def load_base():
    conf = json.loads((BASE/"config.json").read_text(encoding="utf-8"))
    spec = conf["spec"]
    if spec["ids"] != list(pilot.STAGE_IDS) or spec["k"] != 1:
        raise ValueError("Expected the original four questions with k=1.")
    if (spec["checker_sha256"] != auto.digest(pilot.__file__) or
            spec["runner_sha256"] != auto.digest(auto.__file__)):
        raise ValueError("Use the original pilot.py and auto_pilot.py from this run.")
    records = auto.read_log(BASE/"attempts.jsonl", spec)
    auto.report(spec, records)  # also rejects incomplete baselines
    return conf, records


def load_new(log, plan):
    results = {}
    if not log.exists():
        return results
    with log.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index >= len(plan) or not line.endswith("\n"):
                raise ValueError(f"Unexpected or truncated log at row {index+1}")
            (variant,i,a), msgs = plan[index]
            row = json.loads(line)
            n = 2 if variant in ("retry","feedback") else 1
            expected = auto.grade((i,a,n),row["raw"])
            if (row["variant"] != variant or row["messages"] != msgs or
                    any(row[k] != v for k,v in expected.items()) or
                    row["input_tokens"] <= 0 or row["output_tokens"] < 0 or row["elapsed_s"] < 0):
                raise ValueError(f"Invalid result at row {index+1}")
            results[variant,i,a] = row
    return results


def summarize(base, results):
    report = {}
    print("\nEach column counts questions. Routed includes one frozen ROUTE call per item.")
    print("variant       P/2   D/2   either/4   routed/4   D_unknown/4   routed_in   routed_out")
    for variant in ("baseline",) + VARIANTS:
        paths, routes, details = {}, [], {}
        for i in pilot.STAGE_IDS:
            route = base[i,"ROUTE",1]
            choice = route["choice"]
            for a in ("P","D"):
                initial = base[i,a,1]
                if variant == "baseline":
                    path = [initial]
                elif variant in ("retry","feedback"):
                    path = [initial] if initial["valid"] else [initial,results[variant,i,a]]
                else:
                    path = [results[variant,i,a]]
                paths[i,a] = path
            routes.append(route)
            if choice:
                routes.extend(paths[i,choice])
            details[i] = dict(choice=choice, P=paths[i,"P"][-1]["category"],
                              D=paths[i,"D"][-1]["category"],
                              routed=bool(choice and paths[i,choice][-1]["valid"]))
        p = sum(r["P"]=="valid" for r in details.values())
        d = sum(r["D"]=="valid" for r in details.values())
        solved = sum(r["routed"] for r in details.values())
        unknown = sum(r["D"]=="unknown" for r in details.values())
        costs = auto.metrics(routes)
        costs["solved"] = solved
        report[variant] = dict(proofs=p, countermodels=d, either=p+d, routed=costs,
                               d_unknown=unknown, per_item=details,
                               truncated=sum(path[-1]["finish"]=="length" for path in paths.values()),
                               categories=dict(Counter(path[-1]["category"] for path in paths.values())))
        print(f"{variant:12}  {p}/2   {d}/2     {p+d}/4        {solved}/4         {unknown}/4"
              f"       {costs['input_tokens']:7}      {costs['output_tokens']:7}")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan","run","report"], nargs="?", default="plan")
    args=parser.parse_args()
    conf, base=load_base()
    plan=list(tasks(base))
    print(f"Baseline verified: {len(base)} calls. Planned follow-ups: {len(plan)}.")
    if args.mode=="plan":
        for (v,i,a), msgs in plan:
            if i==pilot.STAGE_IDS[0] and v=="fewshot":
                print("\n",a,msgs[0]["content"])
        return
    log=OUT/"attempts.jsonl"
    manifest=OUT/"config.json"
    spec=conf["spec"]
    identity=dict(baseline=conf, baseline_log_sha256=auto.digest(BASE/"attempts.jsonl"),
                  experiment_sha256=auto.digest(__file__), variants=list(VARIANTS))
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))!=identity:
            raise ValueError("Existing output belongs to a different baseline or script.")
    elif log.exists():
        raise ValueError("Log exists without its matching config.")
    records=load_new(log,plan)
    if len(records)<len(plan):
        if args.mode=="report":
            raise ValueError("Collection incomplete. Use run to resume.")
        model=spec["model"]
        if Path(model).is_absolute() and not Path(model).is_dir():
            raise ValueError(f"Restore the original weights at {model} before running.")
        effective=dict(spec)
        if not Path(model).is_dir():
            effective["revision"]=conf["environment"]["resolved_revision"]
        env,generate=auto.load_engine(effective)
        if env!=conf["environment"]:
            changed=[k for k in env if env[k]!=conf["environment"].get(k)]
            raise ValueError(f"Environment differs from baseline: {changed}. Check the original environment.")
        OUT.mkdir(parents=True,exist_ok=True)
        manifest.write_text(auto.dump(identity)+"\n",encoding="utf-8")
        generate([{"role":"user","content":"Reply with OK."}],"ROUTE")
        with log.open("a",encoding="utf-8") as f:
            for (v,i,a),msgs in plan[len(records):]:
                reply=generate(msgs,a)
                n=2 if v in ("retry","feedback") else 1
                row=dict(variant=v,messages=msgs,**reply,**auto.grade((i,a,n),reply["raw"]))
                f.write(auto.dump(row)+"\n")
                f.flush()
                print(v,i,a,row["category"],flush=True)
        records=load_new(log,plan)
    if len(records)!=len(plan):
        raise ValueError("Unexpected number of answers.")
    report=summarize(base,records)
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(OUT/"summary.json")


if __name__=="__main__":
    main()
