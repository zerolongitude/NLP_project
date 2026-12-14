"""Paired 24-item prompt comparison. Put beside auto_pilot.py on AutoDL."""
import argparse
import json
from collections import Counter
from pathlib import Path

import auto_pilot as auto
import pilot

ROOT = Path(__file__).resolve().parent / "runs"
BASE = ROOT / "pilot24-k1"
OUT = ROOT / "pilot24-explain-v1"


def task(prompt):
    instruction = "Return only a JSON object"
    end = 'If unable, return only {"unknown":true}. Do not include Markdown or commentary.'
    if prompt.count(instruction) != 1 or not prompt.endswith(end):
        raise ValueError("Unexpected baseline prompt; check pilot.py.")
    body = prompt[:-len(end)].replace(instruction, "The final answer must be a JSON object")
    return (body + 'If unable, use {"unknown":true} as the final answer. '
            'First give a brief mathematical justification in plain text (at most 80 words). '
            'Then put the final JSON object alone on the last line. No Markdown.')


def evaluate(key, raw):
    # Accept bare JSON as before, or a single final line. Never search for a
    # passing candidate in the explanation, repair formulas or use the labels.
    answer = raw.strip()
    style = "bare"
    try:
        json.loads(answer)
    except (ValueError, RecursionError):
        if "\n" in answer:
            answer = answer.splitlines()[-1].strip()
            style = "last_line"
        try:
            json.loads(answer)
        except (ValueError, RecursionError):
            style = "unparsed"
    return dict(final_answer=answer, extraction=style, **auto.grade(key, answer))


def baseline():
    path = BASE / "config.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Put this script beside the original auto_pilot.py.")
    conf = json.loads(path.read_text(encoding="utf-8"))
    spec = conf["spec"]
    if spec["k"] != 1 or spec["ids"] != list(range(1, 25)):
        raise SystemExit("Expected the 24-item k=1 baseline.")
    if (spec["runner_sha256"] != auto.digest(auto.__file__) or
            spec["checker_sha256"] != auto.digest(pilot.__file__)):
        raise SystemExit("Use the original auto_pilot.py and pilot.py from pilot24-k1.")
    records = auto.read_log(BASE / "attempts.jsonl", spec)
    auto.report(spec, records)
    plan = [(k, [dict(role="user", content=task(r["messages"][0]["content"]))])
            for k, r in records.items() if k[1] != "ROUTE"]
    return conf, records, plan


def restore(log, plan):
    rows = {}
    if log.exists():
        with log.open(encoding="utf-8") as stream:
            for j, line in enumerate(stream):
                if j >= len(plan) or not line.endswith("\n"):
                    raise ValueError(f"Unexpected or incomplete log row {j+1}")
                key, msgs = plan[j]
                row = json.loads(line)
                expected = evaluate(key, row["raw"])
                if row["messages"] != msgs or any(row[k] != v for k, v in expected.items()):
                    raise ValueError(f"Log mismatch at row {j+1}")
                rows[key] = row
    return rows


def summarize(spec, records):
    report = auto.report(spec, records)
    branches = [r for k, r in records.items() if k[1] != "ROUTE"]
    result = {"solved_ids": [], "routed_ids": [],
              "truncated": sum(r["finish"] == "length" for r in branches),
              "branch_output_tokens": sum(r["output_tokens"] for r in branches),
              "extraction": dict(Counter(r.get("extraction", "strict") for r in branches))}
    for a in ("P", "D"):
        eligible = [r for r in branches if r["action"] == a and
                    bool(pilot.ITEMS[r["id"]-1][3]) == (a == "P")]
        result[a] = dict(Counter(r["category"] for r in eligible))
        for r in eligible:
            i = r["id"]
            if r["valid"]:
                result["solved_ids"].append(i)
                if records[i, "ROUTE", 1]["choice"] == a:
                    result["routed_ids"].append(i)
    result["budgets"] = report["budgets"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run", "report"])
    args = parser.parse_args()
    pilot.selftest()
    conf, old, plan = baseline()
    spec = conf["spec"]
    config, log = OUT / "config.json", OUT / "attempts.jsonl"
    meta = dict(baseline=conf, log_hash=auto.digest(BASE / "attempts.jsonl"),
                script_hash=auto.digest(__file__))
    if config.exists():
        if json.loads(config.read_text(encoding="utf-8")) != meta:
            raise SystemExit("Run settings changed. Preserve the existing run and use its original files.")
    elif log.exists():
        raise SystemExit("Found a log without a config. Check the output folder.")
    rows = restore(log, plan)
    print(f"Baseline: {len(old)} calls. Reusing 24 routes. New P/D: {len(rows)}/{len(plan)} complete.")
    if args.mode == "plan":
        print(spec["model"], spec["max_tokens"])
        print(plan[0][1][0]["content"])
        return
    if len(rows) < len(plan):
        if args.mode == "report":
            raise SystemExit("Incomplete. Resume with python compare_reasoning.py run")
        env, generate = auto.load_engine(dict(spec))
        if env != conf["environment"]:
            raise SystemExit("Runtime or model changed. Use the original environment and weights.")
        OUT.mkdir(parents=True, exist_ok=True)
        if not config.exists():
            config.write_text(auto.dump(meta)+"\n", encoding="utf-8")
        with log.open("a", encoding="utf-8") as f:
            for key, msgs in plan[len(rows):]:
                response = generate(msgs, key[1])
                row = dict(messages=msgs, **response, **evaluate(key, response["raw"]))
                f.write(auto.dump(row)+"\n")
                f.flush()
                print(key[:2], row["category"], row["finish"], flush=True)
        rows = restore(log, plan)
    new = {k:r for k,r in old.items() if k[1] == "ROUTE"}
    new.update(rows)
    results = {"baseline": summarize(spec, old), "explain": summarize(spec, new)}
    print("Group      P/12 D/12 Either/24 Routed/24 Truncated/48 OutputTokens")
    for label, r in results.items():
        print(f"{label:10} {r['P'].get('valid',0):4} {r['D'].get('valid',0):4} "
              f"{len(r['solved_ids']):9} {len(r['routed_ids']):9} {r['truncated']:12} "
              f"{r['branch_output_tokens']:12}")
    print("Explain P:", results["explain"]["P"], "D:", results["explain"]["D"])
    print("Extraction:", results["explain"]["extraction"])
    before, after = (set(r["solved_ids"]) for r in results.values())
    print("Gained:", sorted(after-before), "Lost:", sorted(before-after))
    target = OUT / "summary.json"
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
