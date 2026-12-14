"""Offline strict vs notation-normalized proof scores, with unchanged D and ROUTE.
Usage: python notation_audit.py [--limit 8192]. Keep pilot.py and auto_pilot.py unchanged.
"""
import argparse
import json
from pathlib import Path

import auto_pilot as auto
import pilot

ROOT = Path(__file__).resolve().parent / "runs"
DEV = list(pilot.STAGE_IDS)
ALL = list(range(1, 25))
REST = [i for i in ALL if i not in DEV]


def term(s):
    # One pair around the entire expression only. Never assign internal precedence.
    s = s.strip()
    try:
        pilot.parse(s)
    except ValueError:
        s = "(" + s + ")"
        pilot.parse(s)
    return "".join(s.split())


def normalize(raw):
    # No problem, reference answer or previous feedback is used to convert notation.
    obj = json.loads(raw)
    steps = obj.get("steps") if isinstance(obj, dict) else None
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32 or not all(isinstance(s, str) for s in steps):
        raise ValueError("Not a step list")
    if all("=" not in s for s in steps):
        chain = [term(s) for s in steps]
    elif all(s.count("=") == 1 for s in steps):
        chain = []
        for equation in steps:
            left, right = map(term, equation.split("="))
            if not chain:
                chain.append(left)
            if chain[-1] != left:
                raise ValueError("Disconnected chain")
            chain.append(right)
    else:
        raise ValueError("Mixed or ambiguous notation")
    return dict(obj, steps=chain)


def regrade(records):
    out, changes = records.copy(), []
    for key, row in records.items():
        i, action, _ = key
        if action != "P" or row["category"] != "format":
            continue
        answer = row.get("final_answer", row["raw"])
        try:
            obj = normalize(answer)
        except (ValueError, RecursionError):
            continue
        result = auto.grade(key, auto.dump(obj))
        out[key] = {**row, **result}
        changes.append(dict(id=i, original=answer, normalized=obj["steps"],
                            category=result["category"], feedback=result["feedback"]))
    return out, changes


def read(folder, ids):
    spec = dict(ids=ids, k=1)
    rows = auto.read_log(folder / "attempts.jsonl", spec)
    auto.report(spec, rows)
    return rows


def scores(rows, ids):
    summary = auto.report(dict(ids=ids, k=1), rows)
    p = [i for i in ids if rows[i,"P",1]["valid"]]
    d = [i for i in ids if rows[i,"D",1]["valid"]]
    routed = [i for i in ids if rows[i,"ROUTE",1]["choice"] ==
              ("P" if i in p else "D" if i in d else "-")]
    # Policy costs replay independent calls; route includes the routing request.
    costs = {}
    for policy in ("P", "D", "PD", "DP", "route"):
        budget = "1" if policy in ("P","D") else "2"
        m = summary["budgets"][budget][policy]
        costs[policy] = {k:m[k] for k in ("solved","calls","input_tokens","output_tokens")}
    return dict(P=p, D=d, Either=sorted(p+d), Routed=routed, route_ok=summary["correct_routes"],
                replay=costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8192)
    args = parser.parse_args()
    pilot.selftest()
    path = ROOT / f"thinking-k1-t{args.limit}"
    runs = {"Thinking": read(path/"pilot4", DEV)}
    groups = {"pilot4":DEV}
    remaining = path/"remaining20"/"attempts.jsonl"
    if remaining.exists():
        if len(remaining.read_text(encoding="utf-8").splitlines()) < 60:
            print("Remaining 20 incomplete. Showing pilot only.")
        else:
            runs["Thinking"].update(read(remaining.parent, REST))
            groups.update(remaining20=REST, all24=ALL)
    if (ROOT/"pilot24-k1"/"attempts.jsonl").exists():
        runs["Direct"] = read(ROOT/"pilot24-k1", ALL)
        if (ROOT/"pilot24-explain-v1"/"attempts.jsonl").exists():
            import compare_reasoning as explain
            _, base, plan = explain.baseline()
            extra = explain.restore(explain.OUT/"attempts.jsonl", plan)
            if len(extra) != len(plan):
                raise SystemExit("Incomplete Explain log.")
            runs["Explain"] = {**base, **extra}
    report = {"audit_sha256":auto.digest(__file__), "checker_sha256":auto.digest(pilot.__file__),
              "groups":groups, "results":{}}
    print("Group        Model     Scoring      P     D   Either   Routed")
    for name, records in runs.items():
        subset = {k:v for k,v in records.items() if k[0] in groups.get("all24", DEV)}
        revised, changes = regrade(subset)
        result = {"changes": changes}
        for label, ids in groups.items():
            result[label] = {}
            for mode, rows in (("strict",subset), ("normalized",revised)):
                s = scores(rows, ids)
                result[label][mode] = s
                print(f"{label:12} {name:9} {mode:10} {len(s['P']):4} {len(s['D']):5} "
                      f"{len(s['Either']):5}/{len(ids):<2} {len(s['Routed']):5}/{len(ids)}")
        report["results"][name] = result
        print(name, "recovered proofs:", sorted(c["id"] for c in changes if c["category"]=="valid"))
    output = path / ("notation_audit24.json" if "all24" in groups else "notation_audit4.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
