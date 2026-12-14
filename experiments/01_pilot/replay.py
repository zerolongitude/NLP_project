"""Recheck the paired pilot offline, using only the Python standard library."""
import json
from pathlib import Path

import pilot


def replay():
    path = Path(__file__).parent / "data" / "pilot_stages_1_2.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {(i, a) for i in (1, 2) for a in ("P", "D")} | set(pilot.TASKS)
    records = {}
    for line, row in enumerate(rows, 1):
        i, act = key = (row["id"], row["action"])
        if key not in expected or key in records or row["model"] != "manual-pilot":
            raise ValueError(f"Unexpected or duplicate record at line {line}")
        item = pilot.ITEMS[i - 1]
        if row["prompt"] != pilot.prompt(item, act):
            raise ValueError(f"Prompt mismatch at line {line}")
        ok, category, _ = pilot.grade(item, act, row["raw"])
        if category != row["category"] or row["valid"] is not (None if act == "ROUTE" else ok):
            raise ValueError(f"Grade mismatch at line {line}")
        if act == "ROUTE":
            if row["choice"] != pilot.route_choice(row["raw"]) or row["format_valid"] is not ok:
                raise ValueError(f"Choice mismatch at line {line}")
        records[key] = row
    if set(records) != expected:
        raise ValueError(f"Missing records: {expected - set(records)}")

    print(f"Verified {len(records)} records")
    print("Stage 1: question, proof, counterexample")
    for i in (1, 2):
        print(f"{i:02d}", records[i, "P"]["category"], records[i, "D"]["category"])
    print("Stage 2: question, choice, proof, counterexample, routed success")
    for i, choice, p, d, selected in pilot.results(records):
        print(f"{i:02d}", choice, p, d, selected)
    print("Strategy    solved@one-certificate   solved@two-calls   total calls (two-call cap)")
    for policy in ("P", "D", "ROUTE"):
        one = two = calls = 0
        for i in pilot.STAGE_IDS:
            if policy == "ROUTE":
                calls += 1
                action = records[i, "ROUTE"]["choice"]
                if action not in ("P", "D"):
                    continue
            else:
                action = policy
            calls += 1
            success = records[i, action]["valid"]
            one += success
            if not success and policy != "ROUTE":
                calls += 1
                success = records[i, "D" if action == "P" else "P"]["valid"]
            two += success
        n = len(pilot.STAGE_IDS)
        print(f"{policy:10}  {one}/{n}                      {two}/{n}                {calls}")


if __name__ == "__main__":
    replay()
