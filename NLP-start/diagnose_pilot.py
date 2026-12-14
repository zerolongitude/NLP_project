"""Offline diagnostic after auto_pilot.py run --size 24 --k 1. No GPU required."""
from collections import Counter
import json
from pathlib import Path

import auto_pilot as auto
import pilot

ROOT = Path(__file__).resolve().parent


def analyze(spec, records):
    if spec["k"] != 1 or sorted(spec["ids"]) != list(range(1, 25)):
        raise ValueError("Expected a complete 24-question k=1 run.")
    auto.report(spec, records)
    data = []
    for i in spec["ids"]:
        item = pilot.ITEMS[i-1]
        correct = "P" if item[3] else "D"
        row = records[i, correct, 1]
        choice = records[i, "ROUTE", 1]["choice"]
        data.append(dict(id=i, rules=item[0], correct=correct, choice=choice,
                         route_ok=choice == correct, solved=row["valid"],
                         routed=choice == correct and row["valid"],
                         category=row["category"], finish=row["finish"],
                         first_feedback=row["feedback"]))
    return data


def describe(name, rows):
    def rate(subset, key):
        return f"{sum(x[key] for x in subset)}/{len(subset)}" if subset else "-"
    p = [x for x in rows if x["correct"] == "P"]
    d = [x for x in rows if x["correct"] == "D"]
    print(f"{name:17} {rate(rows,'route_ok'):8} {rate(p,'solved'):8} {rate(d,'solved'):8} "
          f"{rate(rows,'solved'):8} {rate(rows,'routed'):8}")


def main():
    folder = ROOT / "runs" / "pilot24-k1"
    config = folder / "config.json"
    if not config.exists():
        raise SystemExit("Run auto_pilot.py run --size 24 --k 1 with your model first.")
    spec = json.loads(config.read_text(encoding="utf-8"))["spec"]
    if spec["checker_sha256"] != auto.digest(pilot.__file__):
        raise SystemExit("Use the same pilot.py as the original run.")
    records = auto.read_log(folder / "attempts.jsonl", spec)
    rows = analyze(spec, records)
    print("Group             RouteOK  P(true)  D(false) Either   Routed")
    describe("All 24", rows)
    describe("Earlier four", [x for x in rows if x["id"] in pilot.STAGE_IDS])
    describe("Remaining 20", [x for x in rows if x["id"] not in pilot.STAGE_IDS])
    for rules, title in [("C","Commutative"),("A","Associative"),("I","Idempotent"),("AI","Assoc + idem")]:
        describe(title, [x for x in rows if x["rules"] == rules])
    print("Either = solved if the correct branch is chosen; Routed = choice correct AND certificate valid.")
    for a in ("P","D"):
        print(a, "on eligible items:", dict(Counter(x["category"] for x in rows if x["correct"]==a)))
    print("Solved with the correct direction but missed by router:",
          [x["id"] for x in rows if x["solved"] and not x["route_ok"]])
    print("Correct direction selected but certificate failed:",
          [x["id"] for x in rows if x["route_ok"] and not x["solved"]])
    print("Truncated calls (all 72):", sum(r["finish"]=="length" for r in records.values()))
    sample=records[14,"P",1]
    print("Q14 one-step proof:", sample["category"], sample["raw"][:500])
    target = folder/"diagnostics.json"
    target.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
