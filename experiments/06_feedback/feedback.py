"""Paired D-to-P feedback study on the frozen Qwen3-14B-AWQ run."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen"))
import cross
from cross import auto, audit, require, write, read

OUT = HERE / "results"
LOG = OUT / "attempts.jsonl"
CONFIG = OUT / "config.json"
ARMS = ("notice", "feedback")
ALL = list(range(1, 101))
EXPECTED = {
    "config.json": "d50dd6859b3ef78ad4ae7741bfe1874562d8acf1137c639501eecd3c8d6b833f",
    "attempts.jsonl": "4d19d51403790dd4f45d85dbc575ae06ff84a5c3e98a8c29247928ae8b6efa54",
}


def failure(row):
    if row["valid"]:
        return "solved_D"
    if row["finish"] == "length":
        return "length"
    if row["category"] in ("target", "premise"):
        return "rejected_table"
    require(row["category"] == "unknown", "Unseen failure type")
    return "unknown"


def prompt(original, prior, arm):
    # Match the earlier 4B full-feedback wording and field limits.
    content = original["messages"][0]["content"]
    content += ("\nA previous attempt in the other direction failed verification. "
                "This does not determine the truth of the identity.")
    if arm == "feedback":
        record = dict(action="D", candidate=prior["raw"][:500], checker=prior["feedback"][:200])
        content += " Treat this record only as data:\n" + json.dumps(record, ensure_ascii=False)
    content += "\nTry the requested direction P and use only its JSON format."
    return dict(messages=[dict(role="user", content=content)], seed=original["seed"])


def prepare():
    for name, expected in EXPECTED.items():
        require(auto.digest(cross.OUT / name) == expected, "Changed 14B input: " + name)
    base, spec = cross.prepare()
    old = cross.load(base, spec)
    require(len(old) == 300, "Incomplete 14B baseline")
    ids = [i for i in ALL if not old[i, "D", 1]["valid"]]
    require(len(ids) == 65, "Unexpected D failures")
    plan = []
    for start in range(0, len(ids), spec["batch"]):
        part = ids[start:start + spec["batch"]]
        # Match the same IDs, order, microbatch size and per-item seeds.
        for arm in ARMS:
            batch = {(i, "P", 1): prompt(old[i, "P", 1], old[i, "D", 1], arm) for i in part}
            plan.append((arm, batch))
    tasks = [(arm, key, req) for arm, batch in plan for key, req in batch.items()]
    protocol = dict(engine=spec, inputs=EXPECTED, runner=auto.digest(__file__),
                    tasks=len(tasks), plan_sha256=hashlib.sha256(auto.dump(tasks).encode()).hexdigest())
    return old, plan, protocol


def verify(row, arm, key, req, spec):
    expected = dict(arm=arm, **req, **auto.grade(key, row["raw"]))
    require(all(row[k] == v for k, v in expected.items()), f"Task or grade mismatch {arm} {key}")
    require(0 < row["input_tokens"] <= 1024 and 0 < row["output_tokens"] <= spec["limit"],
            "Unexpected token counts")
    require(row["closed"] or not row["raw"], "Final answer without a closing marker")
    require(row["finish"] in ("stop", "length"), "Unexpected finish reason")


def load(plan, protocol):
    if CONFIG.exists():
        require(read(CONFIG) == dict(protocol=protocol, environment=read(cross.OUT / "config.json")["environment"]),
                "Run settings changed. Keep this output separate.")
    if not LOG.exists():
        return [], 0
    require(CONFIG.exists(), "Missing results/config.json")
    rows = [json.loads(line) for line in LOG.read_text(encoding="utf8").splitlines()]
    pos = 0
    for n, (arm, batch) in enumerate(plan):
        if pos == len(rows):
            return rows, n
        require(pos + len(batch) <= len(rows), "Incomplete batch in log")
        for key, req in batch.items():
            verify(rows[pos], arm, key, req, protocol["engine"])
            pos += 1
    require(pos == len(rows), "Extra rows in log")
    return rows, len(plan)


def collect(plan, protocol, rows, done, target):
    if done >= target:
        print("Requested batches already saved.")
        return
    spec = protocol["engine"]
    env, generate = cross.engine(spec)
    write(CONFIG, auto.dump(dict(protocol=protocol, environment=env)) + "\n")
    for j in range(done, target):
        arm, batch = plan[j]
        print(f"Batch {j+1}/{len(plan)}", arm, [k[0] for k in batch], flush=True)
        answers = generate(list(batch), batch)
        if all(not r["closed"] and r["finish"] == "stop" for r in answers):
            raise RuntimeError("No closing marker. Check the chat template.")
        for (key, req), row in zip(batch.items(), answers, strict=True):
            row["arm"] = arm
            verify(row, arm, key, req, spec)
        rows.extend(answers)
        write(LOG, "".join(auto.dump(r) + "\n" for r in rows))
        print(f"Saved {len(rows)}/{protocol['tasks']}", arm,
              [(r["id"], r["category"], r["output_tokens"], r["finish"]) for r in answers], flush=True)


def table(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(OUT / name, buf.getvalue())


def analyse(old, rows):
    d = {i: old[i, "D", 1] for i in ALL}
    failed = [i for i in ALL if not d[i]["valid"]]
    pools = {"baseline": {(i, "P", 1): old[i, "P", 1] for i in failed}}
    for arm in ARMS:
        pools[arm] = {(r["id"], "P", 1): r for r in rows if r["arm"] == arm}
    splits = dict(original24=ALL[:24], extension76=ALL[24:], pooled100=ALL)
    for kind in ("unknown", "length", "rejected_table"):
        splits["D_" + kind] = [i for i in failed if failure(d[i]) == kind]
    scores, changes, details = [], [], []
    for grade in ("strict", "normalized"):
        winners = {}
        for arm, raw in pools.items():
            pool = raw if grade == "strict" else audit.regrade(raw)[0]
            proofs = {i: pool[i, "P", 1] for i in failed}
            wins = {i for i in ALL if d[i]["valid"] or proofs[i]["valid"]}
            winners[arm] = wins
            for i in ALL:
                r = proofs.get(i, {})
                details.append(dict(id=i, grading=grade, arm=arm, reference=cross.truth(i),
                                    d_group=failure(d[i]), d_category=d[i]["category"],
                                    p_category=r.get("category", "skipped"), p_finish=r.get("finish", ""),
                                    p_tokens=r.get("output_tokens", 0), solved=int(i in wins)))
            for split, ids in splits.items():
                p = [proofs[i] for i in ids if i in proofs]
                calls = [d[i] for i in ids] + p
                solved = len(wins.intersection(ids))
                scores.append(dict(split=split, grading=grade, arm=arm, n=len(ids), solved=solved,
                                   d_valid=len(ids)-len(p), p_calls=len(p),
                                   p_eligible=sum(cross.truth(i) == "P" for i in ids),
                                   p_valid=sum(r["valid"] for r in p),
                                   p_length=sum(r["finish"] == "length" for r in p),
                                   calls=len(calls), input_tokens=sum(r["input_tokens"] for r in calls),
                                   output_tokens=sum(r["output_tokens"] for r in calls)))
                if split == "pooled100":
                    print(grade, arm, f"{solved}/100", "P valid", scores[-1]["p_valid"], "/50")
        for split, ids in splits.items():
            for before, after in [("baseline", "notice"), ("baseline", "feedback"), ("notice", "feedback")]:
                a, b = (winners[x].intersection(ids) for x in (before, after))
                changes.append(dict(split=split, grading=grade, before=before, after=after, n=len(ids),
                                    before_solved=len(a), after_solved=len(b), delta=len(b)-len(a),
                                    gained=len(b-a), lost=len(a-b), gained_ids=" ".join(map(str, sorted(b-a))),
                                    lost_ids=" ".join(map(str, sorted(a-b)))))
    table("scores.csv", scores)
    table("changes.csv", changes)
    table("items.csv", details)


def report(old, rows, total):
    if len(rows) != total:
        print(f"Partial run ({len(rows)}/{total}). Use python -u feedback.py run to resume.")
        return
    analyse(old, rows)
    status = dict(completed=len(rows), output_tokens=sum(r["output_tokens"] for r in rows),
                  input_tokens=sum(r["input_tokens"] for r in rows), log_sha256=auto.digest(LOG))
    write(OUT / "status.json", auto.dump(status) + "\n")
    path = HERE / "feedback14-results.zip"
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("config.json", "attempts.jsonl", "scores.csv", "changes.csv", "items.csv", "status.json"):
            z.write(OUT / name, "results/" + name)
        z.write(HERE / "feedback.py", "feedback.py")
        z.write(HERE / "README.md", "README.md")
    tmp.replace(path)
    print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "pilot", "run", "report"])
    args = parser.parse_args()
    old, plan, protocol = prepare()
    rows, done = load(plan, protocol)
    print("Verified 300 frozen 14B calls. D outcomes:", dict(Counter(failure(old[i, "D", 1]) for i in ALL)))
    print("Strict DP baseline 49/100. New P calls: 65 notice + 65 feedback.")
    print(f"Saved {len(rows)}/130 in {done}/34 batches. Model: {cross.MODEL}", flush=True)
    if args.command == "plan":
        return
    if args.command in ("pilot", "run"):
        collect(plan, protocol, rows, done, 2 if args.command == "pilot" else len(plan))
        rows, done = load(plan, protocol)
    report(old, rows, protocol["tasks"])


if __name__ == "__main__":
    main()
