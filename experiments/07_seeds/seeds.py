"""Repeat 14B routing and certificate generation under two new decoding seeds."""
import argparse
import csv
import io
import json
from pathlib import Path
import statistics
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen"))
import cross
from cross import auto, audit, read, require, write

OUT = HERE / "results"
LOG = OUT / "attempts.jsonl"
CFG = OUT / "config.json"
SEEDS = (1847, 2026, 42)
TARGET = {"pilot": 12, "original": 144, "run": 296, "full": 600}
LABEL = {144: "original", 296: "routing", 600: "full"}
HASHES = {
    "output14/config.json": "d50dd6859b3ef78ad4ae7741bfe1874562d8acf1137c639501eecd3c8d6b833f",
    "output14/attempts.jsonl": "4d19d51403790dd4f45d85dbc575ae06ff84a5c3e98a8c29247928ae8b6efa54",
    "4b_2026.jsonl": "f8a0134e68e4894b19f8a1527553ca168b177779d3671a55868a47ada344bb62",
    "4b_42.jsonl": "f2743582bd58d31496d76bfe521e3656fdd0aab87e76ec18409894ce39792ea0",
}
ALL = audit.ALL + cross.NEW


def request(old, key, seed):
    return dict(messages=old[key]["messages"], seed=old[key]["seed"] + seed - SEEDS[0])


def verify(row, key, req, spec):
    expected = dict(**req, **auto.grade(key, row["raw"]))
    require(all(row[k] == v for k, v in expected.items()), f"Changed task or grade {key}")
    require(0 < row["input_tokens"] <= 1024 and 0 < row["output_tokens"] <= spec["limit"],
            "Bad token count")
    require(row["closed"] or not row["raw"], "Final answer without closing marker")
    require(row["finish"] in ("stop", "length"), "Unexpected finish reason")


def prepare():
    for name, expected in HASHES.items():
        require(auto.digest(cross.ROOT/name) == expected, "Changed input " + name)
    small, spec = cross.prepare()
    old = cross.load(small, spec)
    require(len(old) == 300 and spec["seed"] == SEEDS[0], "Expected 300 frozen 14B calls")
    order = list(old)
    four = {1847: small}
    for seed in SEEDS[1:]:
        rows = (cross.ROOT/f"4b_{seed}.jsonl").read_text(encoding="utf8").splitlines()
        four[seed] = {}
        for k, line in zip(order[:72], rows, strict=True):
            row = json.loads(line)
            verify(row, k, request(old, k, seed), spec)
            four[seed][k] = row
    parts = [order[:72], order[72:148], order[148:]]
    require(set(parts[0]) == {(i, a, 1) for i in audit.ALL for a in ("ROUTE", "P", "D")},
            "Unexpected original split")
    require(set(parts[1]) == {(i, "ROUTE", 1) for i in cross.NEW}, "Unexpected router split")
    require(set(parts[2]) == {(i, a, 1) for i in cross.NEW for a in ("P", "D")},
            "Unexpected solver split")
    plan = []
    for part in parts:
        for seed in SEEDS[1:]:
            for j in range(0, len(part), spec["batch"]):
                batch = {k: request(old, k, seed) for k in part[j:j+spec["batch"]]}
                plan.append((seed, batch))
    require(len(plan) == 150 and all(len(b) == 4 for _, b in plan), "Bad batch plan")
    protocol = dict(engine=spec, inputs=HASHES, seeds=list(SEEDS), stages=TARGET,
                    runner=auto.digest(__file__))
    return four, old, plan, protocol


def load(plan, protocol):
    if CFG.exists():
        require(read(CFG) == dict(protocol=protocol, environment=read(cross.OUT/"config.json")["environment"]),
                "Different protocol or runtime. Keep this run separate.")
    if not LOG.exists():
        return []
    require(CFG.exists(), "Missing results/config.json")
    rows = [json.loads(x) for x in LOG.read_text(encoding="utf8").splitlines()]
    require(len(rows) % 4 == 0 and len(rows) <= TARGET["full"], "Incomplete or extra batch")
    for j, row in enumerate(rows):
        seed, batch = plan[j//4]
        key = list(batch)[j%4]
        require(row["base_seed"] == seed, "Out-of-order seed")
        verify(row, key, batch[key], protocol["engine"])
    return rows


def collect(plan, protocol, rows, target, checkpoint):
    if len(rows) >= target:
        print("Target already reached. No GPU needed.")
        return
    spec = protocol["engine"]
    env, generate = cross.engine(spec)
    write(CFG, auto.dump(dict(protocol=protocol, environment=env)) + "\n")
    start = time.monotonic()
    for j in range(len(rows)//4, target//4):
        seed, batch = plan[j]
        print(f"Batch {j+1}/{target//4} | seed {seed}", [k[:2] for k in batch], flush=True)
        new = generate(list(batch), batch)
        if all(not r["closed"] and r["finish"] == "stop" for r in new):
            raise RuntimeError("Missing closing markers. Check template.")
        for (key, req), row in zip(batch.items(), new, strict=True):
            row["base_seed"] = seed
            verify(row, key, req, spec)
        rows.extend(new)
        write(LOG, "".join(auto.dump(r)+"\n" for r in rows))
        print(f"Saved {len(rows)}/{target} | {(time.monotonic()-start)/60:.1f} min",
              [(r["choice"] or r["category"], r["output_tokens"]) for r in new], flush=True)
        if len(rows) in LABEL and len(rows) < target:
            checkpoint(load(plan, protocol))


def csv_file(name, data):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(data[0]))
    w.writeheader()
    w.writerows(data)
    write(OUT/name, buf.getvalue())


def ids_text(ids):
    return " ".join(map(str, sorted(ids)))


def analyse(four, old, rows):
    logs = {1847: old, 2026: {}, 42: {}}
    for r in rows:
        logs[r["base_seed"]][r["id"], r["action"], 1] = r
    scores, summary, details, contrasts, routers = [], [], [], [], []
    splits = {"original24": audit.ALL}
    if len(rows) >= 296:
        splits.update(extension76=cross.NEW, pooled100=ALL)
    for split, ids in splits.items():
        full = split == "original24" or len(rows) == 600
        for s in SEEDS:
            r = [logs[s][i,"ROUTE",1] for i in ids]
            routers.append(dict(split=split, router="14B", seed=s, n=len(ids),
                                correct=sum(x["choice"] == cross.truth(x["id"]) for x in r),
                                invalid=sum(not x["choice"] for x in r),
                                length=sum(x["finish"] == "length" for x in r),
                                output_tokens=sum(x["output_tokens"] for x in r)))
        for i in ids:
            choices = [logs[s][i,"ROUTE",1]["choice"] or "invalid" for s in SEEDS]
            details.append(dict(split=split, id=i, reference=cross.truth(i),
                                route_1847=choices[0], route_2026=choices[1], route_42=choices[2],
                                stable=int(len(set(choices)) == 1),
                                route_correct_count=choices.count(cross.truth(i)),
                                routed_wins=sum(any(x["valid"] for x in cross.path(
                                    logs[s] if full else old, logs[s], i, "route")) for s in SEEDS),
                                solver_seeds="matched" if full else "1847"))
        for grade in ("strict", "normalized"):
            def graded(log):
                return log if grade == "strict" else audit.regrade(log)[0]
            fixed = {"4B": graded(four[1847]), "14B": graded(old)}
            series = {}
            for s in SEEDS:
                def add(mode, solver, pool, policy, router="", source=None):
                    paths = {i: cross.path(pool, source, i, policy) for i in ids}
                    wins = {i for i, seq in paths.items() if any(x["valid"] for x in seq)}
                    calls = [x for seq in paths.values() for x in seq]
                    fields = dict(split=split, grading=grade, mode=mode, solver=solver,
                                  policy=policy, router=router, n=len(ids))
                    row = dict(**fields, seed=s, solved=len(wins), calls=len(calls),
                               input_tokens=sum(x["input_tokens"] for x in calls),
                               output_tokens=sum(x["output_tokens"] for x in calls),
                               solved_ids=ids_text(wins))
                    scores.append(row)
                    series.setdefault((mode, solver, policy, router), []).append((row, wins, fields))
                    return wins
                for name, pool in fixed.items():
                    before = add("fixed_solver", name, pool, "route", "4B_1847", four[1847])
                    after = add("fixed_solver", name, pool, "route", "14B", logs[s])
                    contrasts.append(dict(split=split, grading=grade, solver_1847=name,
                                          router14_seed=s, router4_seed=1847,
                                          solved_4=len(before), solved_14=len(after),
                                          delta=len(after)-len(before), gained=ids_text(after-before),
                                          lost=ids_text(before-after)))
                if full:
                    pool = graded(logs[s])
                    for p in ("P","D","PD","DP"):
                        add("matched", "14B", pool, p)
                    add("matched", "14B", pool, "route", "14B", logs[s])
                    if split == "original24":
                        small = graded(four[s])
                        add("matched", "4B", small, "DP")
                        add("matched", "4B", small, "route", "4B", four[s])
                        add("matched", "4B", small, "route", "14B", logs[s])
                        add("matched", "14B", pool, "route", "4B", four[s])
            for group in series.values():
                records, wins, cols = zip(*group)
                counts = [x["solved"] for x in records]
                assert len(counts) == 3
                all_wins, any_wins = set.intersection(*wins), set.union(*wins)
                summary.append(dict(**cols[0], s1847=counts[0], s2026=counts[1], s42=counts[2],
                                    mean_pct=round(100*statistics.mean(counts)/len(ids),3),
                                    sd_pp=round(100*statistics.stdev(counts)/len(ids),3),
                                    always=len(all_wins), sometimes=len(any_wins-all_wins),
                                    never=len(ids)-len(any_wins),
                                    mean_output=round(statistics.mean(x["output_tokens"] for x in records),1)))
    for r in summary:
        if r["grading"] == "strict" and r["solver"] == "14B" and (
                r["policy"] == "DP" or r["router"] == "14B"):
            print(r["split"], r["mode"], r["policy"], "solved (1847/2026/42):",
                  r["s1847"], r["s2026"], r["s42"], "of", r["n"])
    for name, table in [("scores",scores),("summary",summary),("items",details),
                        ("router_changes",contrasts),("routes",routers)]:
        csv_file(name+".csv", table)


def report(four, old, rows):
    n = len(rows)
    if n not in LABEL:
        print(f"{n} calls saved. Use 'python -u seeds.py run' or 'python -u seeds.py full' to continue.")
        return
    analyse(four, old, rows)
    status = dict(stage=LABEL[n], new_calls=n, log_sha256=auto.digest(LOG),
                  input_tokens=sum(x["input_tokens"] for x in rows),
                  output_tokens=sum(x["output_tokens"] for x in rows))
    write(OUT/"status.json", auto.dump(status)+"\n")
    dst = HERE/f"seeds14-{LABEL[n]}.zip"
    tmp = dst.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ["config.json","attempts.jsonl","scores.csv","summary.csv","items.csv",
                     "router_changes.csv","routes.csv","status.json"]:
            z.write(OUT/name, "results/"+name)
        for name in ["README.md", "seeds.py"]:
            z.write(HERE/name, name)
    tmp.replace(dst)
    print("Saved", dst, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan","report",*TARGET])
    args = parser.parse_args()
    four, old, plan, protocol = prepare()
    rows = load(plan, protocol)
    print("Verified 300 baseline 14B calls, 300 baseline 4B calls and 144 extra 4B calls.")
    print("Reuse 1847. New decoding seeds 2026 and 42. Saved:", len(rows), flush=True)
    print("Cumulative targets: pilot 12 | original 144 | run 296 | full 600")
    if args.command == "plan":
        print("Model:", cross.MODEL)
        return
    if args.command in TARGET:
        collect(plan, protocol, rows, TARGET[args.command], lambda rr: report(four, old, rr))
        rows = load(plan, protocol)
    report(four, old, rows)


if __name__ == "__main__":
    main()
