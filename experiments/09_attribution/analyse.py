"""Attribute two-call failures and costs using only frozen 14B trajectories."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import runpy

import numpy as np

SEEDS = (1847, 2026, 42)
POLICIES = ("P", "D", "PD", "DP", "ROUTE", "ORACLE_TRUTH", "ORACLE_PATH")
IDS = list(range(25, 101))
BOOTSTRAP_SEED = 1847
BOOTSTRAP_DRAWS = 50000
PROOF_RADIUS = 3
CHECKER = "experiments/01_pilot/pilot.py"
PAIR_FIELDS = (
    "n", "d_solved", "dp_solved", "route_solved", "d_cost", "dp_cost", "route_cost",
    "pd_cost", "d_calls", "dp_calls", "route_calls", "d_input", "dp_input", "route_input",
    "dp_regret", "route_regret", "common", "common_dp_regret", "common_route_regret", "router_cost",
)
EXPECTED = {
    1847: {"no_valid_candidate": 44, "routing_loss": 1, "route_success": 31, "dp_success": 32},
    2026: {"no_valid_candidate": 48, "routing_loss": 7, "route_success": 21, "dp_success": 28},
    42: {"no_valid_candidate": 46, "routing_loss": 4, "route_success": 26, "dp_success": 30},
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def read_csv(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def index_calls(rows):
    pool = {(row["id"], row["action"]): row for row in rows}
    keys = {(i, action) for i in range(1, 101) for action in ("P", "D", "ROUTE")}
    if len(rows) != len(keys) or pool.keys() != keys:
        raise ValueError("Missing, duplicate, or unexpected 14B calls")
    return pool


def load_inputs(project):
    data = json.loads((project / "data/extension76.json").read_text(encoding="utf8"))
    assert len(data) == 76 and {row["id"] for row in data} == set(IDS)
    baseline = read_jsonl(project / "runs/05_routing/attempts.jsonl")
    extra = read_jsonl(project / "runs/07_seeds/attempts.jsonl")
    assert {row["base_seed"] for row in extra} == set(SEEDS[1:])
    pool = {SEEDS[0]: index_calls(baseline)}
    for seed in SEEDS[1:]:
        pool[seed] = index_calls([row for row in extra if row["base_seed"] == seed])
    return data, pool


def candidate_outcome(row):
    if row["valid"]:
        return "valid"
    return "at_output_limit" if row["finish"] == "length" else row["category"]


def evaluate_item(item, candidates):
    problem_id = item["id"]
    proof, disproof, router = (candidates[problem_id, a] for a in ("P", "D", "ROUTE"))
    reference = item["reference"]
    choice = router["choice"]
    eligible = candidates[problem_id, reference]
    passing = [row for row in (proof, disproof) if row["valid"]]
    if passing and (len(passing) != 1 or passing[0] is not eligible):
        raise ValueError(f"Contradictory certificate for item {problem_id}")
    paths = {
        "P": (proof,),
        "D": (disproof,),
        "PD": (proof,) if proof["valid"] else (proof, disproof),
        "DP": (disproof,) if disproof["valid"] else (disproof, proof),
        "ROUTE": (router, candidates[problem_id, choice]) if choice in ("P", "D") else (router,),
        "ORACLE_TRUTH": (eligible,),
        "ORACLE_PATH": tuple(passing) if passing else (proof, disproof),
    }
    solved = {name: int(any(row["valid"] for row in path)) for name, path in paths.items()}
    if solved["ROUTE"]:
        category = "route_success"
    elif passing:
        category = "routing_loss"
    else:
        category = "no_valid_candidate"
    miss = ""
    if category == "routing_loss":
        if choice in ("P", "D"):
            miss = "wrong_direction"
        else:
            miss = "route_at_output_limit" if router["finish"] == "length" else "invalid_route"
    return {
        "id": problem_id,
        "pair_id": item["pair_id"],
        "rule": item["rule"],
        "proof_distance": item.get("proof_distance"),
        "reference": reference,
        "route_choice": choice or "invalid",
        "proof_valid": solved["P"],
        "disproof_valid": solved["D"],
        "any_valid": solved["DP"],
        "dp_solved": solved["DP"],
        "route_solved": solved["ROUTE"],
        "failure_category": category,
        "eligible_outcome": candidate_outcome(eligible),
        "routing_loss_reason": miss,
        "router_output_tokens": router["output_tokens"],
        "costs": {name: sum(row["output_tokens"] for row in path) for name, path in paths.items()},
        "inputs": {name: sum(row["input_tokens"] for row in path) for name, path in paths.items()},
        "calls": {name: len(path) for name, path in paths.items()},
        "solved": solved,
    }


def flatten(outcome, seed):
    row = {"seed": seed}
    row.update({
        key: value for key, value in outcome.items()
        if key not in ("costs", "inputs", "calls", "solved")
    })
    for policy in POLICIES:
        tag = policy.lower()
        row[tag + "_tokens"] = outcome["costs"][policy]
        row[tag + "_input_tokens"] = outcome["inputs"][policy]
        row[tag + "_calls"] = outcome["calls"][policy]
        row[tag + "_solved"] = outcome["solved"][policy]
        row[tag + "_regret_tokens"] = (
            outcome["costs"][policy] - outcome["costs"]["ORACLE_PATH"]
            if outcome["solved"][policy]
            else ""
        )
    return row


def summarize(outcomes):
    summaries = []
    for seed in (*SEEDS, "overall"):
        subset = outcomes if seed == "overall" else [row for row in outcomes if row["seed"] == seed]
        counts = Counter(row["failure_category"] for row in subset)
        n = len(subset)
        summaries.append({
            "seed": seed,
            "n": n,
            "no_valid_candidate": counts["no_valid_candidate"],
            "routing_loss": counts["routing_loss"],
            "route_success": counts["route_success"],
            "dp_success": sum(row["dp_solved"] for row in subset),
            "no_valid_candidate_pct": round(100 * counts["no_valid_candidate"] / n, 3),
            "routing_loss_pct": round(100 * counts["routing_loss"] / n, 3),
            "route_success_pct": round(100 * counts["route_success"] / n, 3),
            "dp_success_pct": round(100 * sum(row["dp_solved"] for row in subset) / n, 3),
        })
    return summaries


def summarize_costs(outcomes):
    rows = []
    for seed in (*SEEDS, "overall"):
        subset = outcomes if seed == "overall" else [row for row in outcomes if row["seed"] == seed]
        for policy in POLICIES:
            solved = sum(row["solved"][policy] for row in subset)
            tokens = sum(row["costs"][policy] for row in subset)
            regret = sum(
                row["costs"][policy] - row["costs"]["ORACLE_PATH"]
                for row in subset if row["solved"][policy]
            )
            rows.append({
                "seed": seed,
                "policy": policy,
                "n": len(subset),
                "solved": solved,
                "calls": sum(row["calls"][policy] for row in subset),
                "input_tokens": sum(row["inputs"][policy] for row in subset),
                "output_tokens": tokens,
                "tokens_per_success": round(tokens / solved, 3) if solved else "",
                "oracle_regret_tokens": regret,
                "oracle_regret_per_success": round(regret / solved, 3) if solved else "",
            })
    return rows


def aggregate(outcomes):
    totals = Counter(n=len(outcomes))
    for row in outcomes:
        for policy in ("D", "DP", "ROUTE"):
            tag = policy.lower()
            totals[tag + "_solved"] += row["solved"][policy]
            totals[tag + "_cost"] += row["costs"][policy]
            totals[tag + "_calls"] += row["calls"][policy]
            totals[tag + "_input"] += row["inputs"][policy]
        totals["router_cost"] += row["router_output_tokens"]
        totals["pd_cost"] += row["costs"]["PD"]
        oracle = row["costs"]["ORACLE_PATH"]
        dp_extra = row["costs"]["DP"] - oracle
        route_extra = row["costs"]["ROUTE"] - oracle
        if row["solved"]["DP"]:
            totals["dp_regret"] += dp_extra
        if row["solved"]["ROUTE"]:
            assert row["solved"]["DP"]
            totals["route_regret"] += route_extra
            totals["common"] += 1
            totals["common_dp_regret"] += dp_extra
            totals["common_route_regret"] += route_extra
    return totals


def pair_arrays(outcomes):
    groups = defaultdict(list)
    for row in outcomes:
        groups[row["pair_id"]].append(row)
    assert len(groups) == 38
    arrays = []
    for pair_id in sorted(groups):
        rows = groups[pair_id]
        ids = {row["id"] for row in rows}
        assert len(ids) == 2 and {row["reference"] for row in rows} == {"P", "D"}
        assert len(rows) == 6 and {(row["id"], row["seed"]) for row in rows} == set(product(ids, SEEDS))
        totals = aggregate(rows)
        arrays.append([totals[key] for key in PAIR_FIELDS])
    return np.asarray(arrays, dtype=np.int64)


def ratio(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def fallback_probability(totals, match):
    if match == "cost":
        low, high, target = (totals[key] for key in ("d_cost", "dp_cost", "route_cost"))
    elif match == "coverage":
        low, high, target = (totals[key] for key in ("d_solved", "dp_solved", "route_solved"))
    else:
        raise ValueError(f"Unknown match target: {match}")
    low, high, target = np.broadcast_arrays(low, high, target)
    if np.any(high < low):
        raise ValueError("Fallback endpoints must be ordered")
    probability = np.zeros(low.shape, dtype=float)
    np.divide(target - low, high - low, out=probability, where=high != low)
    if match == "cost":
        return np.where(target >= high, 1.0, np.clip(probability, 0, 1)), target >= low
    return np.clip(probability, 0, 1), target <= high


def fallback_expectation(totals, q):
    return {
        key: totals["d_" + key] + q * (totals["dp_" + key] - totals["d_" + key])
        for key in ("solved", "cost", "calls", "input")
    }


def router_budget(totals):
    q, feasible = fallback_probability(totals, "coverage")
    fallback = fallback_expectation(totals, q)
    overhead = totals["router_cost"]
    solver = totals["route_cost"] - overhead
    if np.any(solver < 0):
        raise ValueError("Routing output cost exceeds the cost of the replayed path")
    headroom = np.where(feasible, fallback["cost"] - solver, np.nan)
    return dict(
        feasible=feasible,
        fallback_probability=q,
        fallback_solved=fallback["solved"],
        fallback_output_tokens=fallback["cost"],
        selected_solver_output_tokens=solver,
        actual_router_output_tokens=overhead,
        router_output_per_run=ratio(overhead, totals["n"]),
        break_even_output_per_run=ratio(headroom, totals["n"]),
        needed_cut_pct=100 * (1 - ratio(headroom, overhead)),
    )


def interval_rows(specs, points, draws):
    intervals = []
    for (name, unit), estimate, sample in zip(specs, points, draws, strict=True):
        finite = sample[np.isfinite(sample)]
        lo, hi = np.quantile(finite, [0.025, 0.975]) if len(finite) else (None, None)
        intervals.append(dict(
            metric=name, estimate=round(float(estimate), 3) if np.isfinite(estimate) else "",
            lower=round(float(lo), 3) if lo is not None else "",
            upper=round(float(hi), 3) if hi is not None else "", unit=unit, draws_used=len(finite),
        ))
    return intervals


def interval_statistics(arrays, draws):
    totals = dict(zip(PAIR_FIELDS, arrays.sum(axis=0)))
    boot = dict(zip(PAIR_FIELDS, arrays[draws].sum(axis=1).T))

    def metrics(t):
        q_cost, cost_feasible = fallback_probability(t, "cost")
        q_coverage, coverage_feasible = fallback_probability(t, "coverage")
        cost_match = fallback_expectation(t, q_cost)
        coverage_match = fallback_expectation(t, q_coverage)
        threshold = router_budget(t)
        return (
            100 * ratio(t["dp_solved"] - t["route_solved"], t["n"]),
            100 * (1 - ratio(t["route_cost"], t["dp_cost"])),
            ratio(t["dp_cost"], t["dp_solved"]) - ratio(t["route_cost"], t["route_solved"]),
            ratio(t["dp_regret"], t["dp_solved"]),
            ratio(t["route_regret"], t["route_solved"]),
            100 * ratio(t["route_solved"] - t["d_solved"], t["n"]),
            np.where(cost_feasible, 100 * ratio(cost_match["solved"] - t["route_solved"], t["n"]), np.nan),
            np.where(coverage_feasible, 100 * (1 - ratio(coverage_match["cost"], t["route_cost"])), np.nan),
            ratio(t["common_dp_regret"], t["common"]),
            ratio(t["common_route_regret"], t["common"]),
            ratio(t["common_route_regret"] - t["common_dp_regret"], t["common"]),
            100 * (1 - ratio(t["dp_cost"], t["pd_cost"])),
            100 * (1 - ratio(t["route_cost"] + t["route_input"], t["dp_cost"] + t["dp_input"])),
            threshold["break_even_output_per_run"],
            threshold["router_output_per_run"],
            threshold["needed_cut_pct"],
        )

    specs = (
        ("DP minus ROUTE resolution", "percentage_points"),
        ("ROUTE output tokens saved", "percent"),
        ("DP minus ROUTE tokens per success", "tokens"),
        ("DP oracle-path regret per success", "tokens"),
        ("ROUTE oracle-path regret per success", "tokens"),
        ("ROUTE minus D-only resolution", "percentage_points"),
        ("Fallback minus ROUTE resolution at up to ROUTE output cost", "percentage_points"),
        ("Fallback output tokens saved at at least ROUTE coverage", "percent"),
        ("DP oracle-path regret on common successes", "tokens"),
        ("ROUTE oracle-path regret on common successes", "tokens"),
        ("ROUTE minus DP oracle-path regret on common successes", "tokens"),
        ("DP output tokens saved relative to PD", "percent"),
        ("ROUTE token savings counting input and output equally", "percent"),
        ("Break-even router output at at least ROUTE coverage", "tokens_per_item_run"),
        ("Observed router output", "tokens_per_item_run"),
        ("Router output cut needed for break-even", "percent"),
    )
    return interval_rows(specs, metrics(totals), metrics(boot))


def router_budget_rows(outcomes):
    records = []
    for seed in (*SEEDS, "overall"):
        subset = outcomes if seed == "overall" else [row for row in outcomes if row["seed"] == seed]
        totals = aggregate(subset)
        row = router_budget(totals)
        records.append(dict(seed=seed, n=len(subset), route_solved=totals["route_solved"],
                            **{key: round(float(value), 6) if np.isfinite(value) else ""
                               for key, value in row.items()}))
    return records


def budget_comparison(outcomes):
    records = []
    for seed in (*SEEDS, "overall"):
        subset = outcomes if seed == "overall" else [row for row in outcomes if row["seed"] == seed]
        totals = aggregate(subset)
        for policy, prefix in (("D-only", "d"), ("DP", "dp"), ("ROUTE", "route")):
            q = 0 if policy == "D-only" else 1 if policy == "DP" else ""
            records.append(budget_row(seed, policy, totals["n"], q, True, {
                key: totals[prefix + "_" + key] for key in ("solved", "cost", "calls", "input")
            }))
        for policy, match in (("Fallback at ROUTE budget", "cost"), ("Fallback at ROUTE coverage", "coverage")):
            q, feasible = fallback_probability(totals, match)
            values = fallback_expectation(totals, q) if feasible else None
            records.append(budget_row(seed, policy, totals["n"], float(q), bool(feasible), values))
    return records


def budget_row(seed, policy, n, q, feasible, values):
    return dict(seed=seed, policy=policy, n=n,
                fallback_probability=round(q, 6) if q != "" and feasible else "", feasible=int(feasible),
                solved=round(float(values["solved"]), 3) if feasible else "",
                solve_pct=round(100 * float(values["solved"]) / n, 3) if feasible else "",
                input_tokens=round(float(values["input"]), 3) if feasible else "",
                output_tokens=round(float(values["cost"]), 3) if feasible else "",
                calls=round(float(values["calls"]), 3) if feasible else "")


def crosscheck(project, outcomes):
    expected = read_csv(project / "results/07_seeds/scores.csv")
    names = {"P": "P", "D": "D", "PD": "PD", "DP": "DP", "ROUTE": "route"}
    for seed in SEEDS:
        subset = [row for row in outcomes if row["seed"] == seed]
        for policy, old_name in names.items():
            old = next(
                row for row in expected
                if row["split"] == "extension76" and row["grading"] == "strict"
                and row["mode"] == "matched" and row["solver"] == "14B"
                and row["policy"] == old_name and row["router"] in ("", "14B")
                and int(row["seed"]) == seed
            )
            assert {row["id"] for row in subset if row["solved"][policy]} == set(map(int, old["solved_ids"].split()))
            assert sum(row["solved"][policy] for row in subset) == int(old["solved"])
            assert sum(row["costs"][policy] for row in subset) == int(old["output_tokens"])
            assert sum(row["inputs"][policy] for row in subset) == int(old["input_tokens"])
            assert sum(row["calls"][policy] for row in subset) == int(old["calls"])
    old_items = {
        (int(row["id"]), int(row["seed"])): row
        for row in read_csv(project / "results/08_routers/items.csv")
        if row["split"] == "extension76"
    }
    assert len(old_items) == 228
    for row in outcomes:
        old = old_items[row["id"], row["seed"]]
        assert row["reference"] == old["reference"]
        assert row["proof_valid"] == int(old["valid14_P"])
        assert row["disproof_valid"] == int(old["valid14_D"])


def diagnostic_rows(outcomes):
    rows = []

    def add(seed, analysis, group, sample, field):
        for label, count in sorted(Counter(row[field] for row in sample).items()):
            rows.append(dict(seed=seed, analysis=analysis, group=group, outcome=label,
                             count=count, n=len(sample), pct=round(100 * count / len(sample), 3)))

    for seed in (*SEEDS, "overall"):
        subset = outcomes if seed == "overall" else [row for row in outcomes if row["seed"] == seed]
        for branch in ("P", "D"):
            add(seed, "eligible_branch", branch, [r for r in subset if r["reference"] == branch],
                "eligible_outcome")
        add(seed, "routing_loss", "all", [r for r in subset if r["routing_loss_reason"]],
            "routing_loss_reason")
    for distance in sorted({r["proof_distance"] for r in outcomes if r["reference"] == "P"}):
        add("overall", "proof_distance", distance,
            [r for r in outcomes if r["reference"] == "P" and r["proof_distance"] == distance],
            "eligible_outcome")
    for rule in sorted({r["rule"] for r in outcomes}):
        for branch in ("P", "D"):
            add("overall", "rule_and_branch", f"{rule}:{branch}",
                [r for r in outcomes if r["rule"] == rule and r["reference"] == branch],
                "eligible_outcome")
    return rows


def notation_sensitivity(project):
    policies = {"P": "P", "D": "D", "DP": "DP", "route": "ROUTE"}
    grades = ("strict", "normalized")
    by_seed = {}
    for row in read_csv(project / "results/07_seeds/scores.csv"):
        if (row["split"], row["mode"], row["solver"]) != ("extension76", "matched", "14B"):
            continue
        if row["grading"] not in grades or row["policy"] not in policies:
            continue
        if row["router"] not in ("", "14B"):
            continue
        ids = set(map(int, row["solved_ids"].split()))
        assert ids <= set(IDS) and len(ids) == int(row["solved"])
        by_seed[int(row["seed"]), row["grading"], policies[row["policy"]]] = ids
    rows = []
    for seed in (*SEEDS, "overall"):
        seeds = SEEDS if seed == "overall" else (seed,)
        for grade in grades:
            counts = Counter()
            for s in seeds:
                wins = {policy: by_seed[s, grade, policy] for policy in policies.values()}
                assert wins["DP"] == wins["P"] | wins["D"] and wins["ROUTE"] <= wins["DP"]
                for policy, ids in wins.items():
                    assert by_seed[s, "strict", policy] <= ids
                    counts[policy] += len(ids)
                assert wins["D"] == by_seed[s, "strict", "D"]
            rows.append(dict(seed=seed, grading=grade, n=len(seeds) * len(IDS),
                             p_solved=counts["P"], d_solved=counts["D"], dp_solved=counts["DP"],
                             route_solved=counts["ROUTE"], dp_minus_route=counts["DP"] - counts["ROUTE"]))
    return rows


def certificate_probe(task, checker):
    _, lhs, rhs = task
    for source, verdict, cert in (
        ("and_table", "D", {"table": [[0, 0], [0, 1]]}),
        ("one_rewrite", "P", {"steps": [lhs, rhs]}),
    ):
        if checker["check"](task, verdict, cert)[0]:
            return dict(source=source, verdict=verdict, certificate=cert)
    return None


def probe_records(data, checker):
    records = {}
    for item in data:
        task = tuple(item[key] for key in ("rule", "lhs", "rhs"))
        hit = certificate_probe(task, checker)
        if hit is not None and hit["verdict"] != item["reference"]:
            raise ValueError(f"Probe certificate disagrees with item {item['id']}")
        records[item["id"]] = hit
    return records


def prechecked_outcomes(outcomes, probes, sources):
    rows = []
    for row in outcomes:
        hit = probes[row["id"]]
        if hit is None or hit["source"] not in sources:
            rows.append(row)
            continue
        rows.append({**row, "router_output_tokens": 0,
                     **{key: dict.fromkeys(row[key], value) for key, value in (
                         ("costs", 0), ("inputs", 0), ("calls", 0), ("solved", 1),
                     )}})
    return rows


def precheck_summary(split, outcomes, probes):
    records = []
    for mode, sources in (("none", ()), ("and_only", ("and_table",)),
                          ("rewrite_only", ("one_rewrite",)), ("both", ("and_table", "one_rewrite"))):
        replay = prechecked_outcomes(outcomes, probes, sources)
        hit_ids = {i for i, hit in probes.items() if hit is not None and hit["source"] in sources}
        for seed in (*SEEDS, "overall"):
            chosen = [row for row in replay if seed == "overall" or row["seed"] == seed]
            totals = aggregate(chosen)
            for policy, prefix in (("D-only", "d"), ("DP", "dp"), ("ROUTE", "route")):
                records.append(dict(
                    split=split, seed=seed, precheck=mode, policy=policy, unique_items=len(probes),
                    unique_probe_hits=len(hit_ids), item_runs=len(chosen),
                    probe_hit_runs=sum(row["id"] in hit_ids for row in chosen),
                    solved=totals[prefix + "_solved"], output_tokens=totals[prefix + "_cost"],
                    input_tokens=totals[prefix + "_input"], calls=totals[prefix + "_calls"],
                ))
    return records


def precheck_intervals(gated, arrays, draws):
    def unpack(x):
        return dict(zip(PAIR_FIELDS, np.moveaxis(x, -1, 0), strict=True))

    def metrics(x, y):
        a, b = unpack(x), unpack(y)
        q, feasible = fallback_probability(b, "cost")
        match = fallback_expectation(b, q)
        return (
            100 * ratio(b["dp_solved"] - a["dp_solved"], a["n"]),
            100 * (1 - ratio(b["dp_cost"], a["dp_cost"])),
            100 * ratio(b["route_solved"] - a["route_solved"], a["n"]),
            100 * (1 - ratio(b["route_cost"], a["route_cost"])),
            100 * ratio(b["d_solved"] - b["route_solved"], b["n"]),
            100 * (1 - ratio(b["d_cost"], b["route_cost"])),
            np.where(feasible, 100 * ratio(match["solved"] - b["route_solved"], b["n"]), np.nan),
        )

    specs = (
        ("Prechecked DP minus DP resolution", "percentage_points"),
        ("Prechecked DP output tokens saved relative to DP", "percent"),
        ("Prechecked ROUTE minus ROUTE resolution", "percentage_points"),
        ("Prechecked ROUTE output tokens saved relative to ROUTE", "percent"),
        ("Prechecked D-only minus prechecked ROUTE resolution", "percentage_points"),
        ("Prechecked D-only output tokens saved relative to prechecked ROUTE", "percent"),
        ("Prechecked fallback minus prechecked ROUTE resolution at up to ROUTE cost", "percentage_points"),
    )
    adjusted = pair_arrays(gated)
    return interval_rows(specs, metrics(arrays.sum(axis=0), adjusted.sum(axis=0)),
                         metrics(arrays[draws].sum(axis=1), adjusted[draws].sum(axis=1)))


def rewrite_ball(term, rule, radius, rewrites):
    parents = {term: None}
    frontier = [term]
    for _ in range(radius):
        next_frontier = []
        for node in frontier:
            for other in rewrites(node, rule):
                if other not in parents:
                    parents[other] = node
                    next_frontier.append(other)
        frontier = next_frontier
    return parents


def ancestors(node, parents):
    path = []
    while node is not None:
        path.append(node)
        node = parents[node]
    return path


def render(term):
    return term if isinstance(term, str) else f"({render(term[0])}*{render(term[1])})"


def symbolic_solve(task, checker, radius=PROOF_RADIUS):
    rule, lhs, rhs = task
    check = checker["check"]
    for count, entries in enumerate(product(range(2), repeat=4), 1):
        cert = {"table": [list(entries[:2]), list(entries[2:])]}
        if check(task, "D", cert)[0]:
            return dict(verdict="D", certificate=cert, tables_checked=count, rewrite_states=0)
    parse = checker["parse"]
    left = rewrite_ball(parse(lhs), rule, radius, checker["rewrites"])
    right = rewrite_ball(parse(rhs), rule, radius, checker["rewrites"])
    seen = len(left) + len(right)
    for node in left:
        if node in right:
            path = ancestors(node, left)[::-1] + ancestors(node, right)[1:]
            if len(path) < 2:
                continue
            cert = {"steps": [render(term) for term in path]}
            if not check(task, "P", cert)[0]:
                raise ValueError("Symbolic search emitted an invalid rewrite chain")
            return dict(verdict="P", certificate=cert, tables_checked=count, rewrite_states=seen)
    return dict(verdict="UNKNOWN", certificate=None, tables_checked=count, rewrite_states=seen)


def symbolic_baselines(data, outcomes, checker):
    records = []
    for item in data:
        task = tuple(item[key] for key in ("rule", "lhs", "rhs"))
        answer = symbolic_solve(task, checker)
        if answer["verdict"] not in ("UNKNOWN", item["reference"]):
            raise ValueError(f"Symbolic certificate disagrees with item {item['id']}")
        records.append(dict(id=item["id"], **answer))
    counts = Counter(row["verdict"] for row in records)
    disproved = {row["id"] for row in records if row["verdict"] == "D"}
    model_rows = [row for row in outcomes if row["id"] not in disproved]
    return dict(
        unique_items=len(data), domain_size=2, rewrite_radius_per_endpoint=PROOF_RADIUS,
        proof_certificates=counts["P"], countermodel_certificates=counts["D"],
        unresolved=counts["UNKNOWN"], tables_checked=sum(r["tables_checked"] for r in records),
        hybrid=dict(item_runs=len(outcomes), symbolic_disproofs=len(outcomes) - len(model_rows),
                    llm_proofs=sum(row["solved"]["P"] for row in model_rows), llm_calls=len(model_rows),
                    llm_output_tokens=sum(row["costs"]["P"] for row in model_rows)),
        certificates=records,
    )


def case_records(data, pool, checker):
    items = {row["id"]: row for row in data}
    records = []
    for case, i, seed in (("wrong_direction", 26, 1847), ("route_at_output_limit", 56, 2026),
                          ("route_at_output_limit", 56, 42)):
        item = items[i]
        assert evaluate_item(item, pool[seed])["routing_loss_reason"] == case
        task = tuple(item[key] for key in ("rule", "lhs", "rhs"))
        row = pool[seed][i, "D"]
        cert = json.loads(row["raw"])
        assert checker["check"](task, "D", cert)[0]
        left, right = map(checker["parse"], task[1:])
        variables = sorted(set(task[1] + task[2]) & set("xyzw"))
        for values in product(range(2), repeat=len(variables)):
            env = dict(zip(variables, values))
            lhs, rhs = (checker["evaluate"](term, env, cert["table"]) for term in (left, right))
            if lhs != rhs:
                break
        else:
            raise ValueError(f"No witness for recorded countermodel for item {i}")
        calls = {a: {k: pool[seed][i, a][k] for k in (
            "choice", "category", "finish", "output_tokens", "valid"
        )} for a in ("P", "D", "ROUTE")}
        records.append(dict(case=case, id=i, seed=seed, laws=item["laws"], lhs=task[1], rhs=task[2],
                            table=cert["table"], witness=env, lhs_value=lhs, rhs_value=rhs, calls=calls))
    return records


def make_figures(project, summaries, costs, budgets, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = project / "paper/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    navy, teal, clay, gray = "#17344B", "#147B73", "#C2643C", "#DCE4EA"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 10})

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.19, top=0.75)
    fig.text(0.02, 0.92, "Where do two-call attempts fail?", fontsize=18, weight="bold", color=navy)
    fig.text(0.02, 0.845, "76 extension identities / Same 14B candidates / Three decoding seeds", color="#425B71")
    labels = ["route_success", "routing_loss", "no_valid_candidate"]
    titles = ["ROUTE success", "Available candidate missed by ROUTE", "No valid P or D candidate"]
    colors = [teal, clay, gray]
    x = np.arange(3)
    bottom = np.zeros(3)
    for label, title, color in zip(labels, titles, colors):
        values = np.array([next(row for row in summaries if row["seed"] == seed)[label] for seed in SEEDS])
        ax.bar(x, values, bottom=bottom, color=color, width=0.62, label=title)
        for j, value in enumerate(values):
            if value:
                ax.text(j, bottom[j] + value / 2, str(value), ha="center", va="center",
                        color="white" if label != "no_valid_candidate" else navy,
                        weight="bold", fontsize=11)
        bottom += values
    ax.set_xticks(x, [f"Seed {seed}" for seed in SEEDS])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Item-runs out of 76", color=navy)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EDF1F4")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(figure_dir / f"failure_decomposition.{ext}", dpi=180)
    plt.close(fig)

    selected = ("DP", "ROUTE")
    markers = {"DP": "o", "ROUTE": "s"}
    palette = {"DP": navy, "ROUTE": clay}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.75, wspace=0.32)
    fig.text(0.02, 0.92, "Token savings do not imply cheaper verified solutions", fontsize=17, weight="bold", color=navy)
    fig.text(0.02, 0.845, "Frozen 14B trajectories / Small points: seeds / Large points: pooled mean", color="#425B71")
    for policy in selected:
        rows = [row for row in costs if row["policy"] == policy and row["seed"] != "overall"]
        overall = next(row for row in costs if row["policy"] == policy and row["seed"] == "overall")
        ax.scatter([row["output_tokens"] / 1000 for row in rows], [row["solved"] for row in rows],
                   s=32, color=palette[policy], alpha=0.45, marker=markers[policy])
        ax.scatter([overall["output_tokens"] / 3000], [overall["solved"] / 3], s=105,
                   color=palette[policy], marker=markers[policy], label=policy, zorder=4)
    ax.set_title("A  Total output and verified solutions", loc="left", color=navy, weight="bold")
    ax.set_xlabel("Mean output tokens per seed (thousands)", color=navy)
    ax.set_ylabel("Mean solutions out of 76", color=navy)
    ax.grid(color="#EDF1F4")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5)

    width = 0.29
    for k, policy in enumerate(selected):
        rows = [next(row for row in costs if row["policy"] == policy and row["seed"] == seed)
                for seed in SEEDS]
        positions = x + (k - 0.5) * width
        bx.bar(positions, [row["tokens_per_success"] / 1000 for row in rows], width=width,
               color=palette[policy], label=policy)
    bx.set_xticks(x, [str(seed) for seed in SEEDS])
    bx.set_title("B  Output tokens per verified solution", loc="left", color=navy, weight="bold")
    bx.set_xlabel("14B solver seed", color=navy)
    bx.set_ylabel("Thousand tokens / success", color=navy)
    bx.grid(axis="y", color="#EDF1F4")
    bx.set_axisbelow(True)
    bx.legend(frameon=False, fontsize=8.5)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(figure_dir / f"cost_resolution.{ext}", dpi=180)
    plt.close(fig)

    overall = {row["policy"]: row for row in budgets if row["seed"] == "overall"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.2, 3.15), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.20, top=0.87, wspace=0.39)

    def coords(name):
        row = overall[name]
        return row["output_tokens"] / (row["n"] * 1000), row["solve_pct"]

    d, dp, route = (coords(name) for name in ("D-only", "DP", "ROUTE"))
    matched_budget = coords("Fallback at ROUTE budget")
    matched_coverage = coords("Fallback at ROUTE coverage")
    ax.plot(*zip(d, dp), color=teal, linewidth=2, label="Randomized proof fallback")
    ax.plot(*zip(route, matched_budget), linestyle=":", color=clay)
    ax.plot(*zip(route, matched_coverage), linestyle=":", color=clay)
    for point in (matched_budget, matched_coverage):
        ax.scatter(*point, s=36, facecolors="white", edgecolors=teal, zorder=3)
    for point, name, marker, color, offset in (
        (d, "D-only", "o", teal, (5, -13)), (dp, "DP", "o", teal, (-12, 9)),
        (route, "ROUTE", "s", clay, (4, -14)),
    ):
        ax.scatter(*point, s=44, color=color, marker=marker, zorder=4)
        ax.annotate(name, point, xytext=offset, textcoords="offset points", color=color, fontsize=9)
    ax.set_title("A  At the same token cost", loc="left", color=navy, weight="bold")
    ax.set_xlabel("Output tokens per item-run (thousands)", color=navy)
    ax.set_ylabel("Verified item-runs (%)", color=navy)
    ax.set_xlim(d[0] - 0.55, dp[0] + 0.55)
    ax.set_ylim(d[1] - 1.4, dp[1] + 1.7)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)

    eligible = {branch: {r["outcome"]: r["count"] for r in diagnostics
                         if r["seed"] == "overall" and r["analysis"] == "eligible_branch" and r["group"] == branch}
                for branch in ("P", "D")}
    failure_labels = (
        ("Verified", ("valid",), teal), ("Format", ("format",), clay),
        ("Output cap", ("at_output_limit",), "#9B6816"),
        ("Other", ("endpoints", "rewrite", "target", "premise", "unknown"), gray),
    )
    left = np.zeros(2)
    for label, categories, color in failure_labels:
        values = [sum(eligible[a].get(key, 0) for key in categories) for a in ("P", "D")]
        bx.barh([0, 1], values, left=left, height=0.43, color=color, label=label)
        for y, value in enumerate(values):
            if value >= 9:
                bx.text(left[y] + value / 2, y, str(value), ha="center", va="center",
                        color=navy if label == "Other" else "white", fontsize=9, weight="bold")
        left += values
    assert all(left == len(IDS) * len(SEEDS) / 2)
    bx.set_title("B  Correct-direction attempts", loc="left", color=navy, weight="bold")
    bx.set_yticks([0, 1], ["Proof", "Disproof"])
    bx.invert_yaxis()
    bx.set_xlabel("Attempts out of 114 per branch", color=navy)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=8.5)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    ax.grid(color="#EDF1F4")
    for ext in ("png", "pdf"):
        fig.savefig(figure_dir / f"routing_tradeoff.{ext}", dpi=180, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def make_router_budget_figure(project, thresholds):
    import matplotlib.pyplot as plt

    navy, teal, clay = "#17344B", "#147B73", "#C2643C"
    pooled = next(row for row in thresholds if row["seed"] == "overall")
    n = pooled["n"]
    limit = pooled["break_even_output_per_run"]
    observed = pooled["router_output_per_run"]
    solver = pooled["selected_solver_output_tokens"] / n
    fallback = pooled["fallback_output_tokens"] / n
    right = max(limit, observed) * 1.2
    fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(8.1, 2.7), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.84, wspace=0.36)
    ax.axhline(fallback / 1000, color=teal, linestyle="--", label="Matched-coverage fallback")
    ax.plot([0, right / 1000], [solver / 1000, (solver + right) / 1000], color=navy,
            label="Frozen ROUTE choices")
    for x, label, color, offset in (
        (limit, f"Break-even: {limit:,.0f}", teal, (-42, 15)),
        (observed, f"Observed: {observed:,.0f}", clay, (-66, 8)),
    ):
        ax.scatter(x / 1000, (solver + x) / 1000, color=color, s=38, zorder=4)
        ax.annotate(label, (x / 1000, (solver + x) / 1000), xytext=offset,
                    textcoords="offset points", color=color, fontsize=8.5)
    ax.set_xlim(0, right / 1000)
    ax.set_ylim(solver / 1000 - 0.45, (solver + right) / 1000 + 0.55)
    ax.set_xlabel("Router output per item-run (thousands)", fontsize=9)
    ax.set_ylabel("Total output per item-run (thousands)", fontsize=9)
    ax.set_title("A  Holding 78 solved runs fixed", loc="left", color=navy, weight="bold", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#EDF1F4")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    table_ax.set_title("B  Dependence on decoding seed", loc="left", color=navy, weight="bold", fontsize=11)
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[["Pooled" if row["seed"] == "overall" else str(row["seed"]),
                   f'{row["router_output_per_run"]:,.0f}', f'{row["break_even_output_per_run"]:,.0f}']
                  for row in thresholds],
        colLabels=["Seed", "Observed", "Break-even"], cellLoc="center", colLoc="center",
        colWidths=[0.26, 0.36, 0.38], bbox=[0, 0.19, 1, 0.72],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if r in (0, len(thresholds)):
            cell.set_facecolor("#E8EFF2")
            cell.get_text().set_weight("bold")
        cell.get_text().set_color(navy)
    table_ax.text(0.5, 0.09, "Output tokens per item-run", ha="center", fontsize=8, color=navy)
    for ext in ("png", "pdf"):
        fig.savefig(project / f"paper/figures/router_break_even.{ext}", dpi=180, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def analyse(project, plots=True):
    data, pool = load_inputs(project)
    outcomes = []
    for seed in SEEDS:
        for item in data:
            outcome = evaluate_item(item, pool[seed])
            outcome["seed"] = seed
            outcomes.append(outcome)
    assert len(outcomes) == 228
    crosscheck(project, outcomes)
    for seed in SEEDS:
        counts = Counter(row["failure_category"] for row in outcomes if row["seed"] == seed)
        counts["dp_success"] = sum(row["dp_solved"] for row in outcomes if row["seed"] == seed)
        assert dict(counts) == EXPECTED[seed], (seed, counts)

    checker = runpy.run_path(str(project / CHECKER))
    summaries = summarize(outcomes)
    costs = summarize_costs(outcomes)
    budgets = budget_comparison(outcomes)
    thresholds = router_budget_rows(outcomes)
    diagnostics = diagnostic_rows(outcomes)
    notation = notation_sensitivity(project)
    symbolic = symbolic_baselines(data, outcomes, checker)
    cases = case_records(data, pool, checker)
    arrays = pair_arrays(outcomes)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(arrays), size=(BOOTSTRAP_DRAWS, len(arrays)))
    intervals = interval_statistics(arrays, draws)
    older = json.loads((project / "data/dataset.json").read_text(encoding="utf8"))
    development_pairs = {item["pair_id"] for item in older if item["split"] == "pilot4"}
    older = [item for item in older if item["pair_id"] not in development_pairs]
    older_outcomes = [dict(evaluate_item(item, pool[seed]), seed=seed) for seed in SEEDS for item in older]
    probes = probe_records(data, checker)
    older_probes = probe_records(older, checker)
    gated = prechecked_outcomes(outcomes, probes, ("and_table", "one_rewrite"))
    prechecks = precheck_summary("extension76", outcomes, probes)
    prechecks += precheck_summary("original_without_development_pairs", older_outcomes, older_probes)
    matched_gated = budget_comparison(gated)
    gated_intervals = precheck_intervals(gated, arrays, draws)
    certificates = {
        split: [dict(id=i, **probe) for i, probe in sorted(values.items()) if probe is not None]
        for split, values in (("extension76", probes), ("original_without_development_pairs", older_probes))
    }
    totals = aggregate(outcomes)
    status = {
        "item_runs": len(outcomes),
        "pairs": len(arrays),
        "seeds": list(SEEDS),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "totals": {
            "no_valid_candidate": len(outcomes) - totals["dp_solved"],
            "routing_loss": totals["dp_solved"] - totals["route_solved"],
            "route_success": totals["route_solved"],
            "dp_success": totals["dp_solved"],
            "common_success": totals["common"],
        },
        "inputs": {
            "data": sha256(project / "data/extension76.json"),
            "original_data": sha256(project / "data/dataset.json"),
            "solver_1847": sha256(project / "runs/05_routing/attempts.jsonl"),
            "solver_new_seeds": sha256(project / "runs/07_seeds/attempts.jsonl"),
            "reference_scores": sha256(project / "results/07_seeds/scores.csv"),
            "reference_items": sha256(project / "results/08_routers/items.csv"),
            "checker": sha256(project / CHECKER),
        },
        "bootstrap": "Resample complete true/false pairs including the same three recorded seeds. Intervals are conditional on the logs; the budget and coverage matches are refit in each draw.",
        "fallback": "Attempt D once, then attempt P with probability q on failure. Cost and coverage rows are post-hoc expectations, not a per-item token cap or a deployed policy.",
        "fallback_boundaries": "Use q=1 if DP fits below the ROUTE budget and q=0 if D already meets ROUTE coverage. Infeasible matches are excluded from that interval; draws_used reports the denominator.",
        "oracle_path": "On a resolved item-run, use its valid logged candidate. On unresolved rows the legacy full-coverage bookkeeping charges both calls; this is not a cost lower bound.",
        "regret": "The two-policy contrast uses only common successes. Other rows are policy-specific conditional means and should not be compared directly.",
        "router_break_even": "Minimum randomized fallback cost at at least the observed ROUTE coverage minus the selected candidate cost. Hold choices, solver outputs, and coverage fixed. Negative values mean even free routing cannot match the comparator's tokens.",
        "precheck": "Check one Boolean AND table, then one direct rewrite. On a verified hit, skip all LLM calls; otherwise keep the frozen policy path unchanged. CPU work is not counted as model output tokens. The older split excludes both members of every development pair.",
    }
    output = project / "results/09_attribution"
    for name, rows in (
        ("item_outcomes", [flatten(row, row["seed"]) for row in outcomes]),
        ("failure_summary", summaries), ("policy_costs", costs), ("pair_intervals", intervals),
        ("budget_comparison", budgets), ("router_break_even", thresholds),
        ("failure_diagnostics", diagnostics), ("notation_sensitivity", notation),
        ("precheck_policies", prechecks), ("precheck_intervals", gated_intervals),
        ("precheck_budget_comparison", matched_gated),
    ):
        write_csv(output / f"{name}.csv", rows)
    for name, payload in (("status", status), ("symbolic_baseline", symbolic), ("cases", cases),
                          ("precheck_certificates", certificates)):
        (output / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    if plots:
        make_figures(project, summaries, costs, budgets, diagnostics)
        make_router_budget_figure(project, thresholds)
    print(json.dumps(status["totals"], indent=2))
    for row in intervals:
        print(row)
    return outcomes, summaries, costs, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    analyse(args.project.resolve(), plots=not args.no_plot)


if __name__ == "__main__":
    main()
