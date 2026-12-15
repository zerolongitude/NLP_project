"""Rebuild the 14B cross-seed analysis from verified runs."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

PROJECT = Path(__file__).resolve().parents[2]
FIG = PROJECT / "paper/figures"
ROOT = PROJECT / "results/07_seeds"
SEEDS = (1847, 2026, 42)
SPLITS = {
    "extension76": list(range(25, 101)),
    "original24": list(range(1, 25)),
    "pooled100": list(range(1, 101)),
}


def read_rows(blob):
    return [json.loads(s) for s in blob.decode("utf8").splitlines()]


def index(rows):
    d = {(r["id"], r["action"]): r for r in rows}
    assert len(d) == len(rows) == 300
    return d


def load(frozen):
    raw = (PROJECT / "runs/07_seeds/attempts.jsonl").read_bytes()
    assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == (
        "af7c0e8072cafcb33d4a5170c6c0c12b2524eb7b8afc293f8ecca25df093eb72"
    )
    new = read_rows(raw)
    assert len(new) == 600
    scores = list(
        csv.DictReader((ROOT / "scores.csv").read_text(encoding="utf8").splitlines())
    )
    items = list(
        csv.DictReader((ROOT / "items.csv").read_text(encoding="utf8").splitlines())
    )
    pool = {1847: index(read_rows((frozen / "output14/attempts.jsonl").read_bytes()))}
    for seed in SEEDS[1:]:
        pool[seed] = index([r for r in new if r["base_seed"] == seed])
    small = index(
        [
            r
            for file in ("pilot4", "remaining20", "extension76")
            for r in read_rows((frozen / (file + ".jsonl")).read_bytes())
        ]
    )
    truth = {int(r["id"]): r["reference"] for r in items if r["split"] == "pooled100"}
    pairs = {
        r["id"]: r["pair_id"]
        for r in json.loads((frozen / "extension76.json").read_text("utf8"))
    }
    return pool, small, scores, truth, pairs


def save(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def run(frozen):
    pool, small, scores, truth, pairs = load(frozen)
    matrix, policies, values, misses = [], [], {}, []
    for split, ids in SPLITS.items():
        for sol, candidates in pool.items():
            good = {i for i in ids if candidates[i, truth[i]]["valid"]}
            for route, router in {"4B": small, **pool}.items():
                choices = {i: router[i, "ROUTE"]["choice"] for i in ids}
                solved = {i for i in good if choices[i] == truth[i]}
                lost = good - solved
                calls = [router[i, "ROUTE"] for i in ids] + [
                    candidates[i, a] for i, a in choices.items() if a
                ]
                values[split, route, sol] = solved
                matrix.append(
                    dict(
                        split=split,
                        router="4B" if route == "4B" else "14B",
                        router_seed=1847 if route == "4B" else route,
                        solver14_seed=sol,
                        correct=sum(choices[i] == truth[i] for i in ids),
                        dp=len(good),
                        solved=len(solved),
                        proof=sum(truth[i] == "P" for i in solved),
                        disproof=sum(truth[i] == "D" for i in solved),
                        gap=len(lost),
                        missed_ids=" ".join(map(str, sorted(lost))),
                        calls=len(calls),
                        output_tokens=sum(x["output_tokens"] for x in calls),
                    )
                )
                if route != sol:
                    continue
                for i in sorted(lost):
                    misses.append(
                        dict(
                            split=split,
                            seed=sol,
                            id=i,
                            reference=truth[i],
                            choice=choices[i] or "invalid",
                            finish=router[i, "ROUTE"]["finish"],
                        )
                    )
                rows = {
                    r["policy"]: r
                    for r in scores
                    if r["split"] == split
                    and r["grading"] == "strict"
                    and r["mode"] == "matched"
                    and r["solver"] == "14B"
                    and int(r["seed"]) == sol
                    and r["router"] in ("", "14B")
                }
                for policy, wins in [("route", solved), ("DP", good)]:
                    assert set(map(int, rows[policy]["solved_ids"].split())) == wins
                assert matrix[-1]["output_tokens"] == int(
                    rows["route"]["output_tokens"]
                )
                policies.append(
                    dict(
                        split=split,
                        seed=sol,
                        route_correct=matrix[-1]["correct"],
                        proof=int(rows["P"]["solved"]),
                        disproof=int(rows["D"]["solved"]),
                        dp=len(good),
                        route=len(solved),
                        missed_d=sum(truth[i] == "D" for i in lost),
                        dp_calls=rows["DP"]["calls"],
                        route_calls=rows["route"]["calls"],
                        dp_output=rows["DP"]["output_tokens"],
                        route_output=rows["route"]["output_tokens"],
                    )
                )
    save("cross_seed.csv", matrix)
    save("matched.csv", policies)
    save("missed.csv", misses)
    # Reuse the same 38 pair draws across all conditions. Seeds are held fixed.
    ids = SPLITS["extension76"]
    group = defaultdict(list)
    for i in ids:
        group[pairs[i]].append(i)
    assert len(group) == 38 and all(len(p) == 2 for p in group.values())

    def win(r, s, i):
        return int(i in values["extension76", r, s])

    effects = {
        "14B vs 4B_1847 router, fixed solver 1847": [
            sum(win(r, 1847, i) for r in SEEDS) / 3 - win("4B", 1847, i) for i in ids
        ],
        "14B vs 4B_1847 router, all solver seeds": [
            sum(win(r, s, i) - win("4B", s, i) for r in SEEDS for s in SEEDS) / 9
            for i in ids
        ],
        "Matched 14B DP minus ROUTE": [
            sum(int(pool[s][i, truth[i]]["valid"]) - win(s, s, i) for s in SEEDS) / 3
            for i in ids
        ],
    }
    draws = np.random.default_rng(1847).integers(0, 38, (50000, 38))
    estimates = []
    for name, diff in effects.items():
        item = dict(zip(ids, diff))
        cluster = np.array([sum(item[i] for i in p) / 2 for p in group.values()])
        lo, hi = np.quantile(100 * cluster[draws].mean(axis=1), [0.025, 0.975])
        estimates.append(
            dict(
                contrast=name,
                mean_pp=round(cluster.mean() * 100, 3),
                lower_pp=round(lo, 3),
                upper_pp=round(hi, 3),
            )
        )
    print(estimates)
    save("pair_intervals.csv", estimates)
    plot(values, [r for r in policies if r["split"] == "extension76"])


def plot(values, rows):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 10}
    )
    navy, teal, sand = "#17344B", "#137F77", "#F2B455"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.25), width_ratios=[1, 1.06])
    fig.subplots_adjust(left=0.135, right=0.968, bottom=0.24, top=0.72, wspace=0.42)
    fig.text(
        0.02,
        0.906,
        "Routing across decoding seeds",
        fontsize=18,
        color=navy,
        weight="bold",
    )
    fig.text(
        0.02,
        0.83,
        "76 new identities   /   Strict verification   /   Qwen3-14B-AWQ solver",
        color="#425B71",
        fontsize=11,
    )
    a.set_title(
        "A   Verified solutions",
        loc="left",
        weight="bold",
        fontsize=12,
        color=navy,
        pad=12,
    )
    b.set_title(
        "B   Matched router and solver seeds",
        loc="left",
        weight="bold",
        fontsize=12,
        color=navy,
        pad=12,
    )
    a.set_xlim(-0.5, 2.5)
    a.set_ylim(3.5, -0.5)
    for y, r in enumerate(["4B", *SEEDS]):
        for x, s in enumerate(SEEDS):
            n = len(values["extension76", r, s])
            color = "#E5EBF0" if y == 0 else plt.cm.BuGn(0.25 + 0.55 * (n - 20) / 11)
            a.add_patch(
                Rectangle((x - 0.486, y - 0.476), 0.972, 0.952, facecolor=color)
            )
            a.text(
                x,
                y,
                str(n),
                ha="center",
                va="center",
                weight="bold",
                fontsize=14,
                color="white" if n >= 27 else navy,
            )
    a.set_xticks(range(3), SEEDS)
    a.set_yticks(range(4), ["4B  ·  1847"] + [f"14B  ·  {s}" for s in SEEDS])
    a.set_xlabel("14B solver seed", color=navy)
    a.set_ylabel("Router and seed", color=navy)
    for j, r in enumerate(rows):
        p, d, m = r["proof"], r["disproof"] - r["missed_d"], r["missed_d"]
        for n, left, c in [(p, 0, navy), (d, p, teal), (m, p + d, sand)]:
            b.barh(j, n, left=left, height=0.56, color=c)
            b.text(
                left + n / 2,
                j,
                str(n),
                ha="center",
                va="center",
                weight="bold",
                color=navy if c == sand else "white",
                fontsize=10,
            )
        b.text(r["dp"] + 0.65, j, str(r["dp"]), va="center", color=navy, weight="bold")
    b.set_yticks(range(3), SEEDS)
    b.set_ylim(2.52, -0.52)
    b.set_xlim(0, 35)
    b.set_xticks(range(0, 31, 10))
    b.set_axisbelow(True)
    b.grid(axis="x", color="#DEE6EB")
    b.set_xlabel("Items solved by DP", color=navy)
    for ax in [a, b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=navy)
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in [
                (navy, "Proofs retained"),
                (teal, "Disproofs retained"),
                (sand, "Disproofs missed by routing"),
            ]
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.012),
        fontsize=10,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(
            FIG / ("seed_robustness." + ext),
            dpi=160,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frozen", type=Path)
    a = p.parse_args()
    run(a.frozen)
