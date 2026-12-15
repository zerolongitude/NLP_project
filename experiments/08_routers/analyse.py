"""Reproduce the matched routing tables and figure from the checked summary tables."""

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parents[2]
FIG = PROJECT / "paper/figures"
ROOT = PROJECT / "results/08_routers"
SEEDS = (1847, 2026, 42)
IDS = list(range(25, 101))
MODELS = ("4B", "14B")


def read(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "extension76"]


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse():
    items = {(int(r["id"]), int(r["seed"])): r for r in read("items.csv")}
    grid = {
        (r["router"], int(r["router_seed"]), int(r["solver_seed"])): r
        for r in read("grid.csv")
        if r["solver"] == "14B"
    }
    directions = {(r["router"], int(r["seed"])): r for r in read("directions.csv")}
    assert len(items) == 228 and len(grid) == 18 and len(directions) == 6

    def correct(i, seed, model):
        r = items[i, seed]
        return int(r["route" + model[:-1]] == r["reference"])

    def win(i, seed, model, solver):
        r = items[i, solver]
        return correct(i, seed, model) * int(r["valid14_" + r["reference"]])

    def diff(i, seed, solver):
        return win(i, seed, "14B", solver) - win(i, seed, "4B", solver)

    matched, contrasts = [], []
    for seed in SEEDS:
        for model in MODELS:
            g = grid[model, seed, seed]
            d = directions[model, seed]
            assert sum(correct(i, seed, model) for i in IDS) == int(d["correct"])
            matched.append(
                dict(
                    seed=seed,
                    router=model,
                    direction_correct=int(d["correct"]),
                    invalid=int(d["invalid"]),
                    length=int(d["at_limit"]),
                    proofs=int(g["proofs"]),
                    disproofs=int(g["disproofs"]),
                    solves=int(g["solved"]),
                    dp=int(g["available"]),
                    router_output=int(d["output_tokens"]),
                    solver_output=int(g["output_tokens"]) - int(d["output_tokens"]),
                    total_output=int(g["output_tokens"]),
                    calls=int(g["calls"]),
                )
            )
        for solver in SEEDS:
            a, b = [grid[m, seed, solver] for m in MODELS]
            for model in MODELS:
                wins = {i for i in IDS if win(i, seed, model, solver)}
                assert wins == set(
                    map(int, grid[model, seed, solver]["solved_ids"].split())
                )
            contrasts.append(
                dict(
                    router_seed=seed,
                    solver_seed=solver,
                    solves4=int(a["solved"]),
                    solves14=int(b["solved"]),
                    delta=int(b["solved"]) - int(a["solved"]),
                    output_saved=int(a["output_tokens"]) - int(b["output_tokens"]),
                )
            )
    save("matched.csv", matched)
    save("crossed.csv", contrasts)
    for m in MODELS:
        print(
            m,
            {
                k: sum(x[k] for x in matched if x["router"] == m)
                for k in list(matched[0])[2:]
            },
        )
    # Keep all seeds for each item together and both members of every pair together.
    groups = {}
    for r in json.loads((PROJECT / "data/extension76.json").read_text(encoding="utf8")):
        groups.setdefault(r["pair_id"], []).append(int(r["id"]))
    assert (
        len(groups) == 38 and sorted(i for pair in groups.values() for i in pair) == IDS
    )
    assert all(len(p) == 2 for p in groups.values())
    draws = np.random.default_rng(1847).integers(0, 38, size=(50000, 38))
    intervals = []
    for label, metric in [
        (
            "direction",
            lambda i: np.mean(
                [correct(i, n, "14B") - correct(i, n, "4B") for n in SEEDS]
            ),
        ),
        ("matched", lambda i: np.mean([diff(i, n, n) for n in SEEDS])),
        ("fixed_solver_1847", lambda i: np.mean([diff(i, n, 1847) for n in SEEDS])),
        ("crossed", lambda i: np.mean([diff(i, n, s) for n in SEEDS for s in SEEDS])),
    ]:
        effects = np.array(
            [np.mean([metric(i) for i in pair]) * 100 for pair in groups.values()]
        )
        lo, hi = np.quantile(effects[draws].mean(axis=1), [0.025, 0.975])
        intervals.append(
            dict(
                contrast=label,
                mean_pp=round(float(effects.mean()), 3),
                lower_pp=round(float(lo), 3),
                upper_pp=round(float(hi), 3),
            )
        )
    print(intervals)
    save("pair_intervals.csv", intervals)
    plot(matched, contrasts)


def plot(matched, contrasts):
    dark, teal, clay = "#192F49", "#0B746E", "#B95832"
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 4.05), gridspec_kw={"width_ratios": [1, 1.14]}
    )
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.21, top=0.71, wspace=0.42)
    fig.text(
        0.027,
        0.9,
        "Does the 14B router find more solutions?",
        fontsize=17,
        weight="bold",
        color=dark,
    )
    fig.text(
        0.027,
        0.825,
        "76 extension items   /   Same 14B candidates for both routers   /   Strict verification",
        color="#4B6177",
        fontsize=10.5,
    )
    a.set_title(
        "A    Extra solves with the 14B router",
        loc="left",
        fontsize=11.4,
        weight="bold",
        color=dark,
        pad=12,
    )
    a.set_xlim(-0.5, 2.5)
    a.set_ylim(2.5, -0.5)
    for j, r in enumerate(contrasts):
        y, x = divmod(j, 3)
        n = r["delta"]
        bg = {
            -1: "#FBE0D4",
            0: "#EDF1F5",
            3: "#B6E3D9",
            6: "#147873",
            7: "#106661",
            9: "#084F50",
        }[n]
        a.add_patch(Rectangle((x - 0.484, y - 0.47), 0.968, 0.94, color=bg, lw=0))
        a.text(
            x,
            y,
            f"{n:+d}" if n else "0",
            ha="center",
            va="center",
            size=15,
            weight="bold",
            color="white" if n > 4 else clay if n < 0 else dark,
        )
    a.set_xticks(range(3), SEEDS)
    a.set_yticks(range(3), SEEDS)
    a.set_xlabel("14B solver seed", color=dark)
    a.set_ylabel("Seed shared by both routers", color=dark)
    b.set_title(
        "B    Verified disproofs at matched seeds",
        loc="left",
        fontsize=11.4,
        weight="bold",
        color=dark,
        pad=12,
    )
    for j, seed in enumerate(SEEDS):
        sub = [x for x in matched if x["seed"] == seed]
        for k, r in enumerate(sub):
            y = j + (-0.175 if k == 0 else 0.175)
            n = r["disproofs"]
            b.barh(y, n, color=teal if k else "#49637F", height=0.3)
            b.text(
                n - 0.52,
                y,
                f"{r['router']}    {n}",
                ha="right",
                va="center",
                fontsize=9.5,
                weight="bold",
                color="white",
            )
    b.set_ylim(2.5, -0.5)
    b.set_xlim(0, 26)
    b.set_xticks(range(0, 26, 5))
    b.set_yticks(range(3), SEEDS)
    b.set_axisbelow(True)
    b.grid(axis="x", color="#DFE6EE")
    b.set_xlabel("Disproofs retained by each router", color=dark)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=dark)
    fig.text(
        0.027,
        0.028,
        "Both routers retained all 16 valid proofs across the three matched runs. Only disproof counts differed.",
        color=dark,
        fontsize=10,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(
            FIG / ("router_comparison." + ext),
            dpi=164,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    analyse()
