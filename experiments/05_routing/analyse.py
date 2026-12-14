"""Paired policy replays and figures. Run through python reproduce.py routing --rebuild."""

import csv
from collections import Counter, defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(c, base, new, out, figures):
    """Compare all router and branch assignments, using two already verified logs."""

    def write(name, records):
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    logs = {"4B": base, "14B": new}
    ids = {
        "original24": list(range(1, 25)),
        "extension76": list(range(25, 101)),
        "pooled100": list(range(1, 101)),
    }
    primary = list(
        csv.DictReader((out / "scores.csv").read_text(encoding="utf-8").splitlines())
    )
    modelnames = list(logs)

    # A path is a list of calls actually charged, including failed routing.
    def replay(i, models, proof, disproof, policy):
        p, d = models[proof][i, "P", 1], models[disproof][i, "D", 1]
        if policy in ("DP", "PD"):
            first, other = (d, p) if policy == "DP" else (p, d)
            return [first] if first["valid"] else [first, other]
        route = models[policy][i, "ROUTE", 1]
        return [route] + ({"P": [p], "D": [d]}.get(route["choice"], []))

    def metrics(seq):
        return np.array(
            [
                100 * int(any(x["valid"] for x in seq)),
                len(seq),
                sum(x["output_tokens"] for x in seq),
            ],
            float,
        )

    grid = []
    by_item = {}
    for grading in ["strict", "normalized"]:
        models = (
            logs
            if grading == "strict"
            else {m: c.audit.regrade(v)[0] for m, v in logs.items()}
        )
        for split, keys in ids.items():
            for p in models:
                for d in models:
                    for policy in ["DP", "PD", "4B", "14B"]:
                        paths = {i: replay(i, models, p, d, policy) for i in keys}
                        won = [
                            i
                            for i, seq in paths.items()
                            if any(x["valid"] for x in seq)
                        ]
                        seq = [r for s in paths.values() for r in s]
                        router = policy if policy.endswith("B") else ""
                        name = "route" if router else policy
                        row = dict(
                            split=split,
                            grading=grading,
                            analysis="original" if p == d else "post_hoc",
                            proof_model=p,
                            disproof_model=d,
                            policy=name,
                            router=router,
                            solved=len(won),
                            n=len(keys),
                            calls=len(seq),
                            input_tokens=sum(x["input_tokens"] for x in seq),
                            output_tokens=sum(x["output_tokens"] for x in seq),
                            solved_ids=" ".join(map(str, won)),
                        )
                        grid.append(row)
                        if p == d:
                            matched = next(
                                x
                                for x in primary
                                if x["split"] == split
                                and x["grading"] == grading
                                and x["policy"] == name
                                and x["router"] == router
                                and x["solver"] == p
                            )
                            assert all(
                                int(matched[k]) == row[k]
                                for k in [
                                    "solved",
                                    "calls",
                                    "input_tokens",
                                    "output_tokens",
                                ]
                            )
                        if grading == "strict" and split == "pooled100":
                            by_item[p, d, policy] = {
                                i: metrics(s) for i, s in paths.items()
                            }
    write("policy_grid.csv", grid)
    diagnoses = []
    for split, keys in ids.items():
        for m, model in logs.items():
            for direction in ["P", "D"]:
                group = [i for i in keys if c.truth(i) == direction]

                def grade(i):
                    x = model[i, direction, 1]
                    if x["valid"]:
                        return "valid"
                    if x["finish"] == "length":
                        return "truncated"
                    return x["category"]

                counts = Counter(grade(i) for i in group)
                missed = [
                    i
                    for i in group
                    if grade(i) == "valid"
                    and model[i, "ROUTE", 1]["choice"] != direction
                ]
                diagnoses.append(
                    dict(
                        split=split,
                        model=m,
                        branch=direction,
                        eligible=len(group),
                        valid=counts["valid"],
                        truncated=counts["truncated"],
                        format=counts["format"],
                        invalid_rewrite=counts["rewrite"],
                        endpoints=counts["endpoints"],
                        unknown=counts["unknown"],
                        other=len(group)
                        - sum(
                            counts[k]
                            for k in (
                                "valid",
                                "truncated",
                                "format",
                                "rewrite",
                                "endpoints",
                                "unknown",
                            )
                        ),
                        missed_valid=len(missed),
                        missed_ids=" ".join(map(str, missed)),
                    )
                )
    write("diagnostics.csv", diagnoses)

    def own(m, p):
        return by_item[m, m, m if p == "route" else p]

    def route_only(router, solver):
        return by_item[solver, solver, router]

    def pair_ids(keys):
        sets = defaultdict(list)
        for i in keys:
            sets[c.pilot.ITEMS[i - 1][4]].append(i)
        assert all(
            len(v) == 2 and {c.truth(i) for i in v} == {"P", "D"} for v in sets.values()
        )
        return list(sets.values())

    compares = [
        ("14B vs 4B | DP", own("14B", "DP"), own("4B", "DP")),
        ("14B vs 4B | self-route", own("14B", "route"), own("4B", "route")),
        ("14B vs 4B router | 4B solver", route_only("14B", "4B"), own("4B", "route")),
        ("14B vs 4B router | 14B solver", own("14B", "route"), route_only("4B", "14B")),
        ("4B DP vs PD", own("4B", "DP"), own("4B", "PD")),
        ("14B DP vs PD", own("14B", "DP"), own("14B", "PD")),
        ("4B DP vs self-route", own("4B", "DP"), own("4B", "route")),
        ("14B DP vs self-route", own("14B", "DP"), own("14B", "route")),
        ("post hoc D4 P14 vs 14B DP", by_item["14B", "4B", "DP"], own("14B", "DP")),
    ]
    # Resample each matched pair together. Preserve the original/extension mix when pooling.
    rng = np.random.default_rng(20261215)
    intervals = []
    for split in ids:
        strata = ["original24", "extension76"] if split == "pooled100" else [split]
        pairs = [pair_ids(ids[s]) for s in strata]
        idx = [
            rng.integers(0, len(g), size=(50000, len(g)), dtype=np.int32) for g in pairs
        ]
        for label, a, b in compares:
            total = np.zeros((50000, 3))
            for group, j in zip(pairs, idx):
                values = np.array([sum(a[i] - b[i] for i in pair) for pair in group])
                total += values[j].sum(axis=1)
            total /= len(ids[split])
            effect = np.mean([a[i] - b[i] for i in ids[split]], axis=0)
            lo, hi = np.percentile(total, [2.5, 97.5], axis=0)
            for j, k in enumerate(["strict_pp", "calls_per_item", "output_per_item"]):
                intervals.append(
                    dict(
                        split=split,
                        contrast=label,
                        metric=k,
                        difference=round(float(effect[j]), 3),
                        lower=round(float(lo[j]), 3),
                        upper=round(float(hi[j]), 3),
                    )
                )
    write("paired_intervals.csv", intervals)

    navy = "#173754"
    teal = "#067769"
    orange = "#B74E19"
    pale = "#D6E4EE"
    muted = "#516B80"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": muted,
            "ytick.color": navy,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "svg.fonttype": "none",
            "svg.hashsalt": "routing",
        }
    )

    def export(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(
                figures / (name + "." + ext),
                metadata={"Date": None} if ext == "svg" else None,
                dpi=230,
                bbox_inches="tight",
                pad_inches=0.14,
                facecolor="white",
            )
        # Matplotlib leaves trailing spaces inside multiline SVG paths.
        svg = figures / (name + ".svg")
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        plt.close(fig)

    def subset(model, policy, split="extension76", router=None):
        return next(
            x
            for x in primary
            if x["split"] == split
            and x["grading"] == "strict"
            and x["solver"] == model
            and x["policy"] == policy
            and x["router"] == ((router or model) if policy == "route" else "")
        )

    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10.1, 3.55),
        gridspec_kw=dict(wspace=0.44, width_ratios=[1.25, 1]),
    )
    ax.set_title("A   Verified out of 76", pad=16, fontsize=13, color=navy)
    bx.set_title("B   Output tokens per item", pad=16, fontsize=13, color=navy)
    for j, (model, p) in enumerate(
        [(m, k) for m in modelnames for k in ["PD", "DP", "route"]]
    ):
        y = [5.4, 4.4, 3.4, 2, 1, 0][j]
        r = subset(model, p)
        hit = int(r["solved"])
        tok = int(r["output_tokens"]) / 76
        color = teal if p == "route" else navy if p == "DP" else "#6A879F"
        ax.barh(y, hit, color=color, height=0.69)
        bx.barh(y, tok, color=color, height=0.69)
        ax.text(
            hit - 0.75,
            y,
            str(hit),
            ha="right",
            va="center",
            color="white",
            weight="bold",
        )
        bx.text(
            tok - 350,
            y,
            f"{tok:,.0f}",
            ha="right",
            va="center",
            color="white",
            weight="bold",
        )
    for plot in [ax, bx]:
        plot.set_ylim(-0.58, 5.98)
        plot.set_yticks(
            [5.4, 4.4, 3.4, 2, 1, 0],
            ["4B  PD", "4B  DP", "4B  Route", "14B  PD", "14B  DP", "14B  Route"],
        )
        plot.tick_params(length=0, pad=6)
        plot.axhline(2.7, color=pale, zorder=0, lw=1)
        plot.set_axisbelow(True)
        plot.grid(axis="x", color="#E7EEF4")
    ax.set(xlim=(0, 36), xticks=[0, 8, 16, 24, 32])
    bx.set(
        xlim=(0, 15000),
        xticks=[0, 5000, 10000, 15000],
        xticklabels=["0", "5k", "10k", "15k"],
    )
    export(fig, "05_extension_policies")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.1, 3.04), gridspec_kw=dict(wspace=0.32, width_ratios=[1.1, 1])
    )
    ax.set_title(
        "A   Proof attempts on 38 true items", pad=16, fontsize=12.5, color=navy
    )
    for y, m in zip([1, 0], modelnames):
        r = next(
            x
            for x in diagnoses
            if x["model"] == m and x["split"] == "extension76" and x["branch"] == "P"
        )
        x = 0
        for k, color in [
            ("valid", teal),
            ("format", navy),
            ("other", pale),
            ("truncated", orange),
        ]:
            count = (
                r[k] if k != "other" else 38 - r["valid"] - r["format"] - r["truncated"]
            )
            ax.barh(y, count, left=x, color=color, height=0.57)
            ax.text(
                x + count * 0.5,
                y,
                str(count),
                ha="center",
                va="center",
                color=navy if color == pale else "white",
                weight="bold",
                fontsize=10,
            )
            x += count
    ax.set(
        xlim=(0, 38),
        xticks=[0, 10, 20, 30, 38],
        ylim=(-0.5, 1.5),
        yticks=[1, 0],
        yticklabels=modelnames,
    )
    ax.legend(
        ["Valid", "Format", "Other failures", "Truncated"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        fontsize=9.4,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.92,
        handletextpad=0.5,
    )
    bx.set_title("B   Routed solves on all 76 items", pad=16, fontsize=12.5, color=navy)
    for i, router in enumerate(modelnames):
        for j, solver in enumerate(modelnames):
            r = subset(solver, "route", router=router)
            bg = [[pale, pale], ["#9CCFC6", teal]][i][j]
            bx.add_patch(
                plt.Rectangle((j + 0.006, 1 - i + 0.012), 0.988, 0.976, color=bg)
            )
            bx.text(
                j + 0.5,
                1.5 - i,
                r["solved"] + "/76",
                color="white" if bg == teal else navy,
                fontsize=13,
                weight="bold",
                ha="center",
                va="center",
            )
    bx.set(
        xlim=(0, 2),
        ylim=(0, 2),
        xticks=[0.5, 1.5],
        xticklabels=["4B solver", "14B solver"],
        yticks=[1.5, 0.5],
        yticklabels=["4B router", "14B router"],
    )
    for plot in [ax, bx]:
        plot.tick_params(length=0, pad=7)
    export(fig, "06_proof_and_routing")


if __name__ == "__main__":
    from pathlib import Path
    import sys

    # Only the temporary runner layout has the file hashes used during collection.
    work = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(work))
    import cross

    original, settings = cross.prepare()
    new = cross.load(original, settings)
    build(cross, original, new, root / "results/05_routing", root / "paper/figures")
