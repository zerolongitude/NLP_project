"""Recompute the paired budget table and proof-length plot on the fixed subset."""

import json
from collections import Counter
from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
figures = ROOT / "paper/figures"

out = ROOT / "results/04_budget"
records = list(
    map(
        json.loads,
        (ROOT / "runs/04_budget/attempts.jsonl")
        .read_text(encoding="utf8")
        .splitlines(),
    )
)
meta = {
    x["id"]: x
    for x in json.loads((ROOT / "data/extension76.json").read_text(encoding="utf8"))
}
assert len(records) == 36


def save(name, records):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


caps = (4096, 8192, 16384, 32768)
items = []
for r in records:
    i, a, _ = r["key"]
    final = r["views"]["32768"]
    assert r["finish"] == "stop" and final["closed"] and a == meta[i]["reference"]
    row = dict(
        item=i,
        action=a,
        rule=meta[i]["rule"],
        min_steps=meta[i]["proof_distance"],
        seed=r["seed"],
        output=r["total"],
        old_8192="length",
    )
    for cap in caps:
        v = r["views"][str(cap)]
        assert v["output_tokens"] == min(cap, r["total"])
        assert v["raw"] == (final["raw"] if r["total"] <= cap else "")
        row[f"new_{cap}"] = "length" if v["finish"] == "length" else v["category"]
    row.update(
        first_valid_cap=next((c for c in caps if row[f"new_{c}"] == "valid"), ""),
        feedback=final["feedback"],
    )
    items.append(row)
save("items.csv", items)
summary = []
for cap in caps:
    col = f"new_{cap}"
    counts = Counter(x[col] for x in items)
    ok = counts["valid"]
    n = counts["length"]
    total = sum(min(cap, x["output"]) for x in items)
    summary.append(
        dict(
            prefix_cap=cap,
            valid=ok,
            valid_pct=round(100 * ok / 36, 2),
            truncated=n,
            finished_invalid=36 - ok - n,
            P_valid=sum(x["action"] == "P" and x[col] == "valid" for x in items),
            D_valid=sum(x["action"] == "D" and x[col] == "valid" for x in items),
            total_output=total,
            mean_output=round(total / 36, 2),
            additional_valid=ok - summary[-1]["valid"] if summary else "",
            additional_output=total - summary[-1]["total_output"] if summary else "",
            newly_valid_ids=" ".join(
                str(x["item"]) for x in items if x["first_valid_cap"] == cap
            ),
        )
    )
save("budget_summary.csv", summary)
steps = []
for length in range(1, 7):
    group = [x for x in items if x["min_steps"] == length]
    steps.append(
        dict(
            shortest_proof_steps=length,
            observed=len(group),
            **{
                f"valid_{c}": sum(x[f"new_{c}"] == "valid" for x in group) for c in caps
            },
        )
    )
save("proof_length.csv", steps)

navy = "#153650"
teal = "#007970"
orange = "#B04C17"
pale = "#D7E5ED"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "svg.fonttype": "none",
    }
)
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.34}
)
ax.set_title("A   Outcomes by output limit", pad=15, color=navy)
for y, row in enumerate(summary):
    x = 0
    for key, color in zip(
        ["valid", "finished_invalid", "truncated"], [teal, pale, orange]
    ):
        n = row[key]
        ax.barh(y, n, left=x, height=0.65, color=color)
        if n:
            ax.text(
                x + n / 2,
                y,
                str(n),
                ha="center",
                va="center",
                color=navy if color == pale else "white",
                weight="bold",
            )
        x += n
ax.set(
    xlim=(0, 36),
    xticks=[0, 6, 12, 18, 24, 30, 36],
    yticks=range(4),
    yticklabels=[f"{v:,}" for v in caps],
    ylim=(3.55, -0.55),
)
ax.legend(
    ["Valid", "Finished, invalid", "Truncated"],
    loc="upper center",
    bbox_to_anchor=(0.47, -0.12),
    frameon=False,
    ncol=3,
    fontsize=9.5,
    columnspacing=1.1,
    handlelength=1.1,
)
bx.set_title("B   Proofs at 32,768 tokens", pad=15, color=navy)
for j, g in enumerate(steps):
    n = g["observed"]
    v = g["valid_32768"]
    bx.bar(j, n, color=pale, width=0.71)
    bx.bar(j, v, color=teal, width=0.71)
    bx.text(
        j,
        n + 0.12,
        f"{v}/{n}",
        ha="center",
        weight="bold",
        color=teal if v else navy,
        fontsize=10.3,
    )
bx.set(
    xticks=range(6), xticklabels=list(range(1, 7)), ylim=(0, 7.2), yticks=[0, 2, 4, 6]
)
bx.set_xlabel("Shortest reference proof (steps)", labelpad=10)
for a in (ax, bx):
    a.grid(axis="x" if a == ax else "y", color="#E1E9ED")
    a.tick_params(length=0, pad=6)
fig.savefig(
    figures / "budget_outcomes.png",
    dpi=230,
    bbox_inches="tight",
    pad_inches=0.13,
    facecolor="white",
)
plt.close(fig)
