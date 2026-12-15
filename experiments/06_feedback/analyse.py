"""Rebuild feedback contrasts and the per-item figure from the verified tables."""

from pathlib import Path
import csv
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[2]
FIG = PROJECT / "paper/figures"
ROOT = PROJECT / "results/06_feedback"
arms = ["baseline", "notice", "feedback"]
labels = ["Independent", "Notice", "Full feedback"]
with (ROOT / "items.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
data = {(r["grading"], r["arm"], int(r["id"])): r for r in rows}
assert len(data) == len(rows) == 600
grades = ["strict", "normalized"]


def passed(g, a, i):
    return int(data[g, a, i]["solved"])


def winners(g, a, ids):
    return {i for i in ids if passed(g, a, i)}


def show(s):
    return " ".join(map(str, sorted(s)))


def save(name, entries):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


tests = []
for g in grades:
    for split, ids in [
        ("pooled100", range(1, 101)),
        ("original24", range(1, 25)),
        ("extension76", range(25, 101)),
    ]:
        for a, b in [
            ("notice", "feedback"),
            ("baseline", "feedback"),
            ("baseline", "notice"),
        ]:
            x, y = winners(g, a, ids), winners(g, b, ids)
            gain, loss = y - x, x - y
            n = len(gain) + len(loss)
            # Conditional two-sided exact McNemar test on discordant items.
            p = min(
                1,
                2
                * sum(math.comb(n, j) for j in range(min(len(gain), len(loss)) + 1))
                / 2**n,
            )
            tests.append(
                dict(
                    split=split,
                    grade=g,
                    before=a,
                    after=b,
                    solved_before=len(x),
                    solved_after=len(y),
                    gain=show(gain),
                    loss=show(loss),
                    delta=len(y) - len(x),
                    discordant=n,
                    p_exact_unadjusted=p,
                )
            )
save("paired.csv", tests)
print(tests[0])
assert tests[0]["p_exact_unadjusted"] == 0.375
changed = [
    i
    for i in range(1, 101)
    if any(len({passed(g, a, i) for a in arms}) > 1 for g in grades)
]


def result(a, i):
    r = data["strict", a, i]
    if passed("strict", a, i):
        return "Valid"
    if passed("normalized", a, i):
        return "Notation"
    if r["p_finish"] == "length":
        return "Limit"
    return data["normalized", a, i]["p_category"].capitalize()


save(
    "changed.csv",
    [
        dict(
            id=i,
            d_failure=data["strict", "baseline", i]["d_group"],
            **{a: result(a, i) for a in arms},
        )
        for i in changed
    ],
)
print(changed)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.8, 4.85))
fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
ax.set_xlim(0, 7)
ax.set_ylim(len(changed) + 2.9, -2.4)
ax.axis("off")
dark = "#162E46"
ax.text(
    0.14,
    -1.65,
    "Which proofs changed across prompts?",
    fontsize=15,
    color=dark,
    weight="bold",
)
ax.text(
    0.14,
    -1.0,
    "Qwen3-14B-AWQ   /   Only items with a different verdict under either grading rule",
    color="#42596B",
    fontsize=9,
)
for j, t in enumerate(["Item"] + labels):
    ax.text(
        [0.45, 1.85, 3.86, 5.88][j],
        -0.12,
        t,
        va="center",
        ha="center",
        color=dark,
        fontsize=10,
        weight="bold",
    )
for k, i in enumerate(changed):
    y = k + 1
    ax.text(0.45, y, f"Q{i}", va="center", ha="center", fontsize=10, color=dark)
    for a, x in zip(arms, [1.85, 3.86, 5.88]):
        s = result(a, i)
        bg, fg = {
            "Valid": ("#146C60", "white"),
            "Notation": ("#FBE5B1", "#6C4502"),
        }.get(s, ("#EAF0F5", "#3A5169"))
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.96, y - 0.425),
                1.92,
                0.85,
                boxstyle="round,pad=0,rounding_size=.07",
                facecolor=bg,
                edgecolor="none",
            )
        )
        ax.text(x, y, s, ha="center", va="center", fontsize=10, color=fg)
ax.text(
    0.14,
    len(changed) + 1.34,
    "Valid = strict pass.   Notation = passes only after notation normalization.",
    fontsize=9,
    color=dark,
)
ax.text(
    0.14,
    len(changed) + 2.04,
    "Other cells show the remaining error or an output limit stop.",
    fontsize=9,
    color=dark,
)
for suffix in ("png", "pdf"):
    fig.savefig(
        FIG / ("feedback_items." + suffix),
        dpi=180,
        metadata={"CreationDate": None} if suffix == "pdf" else None,
    )
