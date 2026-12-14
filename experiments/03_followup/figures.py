"""Plot the three original seeds and the single feedback intervention."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
figures = ROOT / "paper/figures"
out = ROOT / "results/03_followup"
scores = list(
    csv.DictReader((out / "scores.csv").read_text(encoding="utf8").splitlines())
)


def score(split, p, mode="strict", s=1847):
    return next(
        x
        for x in scores
        if x["split"] == split
        and x["solver"] == "T"
        and x["seed"] == str(s)
        and x["policy"] == p
        and x["grading"] == mode
    )


navy = "#163556"
teal = "#00796E"
gold = "#B45416"
light = "#DEEAEE"
muted = "#486177"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": navy,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.95), gridspec_kw=dict(wspace=0.44))
ax = axes[0]
ax.set_title("A   Three decoding seeds", pad=14, color=navy, fontsize=13)
for j, p in enumerate(["DP", "T->T", "I->T"]):
    ys = [float(score("original24", p, s=s)["solved"]) for s in (1847, 2026, 42)]
    c = [teal, navy, gold][j]
    ax.plot([0, 1, 2], ys, color=c, marker=["D", "o", "s"][j], lw=2, ms=6)
    ax.text(
        2.12,
        ys[-1],
        p.replace("->", " → "),
        ha="left",
        va="center",
        color=c,
        weight="bold",
        fontsize=10,
    )
ax.set(
    xlim=(-0.15, 2.78),
    xticks=range(3),
    xticklabels=["1847", "2026", "42"],
    ylim=(10.8, 19.2),
    yticks=[12, 14, 16, 18],
)
ax.set_ylabel("Solved out of 24")
ax.set_xlabel("Base seed")
ax.grid(axis="y", color=light)
ax.tick_params(length=0, pad=5)
ax = axes[1]
ax.set_title("B   Feedback at seed 1847", pad=14, color=navy, fontsize=13)
for y, p in enumerate(["PD", "DP"]):
    for dy, k, c in [(0.17, p, navy), (-0.17, p + "+feedback", teal)]:
        v = int(float(score("original24", k)["solved"]))
        ax.barh(y + dy, v, height=0.27, color=c)
        ax.text(
            v - 0.7,
            y + dy,
            str(v),
            ha="right",
            va="center",
            color="white",
            weight="bold",
            fontsize=10,
        )
ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24], yticks=[0, 1], yticklabels=["PD", "DP"])
ax.grid(axis="x", color=light)
ax.tick_params(length=0, pad=5)
ax.legend(
    ["Independent", "With feedback"],
    frameon=False,
    ncol=2,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.1),
    fontsize=10,
)
fig.savefig(
    figures / "seeds_and_feedback.png",
    dpi=190,
    bbox_inches="tight",
    pad_inches=0.09,
    facecolor="white",
)
plt.close(fig)
