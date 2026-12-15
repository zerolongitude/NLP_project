"""Replay one or all experiments, or export a clean GPU bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
RUN = ROOT / "runs"
RES = ROOT / "results"
DATA = ROOT / "data"
PILOT, BASE, EXTRA, BUDGET, ROUTE, FEEDBACK, SEEDS, ROUTERS, ATTRIBUTION = STAGES = (
    "01_pilot",
    "02_baselines",
    "03_followup",
    "04_budget",
    "05_routing",
    "06_feedback",
    "07_seeds",
    "08_routers",
    "09_attribution",
)
# These stages share a saved 14B baseline. Each collector checks the hashes
# of its own code and inputs, so keep its original directory boundaries.
SUPPLEMENTS = {
    FEEDBACK: ("feedback", "feedback14", 130, ("scores", "changes", "items")),
    SEEDS: (
        "seeds",
        "seeds14",
        600,
        ("scores", "summary", "items", "routes", "router_changes"),
    ),
    ROUTERS: ("router", "router4b", 152, ("directions", "grid", "paired", "items")),
}
CHOICES = {s.split("_", 1)[1]: s for s in STAGES}
THINK = "thinking-k1-t8192"


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.suffix == ".sh":
        dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    else:
        shutil.copyfile(src, dst)


def prepare(stage, work):
    """Recreate the runner's hashed inputs. Exclude this stage's saved outputs."""

    def scripts(owner, *names):
        for name in names:
            copy(EXP / owner / name, work / name)

    if stage == ATTRIBUTION:
        scripts(ATTRIBUTION, "analyse.py", "test_analyse.py")
        copy(EXP / PILOT / "pilot.py", work / "experiments/01_pilot/pilot.py")
        copy(DATA / "extension76.json", work / "data/extension76.json")
        copy(DATA / "dataset.json", work / "data/dataset.json")
        copy(RUN / ROUTE / "attempts.jsonl", work / "runs/05_routing/attempts.jsonl")
        copy(RUN / SEEDS / "attempts.jsonl", work / "runs/07_seeds/attempts.jsonl")
        copy(RES / SEEDS / "scores.csv", work / "results/07_seeds/scores.csv")
        copy(RES / ROUTERS / "items.csv", work / "results/08_routers/items.csv")
        return

    if stage in SUPPLEMENTS:
        runner = SUPPLEMENTS[stage][0]
        scripts(stage, runner + ".py", "test_" + runner + ".py")
        copy(EXP / stage / "GPU.md", work / "README.md")
        base = work / "frozen14" if stage == ROUTERS else work
        frozen = base / "frozen"
        prepare(ROUTE, frozen)
        copy(RUN / ROUTE, frozen / "output14")
        if stage in (SEEDS, ROUTERS):
            for seed in (2026, 42):
                copy(
                    RUN / EXTRA / f"seed{seed}" / "attempts.jsonl",
                    frozen / f"4b_{seed}.jsonl",
                )
        if stage == ROUTERS:
            copy(EXP / SEEDS / "seeds.py", base / "seeds.py")
            copy(RUN / SEEDS, base / "results")
        return

    scripts(PILOT, "pilot.py", "export_dataset.py")
    if stage in (PILOT, BASE):
        scripts(PILOT, "replay.py")
        for name in ("dataset.json", "dataset.csv"):
            copy(DATA / name, work / "data" / name)
        copy(RUN / PILOT / "manual.jsonl", work / "data/pilot_stages_1_2.jsonl")
        if stage == BASE:
            for p in (EXP / BASE).glob("*.py"):
                copy(p, work / p.name)
        return

    scripts(BASE, "auto_pilot.py", "thinking_pilot.py", "notation_audit.py")
    # Stages 04 and 05 share the exact same 4B extension log from stage 03.
    prefix = work / "followup" if stage == EXTRA else work
    copy(EXP / EXTRA / "extension.py", prefix / "extension.py")
    copy(DATA / "extension76.json", prefix / "extension76.json")
    if stage == EXTRA:
        for name in ("run.py", "test_followup.py", "run_all.sh"):
            copy(EXP / EXTRA / name, prefix / name)
        for name in ("pilot24-k1", THINK):
            copy(RUN / BASE / name, work / "runs" / name)
    else:
        source = RUN / EXTRA / "extension"
        copy(source / "config.json", work / "baseline_config.json")
        if stage == BUDGET:
            scripts(BUDGET, "budget.py", "test_budget.py")
            copy(source / "attempts.jsonl", work / "baseline_attempts.jsonl")
        elif stage == ROUTE:
            scripts(ROUTE, "cross.py")
            copy(EXP / ROUTE / "check_runner.py", work / "test_cross.py")
            for part in ("pilot4", "remaining20"):
                copy(
                    RUN / BASE / THINK / part / "attempts.jsonl",
                    work / (part + ".jsonl"),
                )
            copy(source / "attempts.jsonl", work / "extension76.jsonl")


def same(actual, expected):
    def content(file):
        s = file.read_text(encoding="utf-8-sig")
        return json.loads(s) if file.suffix == ".json" else s

    if content(actual) != content(expected):
        raise ValueError(f"Replay disagrees with {expected.relative_to(ROOT)}")


def replay(stage, work, args):
    def run(script, *params):
        cmd = [sys.executable, "-B", "-X", "utf8", str(script), *params]
        result = subprocess.run(cmd, cwd=work, capture_output=True, encoding="utf-8")
        if result.returncode or args.verbose:
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()

    def compare(folder, *names):
        for name in names:
            same(work / folder / name, RES / stage / name)

    if stage == ATTRIBUTION:
        if args.test_runner:
            run("test_analyse.py")
        options = () if args.rebuild else ("--no-plot",)
        run("analyse.py", "--project", str(work), *options)
        compare(
            "results/09_attribution",
            "item_outcomes.csv",
            "failure_summary.csv",
            "policy_costs.csv",
            "pair_intervals.csv",
            "budget_comparison.csv",
            "router_break_even.csv",
            "failure_diagnostics.csv",
            "notation_sensitivity.csv",
            "precheck_policies.csv",
            "precheck_intervals.csv",
            "precheck_budget_comparison.csv",
            "precheck_certificates.json",
            "symbolic_baseline.json",
            "cases.json",
            "status.json",
        )
        if args.rebuild:
            for stem in ("failure_decomposition", "cost_resolution", "routing_tradeoff", "router_break_even"):
                for ext in ("png", "pdf"):
                    name = f"paper/figures/{stem}.{ext}"
                    copy(work / name, ROOT / name)
        return "228 frozen item-runs, routing break-even, and checked symbolic probes"

    if stage in SUPPLEMENTS:
        runner, _, count, tables = SUPPLEMENTS[stage]
        if args.test_runner:
            run("test_" + runner + ".py")
        copy(RUN / stage, work / "results")
        run(runner + ".py", "report")
        compare("results", "status.json", *(name + ".csv" for name in tables))
        if args.rebuild:
            params = [str(work / "frozen")] if stage == SEEDS else []
            run(EXP / stage / "analyse.py", *params)
        return f"{count} new calls, {len(tables)} tables and log digest"

    if stage == PILOT:
        run("pilot.py", "--test")
        run("export_dataset.py", "--check")
        run("replay.py")
        return "24 reference answers and 16 manual responses"
    if stage == BASE:
        copy(RUN / BASE, work / "runs")
        run("auto_pilot.py", "report", "--size", "24")
        run("compare_prompts.py", "report")
        run("compare_reasoning.py", "report")
        run("notation_audit.py")
        for file in (
            "pilot24-k1/summary.json",
            "pilot4-prompts-v1/summary.json",
            "pilot24-explain-v1/summary.json",
            THINK + "/notation_audit24.json",
        ):
            same(work / "runs" / file, RUN / BASE / file)
        return "Instruct, prompt variants, explanations and Thinking audit"
    if stage == EXTRA:
        run("followup/extension.py", "--build")
        for ext in ("json", "csv"):
            same(
                work / "followup" / ("extension76." + ext),
                DATA / ("extension76." + ext),
            )
        run("followup/run.py", "report")
        same(work / "followup/output/scores.csv", RES / EXTRA / "crossover.csv")
        if args.test_runner:
            run("followup/test_followup.py")
        copy(RUN / EXTRA, work / "followup/output")
        run("followup/run.py", "report")
        compare(
            "followup/output", "scores.csv", "seed_summary.csv", "feedback_changes.csv"
        )
        if args.rebuild:
            run(EXP / EXTRA / "figures.py")
        return "76 regenerated items, 478 calls and four tables"
    if stage == BUDGET:
        if args.test_runner:
            run("test_budget.py")
        copy(RUN / BUDGET, work / "results")
        run("budget.py", "report")
        compare("results", "selected36.csv", "by_request.csv", "status.json")
        if args.rebuild:
            run(EXP / BUDGET / "analyse.py")
        return "36 targeted generations, four nested prefix budgets"
    if args.test_runner:
        run("test_cross.py")
    copy(RUN / ROUTE, work / "output14")
    data = (work / "output14/attempts.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(data).hexdigest()
        != "4d19d51403790dd4f45d85dbc575ae06ff84a5c3e98a8c29247928ae8b6efa54"
    ):
        raise ValueError("Changed 14B log")
    run("cross.py", "report")
    compare(
        "output14", "items.csv", "scores.csv", "branch_scores.csv", "paired_changes.csv"
    )
    if args.rebuild:
        run(EXP / ROUTE / "analyse.py", str(work))
    return "600 matched responses and four tables"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", *CHOICES])
    parser.add_argument("--verbose", action="store_true", help="Show runner output")
    parser.add_argument(
        "--test-runner", action="store_true", help="Run additional CPU simulation tests"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Regenerate figures and derived tables for stages 03 through 09",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        metavar="NAME.zip",
        help="Export one stage's inputs without new outputs",
    )
    args = parser.parse_args()
    if args.bundle and args.stage in ("all", "pilot"):
        parser.error("Choose a single stage from 02 through 09 for --bundle")
    if args.rebuild and args.stage in ("pilot", "baselines"):
        parser.error("Use --rebuild with stages 03 through 09 or all")
    for stage in STAGES if args.stage == "all" else [CHOICES[args.stage]]:
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            prepare(stage, work)
            files = [p for p in work.rglob("*") if p.is_file()]
            # Package clean inputs only after checking the archived run.
            if args.bundle:
                bundle_root = {
                    BASE: "baselines",
                    EXTRA: "NLP-followup",
                    BUDGET: "budget_scale",
                    ROUTE: "qwen14_compare",
                    ATTRIBUTION: "attribution",
                    **{key: value[1] for key, value in SUPPLEMENTS.items()},
                }[stage]
                content = {
                    p.relative_to(work).as_posix(): p.read_bytes() for p in files
                }
            description = replay(stage, work, args)
            print(f"PASS {stage} | {description}", flush=True)
            if args.bundle:
                with zipfile.ZipFile(
                    args.bundle, "x", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    for name, data in content.items():
                        archive.writestr(bundle_root + "/" + name, data)
                print("Created", args.bundle)


if __name__ == "__main__":
    main()
