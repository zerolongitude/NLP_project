"""Verify all cross-model results from a clean checkout, without loading a model."""

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SNAPSHOT = RUNS / "routing"
RESULTS = ROOT / "results" / "routing"
TABLES = ("items.csv", "scores.csv", "branch_scores.csv", "paired_changes.csv")
# Reconstruct the original flat layout. The collection runner checks script digests.
FILES = {
    **{
        n: ROOT / n
        for n in (
            "pilot.py",
            "auto_pilot.py",
            "thinking_pilot.py",
            "notation_audit.py",
            "export_dataset.py",
        )
    },
    "extension.py": ROOT / "followup/extension.py",
    "extension76.json": ROOT / "followup/extension76.json",
    "cross.py": ROOT / "routing/cross.py",
    "test_cross.py": ROOT / "routing/check_runner.py",
    "pilot4.jsonl": RUNS / "thinking-k1-t8192/pilot4/attempts.jsonl",
    "remaining20.jsonl": RUNS / "thinking-k1-t8192/remaining20/attempts.jsonl",
    "extension76.jsonl": SNAPSHOT / "4b_extension.jsonl",
    "baseline_config.json": SNAPSHOT / "4b_config.json",
}


def bundle(path):
    # Create a fresh GPU input bundle without any 14B results.
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, src in FILES.items():
            archive.write(src, "qwen14_compare/" + name)
    print("Created", path)


def verify(work, args):
    for name, src in FILES.items():
        shutil.copyfile(src, work / name)
    if args.test_runner:
        subprocess.run([sys.executable, "-B", "test_cross.py"], cwd=work, check=True)
    # Only the staged copies are imported. Nothing is written to the frozen run directories.
    sys.path.insert(0, str(work))
    import cross

    base, spec = cross.prepare()
    cross.OUT.mkdir()
    shutil.copyfile(SNAPSHOT / "14b_all.jsonl", cross.OUT / "attempts.jsonl")
    shutil.copyfile(SNAPSHOT / "14b_config.json", cross.OUT / "config.json")
    expected = "4d19d51403790dd4f45d85dbc575ae06ff84a5c3e98a8c29247928ae8b6efa54"
    if cross.auto.digest(cross.OUT / "attempts.jsonl") != expected:
        raise ValueError("The 14B snapshot changed.")
    new = cross.load(base, spec)
    if len(new) != 300 or len(base) != 300:
        raise ValueError("Expected exactly 300 calls per model.")
    cross.report(base, new)
    for name in TABLES:
        if cross.auto.digest(cross.OUT / name) != cross.auto.digest(RESULTS / name):
            raise ValueError("Replayed table differs from " + name)
    print("PASS: all 600 final responses regraded. Four archived tables match.")
    if args.rebuild:
        from analyse import build

        build(cross, base, new, RESULTS, ROOT / "paper/figures")
        print("Rebuilt diagnostics, policy grid, paired intervals and both figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild derived tables and figures using NumPy and Matplotlib.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        metavar="FILE.zip",
        help="Create a standalone 14B collection bundle.",
    )
    parser.add_argument(
        "--test-runner",
        action="store_true",
        help="Exercise collection and resume using temporary CPU fixtures.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        verify(Path(folder), args)
    if args.bundle:
        bundle(args.bundle)


if __name__ == "__main__":
    main()
