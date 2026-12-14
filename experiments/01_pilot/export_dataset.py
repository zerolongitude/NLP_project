"""Export the 24 pilot identities and verified reference solutions."""
import argparse
import csv
import io
from itertools import product
import json
from pathlib import Path

import pilot

DATA = Path(__file__).resolve().parent / "data"


def counterexample(item):
    """Pick the first valid table and the first falsifying assignment."""
    left, right = map(pilot.parse, item[1:3])
    names = sorted(set(item[1] + item[2]) & set("xyzw"))
    for bits in product((0, 1), repeat=4):
        table = [list(bits[:2]), list(bits[2:])]
        if not pilot.check(item, "D", {"table": table})[0]:
            continue
        for values in product((0, 1), repeat=len(names)):
            env = dict(zip(names, values))
            if pilot.evaluate(left, env, table) != pilot.evaluate(right, env, table):
                return table, env
    raise ValueError(f"No counterexample for {item[1]} = {item[2]}")


def records():
    for i, item in enumerate(pilot.ITEMS, 1):
        rule, lhs, rhs, steps, pair = item
        table = witness = None
        if steps is None:
            table, witness = counterexample(item)
        elif not pilot.check(item, "P", {"steps": steps})[0]:
            raise ValueError(f"Invalid reference proof for Q{i}")
        yield dict(id=i, split="pilot4" if i in pilot.STAGE_IDS else "remaining20",
                   pair_id=pair + 1, rule=rule, laws=[pilot.RULES[c] for c in rule],
                   lhs=lhs, rhs=rhs, reference="P" if steps else "D",
                   steps=steps, table=table, witness=witness)


def render(rows):
    yield "dataset.json", json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()})
    yield "dataset.csv", buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed exports without writing.")
    args = parser.parse_args()
    pilot.selftest()
    rows = list(records())
    for name, content in render(rows):
        path = DATA / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"{name} is missing or out of date. Run python export_dataset.py")
        else:
            DATA.mkdir(exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
        print(f"{'Verified' if args.check else 'Wrote'} {name}: {len(rows)} problems")


if __name__ == "__main__":
    main()
