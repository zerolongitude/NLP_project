"""Offline strict scoring. --out must be a NEW directory outside the sealed run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FREEZE = "data/blind100/freeze.json"
FREEZE_SHA256 = "67b903a412c2e9b516a21dca855008286e762437ebedea6747247aa229abbc75"
PUBLIC = "data/blind100/public/questions.json"
CHECKER = "experiments/01_pilot/pilot.py"
PROTOCOL = "experiments/10_blind100/protocol.json"
IDS = range(101, 201)
SEEDS = (1847, 2026, 42)
ACTIONS = ("ROUTE", "P", "D")
POLICIES = ("DP", "ROUTE", "PD", "D-only")
STRATA = ("matched_counts", "support_cue")
RULE_BLOCKS = {"C": 6, "A": 6, "I": 6, "AI": 7}
CAP, DRAWS, BOOT_SEED = 6192, 50000, 1847


def checked_bytes(path, digest):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen input digest mismatch: {path.name}")
    return data


def check_coverage(questions, records, seal):
    """load_sealed authenticates the file digests. Also enforce exact design coverage here."""
    if seal.get("records") != 900 or len(records) != 900:
        raise ValueError("Scoring requires the complete 900-call seal")
    if len(questions) != 100 or {q["id"] for q in questions} != set(IDS):
        raise ValueError("Expected Q101-200")
    keys = {(r["id"], r["base_seed"], r["action"]) for r in records}
    if keys != {(i, s, a) for i in IDS for s in SEEDS for a in ACTIONS}:
        raise ValueError("Missing, duplicate or unexpected sealed calls")
    for r in records:
        if (not isinstance(r["raw"], str) or type(r["output_tokens"]) is not int
                or not 0 < r["output_tokens"] <= 8192):
            raise ValueError("Invalid final answer or generated token count")


def public_item(question, checker):
    inverse = {law: code for code, law in checker["RULES"].items()}
    rule = "".join(inverse[law] for law in question["laws"])
    if rule not in RULE_BLOCKS:
        raise ValueError("Unexpected public law set")
    return rule, question["lhs"], question["rhs"]


def grade_calls(items, records, checker):
    """raw is the post-thinking answer. output_tokens covers the ENTIRE generation."""
    graded = defaultdict(dict)
    for r in records:
        i, seed, a, raw = r["id"], r["base_seed"], r["action"], r["raw"]
        # As in 05/07 auto_pilot.grade: a parseable ROUTE is never a certificate.
        if a == "ROUTE":
            choice = checker["route_choice"](raw)  # rejects extra fields and duplicate keys
            valid, category = False, "route" if choice else "format"
        else:
            choice = None
            valid, category, _ = checker["grade"](items[i], a, raw)
        graded[i, seed][a] = dict(valid=valid, category=category, choice=choice,
                                  output_tokens=r["output_tokens"])
    return graded


def replay(policy, calls, cap=CAP):
    """Charge before checking. No branch may use a prefix of an over-budget call."""
    pending = {"DP": ["D", "P"], "ROUTE": ["ROUTE"], "PD": ["P", "D"],
               "D-only": ["D"]}[policy]
    spent, path, stop = 0, [], "no_certificate"
    while pending:
        if spent == cap:
            stop = "budget_exhausted"
            break  # no tokens left to start the next call
        action = pending.pop(0)
        call = calls[action]
        n = call["output_tokens"]
        charged = min(n, cap - spent)
        path.append({"action": action, "charged_tokens": charged})
        spent += charged
        if charged < n:
            stop = "crossed_cap"
            break
        if action == "ROUTE":
            if call["choice"] not in ("P", "D"):
                stop = "invalid_route"
                break
            pending.append(call["choice"])
        elif call["valid"]:
            stop = "certificate"
            break
    return dict(solved=stop == "certificate", output_tokens=spent, stop=stop, path=path)


def load_groups(manifest, items):
    # This is the only private read; score() calls it AFTER checking the seal, coverage,
    # frozen public inputs and raw candidates. Reference certificates never grade a call.
    relative = "data/blind100/private/answers.json"
    answers = json.loads(checked_bytes(ROOT / relative, manifest["sha256"][relative]))
    fields = ("block_id", "stratum", "rule", "reference")
    groups = {a["id"]: {f: a[f] for f in fields} for a in answers}
    if len(answers) != len(items) or groups.keys() != items.keys():
        raise ValueError("Private/public identity mismatch")
    block_rules = defaultdict(set)
    cells = Counter()
    for i, g in groups.items():
        if g["rule"] != items[i][0]:
            raise ValueError("Private/public rule mismatch")
        block_rules[g["block_id"]].add(g["rule"])
        cells[g["block_id"], g["stratum"], g["reference"]] += 1
    if (any(len(v) != 1 for v in block_rules.values()) or
            Counter(next(iter(v)) for v in block_rules.values()) != RULE_BLOCKS or
            cells != Counter((b, c, ref) for b in block_rules for c in STRATA for ref in ("P", "D"))):
        raise ValueError("Key does not describe the preregistered balanced blocks")
    return groups


def item_results(graded, groups):
    rows = []
    for (i, seed), calls in sorted(graded.items()):
        g = groups[i]
        if any(calls[a]["valid"] and a != g["reference"] for a in ("P", "D")):
            raise ValueError(f"Mechanical verifier and reference disagree on Q{i}")
        rows.append(dict(id=i, base_seed=seed, **g, strict_calls=calls,
                         policies={p: replay(p, calls) for p in POLICIES}))
    return rows


def paired_summary(rows):
    n = len(rows)
    totals = {}
    for p in POLICIES:
        paths = [r["policies"][p] for r in rows]
        solved = sum(x["solved"] for x in paths)
        totals[p] = dict(solved=solved, resolved_pct=100 * solved / n,
                         calls_started=sum(len(x["path"]) for x in paths),
                         output_tokens=sum(x["output_tokens"] for x in paths))
    pairs = Counter((r["policies"]["DP"]["solved"], r["policies"]["ROUTE"]["solved"]) for r in rows)
    wins, losses = pairs[True, False], pairs[False, True]
    return dict(item_seed_runs=n, policies=totals, dp_only=wins, route_only=losses,
                both=pairs[True, True], neither=pairs[False, False], dp_minus_route_pp=100 * (wins-losses) / n)


def block_effects(rows, seeds=SEEDS):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["block_id"]].append(r)
    result = []
    for b, members in sorted(grouped.items()):
        rules = {r["rule"] for r in members}
        # Exactly one item of each reference per condition, paired across ALL seeds.
        cells = defaultdict(list)
        for r in members:
            cells[r["stratum"], r["reference"]].append((r["id"], r["base_seed"]))
        if len(rules) != 1 or set(cells) != {(c, a) for c in STRATA for a in ("P", "D")} or any(
                len(xs) != len(seeds) or len({i for i, _ in xs}) != 1 or {s for _, s in xs} != set(seeds)
                for xs in cells.values()) or len({r["id"] for r in members}) != 4:
            raise ValueError("Incomplete block; cannot resample partial blocks or individual seeds")
        gaps = {c: sum(int(r["policies"]["DP"]["solved"]) - int(r["policies"]["ROUTE"]["solved"])
                       for r in members if r["stratum"] == c) for c in STRATA}
        result.append(dict(block_id=b, rule=rules.pop(), n_per_stratum=2*len(seeds), **gaps,
                           cue_minus_matched=gaps[STRATA[1]] - gaps[STRATA[0]]))
    return result


def bootstrap(blocks, draws=DRAWS, seed=BOOT_SEED):
    # Each vector is the paired DP-minus-ROUTE count for both conditions and
    # their within-block interaction. Identical draws are used for all columns.
    cols = (*STRATA, "cue_minus_matched")
    if not blocks or len({b["n_per_stratum"] for b in blocks}) != 1:
        raise ValueError("Balanced blocks required")
    den = sum(b["n_per_stratum"] for b in blocks)
    rng = np.random.default_rng(seed)
    total, samples = np.zeros(3, dtype=int), np.zeros((draws, 3), dtype=int)
    for rule in RULE_BLOCKS:
        values = np.asarray([[b[c] for c in cols] for b in blocks if b["rule"] == rule], dtype=int)
        k = len(values)
        if k:
            indices = rng.integers(k, size=(draws, k))
            samples += values[indices].sum(axis=1)
            total += values.sum(axis=0)
    lo, hi = np.percentile(100*samples/den, [2.5, 97.5], axis=0)
    return {c: dict(role="primary" if j == 0 else "secondary", estimate_pp=float(100*total[j]/den),
                    lower_95_pp=float(lo[j]), upper_95_pp=float(hi[j])) for j, c in enumerate(cols)}


def unresolved(rows):
    def ids_for(fails):
        missed = {s: {r["id"] for r in rows if r["base_seed"] == s and fails(r)} for s in SEEDS}
        return dict(by_seed={s: sorted(ids) for s, ids in missed.items()},
                    in_all_three_seeds=sorted(set.intersection(*missed.values())))
    out = {p: ids_for(lambda r: not r["policies"][p]["solved"]) for p in POLICIES}
    out["no_strict_candidate_before_budget"] = ids_for(
        lambda r: not any(r["strict_calls"][a]["valid"] for a in ("P", "D")))
    return out


def summarize(rows, seal):
    blocks = block_effects(rows)
    summary = dict(version="blind100-v1", seal={k: seal[k] for k in ("records", "config_sha256", "log_sha256")},
                   freeze_sha256=FREEZE_SHA256, cap=CAP, base_seeds=SEEDS,
                   physical_collection={"calls": seal["records"], "output_tokens": sum(
                       a["output_tokens"] for r in rows for a in r["strict_calls"].values())},
                   cost_definition="Policy totals charge only the replayed path, including thinking, failures and "
                                   "remaining tokens on a crossing; physical collection is reported separately.",
                   interval_method=dict(draws=DRAWS, seed=BOOT_SEED, confidence=0.95,
                       method="Paired percentile bootstrap of complete four-item blocks within rule, with replacement; "
                              "all three seeds retained. Conditional on these rules, seeds and the controlled design."),
                   contrasts=bootstrap(blocks),
                   interpretation="matched_counts: primary DP minus paid ROUTE. support_cue and the within-block "
                       "cue-minus-matched difference: secondary, not substitutes for the primary. PD and D-only, "
                       "seed breakdowns and costs are descriptive. Construction differences are not a pure causal "
                       "effect of support, nor a population prevalence estimate.",
                   breakdown=[], block_paired_net_wins=blocks, unresolved_ids=unresolved(rows))
    for c in (*STRATA, "all"):
        group = rows if c == "all" else [r for r in rows if r["stratum"] == c]
        for s in (*SEEDS, "all"):
            sample = group if s == "all" else [r for r in group if r["base_seed"] == s]
            summary["breakdown"].append(dict(stratum=c, base_seed=s, **paired_summary(sample)))
    return summary


def score(run_dir, out):
    from collect import load_sealed  # collector alone validates the seal, full log and config digests

    questions, records, seal = load_sealed(run_dir)
    check_coverage(questions, records, seal)
    out = out.resolve()
    if out.exists() or out.is_relative_to(run_dir.resolve()) or out.is_relative_to((ROOT / "data/blind100").resolve()):
        raise ValueError("--out must be a new directory outside the sealed run and frozen data")
    manifest = json.loads(checked_bytes(ROOT / FREEZE, FREEZE_SHA256))
    digests = manifest["sha256"]
    checked_bytes(ROOT / PROTOCOL, digests[PROTOCOL])
    if questions != json.loads(checked_bytes(ROOT / PUBLIC, digests[PUBLIC])):
        raise ValueError("Sealed public questions differ from frozen questions")
    source = checked_bytes(ROOT / CHECKER, digests[CHECKER])
    checker = {"__name__": "blind100_strict_checker", "__file__": str(ROOT / CHECKER)}
    exec(compile(source, checker["__file__"], "exec"), checker)  # execute only the pinned checker bytes
    items = {q["id"]: public_item(q, checker) for q in questions}
    graded = grade_calls(items, records, checker)
    rows = item_results(graded, load_groups(manifest, items))
    summary = summarize(rows, seal)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "items.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    with (out / "summary.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        score(args.run_dir, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Scoring refused: {exc}\n")
    print(f"Wrote sealed-run summary.json and items.jsonl under {args.out}")


if __name__ == "__main__":
    main()
