"""Read-only audit of the blind split. Run: python -B verify.py [--self-test]."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BLIND = DATA / "blind100"
sys.path.insert(0, str(ROOT / "experiments" / "01_pilot"))
import pilot  # Original standard-library judge; does not access logs on import.

PUBLIC = {"id", "laws", "lhs", "rhs"}
PRIVATE = {"id", "pair_id", "block_id", "rule", "stratum", "reference",
           "proof_distance", "steps", "table", "witness"}
VARS = frozenset("xyzw")
STRATA = ("support_cue", "matched_counts")
PLAN = {rule: Counter([2, 2, 3, 3, 4, 4] + ([2] if rule == "AI" else []))
        for rule in ("C", "A", "I", "AI")}
TABLES = [[list(bits[:2]), list(bits[2:])] for bits in product((0, 1), repeat=4)]
AND = [[0, 0], [0, 1]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique_keys(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON object member")
        return obj
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def mirror(t):
    return t if isinstance(t, str) else (mirror(t[1]), mirror(t[0]))


def preorder(t):
    return t if isinstance(t, str) else "*" + preorder(t[0]) + preorder(t[1])


def shape(t):
    return preorder(t).translate(str.maketrans("xyzw", "____"))


def shape_key(t):
    return min(shape(t), shape(mirror(t)))


def identity_key(a, b):
    # Binary prefix notation is uniquely decodable. Rename variables jointly on
    # the two sides, *after* orienting the whole identity; do not mirror locally.
    def normalize(left, right):
        names = {}
        return "".join(names.setdefault(c, str(len(names))) if c in VARS else c
                       for c in preorder(left) + "=" + preorder(right))
    ma, mb = mirror(a), mirror(b)
    return min(normalize(x, y) for x, y in ((a, b), (b, a), (ma, mb), (mb, ma)))


def old_exclusions():
    rows = read_json(DATA / "dataset.json") + read_json(DATA / "extension76.json")
    require([r["id"] for r in rows] == list(range(1, 101)), "Invalid frozen baseline IDs")
    pairs = [(pilot.parse(r["lhs"]), pilot.parse(r["rhs"])) for r in rows]
    return {identity_key(a, b) for a, b in pairs}, {shape_key(a) for a, _ in pairs}


def ball(start, rule, radius):
    visited, layer = {start}, {start}
    for _ in range(radius):
        layer = {v for u in layer for v in pilot.rewrites(u, rule)} - visited
        visited.update(layer)
    return visited


def has_shorter(lhs, rhs, rule, distance):
    # Rewrites are reversible. Every path of length <= distance-1 intersects
    # these closed balls. Do not impose term-size, queue-size or pruning caps.
    bound = distance - 1
    return not ball(lhs, rule, bound // 2).isdisjoint(ball(rhs, rule, bound - bound // 2))


def check_row(q, k, lhs, rhs):
    rule, ref = k["rule"], k["reference"]
    require(type(rule) is str and rule in PLAN, "Invalid rule code")
    require(q["laws"] == [pilot.RULES[c] for c in rule], "Public laws do not match rule code")
    require(k["stratum"] in STRATA and ref in ("P", "D"), "Invalid private category")
    require(type(k["pair_id"]) is int and 51 <= k["pair_id"] <= 100, "Invalid pair ID")
    require(type(k["block_id"]) is int and 1 <= k["block_id"] <= 25, "Invalid block ID")
    item = (rule, q["lhs"], q["rhs"])
    dist, steps = k["proof_distance"], k["steps"]
    if ref == "P":
        require(type(dist) is int and 2 <= dist <= 4 and isinstance(steps, list)
                and len(steps) == dist + 1 and k["table"] is None and k["witness"] is None,
                "Invalid proof certificate fields")
        require(pilot.check(item, "P", k)[0], "Proof rejected by judge")
        require(not has_shorter(lhs, rhs, rule, dist), "Nonminimal proof certificate")
    else:
        require(dist is None and steps is None and pilot.check(item, "D", k)[0],
                "Invalid countermodel certificate")
        env = k["witness"]
        require(isinstance(env, dict) and set(env) == VARS
                and all(type(x) is int and x in (0, 1) for x in env.values()),
                "Incomplete or invalid witness assignment")
        require(pilot.evaluate(lhs, env, k["table"]) != pilot.evaluate(rhs, env, k["table"]),
                "Stored witness is not a falsifying assignment")
    # Deliberately call the scalar original judge for *all* 16 tables, not an
    # early-exit any(...) or the generator's bit-parallel semantics.
    valid_tables = [table for table in TABLES if pilot.check(item, "D", {"table": table})[0]]
    require(bool(valid_tables) == (ref == "D"), "Two-element semantics disagree with reference")
    require((AND in valid_tables) == (ref == "D" and k["stratum"] == "support_cue"),
            "AND control disagrees with stratum definition")


def support_relay(before, after, diff):
    # The affected positions may occur in either order. They must encode
    # u -> v and v -> w with three different old variables, not two arbitrary edits.
    counts = Counter(before)
    if len(diff) != 2 or len(set(after)) != 3:
        return False
    for (u, v), (source, w) in (diff, reversed(diff)):
        if source == v and len({u, v, w}) == 3 and counts[u] == 1 and counts[v] >= 2 and w in counts:
            return True
    return False


def check_pair(rows, shapes):
    require(len(rows) == 2 and {r[1]["reference"] for r in rows} == {"P", "D"},
            "Pair must contain one item of each polarity")
    (pq, pk, lhs, rhs), (dq, dk, _, other) = sorted(rows, key=lambda r: r[1]["reference"], reverse=True)
    require(all(pk[f] == dk[f] for f in ("block_id", "rule", "stratum"))
            and pq["lhs"] == dq["lhs"] and shape(rhs) == shape(other), "Mismatched pair")
    sig = shape_key(lhs)
    require(sig not in shapes, "Repeated or mirrored LHS shape")
    shapes.add(sig)
    left, true, false = [preorder(t).replace("*", "") for t in (lhs, rhs, other)]
    require(set(left) == set(true) == VARS, "Unexpected variable support")
    require(len(left) in (8, 9) and len(true) == len(left) + ("I" in pk["rule"]),
            "Invalid leaf count for rule family")
    diff = [(a, b) for a, b in zip(true, false) if a != b]
    if pk["stratum"] == "support_cue":
        require(support_relay(true, false, diff), "Not a two-leaf singleton-support relay")
    else:
        require(len(diff) == 2 and diff[0] == diff[1][::-1] and Counter(true) == Counter(false),
                "Not a two-leaf count-preserving swap")
    profile = (pk["rule"], pk["proof_distance"], len(left), len(true),
               tuple(sorted(Counter(left).values())), tuple(sorted(Counter(true).values())))
    return pk["block_id"], pk["stratum"], profile


def verify(questions, answers):
    """Verify two in-memory arrays against the frozen old identities; return totals only."""
    require(isinstance(questions, list) and isinstance(answers, list)
            and len(questions) == len(answers) == 100, "Expected two arrays of 100 rows")
    seen, shapes = old_exclusions()
    pairs, blocks = defaultdict(list), defaultdict(list)
    for expected_id, (q, k) in enumerate(zip(questions, answers), 101):
        require(isinstance(q, dict) and set(q) == PUBLIC, "Invalid public field whitelist")
        require(isinstance(k, dict) and set(k) == PRIVATE, "Invalid private field whitelist")
        require(type(q["id"]) is int and type(k["id"]) is int and q["id"] == k["id"] == expected_id,
                "Arrays must both be ordered by ID 101..200")
        lhs, rhs = pilot.parse(q["lhs"]), pilot.parse(q["rhs"])
        check_row(q, k, lhs, rhs)
        key = identity_key(lhs, rhs)
        require(key not in seen, "Canonical duplicate identity")
        seen.add(key)
        pairs[k["pair_id"]].append((q, k, lhs, rhs))
    require(set(pairs) == set(range(51, 101)), "Incomplete pair IDs")
    for rows in pairs.values():
        block, stratum, profile = check_pair(rows, shapes)
        blocks[block].append((stratum, profile))
    require(set(blocks) == set(range(1, 26)), "Incomplete block IDs")
    observed = {rule: Counter() for rule in PLAN}
    for members in blocks.values():
        require(len(members) == 2 and {s for s, _ in members} == set(STRATA),
                "Block must contain one pair from each stratum")
        first, second = (p for _, p in members)
        require(first == second, "Block difficulty, length, or count spectra do not match")
        rule, dist = first[:2]
        observed[rule][dist] += 1
    require(observed == PLAN, "Incorrect block distance distribution")
    return {"questions": len(questions), "pairs": len(pairs), "blocks": len(blocks)}


def self_test(questions, answers):
    """Assumes a verified baseline. Mutate copies in memory; never print answers."""
    def reject(q, k, reason):
        try:
            verify(q, k)
        except ValueError as exc:
            if reason not in str(exc):
                raise AssertionError("Unexpected rejection in tamper test") from exc
        else:
            raise AssertionError("Tamper test accepted invalid data")

    q = deepcopy(questions)
    q[0]["reference"] = None
    reject(q, answers, "public field")
    reject(questions[:-1], answers, "100 rows")
    k = deepcopy(answers)
    k[0]["rule"] = "A" if k[0]["rule"] == "C" else "C"
    reject(questions, k, "Public laws")
    k = deepcopy(answers)
    proof = next(r for r in k if r["reference"] == "P")
    proof["steps"][0] = "x"
    reject(questions, k, "Proof rejected")
    k = deepcopy(answers)
    proof = next(r for r in k if r["proof_distance"] == 2)
    proof["steps"] = proof["steps"][:2] + proof["steps"]
    proof["proof_distance"] = 4  # Legal forward/back detour, but no longer shortest.
    reject(questions, k, "Nonminimal proof")
    k = deepcopy(answers)
    next(r for r in k if r["reference"] == "D")["witness"].pop("w")
    reject(questions, k, "witness assignment")
    # Isolate the edit rule: all three alternatives still lose one variable,
    # but respectively edit only one leaf, lack a relay, or use a singleton v.
    before = "zxxxyyyw"
    for after in ("xxxxyyyw", "xxxxywyw", "wxxxyyyx"):
        diff = [(a, b) for a, b in zip(before, after) if a != b]
        if support_relay(before, after, diff):
            raise AssertionError("Tamper test accepted an invalid support mutation")
    return 9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Also run in-memory tamper tests")
    args = parser.parse_args()
    try:
        q = read_json(BLIND / "public" / "questions.json")
        k = read_json(BLIND / "private" / "answers.json")
        totals = verify(q, k)
        if args.self_test:
            totals["tamper_tests"] = self_test(q, k)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print("Verified: " + ", ".join(f"{value} {name}" for name, value in totals.items()))


if __name__ == "__main__":
    main()
