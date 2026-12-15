"""Exploratory public-only certificate controls. No blind key, model or model logs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/01_pilot'))
import pilot

PUBLIC = 'data/blind100/public/questions.json'
JUDGE = 'experiments/01_pilot/pilot.py'
OLD = ('data/dataset.json', 'data/extension76.json')
FROZEN = {PUBLIC, JUDGE, *OLD}
REPORT = ROOT / 'results/10_blind100/public_controls.json'
TABLES = [[list(bits[:2]), list(bits[2:])] for bits in product((0, 1), repeat=4)]
ALL = tuple(range(len(TABLES)))
AND, FIRST, LAST = 1, 3, 5  # Row-major truth tables 0001, 0011 and 0101.
K = (1, 2, 4, 8, 16)


def digest(blob):
    return sha256(blob.replace(b'\r\n', b'\n')).hexdigest()


def task(question):
    reverse = {law: k for k, law in pilot.RULES.items()}
    rule = ''.join(reverse[law] for law in question['laws'])
    return rule, question['lhs'], question['rhs']


def mask_for(item):
    return sum(1 << i for i, table in enumerate(TABLES) if pilot.check(item, 'D', {'table': table})[0])


def learn_order(masks):
    # Greedy maximum additional *distinct* certificates on Q1–100; no test input.
    unseen, remaining, order = list(masks), list(ALL), []
    while remaining:
        t = max(remaining, key=lambda i: (sum(bool(m & (1 << i)) for m in unseen), -i))
        order.append(t)
        remaining.remove(t)
        unseen = [m for m in unseen if not m & (1 << t)]
    return order


def snapshot(masks, order, budget):
    if not 1 <= budget <= len(order) or len(set(order)) != len(order):
        raise ValueError('Invalid table budget or repeated table')
    hits = calls = 0
    for mask in masks:
        for t in order[:budget]:
            calls += 1
            if mask & (1 << t):
                hits += 1
                break
    return dict(identities=len(masks), certified=hits, table_trials=calls)


def minimum_cover(masks):
    """Retrospective certificate-basis size; never use it to fit the transfer order."""
    witness_sets = set(masks) - {0}
    for size in range(len(TABLES) + 1):
        count = sum(all(m & b for m in witness_sets)
                    for indices in combinations(ALL, size)
                    for b in [sum(1 << t for t in indices)])
        if count:
            return dict(tables=size, optimal_subsets=count)
    raise ValueError('Unreachable: the full table set covers every nonempty witness set')


def rendered(t):
    return t if isinstance(t, str) else '(' + rendered(t[0]) + '*' + rendered(t[1]) + ')'


def two_steps(item):
    l, r = map(pilot.parse, item[1:])
    if pilot.check(item, 'P', {'steps': [item[1], item[2]]})[0]:
        return 1
    back = set(pilot.rewrites(r, item[0]))
    for middle in pilot.rewrites(l, item[0]):
        if middle in back:
            cert = {'steps': [item[1], rendered(middle), item[2]]}
            if not pilot.check(item, 'P', cert)[0]:
                raise ValueError('Constructed proof was rejected')
            return 2
    return None


def stress(items, masks):
    # Observable pairs share (laws, lhs) by design. No private group IDs or labels.
    groups = {}
    for idx, q in enumerate(items):
        groups.setdefault((tuple(q['laws']), q['lhs']), []).append(idx)
    by_arm = {'without_support_change': [], 'with_support_change': []}
    for ix in groups.values():
        if len(ix) != 2:
            raise ValueError('Expected two statements per public LHS and rule set')
        flags = [set(items[i]['lhs']) & set('xyzw') != set(items[i]['rhs']) & set('xyzw') for i in ix]
        if sum(flags) > 1:
            raise ValueError('Unexpected public pair structure')
        by_arm['with_support_change' if any(flags) else 'without_support_change'].extend(ix)
    if sorted(map(len, by_arm.values())) != [50, 50]:
        raise ValueError('Unexpected public stratum sizes')
    return {name: [masks[i] for i in ix] for name, ix in by_arm.items()}


def summarize(old, new):
    old_masks = [mask_for(task(q)) for q in old]
    if any(bool(m) != (q['reference'] == 'D') for m, q in zip(old_masks, old, strict=True)):
        raise ValueError('Calibration oracle disagrees with an archived label')
    learned = learn_order(old_masks)
    if any(set(q) != {'id', 'laws', 'lhs', 'rhs'} for q in new) or [q['id'] for q in new] != list(range(101,201)):
        raise ValueError('Public questions malformed or contain non-public fields')
    tasks = [task(q) for q in new]
    masks = [mask_for(x) for x in tasks]
    proof = [two_steps(x) for x in tasks]
    if any(m and p for m, p in zip(masks, proof, strict=True)):
        raise ValueError('Contradictory checked certificates')
    deltas = stress(new, masks)
    scopes = {'old100_calibration': old_masks, 'blind100_public': masks, **deltas}
    portfolios = {}
    for name, group in scopes.items():
        portfolios[name] = {str(k): snapshot(group, learned, k) for k in K}
        portfolios[name]['AND'] = snapshot(group, (AND,), 1)
        portfolios[name]['AND_left_right'] = snapshot(group, (AND,FIRST,LAST), 3)
        portfolios[name]['lexicographic_first4'] = snapshot(group, ALL, 4)
        portfolios[name]['witnesses_per_identity'] = {str(k): v for k, v in sorted(Counter(m.bit_count() for m in group).items())}
    proof_counts = {str(n): sum(v == n for v in proof) for n in (1,2)}
    cascade = {str(k): sum(p is not None or bool(m & sum(1 << i for i in learned[:k]))
                           for p,m in zip(proof,masks,strict=True)) for k in K}
    return dict(kind='exploratory CPU certificate controls, not Qwen predictions or the registered contrast',
                fit='All 100 old identities only. Greedy marginal coverage; ties: ascending row-major binary truth table. No fit on the new split.',
                order=[''.join(str(x) for row in TABLES[t] for x in row) for t in learned],
                portfolios=portfolios, blind_proof_hits_by_minimum_length_up_to_two=proof_counts,
                blind_certified_with_portfolio_and_two_step_search=cascade,
                retrospective_minimum_fixed_distinct_tables={name: minimum_cover(group) for name, group in scopes.items() if name != 'old100_calibration'},
                accounting='Counts are verified statements, not direction guesses. Failed table attempts count. Symbolic work is not an LLM output-token or latency budget. No private IDs/labels, item-level predictions, or certificates are exported. Strata are derived from public paired statements only for aggregate reporting, never for selecting per-item probes.',
                interpretation='Enumerating all 16 tables is a ceiling for two-element disproofs on any input. No success after two proof steps is not evidence of falsity. The cheap controls do not change the registered DP/ROUTE policies.')


def report():
    freeze = json.loads((ROOT / 'data/blind100/freeze.json').read_text(encoding='utf-8'))
    blobs = {p: (ROOT/p).read_bytes() for p in sorted(FROZEN)}
    hashes = {p: digest(b) for p,b in blobs.items()}
    if any(hashes[p] != freeze['sha256'][p] for p in FROZEN):
        raise ValueError('Public inputs or baseline checker have drifted')
    old = [q for p in OLD for q in json.loads(blobs[p])]
    if [q['id'] for q in old] != list(range(1,101)):
        raise ValueError('Bad calibration IDs')
    return dict(inputs_sha256=hashes, **summarize(old, json.loads(blobs[PUBLIC])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Write the first aggregate snapshot without overwriting.')
    args = parser.parse_args()
    summary = report()
    blob = (json.dumps(summary, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    if args.write:
        with REPORT.open('xb') as stream:
            stream.write(blob)
    elif REPORT.read_bytes().replace(b'\r\n', b'\n') != blob:
        raise ValueError('Public-control replay disagrees with the saved report')
    for scope in ('blind100_public','with_support_change','without_support_change'):
        row = summary['portfolios'][scope]
        print(scope, 'AND',row['AND']['certified'], 'old-order first 1/2/4/8/16', [row[str(k)]['certified'] for k in K])
    print('Up to two proof steps; certificate cascade:', summary['blind_proof_hits_by_minimum_length_up_to_two'], summary['blind_certified_with_portfolio_and_two_step_search'])


if __name__ == '__main__':
    main()
