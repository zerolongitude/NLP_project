"""Regression tests for the public CPU control; reads no blind answer key."""
from itertools import product
import json
from pathlib import Path
import unittest

import controls as c


def direct_mask(q):
    """Use an independent stack interpreter and all 16 valuations, with no checker calls."""
    rule = c.task(q)[0]
    def val(expr, env, table):
        stack = []
        for tok in expr:
            if tok in env:
                stack.append(env[tok])
            elif tok == ')':
                b, a = stack.pop(), stack.pop()
                stack.append(table[2*a+b])
        if len(stack) != 1:
            raise ValueError('Invalid expression')
        return stack[0]
    mask = 0
    for index,t in enumerate(product(range(2),repeat=4)):
        def op(a,b):
            return t[2*a+b]
        if not all(('C' not in rule or op(a,b) == op(b,a)) and
                   ('A' not in rule or op(op(a,b),d) == op(a,op(b,d))) and
                   ('I' not in rule or op(a,a) == a) for a,b,d in product(range(2),repeat=3)):
            continue
        envs = (dict(zip('xyzw', v)) for v in product(range(2),repeat=4))
        if any(val(q['lhs'],e,t) != val(q['rhs'],e,t) for e in envs):
            mask |= 1 << index
    return mask


class PublicControlTests(unittest.TestCase):
    def test_all_finite_tables_against_independent_interpreter(self):
        qs=json.loads((c.ROOT/c.PUBLIC).read_text(encoding='utf-8'))
        self.assertEqual([direct_mask(q) for q in qs],[c.mask_for(c.task(q)) for q in qs])

    def test_ties_stop_and_unresolved(self):
        masks=[0, 1 << 1, 1 << 3, (1 << 1)|(1 << 3)]
        order=c.learn_order(masks)
        self.assertEqual(order[:2], [1,3]); self.assertEqual(c.snapshot(masks, order, 2),dict(identities=4, certified=3, table_trials=6))
        self.assertEqual(c.minimum_cover(masks), dict(tables=2,optimal_subsets=1))
        self.assertEqual(c.minimum_cover([0]),dict(tables=0,optimal_subsets=1))
        with self.assertRaises(ValueError):
            c.snapshot(masks,(1,1),2)

    def test_real_proof_not_just_direction(self):
        self.assertEqual(c.two_steps(('C','(x*y)','(y*x)')),1)
        self.assertEqual(c.two_steps(('C','((x*y)*z)','(z*(y*x))')),2)
        self.assertIsNone(c.two_steps(('A','((x*y)*z)','(z*(y*x))')))

    def test_snapshot_and_exact_cover(self):
        summary=c.report(); stored=json.loads(Path(c.REPORT).read_text(encoding='utf-8'))
        self.assertEqual(summary,stored)
        all4=summary['portfolios']['blind100_public']['4']; self.assertEqual((all4['certified'],all4['table_trials']),(50,303))
        self.assertEqual(summary['retrospective_minimum_fixed_distinct_tables']['blind100_public']['tables'],4)
        self.assertEqual(summary['blind_certified_with_portfolio_and_two_step_search']['4'],68)


if __name__ == '__main__':
    unittest.main()
