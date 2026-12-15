"""Unit tests for the frozen-trajectory attribution logic."""

import importlib.util
from pathlib import Path
import runpy
import unittest

MODULE = Path(__file__).with_name("analyse.py")
SPEC = importlib.util.spec_from_file_location("attribution_analyse", MODULE)
analyse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyse)


def candidate(valid, tokens, category=None, finish="stop"):
    return {"valid": valid, "output_tokens": tokens, "input_tokens": 10,
            "category": category or ("valid" if valid else "format"), "finish": finish}


def candidates(proof_valid, disproof_valid, choice, route_tokens=20, route_finish="stop"):
    return {
        (1, "P"): candidate(proof_valid, 100),
        (1, "D"): candidate(disproof_valid, 50),
        (1, "ROUTE"): {**candidate(None, route_tokens, finish=route_finish), "choice": choice},
    }


class AttributionTests(unittest.TestCase):
    def item(self, reference):
        return {"id": 1, "pair_id": 1, "reference": reference, "rule": "C",
                "proof_distance": 1 if reference == "P" else None}

    def test_wrong_route_is_a_routing_loss(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, True, "P"))
        self.assertEqual(row["failure_category"], "routing_loss")
        self.assertEqual(row["solved"]["DP"], 1)
        self.assertEqual(row["solved"]["ROUTE"], 0)
        self.assertEqual(row["costs"]["DP"], 50)
        self.assertEqual(row["costs"]["ROUTE"], 120)
        self.assertEqual(row["costs"]["ORACLE_PATH"], 50)

    def test_proof_first_cost_and_regret(self):
        row = analyse.evaluate_item(self.item("P"), candidates(True, False, "D"))
        self.assertEqual(row["costs"]["DP"], 150)
        self.assertEqual(row["costs"]["PD"], 100)
        self.assertEqual(row["costs"]["ORACLE_PATH"], 100)
        self.assertEqual(row["costs"]["ROUTE"], 70)
        self.assertEqual(row["calls"]["DP"], 2)
        self.assertEqual(row["calls"]["PD"], 1)

    def test_no_valid_candidate_is_not_a_routing_loss(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, False, "P"))
        self.assertEqual(row["failure_category"], "no_valid_candidate")
        self.assertEqual(row["costs"]["ORACLE_PATH"], 150)
        self.assertEqual(row["calls"]["ORACLE_PATH"], 2)
        self.assertEqual(row["solved"]["ORACLE_PATH"], 0)

    def test_invalid_route_has_only_router_cost(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, True, None))
        self.assertEqual(row["failure_category"], "routing_loss")
        self.assertEqual(row["costs"]["ROUTE"], 20)
        self.assertEqual(row["calls"]["ROUTE"], 1)

    def test_route_success_and_common_oracle_regret(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, True, "D"))
        self.assertEqual(row["failure_category"], "route_success")
        self.assertEqual(row["costs"]["ORACLE_PATH"], 50)
        group = analyse.aggregate([row])
        self.assertEqual(group["common"], 1)
        self.assertEqual(group["common_dp_regret"], 0)
        self.assertEqual(group["common_route_regret"], 20)

    def test_router_cap_and_proof_format_are_distinct(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, True, None, route_finish="length"))
        self.assertEqual(row["routing_loss_reason"], "route_at_output_limit")
        self.assertEqual(row["eligible_outcome"], "valid")
        self.assertEqual(analyse.candidate_outcome(candidate(False, 100)), "format")
        self.assertEqual(analyse.candidate_outcome(candidate(False, 100, finish="length")), "at_output_limit")

    def test_contradictory_certificates_rejected(self):
        with self.assertRaisesRegex(ValueError, "Contradictory certificate"):
            analyse.evaluate_item(self.item("D"), candidates(True, True, "D"))

    def test_expected_cost_and_coverage_interpolate(self):
        totals = dict(d_cost=100, dp_cost=300, route_cost=200, d_solved=4, dp_solved=8,
                      route_solved=5, d_calls=10, dp_calls=16, d_input=80, dp_input=120)
        cost_q, cost_feasible = analyse.fallback_probability(totals, "cost")
        cover_q, cover_feasible = analyse.fallback_probability(totals, "coverage")
        self.assertTrue(cost_feasible and cover_feasible)
        self.assertEqual(float(cost_q), 0.5)
        self.assertEqual(analyse.fallback_expectation(totals, cost_q)["solved"], 6)
        self.assertEqual(float(cover_q), 0.25)
        self.assertEqual(analyse.fallback_expectation(totals, cover_q)["cost"], 150)

    def test_infeasible_matches_and_saturated_endpoints(self):
        totals = dict(d_cost=100, dp_cost=300, route_cost=50, d_solved=4, dp_solved=8, route_solved=9)
        self.assertFalse(analyse.fallback_probability(totals, "cost")[1])
        self.assertFalse(analyse.fallback_probability(totals, "coverage")[1])
        totals.update(route_cost=400, route_solved=3)
        self.assertEqual(analyse.fallback_probability(totals, "cost"), (1, True))
        self.assertEqual(analyse.fallback_probability(totals, "coverage"), (0, True))
        totals.update(dp_cost=100, dp_solved=4)
        self.assertEqual(analyse.fallback_probability(totals, "cost"), (1, True))
        self.assertEqual(analyse.fallback_probability(totals, "coverage"), (0, True))

    def test_router_budget_holds_the_selected_candidate_cost_fixed(self):
        totals = dict(n=10, d_solved=4, dp_solved=8, route_solved=5, d_cost=100,
                      dp_cost=300, route_cost=230, router_cost=100, d_calls=10,
                      dp_calls=16, d_input=80, dp_input=120)
        row = analyse.router_budget(totals)
        self.assertEqual(row["fallback_solved"], 5)
        self.assertEqual(row["fallback_output_tokens"], 150)
        self.assertEqual(row["selected_solver_output_tokens"], 130)
        self.assertEqual(row["break_even_output_per_run"], 2)
        self.assertEqual(row["needed_cut_pct"], 80)
        totals.update(route_cost=280, route_solved=3)
        row = analyse.router_budget(totals)
        self.assertEqual(row["fallback_solved"], 4)
        self.assertEqual(row["break_even_output_per_run"], -8)
        totals.update(route_solved=9)
        row = analyse.router_budget(totals)
        self.assertFalse(row["feasible"])
        self.assertTrue(analyse.np.isnan(row["break_even_output_per_run"]))

    def checker(self):
        copied = MODULE.parent / analyse.CHECKER
        source = copied if copied.is_file() else MODULE.parents[2] / analyse.CHECKER
        return runpy.run_path(str(source))

    def test_certificate_probe_checks_two_fixed_candidates_and_can_abstain(self):
        checker = self.checker()
        for task, verdict, source in (
            (("C", "(x*y)", "(y*x)"), "P", "one_rewrite"),
            (("I", "x", "(x*y)"), "D", "and_table"),
        ):
            hit = analyse.certificate_probe(task, checker)
            self.assertEqual((hit["verdict"], hit["source"]), (verdict, source))
            self.assertTrue(checker["check"](task, verdict, hit["certificate"])[0])
        self.assertIsNone(analyse.certificate_probe(("I", "(x*y)", "(y*x)"), checker))

    def test_precheck_treats_all_policies_equally_without_altering_logs(self):
        row = analyse.evaluate_item(self.item("D"), candidates(False, False, "P"))
        hits = {1: {"source": "and_table", "verdict": "D"}}
        self.assertIs(analyse.prechecked_outcomes([row], hits, ("one_rewrite",))[0], row)
        changed = analyse.prechecked_outcomes([row], hits, ("and_table",))[0]
        self.assertEqual(changed["router_output_tokens"], 0)
        for policy in ("D", "DP", "ROUTE"):
            self.assertEqual(changed["solved"][policy], 1)
            self.assertEqual(changed["costs"][policy], 0)
            self.assertEqual(changed["calls"][policy], 0)
            self.assertEqual(row["solved"][policy], 0)
            self.assertGreater(row["costs"][policy], 0)

    def test_symbolic_baseline_returns_checked_certificates_or_unknown(self):
        checker = self.checker()
        for task, verdict in ((('C', '(x*y)', '(y*x)'), 'P'), (('I', '(x*y)', '(y*x)'), 'D')):
            result = analyse.symbolic_solve(task, checker)
            self.assertEqual(result["verdict"], verdict)
            self.assertTrue(checker["check"](task, verdict, result["certificate"])[0])
        self.assertEqual(analyse.symbolic_solve(('C', '(x*y)', '(y*x)'), checker, radius=0)["verdict"],
                         "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
