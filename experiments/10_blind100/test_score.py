"""CPU only: synthetic certificates/labels/runs, never the real blind-set key."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import collect
import score as sc

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "01_pilot/pilot.py"


def call(n, valid=False, choice=None):
    return dict(output_tokens=n, valid=valid, choice=choice)


class ReplayTests(unittest.TestCase):
    def test_exact_cap_or_one_token_over(self):
        calls = dict(D=call(6000), P=call(192, True), ROUTE=call(99, choice="P"))
        r = sc.replay("DP", calls)
        self.assertEqual((r["solved"], r["output_tokens"]), (True, 6192))
        calls["P"] = call(193, True)
        r = sc.replay("DP", calls)
        self.assertEqual((r["solved"], r["stop"], r["output_tokens"]), (False, "crossed_cap", 6192))
        self.assertEqual(r["path"], [dict(action="D", charged_tokens=6000), dict(action="P", charged_tokens=192)])
        self.assertTrue(sc.replay("ROUTE", calls)["solved"])  # a genuine paired loss for DP is possible
        self.assertEqual(sc.replay("PD", calls)["output_tokens"], 193)
        self.assertEqual(sc.replay("D-only", calls)["output_tokens"], 6000)

    def test_first_call_exhausts_budget_without_fallback(self):
        calls = dict(D=call(6200, True), P=call(1, True))
        r = sc.replay("DP", calls)
        self.assertFalse(r["solved"])
        self.assertEqual(r["path"], [dict(action="D", charged_tokens=6192)])
        calls["D"] = call(6192)
        self.assertEqual(sc.replay("DP", calls)["stop"], "budget_exhausted")
        self.assertEqual(len(sc.replay("DP", calls)["path"]), 1)
        calls["D"] = call(6192, True)
        self.assertTrue(sc.replay("D-only", calls)["solved"])

    def test_paid_route_boundary_and_invalid_route(self):
        calls = dict(ROUTE=call(6193, valid=True, choice="P"), P=call(2, True), D=call(1, True))
        self.assertEqual(sc.replay("ROUTE", calls), dict(solved=False, stop="crossed_cap", output_tokens=6192,
                                                         path=[dict(action="ROUTE", charged_tokens=6192)]))
        calls["ROUTE"] = call(6191, choice="P")
        r = sc.replay("ROUTE", calls)
        self.assertEqual((r["solved"], r["path"][-1]["charged_tokens"]), (False, 1))
        calls["ROUTE"] = call(6190, choice="P")
        self.assertTrue(sc.replay("ROUTE", calls)["solved"])
        calls["ROUTE"] = call(155, valid=True)
        r = sc.replay("ROUTE", calls)
        self.assertEqual((r["stop"], r["output_tokens"], len(r["path"])), ("invalid_route", 155, 1))

    def test_strict_raw_only_no_repair_or_trusted_grade_columns(self):
        checker = runpy.run_path(str(PILOT))
        laws = [checker["RULES"]["A"]]
        rows = []
        items = {1: sc.public_item(dict(laws=laws, lhs="((x*y)*z)", rhs="(x*(y*z))"), checker),
                 2: sc.public_item(dict(laws=laws, lhs="(x*y)", rhs="(y*x)"), checker)}
        for i, a, raw, n in [(1, "P", '{"steps":["((x*y)*z)","(x*(y*z))"]}', 245),
                              (1, "D", '{"table":[[0,1],[0,1]]}', 851),
                              (1, "ROUTE", '{"action":"P","action":"D"}', 300),
                              (2, "P", '```json\n{"steps":["(x*y)","(y*x)"]}\n```', 2),
                              (2, "D", '{"table":[[0,0],[1,1]]}', 200),
                              (2, "ROUTE", '{"action":"D","why":"ok"}', 12)]:
            rows.append(dict(id=i, base_seed=42, action=a, raw=raw, output_tokens=n, valid=True, choice="P"))
        graded = sc.grade_calls(items, rows, checker)
        self.assertTrue(graded[1,42]["P"]["valid"])
        self.assertEqual(graded[1,42]["D"]["category"], "target")
        self.assertEqual(graded[2,42]["P"]["category"], "format")
        self.assertTrue(graded[2,42]["D"]["valid"])
        for i in (1, 2):
            self.assertIsNone(graded[i,42]["ROUTE"]["choice"])
        self.assertEqual(sc.replay("DP", graded[1,42])["output_tokens"], 1096)


class StatsTests(unittest.TestCase):
    def fixture(self):
        rows = []
        # Two C blocks, one A block; every block has cue = matched + 1/3.
        for b, rule in enumerate(("C", "C", "A")):
            for g, condition in enumerate(sc.STRATA):
                pairs = (["W", "L", "W", "T", "T", "N"] if b == 0 else
                         ["L", "L", "L", "N", "N", "N"] if b == 1 else list("NNNNNN"))
                if g == 1:
                    pairs = (["W", "W", "W", "T", "T", "N"] if b == 0 else
                             ["W", "L", "L", "N", "N", "N"] if b == 1 else list("WWNNNN"))
                for j, pair in enumerate(pairs):
                    dp, route = dict(W=(True,False), L=(False,True), T=(True,True), N=(False,False))[pair]
                    paths = {p: dict(solved=(dp if p in ("DP", "PD") else route), path=[{}], output_tokens=5)
                             for p in sc.POLICIES}
                    rows.append(dict(id=1+4*b+2*g+j//3, reference=("P", "D")[j//3], stratum=condition,
                                     rule=rule, base_seed=sc.SEEDS[j%3], block_id=b, policies=paths))
        return rows

    def test_paired_wins_losses_ties_and_block_interaction(self):
        rows = self.fixture()
        r = sc.paired_summary([r for r in rows if r["stratum"] == "matched_counts"])
        self.assertEqual((r["dp_only"], r["route_only"], r["both"], r["neither"]), (2, 4, 2, 10))
        self.assertAlmostEqual(r["dp_minus_route_pp"], -100/9)
        self.assertEqual(r["policies"]["DP"]["output_tokens"], 90)
        blocks = sc.block_effects(rows)
        self.assertEqual([b["matched_counts"] for b in blocks], [1, -3, 0])
        self.assertEqual([b["cue_minus_matched"] for b in blocks], [2, 2, 2])
        with self.assertRaises(ValueError):
            sc.block_effects(rows[1:])

    def test_bootstrap_exact_toy_distribution_and_identical_draws_for_interaction(self):
        blocks = sc.block_effects(self.fixture())
        ci = sc.bootstrap(blocks)
        # Stratified draws always keep A; C+C is either -6, -2 or +2 matched net wins.
        self.assertAlmostEqual(ci["matched_counts"]["lower_95_pp"], -100/3)
        self.assertAlmostEqual(ci["matched_counts"]["upper_95_pp"], 100/9)
        self.assertAlmostEqual(ci["matched_counts"]["estimate_pp"], -100/9)
        for field in ("estimate_pp", "lower_95_pp", "upper_95_pp"):
            self.assertAlmostEqual(ci["cue_minus_matched"][field], 100/3)
        self.assertEqual(ci, sc.bootstrap(blocks))


class GateTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(dir=HERE, prefix=".synthetic-score-")
        self.addCleanup(t.cleanup)
        self.folder = Path(t.name)
        self.run, self.out = self.folder/"synthetic-run", self.folder/"offline-output"
        self.run.mkdir()

    def test_real_loader_missing_seal_does_not_touch_frozen_inputs(self):
        # No private OR public file needs opening to reject an unsealed directory.
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected file read")):
            with self.assertRaisesRegex(ValueError, "seal.json"):
                sc.score(self.run, self.out)
        self.assertFalse(self.out.exists())

    def test_import_does_not_open_key(self):
        import sys
        # Audit every Python-level file open, including builtins/open, pathlib, and imports.
        # Use a subprocess so sys.addaudithook does not persist after this test.
        import subprocess
        source = ("import sys\nfrom pathlib import Path\n"
                  "def guard(event, args):\n"
                  " if event == 'open' and isinstance(args[0], str) and 'private' in Path(args[0]).parts:\n"
                  "  raise AssertionError('private file opened at import')\n"
                  "sys.addaudithook(guard)\nimport score")
        subprocess.run([sys.executable, "-B", "-c", source], cwd=HERE, check=True)

    def test_incomplete_or_duplicate_coverage_cannot_open_key(self):
        qs = [dict(id=i) for i in sc.IDS]
        rows = [dict(id=i, base_seed=s, action=a, raw="", output_tokens=1)
                for i in sc.IDS for s in sc.SEEDS for a in sc.ACTIONS]
        for bad, count in [(rows[:-1], 899), ([rows[0]]+rows[:-1], 900)]:
            with patch.object(collect, "load_sealed", return_value=(qs, bad, {"records":count})), \
                 patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected file read")):
                with self.assertRaises(ValueError):
                    sc.score(self.run, self.out)
        self.assertFalse(self.out.exists())

    def test_synthetic_900_end_to_end_private_digest_and_no_overwrite(self):
        # Entire fake freeze lives in a temporary tree. No production question or key is read.
        project = self.folder/"synthetic-project"
        pilot_code = PILOT.read_bytes()
        law = runpy.run_path(str(PILOT))["RULES"]
        qs, keys = [], []
        for block, rule in enumerate(r for r, k in sc.RULE_BLOCKS.items() for _ in range(k)):
            for c in sc.STRATA:
                for ref in ("P", "D"):
                    i = 101 + len(qs)
                    q = dict(id=i, laws=[law[k] for k in rule], lhs="x", rhs="x" if ref == "P" else "y")
                    qs.append(q)
                    keys.append(dict(id=i, rule=rule, stratum=c, reference=ref, block_id=block,
                                     table="synthetic certificate field must never be used"))
        key_rel = "data/blind100/private/answers.json"
        contents = {sc.CHECKER: pilot_code, sc.PROTOCOL: b'{}', sc.PUBLIC: json.dumps(qs).encode(),
                    key_rel: json.dumps(keys).encode()}
        def digest(blob):
            return hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()
        freeze = json.dumps({"sha256": {f:digest(v) for f,v in contents.items()}}).encode()
        for name, data in {**contents, sc.FREEZE:freeze}.items():
            p = project/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        plan = [dict(id=i, base_seed=s, action=a, seed=s+3*i+sc.ACTIONS.index(a), messages=[
            dict(role="user", content="Synthetic test, not model input")])
            for s in sc.SEEDS for i in sc.IDS for a in sc.ACTIONS]
        binding = dict(format="UNIT-TEST-ONLY", engine=dict(limit=8192), plan_sha256=digest(collect.encoded(plan)))
        env = dict(weights=dict(shards={"synthetic": 16}))
        cfg = dict(protocol=binding, environment=env, shard_sha256={"synthetic": "1"*64}, tokenized_plan_sha256="2"*64)
        cfg_bytes = collect.encoded(cfg)
        (self.run/"config.json").write_bytes(cfg_bytes)
        for j in range(0, len(plan), collect.BATCH):
            start, chunk, receipt = collect.batch_names(j//collect.BATCH)
            batch = []
            for req in plan[j:j+collect.BATCH]:
                raw = {"ROUTE": '{"action":"P"}', "P": '{"unknown":true}', "D": '{"table":[[0,0],[0,1]]}'}[req["action"]]
                batch.append(dict(**req, input_tokens=4, output_token_ids=[1]*15+[collect.END]+[2]*4,
                                  output_tokens=20, closed=True, tokens_through_end=16, raw=raw, finish="stop"))
            data = b"".join(map(collect.encoded, batch))
            (self.run/start).write_bytes(collect.encoded(dict(config=digest(cfg_bytes), first=j)))
            (self.run/chunk).write_bytes(data)
            (self.run/receipt).write_bytes(collect.encoded(digest(data)))
        # Replace only the public preparation data. The real collector verifies all
        # 225 batch receipts, all 900 requests/lengths, and the seal on every score.
        with patch.object(collect, "prepare", return_value=(qs, plan, binding, env)), \
             patch.object(sc, "ROOT", project), patch.object(sc, "FREEZE_SHA256", digest(freeze)):
            collect.seal_run(self.run)
            stamp = self.run/"seal.json"
            original = stamp.read_bytes()
            stamp.write_bytes(original + b" ")
            with patch.object(sc, "checked_bytes", side_effect=AssertionError("unchecked seal reached key")):
                with self.assertRaisesRegex(ValueError, "Seal mismatch"):
                    sc.score(self.run, self.out)
            stamp.write_bytes(original)
            (project/key_rel).write_bytes(contents[key_rel] + b" ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                sc.score(self.run, self.out)
            self.assertFalse(self.out.exists())
            (project/key_rel).write_bytes(contents[key_rel])
            sc.score(self.run, self.out)
            with self.assertRaisesRegex(ValueError, "must be a new directory"):
                sc.score(self.run, self.out)
        summary = json.loads((self.out/"summary.json").read_bytes())
        lines = [json.loads(s) for s in (self.out/"items.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 300)
        self.assertNotIn("table", lines[0])
        self.assertEqual(summary["physical_collection"], dict(calls=900, output_tokens=18000))
        primary = summary["contrasts"]["matched_counts"]
        self.assertEqual([primary[k] for k in ("role", "estimate_pp", "lower_95_pp", "upper_95_pp")],
                         ["primary", 50, 50, 50])
        pooled = next(r for r in summary["breakdown"] if r["stratum"] == "all" and r["base_seed"] == "all")
        self.assertEqual(pooled["policies"]["DP"]["output_tokens"], 9000)
        self.assertEqual(pooled["policies"]["ROUTE"]["output_tokens"], 12000)
        self.assertEqual(len(summary["unresolved_ids"]["DP"]["in_all_three_seeds"]), 50)


if __name__ == "__main__":
    unittest.main()
