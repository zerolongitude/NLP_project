"""CPU-only tests. All persisted records are synthetic, in disposable workspace folders."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect as c


class PublicPilot:
    RULES = dict(C='commutative', A='associative', I='idempotent')

    @staticmethod
    def parse(term):
        if term not in ('x', 'y'):
            raise ValueError('synthetic terms only')

    @staticmethod
    def prompt(item, action):
        rule, left, right = item  # No ID, answer, partner, pairing or seed supplied.
        return f'SYNTHETIC {rule}: {left} = {right}; {action}'


def synthetic(row):
    return dict(**row, raw='', input_tokens=5, output_tokens=1, output_token_ids=[7],
                tokens_through_end=None, closed=False, finish='stop')


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='.synthetic-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root/'synthetic-run'
        self.q = [dict(id=i, lhs='x', rhs='y', laws=['commutative']) for i in range(101, 201)]
        self.plan = c.render(self.q, PublicPilot)
        self.ref = dict(weights=dict(shards={'synthetic-shard': 16}))
        self.binding = dict(format='UNIT-TEST-ONLY', engine=dict(limit=8192),
                            plan_sha256=c.digest(c.encoded(self.plan)))
        self.cfg = dict(protocol=self.binding, environment=self.ref,
                        shard_sha256={'synthetic-shard': '0'*64}, tokenized_plan_sha256='1'*64)

    def inputs(self):
        return patch.object(c, 'prepare', return_value=(self.q, self.plan, self.binding, self.ref))

    def commit(self, count, mutate=None):
        self.run.mkdir(exist_ok=True)
        (self.run/'config.json').write_bytes(c.encoded(self.cfg))
        for j in range(count):
            batch = [synthetic(req) for req in self.plan[4*j:4*j+4]]
            if mutate:
                mutate(batch)
            start, chunk, receipt = c.batch_names(j)
            data = b''.join(map(c.encoded, batch))
            (self.run/start).write_bytes(c.encoded(dict(config=c.digest(c.encoded(self.cfg)), first=4*j)))
            (self.run/chunk).write_bytes(data)
            (self.run/receipt).write_bytes(c.encoded(c.digest(data)))

    def inspect(self):
        return c.inspect(self.run, self.plan, self.binding, self.ref)

    def test_official_plan_public_files_only(self):
        # A positive allowlist, not just a search for one particular private path.
        allowed = {(c.ROOT/n).resolve() for n in (c.FREEZE, c.PROTOCOL, c.PUBLIC, c.PILOT, c.BASE)}
        allowed.add(Path(c.__file__).resolve())
        reads = set()
        orig = Path.read_bytes

        def read_bytes(path):
            self.assertIn(path.resolve(), allowed)
            reads.add(path.resolve())
            return orig(path)
        with patch.object(Path, 'read_bytes', read_bytes):
            qs, plan, binding, _ = c.prepare()
        self.assertEqual(reads, allowed)
        self.assertEqual(len(qs), 100)
        self.assertEqual(binding['plan_sha256'], '4529d4394bac25607d2a9c00bd65f39ddd8dc88b9119204493a0ab144683a123')
        self.assertEqual({(r['base_seed'], r['id'], r['action']) for r in plan},
                         {(s, i, a) for s in c.SEEDS for i in range(101, 201) for a in c.ACTIONS})
        self.assertEqual(len(plan), 900)
        for r in plan:
            self.assertEqual(r['seed'], r['base_seed']+3*r['id']+c.ACTIONS.index(r['action']))
            m, = r['messages']
            self.assertEqual(set(m), {'role', 'content'})
            self.assertEqual(m['role'], 'user')
            q = qs[r['id']-101]
            self.assertIn(f"Target identity: {q['lhs']} = {q['rhs']}.\n", m['content'])
            self.assertNotIn(str(r['id']), m['content'])

    def test_public_schema_id_and_manifest_drift(self):
        for bad in [dict(self.q[0], answer='FORBIDDEN'), dict(self.q[0], id=102),
                    dict(self.q[0], laws=['FORBIDDEN']), dict(self.q[0], lhs='FORBIDDEN')]:
            with self.assertRaises(ValueError):
                c.render([bad, *self.q[1:]], PublicPilot)
        original = c.normalized
        with patch.object(c, 'normalized', side_effect=lambda p: original(p) + (b' ' if p == c.ROOT/c.PUBLIC else b'')):
            with self.assertRaisesRegex(ValueError, 'Frozen public input drift'):
                c.prepare()

    def test_final_only_after_last_marker_all_tokens_charged(self):
        tok = SimpleNamespace(decode=lambda ids, skip_special_tokens: ' '.join(map(str, ids)))
        for ids, text, boundary in [([11, 12], '', None), ([12, c.END, 13, c.END, 19], '19', 4),
                                    ([c.END], '', 1)]:
            out = SimpleNamespace(prompt_token_ids=[4], outputs=[SimpleNamespace(token_ids=ids, finish_reason='length')])
            row = c.record(self.plan[0], out, tok, [4])
            c.valid_row(row, self.plan[0], 8192)
            self.assertEqual((row['raw'], row['tokens_through_end'], row['output_tokens']), (text, boundary, len(ids)))
            if boundary is None:
                with self.assertRaises(ValueError):
                    c.valid_row(dict(row, raw='SYNTHETIC provisional text'), self.plan[0], 8192)
            with self.assertRaises(ValueError):
                c.record(self.plan[0], out, tok, [99])

    def test_duplicate_wrong_count_missing_and_config_drift(self):
        self.commit(1, lambda rows: rows.__setitem__(1, rows[0]))
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.inspect()
        self.commit(1, lambda rows: rows[0].update(output_tokens=0))
        with self.assertRaisesRegex(ValueError, 'token usage'):
            self.inspect()
        self.commit(1)
        with self.inputs(), self.assertRaisesRegex(ValueError, 'Incomplete collection'):
            c.seal_run(self.run)
        self.assertFalse((self.run/'seal.json').exists())
        (self.run/'002.started').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'gaps'):
            self.inspect()
        (self.run/'002.started').unlink()
        (self.run/'config.json').write_bytes(c.encoded(dict(self.cfg, environment={})))
        with self.assertRaisesRegex(ValueError, 'configuration drift'):
            self.inspect()

    def test_committed_prefix_resumes_but_ambiguous_calls_never_retry(self):
        self.commit(1)
        seen = []

        def interrupted(batch):
            seen.extend(batch)
            raise RuntimeError('synthetic interruption')
        with self.inputs(), patch.object(c, 'engine', return_value=(self.cfg, interrupted)) as eng:
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                c.run(self.run, self.root)
            self.assertEqual(seen, self.plan[4:8])
            with self.assertRaisesRegex(ValueError, 'Missing/non-regular'):
                c.run(self.run, self.root)
            eng.assert_called_once()

    def test_engine_failure_no_artifacts_and_changed_checkpoint_on_resume(self):
        with self.inputs(), patch.object(c, 'engine', side_effect=ValueError('CUDA unavailable')):
            with self.assertRaisesRegex(ValueError, 'CUDA'):
                c.run(self.run, self.root)
            self.assertFalse(self.run.exists())
        self.commit(1)
        changed = dict(self.cfg, shard_sha256={'synthetic-shard': '2'*64})
        with self.inputs(), patch.object(c, 'engine', return_value=(changed, None)):
            with self.assertRaisesRegex(ValueError, 'changed on resume'):
                c.run(self.run, self.root)
        self.assertFalse((self.run/'001.started').exists())

    def test_seal_complete_only_and_detects_changes_even_with_updated_batch_receipt(self):
        self.commit(224)
        # Exercise the last real IO/commit path, but only with a synthetic plan and no model.
        with self.inputs(), patch.object(c, 'engine', return_value=(self.cfg, lambda batch: list(map(synthetic, batch)))):
            with self.assertRaisesRegex(ValueError, 'seal.json'):
                c.load_sealed(self.run)
            with contextlib.redirect_stdout(io.StringIO()):
                c.run(self.run, self.root)
            seal = c.seal_run(self.run)
            self.assertEqual(c.seal_run(self.run), seal)
            qs, rows, stamp = c.load_sealed(self.run)
            self.assertEqual((qs, len(rows), stamp['records']), (self.q, 900, 900))
            with self.assertRaisesRegex(ValueError, 'Already sealed'):
                c.run(self.run, self.root)
            path = self.run/'000.jsonl'
            old = path.read_bytes()
            altered = old.replace(b'"input_tokens":5', b'"input_tokens":6')
            path.write_bytes(altered)
            with self.assertRaisesRegex(ValueError, 'batch digest'):
                c.load_sealed(self.run)
            (self.run/'000.sha256').write_bytes(c.encoded(c.digest(altered)))
            with self.assertRaisesRegex(ValueError, 'Seal mismatch'):
                c.load_sealed(self.run)
            with self.assertRaisesRegex(ValueError, 'never replace'):
                c.seal_run(self.run)
            self.assertEqual((self.run/'seal.json').read_bytes(), c.encoded(seal))
        # Synthetic inputs/fixtures cannot pass the unpatched production load_sealed interface.
        with self.assertRaisesRegex(ValueError, 'configuration drift'):
            c.load_sealed(self.run)

    def test_synthetic_shard_integrity(self):
        index_name, name = 'model.safetensors.index.json', 'synthetic.safetensors'
        header = c.encoded({'tensor1': {'data_offsets': [0, 4]}})
        shard = len(header).to_bytes(8, 'little') + header + b'UNIT'
        index = c.encoded(dict(weight_map={'tensor1': name}))
        (self.root/index_name).write_bytes(index)
        (self.root/name).write_bytes(shard)
        expect = dict(metadata={index_name: c.digest(index)}, shards={name: len(shard)})
        self.assertEqual(c.model_identity(self.root, expect), {name: c.digest(shard)})
        (self.root/name).write_bytes(shard[:-1])
        with self.assertRaisesRegex(ValueError, 'Incomplete model shard'):
            c.model_identity(self.root, expect)
        (self.root/index_name).write_bytes(index + b' ')
        with self.assertRaisesRegex(ValueError, 'metadata differs'):
            c.model_identity(self.root, expect)


if __name__ == '__main__':
    unittest.main()
