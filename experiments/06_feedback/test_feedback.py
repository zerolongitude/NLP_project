"""Exercise resume, validation and tables without a GPU or any real output writes."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import feedback as f


def main():
    old, plan, protocol = f.prepare()
    assert len(plan) == 34
    for a, b in zip(plan[::2], plan[1::2], strict=True):
        assert a[0] == "notice" and b[0] == "feedback" and list(a[1]) == list(b[1])
        for k, req in a[1].items():
            d = old[k[0], "D", 1]
            assert not d["valid"] and req["seed"] == b[1][k]["seed"] == old[k]["seed"]
            notice = req["messages"][0]["content"]
            full = b[1][k]["messages"][0]["content"]
            assert notice.startswith(old[k]["messages"][0]["content"])
            assert '"checker"' not in notice and d["feedback"] in full
            assert json.loads(full.split("as data:\n")[1].splitlines()[0])["candidate"] == d["raw"]

    env = f.read(f.cross.OUT / "config.json")["environment"]

    def fake(keys, batch):
        return [{**old[k], **batch[k]} for k in keys]

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "results"
        for file in ("README.md", "feedback.py"):
            (root / file).write_bytes((f.HERE / file).read_bytes())
        with patch.multiple(f, HERE=root, OUT=out, LOG=out/"attempts.jsonl", CONFIG=out/"config.json"), \
                patch.object(f.cross, "engine", return_value=(env, fake)) as engine, patch("builtins.print"):
            for n, count in [(1, 4), (2, 8), (2, 8), (33, 129), (34, 130), (34, 130)]:
                rows, done = f.load(plan, protocol)
                f.collect(plan, protocol, rows, done, n)
                rows, done = f.load(plan, protocol)
                assert done == n and len(rows) == count
                f.report(old, rows, 130)
                assert (root / "feedback14-results.zip").exists() == (n == 34)
            assert engine.call_count == 4
            with ZipFile(root / "feedback14-results.zip") as z:
                assert z.testzip() is None and "results/attempts.jsonl" in z.namelist()
            scores = list(csv.DictReader((out/"scores.csv").read_text().splitlines()))
            pooled = [r for r in scores if r["split"] == "pooled100"]
            assert [int(r["solved"]) for r in pooled] == [49]*3 + [54]*3
            assert all(int(r["calls"]) == 165 and int(r["p_eligible"]) == 50 for r in pooled)
            assert int(pooled[0]["output_tokens"]) == 761513
            changes = list(csv.DictReader((out/"changes.csv").read_text().splitlines()))
            assert all(r["gained"] == r["lost"] == "0" for r in changes)
            rows[0]["seed"] += 1
            f.write(f.LOG, "".join(f.auto.dump(r)+"\n" for r in rows))
            try:
                f.load(plan, protocol)
            except ValueError as e:
                assert "mismatch" in str(e)
            else:
                raise AssertionError("Modified seed was accepted")
    print("PASS paired prompts, resume, replay, metrics, archive and changed-seed rejection.")


if __name__ == "__main__":
    main()
