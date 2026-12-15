"""Mock collection in a temporary folder. Reuse recorded outputs to test scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
import csv
import seeds as s


def main():
    four, old, plan, protocol = s.prepare()
    for seed in (2026,42):
        assert [key for n,b in plan if n == seed for key in b] == list(old)
    env = s.read(s.cross.OUT/"config.json")["environment"]
    calls = []
    def generate(keys, batch):
        result = []
        for k in keys:
            req = batch[k]
            assert req["messages"] == old[k]["messages"]
            seed = req["seed"]-3*k[0]-("ROUTE","P","D").index(k[1])
            assert seed in (2026,42)
            calls.append((seed,k))
            result.append({**old[k], **req})
        return result

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root/"results"
        for file in ("README.md","seeds.py"):
            (root/file).write_bytes((s.HERE/file).read_bytes())
        with patch.multiple(s,HERE=root,OUT=out,CFG=out/"config.json",LOG=out/"attempts.jsonl"), \
                patch.object(s.cross,"engine",return_value=(env,generate)) as engine, patch("builtins.print"):
            def checkpoint(rr):
                s.report(four,old,rr)
            def table(name):
                return list(csv.DictReader((out/name).read_text(encoding="utf8").splitlines()))
            for target in (4,12,12,296,296,600,600):
                rows=s.load(plan,protocol)
                s.collect(plan,protocol,rows,target,checkpoint)
                rows=s.load(plan,protocol)
                assert len(rows)==target==len(calls)==len(set(calls))
                checkpoint(rows)
                if target in (296,600):
                    summary=table("summary.csv")
                    grouped={(r["split"],r["mode"],r["solver"],r["policy"],r["router"]):r
                             for r in summary if r["grading"]=="strict"}
                    def counts(*k):
                        return tuple(int(grouped[k][f"s{n}"]) for n in s.SEEDS)
                    assert counts("extension76","fixed_solver","14B","route","14B")== (31,31,31)
                    assert counts("extension76","fixed_solver","14B","route","4B_1847")== (22,22,22)
                    assert counts("original24","matched","4B","route","4B")== (16,17,16)
                    assert counts("original24","matched","14B","DP","")== (17,17,17)
                    assert len(table("routes.csv"))==9
                    assert all(r["stable"]=="1" for r in table("items.csv"))
                    if target==296:
                        assert not any(k[:2]==("extension76","matched") for k in grouped)
                    else:
                        assert counts("pooled100","matched","14B","DP","")== (49,49,49)
                        assert counts("pooled100","matched","14B","route","14B")== (47,47,47)
            assert engine.call_count==4
            for n,label in s.LABEL.items():
                with ZipFile(root/f"seeds14-{label}.zip") as z:
                    assert z.testzip() is None and len(z.read("results/attempts.jsonl").splitlines())==n
            rows[0]["seed"]+=1
            s.write(s.LOG,"".join(s.auto.dump(r)+"\n" for r in rows))
            try:
                s.load(plan,protocol)
            except ValueError as ex:
                assert "Changed task" in str(ex)
            else:
                raise AssertionError("Modified seed was accepted")
    print("PASS order, sampling seeds, interrupted batches, all checkpoints, metrics and seed rejection.")


if __name__=="__main__":
    main()
