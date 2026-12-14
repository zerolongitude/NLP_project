"""Local integration checks. All generated replies are synthetic and temporary."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
from unittest.mock import patch
import zipfile
import budget as b


def main():
    base,order=b.setup()
    tok=NS(decode=lambda ids,**kwargs:"".join(chr(n) for n in ids))
    k=order[0]
    proof=json.dumps({"steps":b.pilot.ITEMS[k[0]-1][3]})
    def req(ids,finish="stop"):
        return NS(prompt_token_ids=[1,2],outputs=[NS(token_ids=ids,finish_reason=finish)])
    ids=[9]*8500+[b.tp.END]+list(map(ord,proof))
    test=b.score_request(k,base[k],req(ids),tok)["views"]
    assert test["8192"]["finish"]=="length" and not test["8192"]["raw"]
    assert test["16384"]["valid"] and test["32768"]["valid"]
    ids=[9]*8191+[b.tp.END]+list(map(ord,proof))
    test=b.score_request(k,base[k],req(ids),tok)["views"]
    assert test["8192"]["closed"] and not test["8192"]["raw"]
    assert test["16384"]["valid"]
    items={r["id"]:r for r in b.read(b.extension.FILE)}
    def generate(batch,base):
        out=[]
        for key in batch:
            i,a,_=key
            row=items[i]
            text=json.dumps({"action":row["reference"]}) if a=="ROUTE" else json.dumps(
                ({"steps":row["steps"]} if a=="P" else {"table":row["table"]})
                if a==row["reference"] else {"unknown":True})
            ids=[9]*8400+[b.tp.END]+list(map(ord,text))
            out.append(b.score_request(key,base[key],req(ids),tok))
        return out
    with tempfile.TemporaryDirectory() as tmp,patch.object(b,"ROOT",Path(tmp)), \
            patch.object(b,"OUT",Path(tmp)/"results"),patch.object(b,"engine",return_value=({},generate)), \
            patch("builtins.print"):
        def run(target,batches=None):
            rows=b.load(base,order)
            b.collect(base,order,rows,target,batches)
            rows=b.load(base,order)
            b.report(base,order,rows)
            return rows
        assert len(run(36,1))==2
        assert len(run(36))==36
        assert len(run(36))==36
        assert len(run(228))==228
        for scope in ("partial","targeted","full"):
            with zipfile.ZipFile(Path(tmp)/("budget-"+scope+".zip")) as z:
                assert z.testzip() is None
                assert json.loads(z.read("results/status.json"))["status"]==scope
        def csvrows(name):
            return list(csv.DictReader((b.OUT/name).read_text(encoding="utf8").splitlines()))
        policies={(r["source"],r["policy"]):int(r["solved"]) for r in csvrows("all76_policies.csv") if r["grading"]=="strict"}
        assert [policies["original8192",p] for p in ("P","D","PD","DP","route")]==[3,28,31,31,22]
        assert policies["prefix8192","DP"]==0 and policies["prefix16384","DP"]==76
        assert policies["prefix32768","route"]==76
        assert [int(r["strict"]) for r in csvrows("selected36.csv") if r["action"]=="all"]==[0,0,0,36,36]
        assert len(csvrows("by_request.csv"))==228*5
    print("PASS: cutoff boundary, final-only grading, restart, subset, full policy replay and archives.")


if __name__=="__main__":
    main()
