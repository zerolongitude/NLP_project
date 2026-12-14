"""CPU-only integration check. Synthetic responses are confined to a temporary folder."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import run as r


def mock_request(messages):
    content = messages[0]["content"]
    answer = '{"action":"P"}' if "Choose which action" in content else '{"unknown":true}'
    return NS(prompt_token_ids=[1], outputs=[NS(token_ids=[r.tp.END,*map(ord,answer)],finish_reason="stop")])


def test():
    fast,base = r.prepare()
    plans = r.jobs(base)
    assert [len(x) for x in plans.values()]==[72,72,30,228,76]
    assert r.ext.build()==r.read(r.ext.FILE)
    assert all(r.pilot.prompt((row["rule"],row["lhs"],row["rhs"]),action)==msgs[0]["content"]
               for (i,action,_),msgs,_ in plans["extension"] for row in [r.read(r.ext.FILE)[i-25]])
    old = r.table("original24",1847,r.audit.ALL,base,fast,True)
    strict = {x["policy"]:(x["solved"],x["output_tokens"]) for x in old if x["grading"]=="strict"}
    for k,v in {"I->T":(13,108912),"T->T":(16,186422),"T->I":(1,74984),"I->I":(0,731)}.items():
        assert strict[k]==v
    mock_llm = NS(chat=lambda prompts,**kwargs:[mock_request(m) for m in prompts])
    mock_tok = NS(decode=lambda ids,**kwargs:"".join(map(chr,ids)),apply_chat_template=lambda *a,**k:[1])
    def fake_fast(m,a):
        return dict(raw='{"action":"D"}',input_tokens=5,output_tokens=6,elapsed_s=0,finish="stop")
    with tempfile.TemporaryDirectory() as tmp, patch.object(r,"OUT",Path(tmp)), \
            patch.object(r.tp,"check_weights",return_value=r.read(r.OLD/"config.json")["weights"]), \
            patch.object(r.tp,"make_engine",return_value=(mock_llm,mock_tok,{})), \
            patch.dict(sys.modules,{"vllm":NS(SamplingParams=NS)}), \
            patch.object(r.auto,"load_engine",return_value=({},fake_fast)), \
            patch.object(Path,"is_dir",return_value=True), patch("builtins.print"):
        def reload_logs():
            return {k:r.load(k,plan) for k,plan in plans.items()}
        logs=reload_logs()
        r.collect(plans,logs,"thinking",1)
        assert len(reload_logs()["seed2026"])==4
        r.collect(plans,reload_logs(),"thinking",None)
        r.collect(plans,reload_logs(),"router",None)
        logs=reload_logs()
        assert sum(map(len,logs.values()))==478
        r.collect(plans,logs,"thinking",None)
        r.report(fast,base,logs)
        def results(name):
            with (r.OUT/name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        assert len(results("seed_summary.csv"))==20
        changes=results("feedback_changes.csv")
        assert [int(c["switched"]) for c in changes]==[18,12,15,12]
        assert [int(c["with_feedback"]) for c in changes]==[6,12,9,12]
        assert any(x["split"]=="pooled100" and x["policy"]=="I->T" and x["solved"]=="13.0"
                   for x in results("scores.csv"))
        path=r.OUT/"router"/"attempts.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"seed": 1847','"seed": 0'),encoding="utf-8")
        try:
            reload_logs()
        except ValueError:
            pass
        else:
            raise AssertionError("Altered request was accepted")
    print("PASS: original replay, generation, 478 simulated calls, restart, grading, reports, tamper rejection.")


if __name__=="__main__":
    test()
