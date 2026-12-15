"""Exercise the full collection and replay flow with a simulated vLLM backend."""
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile
import router as r


def test():
    small,large,plan,cfg=r.prepare()
    env=cfg["environment"]
    weights=env["weights"]
    observed=[]
    reference={r.auto.dump(small[1847][i,"ROUTE",1]["messages"]):i for i in r.cross.NEW}
    assert len(reference)==76

    class MockModel:
        def __init__(self,**args):
            assert args["model"].endswith("Qwen3-4B-Thinking-2507")
            assert args["max_model_len"]==9216 and args["seed"]==1847
        def get_tokenizer(self):
            return NS(encode=lambda *a,**kw:[r.tp.END],apply_chat_template=lambda *a,**kw:[1,2],
                      decode=lambda ids,**kw:"".join(map(chr,ids)))
        def chat(self,msgs,sampling_params,use_tqdm):
            answers=[]
            for m,param in zip(msgs,sampling_params,strict=True):
                i=reference[r.auto.dump(m)]
                n=param.seed-3*i
                assert param.max_tokens==8192 and param.temperature==0.6 and n in (2026,42)
                observed.append((n,i))
                raw=small[1847][i,"ROUTE",1]["raw"]
                ids=[1,r.tp.END]+list(map(ord,raw)) if raw else [1,2,3]
                answers.append(NS(prompt_token_ids=[1,2],outputs=[
                    NS(token_ids=ids,finish_reason="stop" if raw else "length")]))
            return answers

    modules=dict(vllm=NS(__version__=env["vllm"],LLM=MockModel,SamplingParams=NS),
                 torch=NS(__version__=env["torch"],cuda=NS(is_available=lambda:True,
                                                        get_device_name=lambda i:env["gpu"])),
                 transformers=NS(__version__=env["transformers"]))
    with tempfile.TemporaryDirectory() as tmp:
        top=Path(tmp)
        out=top/"results"
        for file in ("README.md","router.py"):
            (top/file).write_bytes((r.HOME/file).read_bytes())
        with patch.multiple(r,HOME=top,OUT=out,LOG=out/"attempts.jsonl",CFG=out/"config.json"), \
                patch.dict(sys.modules,modules),patch.object(sys,"version",env["python"]), \
                patch.object(r.tp,"check_weights",return_value=weights) as check,patch("builtins.print"):
            for target in [4,4,76,80,152,152]:
                rows=r.load(plan,cfg)
                r.collect(plan,cfg,rows,target)
                saved=r.load(plan,cfg)
                assert len(saved)==len(observed)==target
                r.report(small,large,saved)
                assert (top/"router4b-results.zip").exists()==(target==152)
            assert check.call_count==4
            assert observed==[(n,i) for n in (2026,42) for i in range(25,101)]
            with ZipFile(top/"router4b-results.zip") as z:
                assert z.testzip() is None and len(z.read("results/attempts.jsonl").splitlines())==152
            pairs=list(csv.DictReader((out/"paired.csv").read_text().splitlines()))
            matched=[(int(x["solved4"]),int(x["solved14"])) for x in pairs
                     if x["split"]=="extension76" and x["solver"]=="14B"
                     and x["solver_seed"]==x["router_seed"]]
            assert matched==[(22,31),(20,21),(21,26)],matched
            assert len(pairs)==36
            saved[0]["seed"]+=1
            r.write(r.LOG,"".join(r.auto.dump(x)+"\n" for x in saved))
            try:
                r.load(plan,cfg)
            except ValueError as exc:
                assert "Changed task" in str(exc)
            else:
                raise AssertionError("Wrong seed accepted")
    print("PASS simulated inference, resume, all seeds, matched scoring, archive and seed checks.")


if __name__=="__main__":
    test()
