"""CPU integration checks with a temporary, synthetic vLLM backend."""
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import csv
import json
import zipfile

import cross as c


def test():
    base,spec=c.prepare()
    requests=list(base)
    rendered={c.auto.dump(v["messages"]):k for k,v in base.items()}
    assert len(rendered)==300
    class Engine:
        def __init__(self,**kwargs):
            assert kwargs["max_model_len"]==9216 and kwargs["dtype"]=="half"
        def get_tokenizer(self):
            return NS(encode=lambda *args,**kwargs:[c.tp.END],apply_chat_template=lambda *a,**k:[1],
                      decode=lambda ids,**kwargs:"".join(map(chr,ids)))
        def chat(self,msgs,sampling_params,use_tqdm,chat_template_kwargs):
            assert chat_template_kwargs["enable_thinking"] and not use_tqdm
            out=[]
            for m,p in zip(msgs,sampling_params,strict=True):
                key=rendered[c.auto.dump(m)]
                assert p.seed==base[key]["seed"] and p.max_tokens==8192 and p.temperature==.6
                raw=base[key]["raw"]
                ids=[1,2,c.tp.END]+list(map(ord,raw)) if raw else [1,2,3]
                out.append(NS(outputs=[NS(token_ids=ids,finish_reason="stop" if raw else "length")],
                              prompt_token_ids=[1,2]))
            return out
    mods=dict(torch=NS(__version__="mock",cuda=NS(is_available=lambda:True,get_device_name=lambda _: "mock")),
              transformers=NS(__version__="mock"),vllm=NS(__version__="mock",LLM=Engine,SamplingParams=NS))
    with tempfile.TemporaryDirectory() as tmp,patch.object(c,"ROOT",Path(tmp)), \
        patch.object(c,"OUT",Path(tmp)/"output14"),patch.object(c,"weights",return_value={}), \
        patch.dict(sys.modules,mods),patch("builtins.print"):
        def run(n):
            rows=c.load(base,spec)
            c.collect(base,spec,rows,n)
            rows=c.load(base,spec)
            assert list(rows)==requests[:n]
            c.report(base,rows)
        for n in [4,12,12,72,300]:
            run(n)
        for stage in ["partial","pilot4","original24","full"]:
            with zipfile.ZipFile(Path(tmp)/("comparison-"+stage+".zip")) as z:
                assert z.testzip() is None
        scores=list(csv.DictReader((c.OUT/"scores.csv").read_text(encoding="utf8").splitlines()))
        for name in ["4B","14B"]:
            sub=[r for r in scores if r["grading"]=="strict" and r["solver"]==name and r["split"]=="pooled100"]
            assert [int(r["solved"]) for r in sub]==[9,40,49,49,38,38]
        paired=list(csv.DictReader((c.OUT/"paired_changes.csv").read_text(encoding="utf8").splitlines()))
        assert all(r["gained"]==r["lost"]=="[]" for r in paired)
        f=c.OUT/"attempts.jsonl"
        data=f.read_text(encoding="utf8").splitlines()
        v=json.loads(data[1])
        v["seed"]+=1
        data[1]=json.dumps(v)
        f.write_text("\n".join(data)+"\n",encoding="utf8")
        try:
            c.load(base,spec)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered request accepted")
    print("PASS: 300 CPU fixtures, resume, policy replay, paired comparisons, ZIPs, seed mismatch rejection.")


if __name__=="__main__":
    test()
