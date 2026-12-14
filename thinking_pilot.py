"""Qwen3-4B-Thinking-2507 pilot. Copy next to auto_pilot.py and pilot.py.
plan/run/report default to the four development items. --size 24 adds the
other 20 under the same settings, preserving the four original observations.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import auto_pilot as auto
import pilot

ROOT = Path(__file__).resolve().parent
MODEL = Path("/root/autodl-tmp/models/Qwen3-4B-Thinking-2507")
END = 151668  # Qwen3-4B-Thinking-2507 </think>
BATCH = 4


def check_weights():
    files = [MODEL / "config.json", MODEL / "tokenizer_config.json", MODEL / "tokenizer.json"]
    index = MODEL / "model.safetensors.index.json"
    if index.exists():
        files.append(index)
        files.extend(MODEL / x for x in set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files.append(MODEL / "model.safetensors")
    missing = [p.name for p in files if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise SystemExit(f"Missing or empty files under {MODEL}: {missing}. Finish downloading first.")
    return {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files}


def make_engine(spec):
    import torch
    import transformers
    import vllm
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not visible in this Python environment.")
    env = dict(python=sys.version.split()[0], gpu=torch.cuda.get_device_name(0),
               torch=str(torch.__version__), vllm=vllm.__version__, transformers=transformers.__version__)
    llm = vllm.LLM(model=spec["model"], dtype="auto", max_model_len=spec["limit"]+1024,
                   max_num_seqs=BATCH, gpu_memory_utilization=0.85, seed=spec["seed"],
                   generation_config="vllm")
    tok = llm.get_tokenizer()
    if tok.encode("</think>", add_special_tokens=False) != [END]:
        raise RuntimeError("Unexpected tokenizer: check the Thinking model directory.")
    return llm, tok, env


def result(key, messages, request, tok, seconds, seed):
    ans = request.outputs[0]
    ids = list(ans.token_ids)
    # Use token IDs, even when the engine strips special tokens from ans.text.
    # Never score an example or provisional JSON written before </think>.
    pos = len(ids) - ids[::-1].index(END) if END in ids else None
    final = tok.decode(ids[pos:], skip_special_tokens=True).strip() if pos is not None else ""
    return dict(messages=messages, raw=final, seed=seed, finish=ans.finish_reason,
                closed=pos is not None, tokens_through_end=pos,
                input_tokens=len(request.prompt_token_ids), output_tokens=len(ids),
                batch_seconds=seconds, elapsed_s=seconds, **auto.grade(key, final))


def collect(folder, spec, records, llm, tok):
    from vllm import SamplingParams
    pending = [(key, msgs) for key, msgs in auto.schedule(spec, records) if key not in records]
    with (folder / "attempts.jsonl").open("a", encoding="utf-8") as f:
        for j in range(0, len(pending), BATCH):
            batch = pending[j:j+BATCH]
            seeds = [spec["seed"] + i*3 + ("ROUTE", "P", "D").index(a) for (i,a,_),_ in batch]
            params = [SamplingParams(**spec["sampling"], max_tokens=spec["limit"], seed=s)
                      for s in seeds]
            print("Starting:", [key[:2] for key,_ in batch], flush=True)
            start = time.perf_counter()
            outputs = llm.chat([m for _,m in batch], sampling_params=params, use_tqdm=False)
            seconds = time.perf_counter() - start
            for (key, msgs), req, seed in zip(batch, outputs, seeds, strict=True):
                r = result(key, msgs, req, tok, seconds, seed)
                f.write(auto.dump(r)+"\n")
                f.flush()
                print(key[:2], r["choice"] or r["category"], r["finish"],
                      r["output_tokens"], "tokens", "closed" if r["closed"] else "NO_END", flush=True)


def summarize(spec, records):
    data = auto.report(spec, records)
    # A batch time is shared by concurrent requests, not a policy's latency.
    for policies in data["budgets"].values():
        for totals in policies.values():
            totals.pop("elapsed_s", None)
    groups = {}
    ids = spec["ids"]
    correct = {i: "P" if pilot.ITEMS[i-1][3] else "D" for i in ids}
    for a in ("ROUTE", "P", "D"):
        rows = [records[i,a,1] for i in ids]
        groups[a] = dict(output_tokens=sum(r["output_tokens"] for r in rows),
                         truncated=sum(r["finish"] == "length" for r in rows),
                         no_end=sum(not r["closed"] for r in rows),
                         empty_final=sum(not r["raw"] for r in rows),
                         format_errors=sum(r["category"] == "format" for r in rows))
    solved = [i for i in ids if records[i,correct[i],1]["valid"]]
    routed = [i for i in solved if records[i,"ROUTE",1]["choice"] == correct[i]]
    data.update(groups=groups, solved_ids=solved, routed_ids=routed,
                eligible_errors={a:dict(Counter(records[i,a,1]["category"] for i in ids
                                               if correct[i]==a)) for a in ("P","D")})
    n = len(ids)
    print(f"Verified {len(records)} calls. RouteOK {data['correct_routes']}/{n} "
          f"Either {len(solved)}/{n} Routed {len(routed)}/{n}")
    print("Eligible P/D:", data["eligible_errors"])
    for a, counts in groups.items():
        print(a, counts)
    print("Truncated:", data["truncated"], "Missing </think>:", sum(x["no_end"] for x in groups.values()),
          "Invalid routes:", data["bad_routes"])
    print("Solved:", solved, "Routed:", routed)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan","run","report"])
    parser.add_argument("--size", type=int, choices=[4,24], default=4)
    parser.add_argument("--limit", type=int, choices=[4096,8192,16384,32768], default=8192)
    args = parser.parse_args()
    pilot.selftest()
    dev = list(pilot.STAGE_IDS)
    all_ids = list(range(1,25))
    parts = [("pilot4", dev)]
    if args.size == 24:
        parts.append(("remaining20", [i for i in all_ids if i not in dev]))
    base = ROOT / "runs" / f"thinking-k1-t{args.limit}"
    common = dict(k=1, model=str(MODEL), seed=1847, limit=args.limit,
                  sampling=dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0),
                  checker=auto.digest(pilot.__file__), runner=auto.digest(auto.__file__),
                  script=auto.digest(__file__))
    conf = base / "config.json"
    saved = json.loads(conf.read_text(encoding="utf-8")) if conf.exists() else None
    if saved and saved["spec"] != common:
        raise SystemExit("Configuration or scripts changed. Use the original files for this run.")
    if not saved and base.exists() and any(base.glob("*/attempts.jsonl")):
        raise SystemExit("Existing attempts without config; restore config.json first.")
    print(f"Thinking model: {MODEL}\nPer-call output cap: {args.limit}. Directory: {base}")
    engine = None
    combined = {}
    if args.mode != "report":
        weights = check_weights()
        if saved and saved["weights"] != weights:
            raise SystemExit("Model files changed. Restore the previous download before resuming.")
    for name, ids in parts:
        folder = base / name
        log = folder / "attempts.jsonl"
        spec = dict(common, ids=ids)
        records = auto.read_log(log, spec)
        print(f"{name}: {len(records)}/{3*len(ids)} calls already saved.", flush=True)
        if args.mode == "plan":
            continue
        if len(records) < 3*len(ids):
            if args.mode == "report":
                raise SystemExit(f"Incomplete: {name}. Resume with run and the same options.")
            if engine is None:
                engine, tok, env = make_engine(spec)
                if saved and saved["environment"] != env:
                    raise SystemExit("Environment differs from the previous run.")
                if not saved:
                    base.mkdir(parents=True, exist_ok=True)
                    conf.write_text(auto.dump(dict(spec=common, weights=weights, environment=env))+"\n",
                                    encoding="utf-8")
            folder.mkdir(parents=True, exist_ok=True)
            collect(folder, spec, records, engine, tok)
            records = auto.read_log(log, spec)
        summary = summarize(spec, records)
        (folder / "summary.json").write_text(auto.dump(summary)+"\n", encoding="utf-8")
        combined.update(records)
    if args.mode == "plan":
        print("Plan OK. No GPU model loaded.")
    elif args.size == 24:
        print("All 24 (includes the 4 pilot items):")
        summary = summarize(dict(common, ids=all_ids), combined)
        (base / "summary24.json").write_text(auto.dump(summary)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
