# 4B routing under two additional decoding seeds

Run the two missing Qwen3-4B-Thinking-2507 ROUTE passes on items 25 to 100 at base seeds 2026 and 42. Reuse seed 1847, the existing original 24 items, all 14B calls, and saved proof and disproof attempts. No 14B model needs to be loaded.

## AutoDL

Use the original RTX 4090 environment. The expected checkpoint directory is /root/autodl-tmp/models/Qwen3-4B-Thinking-2507. Upload router4b.zip to /root/autodl-tmp.

```bash
cd /root/autodl-tmp
unzip -n router4b.zip
cd router4b
source /root/autodl-tmp/nlp-fast/bin/activate
python router.py check && python -u router.py run
```

The check command verifies the existing logs and checks 4B file names and sizes before GPU initialization. The script does not download weights. If the checkpoint is absent, restore the original Qwen3-4B-Thinking-2507 files. The Instruct checkpoint is a different model.

The run command saves each completed batch of four atomically. Run one process at a time. On interruption, repeat the same run command from the same folder. The first seed ends at 76 calls and the second at 152. The final output is router4b-results.zip. Keep frozen14/ unchanged. It contains prior data and the original verification code.

Optional commands include `python router.py plan` for offline validation, `python -u router.py pilot` for the first four requests, `python router.py report` for offline regrading after completion and `python test_router.py` for a synthetic run in a temporary folder. For local replay, extract the new results/ folder beside router.py in a clean copy of this bundle.

## Analysis

The 76 new identities are the primary split. All comparisons use strict verification. Hold the solver and its seed fixed within each paired comparison. The primary comparison matches the router and 14B solver base seeds at 1847, 2026 and 42. Also inspect both routers with 14B candidates fixed at 1847 for continuity with the earlier study. The full grid crosses all three router seeds with each of three 14B solver seeds. These combinations reuse requests. They are dependent observations. The 4B extension solver has one seed only and is a secondary fixed reference.

- directions.csv records direction accuracy, invalid choices, truncations and token costs.
- grid.csv reports verified solves and costs including routing. A failed parse terminates a route. The available column counts solutions possible from both candidate branches under DP.
- paired.csv gives the 14B router minus 4B router difference at the same router seed, solver and solver seed. The columns gained and lost list item IDs.
- items.csv provides per-item choices and matched 14B proof and disproof validity.
- status.json counts only the 152 new requests. config.json and attempts.jsonl support offline replay.

Sampling uses the existing 4B chat template and thinking model. Each route request uses its base seed plus three times the item ID, temperature 0.6, top-p 0.95, top-k 20 and the original 8192-token cap. The engine initialization seed remains 1847. Only text after the closing thinking marker is scored.
