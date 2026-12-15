# 14B decoding seed study

This bundle reuses the original 1847 run of Qwen3-14B-AWQ. It varies the request seed on the same GPU model under the same settings. It does not rerun the feedback study.

## AutoDL

Upload seeds14.zip to /root/autodl-tmp on the original RTX 4090 system. Use the same nlp-fast environment and keep the Qwen3-14B-AWQ weights in /root/autodl-tmp/models. The runner checks the original environment and model files and does not download weights.

```bash
cd /root/autodl-tmp
unzip -n seeds14.zip
cd seeds14
source /root/autodl-tmp/nlp-fast/bin/activate
python seeds.py plan
python -u seeds.py run
```

Only one process should use this directory at a time. The run command starts from zero or resumes from the last complete batch of four. Repeating a completed command requires no GPU. Do not edit frozen/ or seeds.py during a run.

| Command argument | Cumulative new calls | Scope | Archive |
| --- | ---: | --- | --- |
| pilot | 12 | Optional smoke test on the four development items at 2026 | Log only |
| original | 144 | Original 24, all three actions for each new seed | seeds14-original.zip |
| run | 296 | Also vary the router on the 76 new items with fixed candidates | seeds14-routing.zip |
| full | 600 | Also regenerate P and D for both new seeds on the 76 new items | seeds14-full.zip |

Use `python -u seeds.py full` to run all stages in one process or extend an existing run. Passing an earlier checkpoint automatically writes its archive. Return only the archive for your highest completed stage. With the previous 4090 batch timings, a rough budget is 29 minutes for original, 60 minutes for run and 187 minutes for full, excluding initialization. Decoding lengths can change these times. Use `python seeds.py report` to regenerate tables and the archive offline at a completed stage. For offline replay elsewhere, extract the returned results/ into a fresh copy of this bundle. The CPU-only `python test_seeds.py` simulates outputs in a temporary directory.

## Protocol and interpretation

The base seeds are 1847, 2026 and 42. The vLLM engine initialization seed stays at 1847, matching the 4B experiment. Each sampling request uses the base seed plus three times the item ID plus 0, 1 or 2 for ROUTE, P or D. Prompt text, item order within each batch, temperature 0.6, top-p 0.95, top-k 20, thinking mode and 8192-token output limit remain fixed. Every action is sampled independently. Policy costs include only the calls on the replayed path.

- The primary routing comparison on the extension76 split uses the same 1847 solver candidates for all three 14B router seeds. Compare their coverage against the single recorded 4B router at 1847. This tests sensitivity to 14B routing randomness. The 4B router has only one seed on the extension. Repeated scores for that fixed comparator are identical by construction.
- The original24 split includes the four development questions. Here both models have all three seeds, so the matched rows support comparisons with both models varying. Original 4B calls are included for offline scoring only.
- At full, matched 14B results on extension76 and pooled100 vary both router and solver. Each matched row uses the same base seed for every action. The 14B fixed_solver rows always keep solver candidates at 1847. A result for one seed is one pass per item. The three seeds are repeated draws on the same questions.
- Treat differences across just three seeds as descriptive. Strict grading is primary. Normalized grading uses the existing notation audit. No policy sees a reference answer.

## Returned data

- summary.csv contains solve counts at each seed, mean solve percentage, sample standard deviation in percentage points, item stability and mean output tokens. P and D here use the entire split as denominator.
- scores.csv includes per-seed successes, IDs and simulated policy costs. PD and DP stop at the first valid certificate. An invalid route ends the attempt.
- routes.csv measures 14B direction accuracy, invalid decisions and output usage. items.csv tracks choice stability and strict routed wins. Its solver_seeds field identifies which candidates were used.
- router_changes.csv lists paired gains and losses against the fixed 4B router on each frozen solver pool.
- status.json counts only newly generated calls. config.json and attempts.jsonl hold settings and checked final answers.
