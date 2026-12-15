# 14B feedback after failed disproofs

Does a rejected candidate and its checker message help more than a failure notice alone?

## Run on AutoDL

Use the original RTX 4090 environment with Python 3.12.3, torch 2.8.0+cu128, transformers 4.56.2, vLLM 0.11.0 and the existing Qwen3-14B-AWQ checkpoint. The frozen runner checks the environment and model metadata against the recorded run. No download is triggered. Leave frozen/ unchanged.

```bash
cd /root/autodl-tmp
unzip -n feedback14.zip
cd feedback14
source /root/autodl-tmp/nlp-fast/bin/activate
python feedback.py plan
python -u feedback.py run
```

The plan runs on CPU. The run command starts the GPU engine once and automatically creates feedback14-results.zip after 130 calls. Use the same run command to resume. Run one process at a time. Each completed batch is saved atomically. A batch interrupted before saving will be repeated. For an optional smoke test, run `python -u feedback.py pilot` before the full run. It saves the first eight calls, which count toward the 130. A separate invocation reloads the GPU engine. Use `python feedback.py report` for offline verification and repackaging after completion.

## Design

We reuse the original 100 D attempts. The 35 verified countermodels end the search. All 65 failures trigger P in both new arms, including 15 false identities. This gate uses only verification outcomes. The recorded P prompt and per-item seed are reused throughout.

| Arm | Information added to the original proof prompt | New calls |
|---|---|---:|
| baseline | None. Replay the independent P call from the original run. | 0 |
| notice | The other direction failed verification and this does not decide the identity. Repeat the P output instruction. | 65 |
| feedback | Same notice and instruction, plus the failed D final answer and checker message in the earlier 4B format. | 65 |

The main contrast is feedback versus notice. It measures the joint effect of the previous answer and checker message, including extra prompt length. Historical baseline comparisons also involve different batch composition. Both new arms use the same groups of up to four questions and the same sampling settings with an 8192-token cap covering reasoning and final output. No new router calls are made. Keep the 24 original items separate from the 76 additional items when interpreting generalization. Results are descriptive for one seed.

## Results

- scores.csv reports DP coverage, valid proofs, length stops and replayed token costs per split and arm. Each pooled policy uses 100 D and 65 P calls. Only 50 targets admit proofs. Strict grading is primary. The secondary notation audit rechecks P format errors using the existing normalizer.
- changes.csv lists paired gains and losses by ID. Positive delta favors the after arm.
- items.csv lists per-question outcomes. D_unknown, D_length and D_rejected_table in the summary tables describe the 41 abstentions, 14 truncations and 10 rejected tables. The last subgroup is small.
- status.json counts only the 130 new requests and their token usage. attempts.jsonl and config.json allow a replay using this package.

To replay on another machine, extract the returned results/ folder next to feedback.py in a fresh copy of this bundle and run `python feedback.py report`. The included test_feedback.py exercises offline replay and resume in a temporary directory with mock outputs.
