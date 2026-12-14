# GPU experiments

[Back to the project](../README.md) · [Saved runs](../runs/) · [Manual pilot](manual-pilot.md)

Use the offline commands in the README to review the existing results. Follow this guide only to collect new responses. The runners resume saved requests, so running them alongside the published snapshots can reuse old answers.

## Prepare a clean run directory

From the repository root on a Linux GPU machine, copy the scripts and the manual pilot data into a new working directory. Leave the committed `runs/` directory behind.

```bash
run_dir=$(mktemp -d ./experiment-XXXXXXXX)
cp *.py "$run_dir/"
cp -r data "$run_dir/"
cd "$run_dir"
nvidia-smi
python --version
python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available())"
python pilot.py --test
python replay.py
python auto_pilot.py plan
```

The recorded environment used one RTX 4090, Python 3.12.3, PyTorch 2.8.0+cu128, vLLM 0.11.0, and Transformers 4.56.2. Use an environment with a compatible CUDA runtime. Check that the last value in the Python environment check is `True`. The verifier and replay should confirm 24 problems and 16 manual responses. The plan should show 12 calls.

## Collect the Instruct baseline

The default model is Qwen/Qwen3-4B-Instruct-2507. To use a local copy, append `--model /path/to/model` to both baseline run commands. Keep the same model path when resuming.

```bash
python auto_pilot.py run
python auto_pilot.py report
python compare_prompts.py run
python compare_prompts.py report
```

The four development problems are 5, 12, 9, and 15. The baseline collects one route, one proof attempt, and one counterexample attempt per problem. The warm-up request does not count. The model sees the problem and task, never the reference solution. The baseline uses greedy decoding, a 4,096-token context, 32 output tokens for routing, and 512 for each evidence attempt.

Inspect `runs/pilot4-k1/` before expanding the run:

| File | What to check |
| --- | --- |
| `config.json` | Model identity, hardware, software, sampling settings, and script hashes |
| `attempts.jsonl` | Prompts, answers, feedback, token usage, and timing |
| `summary.json` | 12 calls, invalid routes, truncation, and error categories |

The prompt comparison uses the four saved routing choices. For the full baseline and the explanation condition, run:

```bash
python auto_pilot.py run --size 24 --k 1
python auto_pilot.py report --size 24 --k 1
python diagnose_pilot.py
python compare_reasoning.py run
python compare_reasoning.py report
```

The full baseline collects 72 calls. The explanation condition reuses its 24 routing choices and collects 48 new responses. Compare proof success on the 12 provable identities and counterexample success on the other 12. Distinguish invalid syntax, invalid mathematics, and abstentions.

## Collect the Thinking responses

[thinking_pilot.py](../thinking_pilot.py) expects the model at `/root/autodl-tmp/models/Qwen3-4B-Thinking-2507`. If needed, set the `MODEL` path in the working copy before starting a new run. Keep that script unchanged when resuming.

```bash
python thinking_pilot.py plan
python thinking_pilot.py run
python thinking_pilot.py report
python thinking_pilot.py run --size 24
python thinking_pilot.py report --size 24
python notation_audit.py
```

The four-problem pilot uses 12 calls. The full run reuses those calls and adds 60 for the remaining 20 problems. The default output cap is 8,192 tokens per call. Check the number of truncated responses, missing closing markers, and invalid routes. The runner saves the final answer after the closing marker and counts all generated tokens. The audit reports both strict and normalized scores.

## Read the policy replay

The call budget `B` includes routing and failed attempts. The retry limit `k` applies separately to each direction. At `k=1`, use `B=1` for proof-only and counterexample-only policies, and `B=2` for the two fixed orders and the router. The router stops if its choice is invalid. With three calls it can try both branches after a valid choice.

For larger retry limits, P and D exhaust the first direction before switching, while PD and DP alternate. The `random_expected` row averages the two fixed starting directions. Token counts include unsuccessful attempts. Batched requests share elapsed time, so summing their timings does not give end-to-end latency.

## Optional extensions

- For retries with verifier feedback, use `python auto_pilot.py run --size 24 --k 2` and the corresponding `report` command. This separate experiment uses at most 120 calls. Each retry sees its own preceding answer and feedback. To study feedback effects, compare against the same retry budget without feedback.
- Resume with the original command and run one writer per directory. For a changed Instruct configuration, use a fresh directory or `--name`. The comparison scripts expect default baseline names.
- For a larger study, keep related templates together when splitting development and test data. Check how many false identities admit a simple left or right projection. Require a verified proof or counterexample for every label. Freeze the evaluation protocol before testing. Report uncertainty by template pair and retain failed attempts.
- Git tracks the published snapshot. New runs, local environments, and model files are ignored by default. Review any new logs before sharing them.
