# Collect new GPU responses

[Project](../README.md) · [Archived runs](../runs/README.md) · [Manual interface](../experiments/01_pilot/README.md)

Use `python reproduce.py` to verify saved results offline. For fresh inference, first build the bundle for the stage you want. This recreates the layout the original collectors expect and includes only the required predecessor records. Choose an unused archive name. A standalone bundle keeps new model outputs separate from the published runs.

| Stage | Build from repository root | Extracted folder | Run inside that folder |
| --- | --- | --- | --- |
| 02 | `python reproduce.py baselines --bundle baselines.zip` | `baselines/` | `python auto_pilot.py plan`, then see below |
| 03 | `python reproduce.py followup --bundle followup.zip` | `NLP-followup/` | `python followup/run.py plan`, then `bash followup/run_all.sh` |
| 04 | `python reproduce.py budget --bundle budget.zip` | `budget_scale/` | `python budget.py plan`, then `python -u budget.py run` |
| 05 | `python reproduce.py routing --bundle routing.zip` | `qwen14_compare/` | `python cross.py plan`, then `python -u cross.py pilot` and `python -u cross.py full` |
| [06](../experiments/06_feedback/GPU.md) | `python reproduce.py feedback --bundle feedback14.zip` | `feedback14/` | `python feedback.py plan`, then `python -u feedback.py run` |
| [07](../experiments/07_seeds/GPU.md) | `python reproduce.py seeds --bundle seeds14.zip` | `seeds14/` | `python seeds.py plan`, then `python -u seeds.py full` |
| [08](../experiments/08_routers/GPU.md) | `python reproduce.py routers --bundle router4b.zip` | `router4b/` | `python router.py check`, then `python -u router.py run` |

Copy your chosen zip to a fresh directory on a Linux GPU machine, extract it, activate the CUDA environment and change into the directory from the table. The recorded AutoDL setup used an RTX 4090, Python 3.12.3, PyTorch 2.8.0+cu128, vLLM 0.11.0 and Transformers 4.56.2.

```bash
nvidia-smi
python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available())"
```

Use one writer per folder. Resume a partial job with the same command and unchanged environment. Each new decoding run can produce different outputs even if the seed is unchanged.

- **03** expects Qwen3-4B-Instruct-2507 and Qwen3-4B-Thinking-2507 in `/root/autodl-tmp/models/`. The script runs them sequentially. The complete 478-request run produces `followup-results.zip`.
- **04** uses the same 4B Thinking directory. The default 36-request study produces `budget-targeted.zip`. The optional `--full` run adds 192 requests to cover the entire extension. The repository reports only the targeted study.
- **05** downloads Qwen3-14B-AWQ via ModelScope on first use if the files are missing. Provide the ModelScope Python package and space for the model under `/root/autodl-tmp/models/`. The full 300-request run includes the 12 pilot calls and produces `comparison-full.zip`.
- **06** uses the installed 14B checkpoint, reuses 35 verified disproofs and makes 130 new proof calls. The result is `feedback14-results.zip`.
- **07** uses the same 14B checkpoint. The `full` target makes 600 calls and saves `seeds14-full.zip`. The shorter `run` target stops after 296 calls.
- **08** loads only Qwen3-4B-Thinking-2507. The bundle includes the archived 14B responses for scoring. Its 152 new choices produce `router4b-results.zip`.

The last three bundles include the recorded predecessor logs in their own directory layout. Each collector verifies those records and checks its runtime. Leave the embedded inputs unchanged. To replay returned results, extract the new `results/` directory next to the collector in a fresh copy of its bundle and use the `report` command.

## Blind100 · public-only collection

Stage 10 is separate from the old replay and has **no Qwen scores** until 900 fresh calls are sealed. The CPU certificate control is not a substitute. Use the prepared [public GPU bundle](../blind100-public.zip), not the project archive; it contains only six allow-listed files, no private key, generator or per-item results. To reproduce the archive from the full repository under an unused name, use `python experiments/10_blind100/bundle.py another-public.zip`. No weights are downloaded by the collector.

On the original Linux GPU machine, place `blind100-public.zip` in `/root/autodl-tmp`, with the existing `nlp-fast` environment and stage-05 weights available. Start in a fresh extraction directory; do not merge with another run. From the shell:

```bash
cd /root/autodl-tmp
unzip -n blind100-public.zip
cd blind100-public
source /root/autodl-tmp/nlp-fast/bin/activate
python -B experiments/10_blind100/collect.py plan
python -B -u experiments/10_blind100/collect.py run --model-dir /root/autodl-tmp/models/Qwen3-14B-AWQ --run-dir returned10
python -B experiments/10_blind100/collect.py seal --run-dir returned10
```

The unit of resume is a **completed batch**. Do not edit a partially recorded batch or rerun lost requests after looking at outputs; preserve an interrupted directory and document incomplete coverage. Never place the offline key on the collection machine or mount the project for the model. Return the **entire** `returned10/` directory (including config, batch records, start records and seal), not just the seal. Do not rename files within it or re-encode JSONL. On the offline machine place that directory at `runs/10_blind100/` in the full repository and, **from the repository root**, run:

```bash
python -B experiments/10_blind100/score.py --run-dir runs/10_blind100 --out results/10_blind100/model
```

Unsealed or incomplete records must not be opened against the key. Retain a separate copy of the seal when transferring the data; checksums detect accidental changes, not falsified provenance. The model result and the [public CPU control](../results/10_blind100/public_controls.json) have separate output paths.

## Baseline collection details

Run these commands inside the extracted baselines directory.

### Collect the Instruct baseline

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

### Collect the Thinking responses

[thinking_pilot.py](../experiments/02_baselines/thinking_pilot.py) expects the model at `/root/autodl-tmp/models/Qwen3-4B-Thinking-2507`. If needed, set the `MODEL` path in the working copy before starting a new run. Keep that script unchanged when resuming.

```bash
python thinking_pilot.py plan
python thinking_pilot.py run
python thinking_pilot.py report
python thinking_pilot.py run --size 24
python thinking_pilot.py report --size 24
python notation_audit.py
```

The four-problem pilot uses 12 calls. The full run reuses those calls and adds 60 for the remaining 20 problems. The default output cap is 8,192 tokens per call. Check the number of truncated responses, missing closing markers, and invalid routes. The runner saves the final answer after the closing marker and counts all generated tokens. The audit reports both strict and normalized scores.

### Read the policy replay

The call budget `B` includes routing and failed attempts. The retry limit `k` applies separately to each direction. At `k=1`, use `B=1` for proof-only and counterexample-only policies, and `B=2` for the two fixed orders and the router. The router stops if its choice is invalid. With three calls it can try both branches after a valid choice.

For larger retry limits, P and D exhaust the first direction before switching, while PD and DP alternate. The `random_expected` row averages the two fixed starting directions. Token counts include unsuccessful attempts. Batched requests share elapsed time, so summing their timings does not give end-to-end latency.
