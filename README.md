# Prove or Disprove First?

Given two model calls, should a language model spend one choosing a direction or immediately try to find a counterexample?

**On the 76 new identities, the answer depended on the model.** With Qwen3-4B-Thinking-2507, trying a counterexample first solved nine more problems than routing and used 3.2% fewer output tokens. With Qwen3-14B-AWQ, routing saved 13.8% of the output tokens and gave up one solve.

[Reproduce the study](#reproduce-the-study) · [100 identities](data/README.md) · [Cross-model results](experiments/05_routing/README.md) · [GPU instructions](docs/GPU_GUIDE.md)

## Experiments in order

Read the stages in order to follow the research question. Each can also be replayed independently from the saved records. The same numbers identify the code, run logs and results.

| Stage | Question | Evidence | Offline command |
| --- | --- | --- | --- |
| [01 · Manual pilot](experiments/01_pilot/README.md) | Does the verifier accept valid evidence and reject invalid steps? | [16 manual responses](runs/01_pilot/manual.jsonl) | `python reproduce.py pilot` |
| [02 · 4B baselines](experiments/02_baselines/README.md) | Do prompt changes and reasoning improve verification on the first 24 items? | [Item scores](results/02_baselines/thinking_items_24.csv) | `python reproduce.py baselines` |
| [03 · Robustness and extension](experiments/03_followup/README.md) | Do results hold across seeds, feedback conditions and 76 new items? | [Seed summary](results/03_followup/seed_summary.csv) · [Feedback](results/03_followup/feedback_changes.csv) | `python reproduce.py followup` |
| [04 · Output budget](experiments/04_budget/README.md) | Does more generation recover previously truncated answers? | [36 selected requests](results/04_budget/budget_summary.csv) | `python reproduce.py budget` |
| [05 · Cross-model routing](experiments/05_routing/README.md) | What changes when we swap the router or the solver? | [Policy scores](results/05_routing/scores.csv) · [Paired changes](results/05_routing/paired_changes.csv) | `python reproduce.py routing` |

Stages 04 and 05 both use the original 4B responses from stage 03. Stage 05 keeps the 8,192-token cap. It does not use the longer generations from stage 04.

## How a problem is scored

The [dataset](data/README.md) has 50 matched pairs. Each pair shares the laws and left-hand expression. One proposed identity has a proof, and the other has a two-element counterexample.

- **P** submits a sequence of terms. The checker verifies both endpoints and a single legal rewrite between consecutive terms.
- **D** submits a 2 × 2 operation table. The checker exhaustively tests the premises and looks for an assignment that violates the target.
- **DP and PD** try both independent candidates in opposite orders and stop at the first verified answer. They solve the same items by construction. The order determines how much work they use.
- **ROUTE** spends one call choosing P or D and one call on the chosen candidate. An invalid choice ends the attempt. Choosing the right direction alone earns no credit.

We replay policies on the same recorded answers. Strict scoring uses the submitted syntax. The [notation audit](experiments/02_baselines/notation_audit.py) also tests limited repairs such as adding outer parentheses, while retaining the same mathematical checks.

## Main comparison

Each model answered three prompts per identity at a limit of 8,192 output tokens per call. The first 24 items include four development problems. The main comparison below uses only the 76 additional items.

| Model | DP solved | ROUTE solved | DP output tokens | ROUTE output tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Thinking-2507 | 31/76 | 22/76 | 856,231 | 884,793 |
| Qwen3-14B-AWQ | 32/76 | 31/76 | 662,273 | 570,906 |

![Strict solves and output tokens per item for both models on the 76 new problems](paper/figures/05_extension_policies.png)

Holding the 14B solver fixed, swapping the 4B router for the 14B router increased strict solves from 22 to 31. Both models solved 49/100 across the full set when given both branches. They shared 37 successes. See the [routing matrix and uncertainty estimates](experiments/05_routing/README.md).

The two checkpoints differ in training, chat template and quantization. This comparison uses one decoding seed. Output tokens include reasoning and failed attempts and do not measure wall time or financial cost.

## Reproduce the study

From the repository root, run the following with Python 3.10 or later. Verification uses only the standard library, works offline and writes intermediate files in temporary directories.

```bash
python reproduce.py
```

Use `--verbose` to see the underlying reports. Add `--test-runner` to exercise resume and packaging with temporary CPU fixtures. For derived tables, plots and paired bootstrap intervals, install the plotting dependencies and rebuild.

```bash
python -m pip install -r experiments/requirements.txt
python reproduce.py --rebuild
```

The rebuild updates derived files for stages 03–05. To regenerate the original four baseline figures separately, run `python paper/make_figures.py`. For fresh inference, use the [GPU guide](docs/GPU_GUIDE.md). The replay tool assembles the original file layout so that checksums embedded in the saved runs stay valid.

## Repository map

| Location | Contents |
| --- | --- |
| [data/](data/README.md) | The original 24 and new 76 items in JSON and CSV, including reference certificates |
| [experiments/](experiments/) | Five numbered stages, with code, methods and results for each |
| [runs/](runs/README.md) | Frozen prompts, final answers, generation metadata and configurations |
| [results/](results/README.md) | Analysis tables, item-level outcomes and paired comparisons |
| [paper/](paper/) | [Figures](paper/figures/) and [LaTeX results](paper/results_cross.tex) |
| [docs/](docs/GPU_GUIDE.md) | GPU workflow and fresh collection commands |

On Windows, [start.cmd](start.cmd) opens the original manual interface. The saved pilot is separate from new local entries.
