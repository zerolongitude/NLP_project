# Prove or Disprove First?

Given two model calls, should a language model spend one choosing a direction or immediately try to find a counterexample?

**On 76 new identities, trying to disprove first solved 30 items on average with Qwen3-14B-AWQ. Asking the same model to choose a direction solved 26.** Across three decoding seeds, routing used 10.1% fewer output tokens in aggregate. All 12 missed solutions across the three runs were counterexamples.

[Reproduce the study](#reproduce-the-study) · [100 identities](data/README.md) · [Feedback](experiments/06_feedback/README.md) · [Seed robustness](experiments/07_seeds/README.md) · [Matched routers](experiments/08_routers/README.md) · [GPU instructions](docs/GPU_GUIDE.md)

## Experiments in order

Read the stages in order to follow the research question. Each can also be replayed independently from the saved records. The same numbers identify the code, run logs and results.

| Stage | Question | Evidence | Offline command |
| --- | --- | --- | --- |
| [01 · Manual pilot](experiments/01_pilot/README.md) | Does the verifier accept valid evidence and reject invalid steps? | [16 manual responses](runs/01_pilot/manual.jsonl) | `python reproduce.py pilot` |
| [02 · 4B baselines](experiments/02_baselines/README.md) | Do prompt changes and reasoning improve verification on the first 24 items? | [Item scores](results/02_baselines/thinking_items_24.csv) | `python reproduce.py baselines` |
| [03 · Robustness and extension](experiments/03_followup/README.md) | Do results hold across seeds, feedback conditions and 76 new items? | [Seed summary](results/03_followup/seed_summary.csv) · [Feedback](results/03_followup/feedback_changes.csv) | `python reproduce.py followup` |
| [04 · Output budget](experiments/04_budget/README.md) | Does more generation recover previously truncated answers? | [36 selected requests](results/04_budget/budget_summary.csv) | `python reproduce.py budget` |
| [05 · Cross-model routing](experiments/05_routing/README.md) | What changes when we swap the router or the solver? | [Policy scores](results/05_routing/scores.csv) · [Paired changes](results/05_routing/paired_changes.csv) | `python reproduce.py routing` |
| [06 · 14B feedback](experiments/06_feedback/README.md) | Does a failed counterexample and checker message help the next proof? | [Scores](results/06_feedback/scores.csv) · [Paired tests](results/06_feedback/paired.csv) | `python reproduce.py feedback` |
| [07 · 14B decoding seeds](experiments/07_seeds/README.md) | How stable are the solutions and token savings across three seeds? | [Summary](results/07_seeds/summary.csv) · [Missed solutions](results/07_seeds/missed.csv) | `python reproduce.py seeds` |
| [08 · Matched routers](experiments/08_routers/README.md) | Which router selects more verified 14B candidates under matched seeds? | [Matched scores](results/08_routers/matched.csv) · [Intervals](results/08_routers/pair_intervals.csv) | `python reproduce.py routers` |

Stages 04 and 05 use the original 4B answers from stage 03. Stages 06 and 07 independently reuse the 14B answers from stage 05. Stage 08 adds the missing 4B routing decisions to stage 07. Only stage 04 increases the 8,192-token limit.

## How a problem is scored

The [dataset](data/README.md) has 50 matched pairs. Each pair shares the laws and left-hand expression. One proposed identity has a proof, and the other has a two-element counterexample.

- **P** submits a sequence of terms. The checker verifies both endpoints and a single legal rewrite between consecutive terms.
- **D** submits a 2 × 2 operation table. The checker exhaustively tests the premises and looks for an assignment that violates the target.
- **DP and PD** try both independent candidates in opposite orders and stop at the first verified answer. They solve the same items by construction. The order determines how much work they use.
- **ROUTE** spends one call choosing P or D and one call on the chosen candidate. An invalid choice ends the attempt. Choosing the right direction alone earns no credit.

We replay policies on the same recorded answers. Strict scoring uses the submitted syntax. The [notation audit](experiments/02_baselines/notation_audit.py) also tests limited repairs such as adding outer parentheses, while retaining the same mathematical checks.

## Three-seed results

We evaluated the 76 new items separately from the original 24, which include four development items. In each row, both routers choose from the same 14B proof and disproof attempts. Counts use strict verification.

| Base seed | 14B DP | 4B router → 14B solver | 14B router → 14B solver |
| --- | ---: | ---: | ---: |
| 1847 | 32 | 22 | 31 |
| 2026 | 28 | 22 | 21 |
| 42 | 30 | 23 | 26 |
| Mean solves out of 76 | **30.0** | **22.3** | **26.0** |

Switching routers gained nine solves at seed 1847, lost one at 2026 and gained three at 42. Both routers retained all 16 available proofs across the three runs. The 4B router retained 51 of 74 counterexamples and the 14B router retained 62. The mean gain was 4.82 percentage points. The [paired 95% bootstrap interval](results/08_routers/pair_intervals.csv) spans zero (−0.44 to 10.09 points).

![Crossed router and solver seeds with disproofs retained by each router](paper/figures/router_comparison.png)

The 14B router used 43.3% fewer tokens for direction selection. Including the selected solver calls, its output token total was 20.4% lower than the 4B router pipeline. These counts include reasoning and failures. They do not measure latency or monetary cost. The checkpoints also differ in training, quantization and chat template.

**Feedback after a failed disproof.** On the pooled 100 items at seed 1847, the independent baseline solved 49. A failure notice solved 51, and including the prior answer and checker message solved 48. The [paired comparison](experiments/06_feedback/README.md) found no clear advantage for the additional detail.

For the original 4B and 14B solver comparison at seed 1847, see [stage 05](experiments/05_routing/README.md). The 4B solver has only one seed on the extension.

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

The rebuild updates derived files for stages 03–08. To regenerate the original four baseline figures separately, run `python paper/make_figures.py`. For fresh inference, use the [GPU guide](docs/GPU_GUIDE.md). The replay tool assembles the original file layout so that checksums embedded in the saved runs stay valid.

## Repository map

| Location | Contents |
| --- | --- |
| [data/](data/README.md) | The original 24 and new 76 items in JSON and CSV, including reference certificates |
| [experiments/](experiments/) | Eight numbered stages, with code, methods and results for each |
| [runs/](runs/README.md) | Frozen prompts, final answers, generation metadata and configurations |
| [results/](results/README.md) | Analysis tables, item-level outcomes and paired comparisons |
| [paper/](paper/) | [Figures](paper/figures/) and [initial comparison](paper/results_cross.tex), [feedback](paper/results_feedback.tex), [seed robustness](paper/results_seeds.tex) and [router results](paper/results_routers.tex) in LaTeX |
| [docs/](docs/GPU_GUIDE.md) | GPU workflow and fresh collection commands |

On Windows, [start.cmd](start.cmd) opens the original manual interface. The saved pilot is separate from new local entries.
