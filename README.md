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
| [09 · Attribution](paper/results_attribution.tex) | What does routing buy at matched expected output cost, and why do certificates fail? | [Matched comparisons](results/09_attribution/budget_comparison.csv) · [Paired intervals](results/09_attribution/pair_intervals.csv) · [Symbolic control](results/09_attribution/symbolic_baseline.json) | `python reproduce.py attribution` |

Stages 04 and 05 use the original 4B answers from stage 03. Stages 06 and 07 independently reuse the 14B answers from stage 05. Stage 08 adds the missing 4B routing decisions to stage 07. Stage 09 is CPU-only and does not generate new model outputs. Only stage 04 increases the 8,192-token limit.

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

## Matched-cost replay and symbolic control

At the same expected output cost as ROUTE, trying a proof with probability 0.751 after a failed disproof yielded 86.0 expected solves versus 78 across the 228 item--seed runs. The paired interval for the difference spans zero. This is an exploratory replay with a post-hoc cost match, not a test of a pre-tuned policy. The [matched-cost figure](paper/figures/routing_tradeoff.pdf) also shows how often the eligible proof and disproof calls failed for format, the output cap, and other reasons.

Holding ROUTE's recorded choices and solver outputs fixed, it could spend about 1,006 output tokens per item-run on direction selection and match the expected cost of the simple fallback at no lower coverage, versus 2,721 observed. This [break-even estimate](paper/figures/router_break_even.pdf) varies across seeds and does not predict what happens when truncating router outputs.

A shared symbolic precheck tries one Boolean AND countermodel and one direct rewrite. It verified 17 of 76 extension identities before any LLM call. Applied equally to all policies, it raised DP from 90 to 98 verified runs and cut its model output by 14.8%. On 20 older items outside the development pairs, it verified only one. The [ablation and split results](results/09_attribution/precheck_policies.csv) describe frozen replay, not CPU-versus-GPU runtime.

A larger symbolic control used only the input equations: enumerating the 16 two-element operation tables found 38 countermodels, and bounded bidirectional rewriting produced 38 proofs. All 76 certificates were checked. The experiment studies how to allocate calls when certificates come from an LLM, not whether an LLM can outperform symbolic search on these identities.

## Blind follow-up · what survives removing a shortcut?

The [new Q101–200 cohort](data/README.md) is separate from all Qwen results above. An **exploratory, model-free transfer control** fitted a single ordering of all 16 two-element tables on Q1–100. Ties use row-major binary order; nothing is fitted to Q101–200. Its first four tables (left projection, AND, NOR, right projection) provided verified countermodels for **50/50 false identities** in 303 table trials across all 100 statements. AND alone found 25/25 false identities with a variable-support change but 0/25 without it. The four-table list found 25/25 in both groups; even AND plus the two projections alone found 19/25 in the no-change group. Two-step rewrite search supplied 18 additional proofs, for **68/100 checked certificates**, no LLM. The remaining 32 are unresolved by this shallow control, not declared false. [Aggregate counts and trial budgets](results/10_blind100/public_controls.json).

A separate **retrospective** enumeration of fixed table sets finds that no three tables cover all 50 countermodels; the minimum is four (three on the no-change group alone, one on the cue group). This is a lower bound for using one shared set of tables, not for an adaptive solver or an LLM. There is also an algebraic explanation: AND detects differing variable sets. In the matched construction the true target and its mutated counterpart have identical leaf multiplicities, so parity functions cannot distinguish them; AND/OR cannot distinguish equal variable sets either. For the eligible associative/idempotent cases the remaining witnesses are left/right projection, which select an endpoint variable. For commutativity alone, NAND and NOR are isomorphic under exchanging 0 and 1, so testing one suffices. This depends on the eligible rules, binary domain and construction; it is not a universal four-table solver. The matched group removes one shortcut, not every cheap countermodel.

**Registered Qwen3-14B-AWQ result: pending.** No symbolic hit or synthetic test is counted as a language-model solve. The [fixed protocol](experiments/10_blind100/protocol.json) leaves DP and ROUTE unmodified, charges 6,192 output tokens per item, and resamples whole matched blocks. To replay the public control run `python experiments/10_blind100/controls.py`. For blind collection and offline scoring use the [GPU instructions](docs/GPU_GUIDE.md#blind100--public-only-collection).

## Reproduce the study

From the repository root, run the following with Python 3.10 or later. The full replay, including stage 09's paired intervals, needs the listed CPU dependencies. No model weights or GPU are required. Stages 01–08 can still be replayed individually with just the standard library if `--rebuild` is omitted.

```bash
python -m pip install -r experiments/requirements.txt
python reproduce.py --test-runner
```

To replay stage 09 and regenerate its figures only:

```bash
python reproduce.py attribution --test-runner --rebuild
```

Use `--verbose` to see the underlying reports. `--rebuild` with no stage updates the figures for stages 03–09. To regenerate the original four baseline figures separately, run `python paper/make_figures.py`. For fresh inference, use the [GPU guide](docs/GPU_GUIDE.md). The replay tool assembles the original file layout so that checksums embedded in the saved runs stay valid.

## Repository map

| Location | Contents |
| --- | --- |
| [data/](data/README.md) | The original 24+76 evaluated items; a separate statement-only 100-item holdout with an offline answer key |
| [experiments/](experiments/) | Nine replayable legacy stages and stage 10 blind collection, sealed scoring, and public controls |
| [runs/](runs/README.md) | Frozen prompts, final answers, generation metadata and configurations |
| [results/](results/README.md) | Analysis tables, item-level outcomes and paired comparisons |
| [paper/](paper/) | [Figures](paper/figures/) and LaTeX results, including the [matched-cost and failure analysis](paper/results_attribution.tex) |
| [docs/](docs/GPU_GUIDE.md) | GPU workflow and fresh collection commands |

On Windows, [start.cmd](start.cmd) opens the original manual interface. The saved pilot is separate from new local entries.
