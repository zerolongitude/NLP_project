# Results by experiment

[Project](../README.md) · [Recorded answers](../runs/README.md) · [Figure directory](../paper/figures/)

Stage 01 has a [manual verification table](../experiments/01_pilot/README.md). The model comparisons start at stage 02.

| Stage | Start here | Further detail |
| --- | --- | --- |
| [02 · 4B baselines](02_baselines/) | [24-item policy replay](02_baselines/thinking_policy_replay_24.csv) | [Items and verdicts](02_baselines/thinking_items_24.csv) |
| [03 · Robustness](03_followup/) | [Seed variation](03_followup/seed_summary.csv) and [feedback changes](03_followup/feedback_changes.csv) | [Scores by split and seed](03_followup/scores.csv) · [Instruct and Thinking crossover](03_followup/crossover.csv) |
| [04 · Output budget](04_budget/) | [Within-generation comparison](04_budget/budget_summary.csv) | [Proof length](04_budget/proof_length.csv) · [Prefix records](04_budget/by_request.csv) |
| [05 · Routing](05_routing/) | [Policies and token costs](05_routing/scores.csv) · [Branch accuracy](05_routing/branch_scores.csv) | [Paired changes](05_routing/paired_changes.csv) · [Intervals](05_routing/paired_intervals.csv) · [Exploratory model assignments](05_routing/policy_grid.csv) |
| [06 · Feedback](06_feedback/) | [Strict and normalized scores](06_feedback/scores.csv) · [Paired tests](06_feedback/paired.csv) | [Changed proofs](06_feedback/changed.csv) · [All arms](06_feedback/items.csv) |
| [07 · Seeds](07_seeds/) | [Three-seed summary](07_seeds/summary.csv) · [DP and routing](07_seeds/matched.csv) | [Missed solutions](07_seeds/missed.csv) · [14B cross-seed replay](07_seeds/cross_seed.csv) |
| [08 · Routers](08_routers/) | [Matched routers](08_routers/matched.csv) · [Intervals](08_routers/pair_intervals.csv) | [Direction accuracy](08_routers/directions.csv) · [Crossed seeds](08_routers/crossed.csv) · [All policies](08_routers/grid.csv) |
| [09 · Attribution](09_attribution/) | [Matched cost and coverage](09_attribution/budget_comparison.csv) · [Routing break-even](09_attribution/router_break_even.csv) · [Paired intervals](09_attribution/pair_intervals.csv) | [Failure diagnostics](09_attribution/failure_diagnostics.csv) · [Precheck replay](09_attribution/precheck_policies.csv) · [Precheck intervals](09_attribution/precheck_intervals.csv) · [Checked symbolic certificates](09_attribution/symbolic_baseline.json) |

**10 · Separate blind transfer cohort (Q101–200):** [Public symbolic controls](10_blind100/public_controls.json) report only checked countermodels and short proofs aggregated over statements. The Qwen comparison is **pending a sealed 900-call run**; don't pool these counts with model scores from 01–09. [GPU collection and offline scoring](../docs/GPU_GUIDE.md#blind100--public-only-collection).

## Reading the tables

- Use strict scoring for the primary result. Normalized scoring checks sensitivity to notation.
- Stage 03 uses I for 4B Instruct and T for 4B Thinking. Stage 05 uses 4B Thinking and 14B AWQ with thinking enabled.
- A solve requires a verified proof or a verified counterexample. A correct route only measures direction choice. Branch accuracy uses eligible items, while policy coverage uses the full split.
- The original 24 include the four development items. The pooled 100 include both the original 24 and the 76 new problems. The 36 budget requests are a selected subset of the new problems.
- Output tokens include calls on each policy's replayed path. Different policies reuse candidates. Do not sum policy totals or nested prefix totals as actual GPU consumption.
- In stage 07 the extension comparison holds the 4B router at 1847. Use stage 08 for the final comparison with both routers varying across the same three seeds.
- Stage 09's matched points are expectations of a fixed-probability proof fallback on frozen 14B trajectories. The coverage match uses D alone when it already exceeds ROUTE and the cost match stops at DP when both fit the available budget. Intervals resample complete true/false pairs with all their seeds.
- Compare Oracle-path excess cost on common successes in stage 09. On unresolved runs, the legacy Oracle-path accounting charges both attempts by convention, so its all-run cost is not a lower bound.
