# 08 · Matched 4B and 14B routers

[Project](../../README.md) · [Previous · 14B seeds](../07_seeds/README.md)

We added 152 direction choices from Qwen3-4B-Thinking-2507 at seeds 2026 and 42 on the 76 new identities. For each seed, both routers select from the same Qwen3-14B-AWQ candidates. The original 24 already have three router seeds for both models and are reported separately.

| Seed | Correct routes, 4B | Correct routes, 14B | Solves, 4B router | Solves, 14B router | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1847 | 59 | 64 | 22 | 31 | +9 |
| 2026 | 59 | 58 | 22 | 21 | −1 |
| 42 | 62 | 65 | 23 | 26 | +3 |

The 14B router improved mean solve rate by 4.82 percentage points (95% paired bootstrap interval −0.44 to 10.09). The direction of the effect varied by seed. We averaged the paired differences across seeds per identity and resampled 38 true/false pairs 50,000 times, preserving all decodes for each pair. These intervals describe variation across pairs conditional on the recorded calls.

![Differences across nine combinations and counterexamples retained at matched seeds](../../paper/figures/router_comparison.png)

The diagonal is the primary comparison. The exploratory grid crosses three shared router seeds with three 14B solver seeds. Its nine cells reuse calls. The 14B router yielded more solutions in five cells, tied in three and yielded fewer in one.

## Where the difference came from

Across the three matched runs, both routers retained all 16 available proofs. The 14B router retained 62 of 74 countermodels compared with 51 for 4B. Invalid choices fell from 13 to two. These totals count repeated items across seeds.

| Router | Routing output tokens | Solver output tokens | Total output tokens | Calls |
| --- | ---: | ---: | ---: | ---: |
| 4B | 1,094,023 | 1,082,571 | 2,176,594 | 443 |
| 14B | 620,488 | 1,111,628 | 1,732,116 | 454 |

The 14B router reduced routing tokens by 43.3% and total output tokens by 20.4%. Fewer invalid routes led to more solver calls. Token savings alone do not establish runtime or monetary savings. The checkpoints also differ in training, chat template and quantization.

[Matched results](../../results/08_routers/matched.csv) · [Crossed seeds](../../results/08_routers/crossed.csv) · [Intervals](../../results/08_routers/pair_intervals.csv) · [Responses](../../runs/08_routers/) · [LaTeX](../../paper/results_routers.tex)

## Replay

Run `python reproduce.py routers` from the project root. Add `--rebuild` to regenerate the paired intervals, derived tables and figure. For fresh GPU calls, [build the bundle](../../docs/GPU_GUIDE.md) and follow [the collector instructions](GPU.md).
