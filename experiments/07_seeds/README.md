# 07 · 14B decoding seeds

[Project](../../README.md) · [Previous · Feedback](../06_feedback/README.md) · [Next · Matched routers](../08_routers/README.md)

We repeated ROUTE, P and D on all 100 identities at base seeds 2026 and 42 and reused seed 1847 from stage 05. All three runs use Qwen3-14B-AWQ, the same per-item seed offsets and an 8,192-token cap. Replaying each policy on the same candidates separates direction selection from certificate generation.

| Seed | Correct routes on 76 | DP on 76 | ROUTE on 76 | DP on 100 | ROUTE on 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1847 | 64 | 32 | 31 | 49 | 47 |
| 2026 | 58 | 28 | 21 | 48 | 41 |
| 42 | 65 | 30 | 26 | 50 | 44 |

On the new 76, routing retained all 16 available proofs across the three runs. It missed 12 countermodels. Routing used 10.1% fewer output tokens in aggregate, with 454 calls compared with 382 for DP. Among the 100 pooled items, 39 passed DP at all three seeds and 32 passed routing at all three. The three runs repeat the same questions.

![14B solver seed sensitivity and the composition of missed answers](../../paper/figures/seed_robustness.png)

Panel A uses the original 4B router at seed 1847 as a reference. [Stage 08](../08_routers/README.md) varies both routers for a matched comparison. In [the summary](../../results/07_seeds/summary.csv), `matched` uses the same base seed for router and solver. In `fixed_solver`, the candidate answers stay at 1847.

[Policy counts](../../results/07_seeds/matched.csv) · [Missed items](../../results/07_seeds/missed.csv) · [Responses](../../runs/07_seeds/) · [LaTeX](../../paper/results_seeds.tex)

## Replay

Run `python reproduce.py seeds` from the project root. Add `--rebuild` to regenerate cross-seed tables, paired intervals and the figure. For fresh GPU calls, [build the bundle](../../docs/GPU_GUIDE.md) and follow [the collector instructions](GPU.md).
