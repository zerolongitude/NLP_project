# 06 · Feedback after failed disproofs

[Project](../../README.md) · [Previous · Routing](../05_routing/README.md) · [Next · Seeds](../07_seeds/README.md)

Does providing the failed candidate and checker message help more than a simple notice? We reused the 100 disproofs from Qwen3-14B-AWQ at seed 1847. The 35 accepted countermodels ended the search. On the other 65 items, we requested a proof twice, once per condition. Both new arms used identical request seeds, batch composition and an 8,192-token limit. The earlier independent proof calls serve as a historical baseline.

| Proof prompt | Original 24 | New 76 | All 100 | All after notation audit |
| --- | ---: | ---: | ---: | ---: |
| Independent | 17 | 32 | 49 | 54 |
| Failure notice | 17 | 34 | 51 | 55 |
| Notice, candidate and checker message | 18 | 30 | 48 | 54 |

The detailed prompt gained Q14 and lost Q30, Q60, Q95 and Q97 relative to the notice (two-sided exact McNemar p = 0.375). The notation audit reduced the gap to one. Of the 65 failed disproofs, 41 were abstentions and 14 reached the token limit. Only 10 supplied a rejected table. The intervention includes both the prior answer and checker text, so it cannot isolate the effect of verifier feedback alone.

![Proof outcomes that differ across conditions](../../paper/figures/feedback_items.png)

[Scores](../../results/06_feedback/scores.csv) · [Paired tests](../../results/06_feedback/paired.csv) · [Changed items](../../results/06_feedback/changed.csv) · [Responses](../../runs/06_feedback/) · [LaTeX](../../paper/results_feedback.tex)

## Replay

Run `python reproduce.py feedback` from the project root. Add `--rebuild` to regenerate the paired tests, item analysis and figure. For fresh GPU calls, [build the bundle](../../docs/GPU_GUIDE.md) and follow [the collector instructions](GPU.md).
