# 03 · Robustness, feedback and the 76-item extension

[Project](../../README.md) · [Previous · Baselines](../02_baselines/README.md) · [Next · Token budget](../04_budget/README.md)

Run `python reproduce.py followup` from the repository root. It regenerates the added problems, checks the 478 new calls and verifies the tables. See the [GPU guide](../../docs/GPU_GUIDE.md) to collect fresh responses.

## What was added?

| Job | Requests | Design |
| --- | ---: | --- |
| [seed2026](../../runs/03_followup/seed2026/) and [seed42](../../runs/03_followup/seed42/) | 144 | Three requests per original item at each new seed. Reuse the original seed 1847 as the third observation. |
| [feedback](../../runs/03_followup/feedback/) | 30 | Repeat the second branch after 18 failed proofs and 12 failed disproofs at seed 1847. |
| [extension](../../runs/03_followup/extension/) | 228 | One choice, proof and disproof on each new item with the 4B Thinking model. |
| [router](../../runs/03_followup/router/) | 76 | One Instruct direction choice per new item, paired with the recorded Thinking attempts. |

## Seeds and feedback on the original 24

DP solved 18/24 on each seed, with 14 items solved all three times. Thinking routing solved 16, 17 and 16. The fixed Instruct router with a Thinking solver solved 13, 14 and 12. These repeated decodes measure variability on the same items.

![Three seeds and the feedback comparison on the original 24](../../paper/figures/seeds_and_feedback.png)

After a strict failure, the second prompt included the previous final answer and the verifier message. With this change DP went from 18 to 21 solves and PD from 18 to 17. Eleven failed disproofs returned unknown. We cannot isolate the contribution of the checker message from the rest of the prompt change. The normalized 24/24 for DP with feedback applies only to these original items at this seed.

## Generalization to new items

The [generator](extension.py) checks 38 additional pairs with new shapes and seven combinations of assumptions. At seed 1847 the 4B Thinking model verified 3/38 proofs and 28/38 disproofs. DP solved 31/76 and Thinking routing solved 22/76. The 4B Instruct router chose P for all 76 items, so the Instruct-to-Thinking combination solved only three.

The new items include larger expressions and additional laws. The change in solve rate cannot be attributed to a single factor. The next two experiments investigate the generation limit and the choice of model separately.

[Scores](../../results/03_followup/scores.csv) · [Seed variation](../../results/03_followup/seed_summary.csv) · [Feedback gains and losses](../../results/03_followup/feedback_changes.csv) · [Runner](run.py)
