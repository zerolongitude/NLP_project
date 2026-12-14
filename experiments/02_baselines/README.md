# 02 · 4B baselines on the original 24 identities

[Project](../../README.md) · [Previous · Manual pilot](../01_pilot/README.md) · [Next · Follow-up tests](../03_followup/README.md)

Run **python reproduce.py baselines --verbose** from the repository root. This checks the prompt comparison, direct JSON responses, explanation condition and notation audit without loading a model. See [GPU collection](../../docs/GPU_GUIDE.md) for fresh runs.

## Collection order

1. [Direct Instruct baseline](auto_pilot.py) and [prompt variants](compare_prompts.py) on the four development items.
2. Direct Instruct responses on all 24 items, [diagnostics](diagnose_pilot.py), and the [brief explanation condition](compare_reasoning.py).
3. [Thinking model](thinking_pilot.py) on four development items and the other 20, then [strict and normalized evaluation](notation_audit.py).

## Policy comparison on Qwen3-4B-Thinking-2507

We recorded three independent responses per problem: a direction choice, a proof attempt, and a counterexample attempt. We replayed five policies on these [72 calls](../../runs/02_baselines/thinking-k1-t8192/summary24.json). A policy stops at the first verified answer. When a policy switches directions, the second attempt receives no feedback from the first.

| Policy | Strict solved | Calls | Output tokens | Normalized solved | Calls | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Proof only (P) | 6/24 | 24 | 109,284 | 9/24 | 24 | 109,284 |
| Counterexample only (D) | 12/24 | 24 | 105,067 | 12/24 | 24 | 105,067 |
| Proof, then counterexample (PD) | 18/24 | 42 | 192,656 | 21/24 | 39 | 180,818 |
| Counterexample, then proof (DP) | **18/24** | **36** | **159,553** | **21/24** | **36** | **159,553** |
| Choose a direction, then try it (ROUTE) | 16/24 | 47 | 186,422 | 19/24 | 47 | 186,422 |

The router chose correctly on 21 of 24 problems, but choosing consumed 74,542 output tokens. One choice hit the output limit, leaving no direction to follow. That explains why ROUTE used 47 calls instead of 48. The policy budget counts calls. Total output tokens can vary. Counts include unsuccessful attempts.

**Strict scoring** requires the specified syntax. **Normalized scoring** also accepts a missing pair of outer parentheses or a connected list of equations expressed as a sequence of terms. The same verifier checks every rewrite. This recovered proofs 5, 10, and 15 for the Thinking model. Earlier success can eliminate a second call, so normalization can change costs as well as scores.

## Pilot model comparison

“Either” counts problems with a verified answer in at least one branch. “Routed” counts only answers from the branch the model selected.

| Configuration | Either, strict | Either, normalized | Routed, strict | Routed, normalized |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507, direct JSON | 1/24 | 2/24 | 0/24 | 1/24 |
| Same model, brief explanation before JSON | 3/24 | 4/24 | 3/24 | 4/24 |
| Qwen3-4B-Thinking-2507 | 18/24 | 21/24 | 16/24 | 19/24 |

The explanation condition reused the direct model's choices. The Thinking model made its own choices and used different sampling settings and a larger output budget. Five of its 72 calls hit the 8,192-token cap. These comparisons cannot isolate the effect of training alone.

We used four problems to develop the workflow. On the [remaining 20](../../runs/02_baselines/thinking-k1-t8192/remaining20/summary.json), DP solved 16 and ROUTE solved 14 under strict scoring. The sample is small and the problems share templates, so the best order may differ on other datasets.

[Per-item results](../../results/02_baselines/thinking_items_24.csv) · [Policy table](../../results/02_baselines/thinking_policy_replay_24.csv) · [Cost figure](../../paper/figures/01_policy_cost.png)
