# 04 · How much does a longer output help?

[Project](../../README.md) · [Previous · Follow-up tests](../03_followup/README.md) · [Next · Cross-model routing](../05_routing/README.md)

Run `python reproduce.py budget` from the repository root. The [GPU guide](../../docs/GPU_GUIDE.md) describes how to create an independent collection folder.

## Selection and comparison

We selected only the correct-direction requests that had hit the 8,192-token limit in the [4B extension](../../runs/03_followup/extension/). There were 29 proofs and seven counterexamples. Reference labels determined eligibility and never appeared in model prompts.

Each request was generated again once with a 32,768-token cap. The [collector](budget.py) graded nested prefixes of that same generation at four cutoffs, accepting only a final answer after the reasoning block. The saved records contain final answers, prefix grades and usage counts. They do not retain the full generated reasoning sequence.

| Prefix limit | Strict solves | Still truncated | Finished without a valid answer | Output tokens at this cutoff |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0/36 | 36 | 0 | 147,456 |
| 8,192 | 7/36 | 25 | 4 | 274,845 |
| 16,384 | 11/36 | 3 | 22 | 371,747 |
| 32,768 | 11/36 | 0 | 25 | 378,603 |

![Prefix outcomes and shortest proof lengths for the previously truncated requests](../../paper/figures/budget_outcomes.png)

## Reading the result

The historical 8,192-token run failed all 36 by selection. The new run already solved seven within 8,192 tokens. Batch size and sequence length changed, and the generations differed despite matching request seeds. We compare the new prefixes with one another. The increase to 16,384 recovered Q38, Q45, Q60 and Q86. The largest budget added no further successes.

Among the 29 selected proofs, 6/12 requiring one to three rewrites passed, compared with 0/17 requiring four to six. These are exploratory groups from previously truncated items. The study cannot estimate whole-dataset policy scores or a universal limit on proof length. The full 228-request budget sweep was not run.

[Summary](../../results/04_budget/budget_summary.csv) · [Per-request outcomes](../../results/04_budget/items.csv) · [Proof lengths](../../results/04_budget/proof_length.csv) · [Archived records](../../runs/04_budget/)
