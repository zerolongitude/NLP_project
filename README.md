# Prove or Disprove First?

When a language model has two calls to settle an equation, should it spend the first call choosing a strategy or try to solve the problem immediately?

In this NLP course project, **trying a counterexample first solved 18 of 24 problems**, compared with **16 of 24** when the model chose a direction first. The counterexample-first policy used **14.4% fewer output tokens**. These results come from a small pilot with Qwen3-4B-Thinking-2507.

[Dataset](data/README.md) ([JSON](data/dataset.json) · [CSV](data/dataset.csv)) · [Item results](results/thinking_items_24.csv) · [Policy costs](results/thinking_policy_replay_24.csv) · [Scoring audit](runs/thinking-k1-t8192/notation_audit24.json)

## Reproduce the results offline

Run these commands from the repository root with Python 3.10 or later. They use only the standard library and the saved responses. No GPU, API key, or model download is needed.

```bash
python pilot.py --test
python notation_audit.py
```

The first command checks the reference solutions and six invalid examples. The second regrades all three model configurations and prints scores for the four development problems, the remaining 20, and all 24. It regenerates the [audit JSON](runs/thinking-k1-t8192/notation_audit24.json).

## Dataset and verifier

The [24 problems and reference solutions](data/README.md) use the same IDs as the run logs. Run `python export_dataset.py --check` to verify both exports against the original problem generator and verifier in [pilot.py](pilot.py).

Each problem gives a binary operation, one or more laws, and a proposed identity. The 12 pairs of problems share premises within each pair. One identity in each pair has a proof; the other has a counterexample.

- **Prove (P):** Submit a sequence of expressions. The verifier checks both endpoints and requires each step to apply one law to one subexpression, in either direction.
- **Disprove (D):** Submit a 2 × 2 operation table on `{0, 1}`. The verifier checks that every premise holds for every assignment and that the target fails for at least one assignment.

For example, under idempotence, `x*x = x`, the chain `((x*y)*(x*y)) → (x*y) → ((x*x)*y)` is valid. The first step contracts a repeated expression. The second expands only `x`. An `unknown` response earns no credit and says nothing about whether the identity holds.

## Does routing pay off?

We recorded three independent responses per problem: a direction choice, a proof attempt, and a counterexample attempt. We replayed five policies on these [72 calls](runs/thinking-k1-t8192/summary24.json). A policy stops at the first verified answer. When a policy switches directions, the second attempt receives no feedback from the first.

| Policy | Strict solved | Calls | Output tokens | Normalized solved | Calls | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Proof only (P) | 6/24 | 24 | 109,284 | 9/24 | 24 | 109,284 |
| Counterexample only (D) | 12/24 | 24 | 105,067 | 12/24 | 24 | 105,067 |
| Proof, then counterexample (PD) | 18/24 | 42 | 192,656 | 21/24 | 39 | 180,818 |
| Counterexample, then proof (DP) | **18/24** | **36** | **159,553** | **21/24** | **36** | **159,553** |
| Choose a direction, then try it (ROUTE) | 16/24 | 47 | 186,422 | 19/24 | 47 | 186,422 |

The router chose correctly on 21 of 24 problems, but choosing consumed 74,542 output tokens. One choice hit the output limit, leaving no direction to follow. That explains why ROUTE used 47 calls instead of 48. The budget limits calls per problem, not total tokens. Counts include unsuccessful attempts.

**Strict scoring** requires the specified syntax. **Normalized scoring** also accepts a missing pair of outer parentheses or a connected list of equations expressed as a sequence of terms. The same verifier checks every rewrite. This recovered proofs 5, 10, and 15 for the Thinking model. Earlier success can eliminate a second call, so normalization can change costs as well as scores.

## Model comparison

“Either” counts problems with a verified answer in at least one branch. “Routed” counts only answers from the branch the model selected.

| Configuration | Either, strict | Either, normalized | Routed, strict | Routed, normalized |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507, direct JSON | 1/24 | 2/24 | 0/24 | 1/24 |
| Same model, brief explanation before JSON | 3/24 | 4/24 | 3/24 | 4/24 |
| Qwen3-4B-Thinking-2507 | 18/24 | 21/24 | 16/24 | 19/24 |

The explanation condition reused the direct model's choices. The Thinking model made its own choices and used different sampling settings and a larger output budget. Five of its 72 calls hit the 8,192-token cap. These comparisons cannot isolate the effect of training alone.

We used four problems to develop the workflow. On the [remaining 20](runs/thinking-k1-t8192/remaining20/summary.json), DP solved 16 and ROUTE solved 14 under strict scoring. The sample is small and the problems share templates, so the best order may differ on other datasets.

## Project files

- [Manual pilot](docs/manual-pilot.md) and [16 saved responses](data/pilot_stages_1_2.jsonl): run `python replay.py` to verify the first two stages.
- [GPU guide](docs/GPU_GUIDE.md) and [run snapshots](runs/): model settings, recorded answers, and summaries. Run new experiments in a separate directory to preserve these snapshots.
- [Verifier](pilot.py), [Instruct runner](auto_pilot.py), [Thinking runner](thinking_pilot.py), and [notation audit](notation_audit.py): the code behind the results.

For a more detailed breakdown, run the following commands from the repository root:

```bash
python auto_pilot.py report --size 24
python compare_prompts.py report
python compare_reasoning.py report
```

On Linux, `python thinking_pilot.py report --size 24` also reproduces the original Thinking summary. Its configuration check uses the Linux model path recorded during collection. On Windows, use `python notation_audit.py` for the cross-platform comparison.
