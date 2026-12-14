# Manual pilot: stages 1 and 2

[Back to the project](../README.md)

This pilot tested the prompts, record format, and verifier before GPU collection. Its scores are separate from the Qwen results.

## Check the saved responses

Run from the repository root with Python 3.10 or later:

```bash
python pilot.py --test
python replay.py
```

The first command checks 12 reference proofs, 12 counterexamples, and six cases the verifier should reject. The second checks the prompts, answers, grades, and choices in the [16 recorded responses](../data/pilot_stages_1_2.jsonl). Neither command calls a model.

## Stage 1: check the verifier

We tried both directions on problems 1 and 2. The verifier accepted a two-step proof for problem 1 and a counterexample for problem 2. The other two responses were `unknown`, which means the model supplied no evidence.

## Stage 2: choose a direction

We collected one direction choice and two attempts per problem, for 12 responses.

| Problem | Choice | Proof | Counterexample | Chosen answer |
| --- | --- | --- | --- | --- |
| 5 | P | Valid | Unknown | Valid |
| 12 | D | Unknown | Valid | Valid |
| 9 | D | Unknown | Valid | Valid |
| 15 | P | Valid | Unknown | Valid |

| Policy | Solved with one evidence attempt | Solved with at most two calls | Total calls under the two-call limit |
| --- | ---: | ---: | ---: |
| Proof first | 2/4 | 4/4 | 6 |
| Counterexample first | 2/4 | 4/4 | 6 |
| Model chooses first | 4/4 | 4/4 | 8 |

The first two policies switch directions after a failed attempt. The third spends one call choosing a direction and another generating the answer. We replayed the saved responses without passing feedback between branches. We did not measure tokens, cost, or latency.

These four problems come from two template pairs. Problems 9 and 12 admit the same counterexample table. The proof for problem 5 was saved before its direction choice, so the record cannot establish that the conversations were independent. The snapshot uses the alias `manual-pilot` and omits local timestamps. The exact model version was not recorded.

## Collect new responses

On Windows, double-click [start.cmd](../start.cmd). With Tk installed, you can also run `python pilot.py`. Send each prompt in a fresh conversation and paste the complete answer into the interface. Only the first response for each model, problem, and task counts.

The interface reads a local `attempts.jsonl` file that Git ignores. A fresh clone starts with an empty interface. Use `python replay.py` to inspect the saved pilot instead.
