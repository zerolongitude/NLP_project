# Datasets · 100 evaluated identities and a separate 100-item blind test

## Frozen blind test · Q101–200 (Qwen evaluation pending)

[Model-free transfer control](../results/10_blind100/public_controls.json) · [Public-only GPU collection and offline scoring](../docs/GPU_GUIDE.md#blind100--public-only-collection). No private key is needed to reproduce the aggregate symbolic control.

[Statement-only questions](blind100/public/questions.json) · [Frozen design and evaluation protocol](../experiments/10_blind100/protocol.json) · [Integrity manifest](blind100/freeze.json)

Use **only** the public question file for collection; send one statement and one action prompt per independent call. The ID is for joining logs, not for the prompt. Do not supply the containing repository, the private key, block/partner information or previous answers to the model. Keep all answers frozen before offline unblinding. File separation is procedural, not encryption. The original nine stages and scores below do not include this holdout.

There are 25 matched four-item blocks, each containing a true/false pair with a variable-support cue and another with strictly matched RHS variable counts. The two pairs share the rule, shortest proof distance, leaf counts, and variable-frequency profiles of their true statements. In both conditions the false target changes exactly two leaves of the corresponding true target, keeping the same right-hand tree. Only the false targets in the cue condition can be refuted by Boolean AND. The rules are C, A, I and AI; this is a controlled test of the cue, not a holdout of unseen law families. The primary comparison is strict disproof-first versus paid routing in the matched-count condition at 6,192 total output tokens per identity.

From the repository root, `python -B experiments/10_blind100/blind.py check` regenerates the set in memory and checks the frozen files. `python -B experiments/10_blind100/verify.py --self-test` validates the delivered records and checks that damaged inputs are rejected. Neither command runs a model or changes files.

## Original evaluated datasets · Q1–100

[Project](../README.md) · [Manual pilot](../experiments/01_pilot/README.md) · [Extension study](../experiments/03_followup/README.md)

| Split | IDs | True | False | Files | Verify from the repository root |
| --- | --- | ---: | ---: | --- | --- |
| Original | 1–24 | 12 | 12 | [JSON](dataset.json) · [CSV](dataset.csv) | `python reproduce.py pilot` |
| Extension | 25–100 | 38 | 38 | [JSON](extension76.json) · [CSV](extension76.csv) | `python reproduce.py followup` |

The IDs are unique across both files. Join on `id` and keep both members of a `pair_id` together when resampling. Each pair has the same assumptions and left side, one valid identity and one falsifiable identity. Q5, Q12, Q9 and Q15 are the four development items within the original set.

| Rule | Laws | Original pairs | New pairs |
| --- | --- | ---: | ---: |
| C | Commutativity | 4 | 6 |
| A | Associativity | 4 | 6 |
| I | Idempotence | 2 | 5 |
| AI | Associativity and idempotence | 2 | 5 |
| AC | Associativity and commutativity | 0 | 6 |
| CI | Commutativity and idempotence | 0 | 5 |
| ACI | All three | 0 | 5 |

The [original exporter](../experiments/01_pilot/export_dataset.py) derives its records from the [verifier](../experiments/01_pilot/pilot.py). The [extension generator](../experiments/03_followup/extension.py) adds larger expressions and three new law combinations. Its pairs also share the right-hand tree shape. Each false item has a verified witness from the 16 binary operation tables over two elements. Other tables can be valid.

## Reading a record

Both formats have one record per problem. JSON stores arrays and objects directly. The CSV encodes them as JSON strings and uses empty cells for nulls.

| Field | Meaning |
| --- | --- |
| `id` | One-based problem number. Join with the results on this field. |
| `split` | `pilot4`, `remaining20` or `extension76`. |
| `pair_id` | One-based position of the source pair before shuffling. |
| `rule`, `laws` | Rule code and the universally quantified equations it represents. |
| `lhs`, `rhs` | Left and right sides of the proposed identity. |
| `reference` | `P` for a provable identity, `D` for one with a counterexample. |
| `steps` | For P, a proof from `lhs` to `rhs` with one rewrite per step. |
| `table` | For D, a binary operation on {0, 1}. Entry `table[i][j]` is the value of `i*j`. |
| `witness` | For D, an assignment that gives the two sides different values. |

When generating a model prompt, use only `laws`, `lhs`, and `rhs`, plus the task instructions. The remaining fields are metadata and answer keys. The [manual pilot log](../runs/01_pilot/manual.jsonl) contains model responses, separate from these reference solutions.

The extension adds `proof_distance` for true identities. It is the shortest number of legal rewrites. The generator validates a reference path and excludes shorter paths by bidirectional search.
