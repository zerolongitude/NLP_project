# Dataset · 100 identities in 50 matched pairs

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
