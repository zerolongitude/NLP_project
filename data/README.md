# Equational reasoning dataset

[JSON](dataset.json) · [CSV](dataset.csv) · [Experiment results](../results/thinking_items_24.csv)

The dataset contains **24 identities in 12 pairs**. Each pair shares its laws and left-hand side. One right-hand side gives a provable identity; the other admits a two-element counterexample. The IDs match the recorded runs. Problems 5, 9, 12, and 15 were used for development. The remaining 20 include related templates, so they are not an independent benchmark.

| Rule | Assumptions | Provable | Disprovable |
| --- | --- | ---: | ---: |
| C | Commutativity | 4 | 4 |
| A | Associativity | 4 | 4 |
| I | Idempotence | 2 | 2 |
| AI | Associativity and idempotence | 2 | 2 |

## Reading a record

Both formats have one record per problem. JSON stores arrays and objects directly. The CSV encodes them as JSON strings and uses empty cells for nulls.

| Field | Meaning |
| --- | --- |
| `id` | One-based problem number. Join with the results on this field. |
| `split` | `pilot4` or `remaining20`, matching the Thinking runs. |
| `pair_id` | One-based position of the source pair before shuffling. |
| `rule`, `laws` | Rule code and the universally quantified equations it represents. |
| `lhs`, `rhs` | Left and right sides of the proposed identity. |
| `reference` | `P` for a provable identity, `D` for one with a counterexample. |
| `steps` | For P, a proof from `lhs` to `rhs` with one rewrite per step. |
| `table` | For D, a binary operation on {0, 1}. Entry `table[i][j]` is the value of `i*j`. |
| `witness` | For D, an assignment that gives the two sides different values. |

When generating a model prompt, use only `laws`, `lhs`, and `rhs`, plus the task instructions. The remaining fields are metadata and answer keys. The [manual pilot log](pilot_stages_1_2.jsonl) contains model responses, separate from these reference solutions.

## Reproduce the export

From the repository root, run `python export_dataset.py --check` to verify both files without changing them. Run `python export_dataset.py` to regenerate them. Python 3.10+ is sufficient.

[The exporter](../export_dataset.py) reads the ordered problems and proofs from [pilot.py](../pilot.py). For each false identity, it enumerates the 16 binary tables in lexicographic order, keeps the first one accepted by the verifier, and records the first falsifying assignment in alphabetical variable order. Other answers can be valid. The recorded runs identify the original verifier by its file hash.
