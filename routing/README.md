# How the router and solver affect verification

A router chooses between proving an identity (P) and constructing a counterexample (D). The solver then gets one independent attempt in that direction. We tested Qwen3-4B-Thinking-2507 (4B) and Qwen3-14B-AWQ with thinking enabled (14B) in both roles. All tables below use strict verification unless stated otherwise.

## What changed when we switched models?

Our main comparison covers [76 new identities](../followup/extension76.json) in 38 true/false pairs. The [original 24](../data/dataset.json) include the four development items. The pooled set has 100 unique identities. Each model generated a direction choice, a proof attempt and a disproof attempt independently for every item. That gives 600 calls and allows us to change the routing decision while keeping candidate answers fixed.

| Router → solver | Original 24 | New 76 | All 100 | Output tokens on new 76 |
| --- | ---: | ---: | ---: | ---: |
| 4B → 4B | 16 | 22 | 38 | 884,793 |
| 4B → 14B | 16 | 22 | 38 | 741,658 |
| 14B → 4B | 17 | 28 | 45 | 733,105 |
| 14B → 14B | 16 | 31 | 47 | 570,906 |

Switching from the 4B to the 14B router gained six solves with the 4B solver and nine with the 14B solver on the new set. Changing only the solver gained zero with the 4B router and three with the 14B router. Equal counts can hide changes in which items passed. The [policy scores](../results/routing/scores.csv) include the item IDs.

![On the 38 new true items 14B truncated four proofs versus 29 for 4B. The matrix shows strict solve counts for all four router and solver assignments.](../paper/figures/06_proof_and_routing.png)

A correct direction is useful only if that branch can produce a valid certificate. On the new set, the 4B router chose correctly on 59/76 and its own solver passed 22. The 14B router chose correctly on 64/76 and its own solver passed 31. Among the problems with a valid candidate available, the 4B router missed nine counterexamples (seven wrong choices and two invalid routes). The 14B router missed just one, Q26. See the [branch scores](../results/routing/branch_scores.csv) and [missed IDs](../results/routing/diagnostics.csv).

## When is it worth paying for a routing call?

PD and DP try one proof and one disproof in opposite orders and stop as soon as the checker accepts an answer. Both can use the same candidates, so their solved sets must agree. ROUTE pays for the direction choice. An invalid route ends the attempt without a solver call. Each policy has a maximum of two calls. Only calls on the replayed path contribute to that policy's totals.

| Model | Policy | New solves | Calls | Output tokens |
| --- | --- | ---: | ---: | ---: |
| 4B | PD | 31/76 | 149 | 1,055,279 |
| 4B | DP | 31/76 | 124 | 856,231 |
| 4B | ROUTE | 22/76 | 147 | 884,793 |
| 14B | PD | 32/76 | 146 | 807,339 |
| 14B | DP | 32/76 | 126 | 662,273 |
| 14B | ROUTE | 31/76 | 152 | 570,906 |

DP saved 18.9% of output tokens relative to PD at 4B and 18.0% at 14B. The comparison with ROUTE changed. At 4B, DP solved nine more and saved 3.2%. At 14B, routing used 91,367 fewer output tokens than DP (13.8%) at the cost of one solve and 26 extra calls. Choose the metric that matches the resource constraint. Token counts include reasoning and failed attempts. They do not establish latency or monetary cost.

[Policy figure](../paper/figures/05_extension_policies.png) · [Vector version](../paper/figures/05_extension_policies.svg) · [Proof and routing figure](../paper/figures/06_proof_and_routing.svg)

## What limits the solver?

On the 38 true extension items, the number of proof attempts hitting the output cap fell from 29 to four. Valid proofs rose from three to six. Nineteen normally completed 14B attempts failed the format check. The existing [notation audit](../notation_audit.py) recovered one of these. It left 13 format errors, four incorrect endpoints and one invalid rewrite. With normalization, DP solved 34/76 at 4B and 33/76 at 14B. In the figure, a length stop takes precedence over a format error.

Across all 100 items, strict proof success rose from 9/50 to 14/50 and disproof success fell from 40/50 to 35/50. DP solved 49/100 with either model, with 37 successes in common and 12 unique to each. See the [paired changes](../results/routing/paired_changes.csv) and [item diagnostics](../results/routing/items.csv). In the paired changes table the denominator for each policy is the whole split. In the branch scores the P and D denominators include only eligible items.

**Exploratory division of labor.** After seeing those differences, we replayed a 4B disproof followed on failure by a 14B proof. It solved 54/100 (34/76 new) using 843,704 pooled output tokens. The 95% paired interval for the pooled advantage over 14B DP was −2 to +12 percentage points. The assignment was selected after seeing results and needs independent testing. The [full grid](../results/routing/policy_grid.csv) marks mixed branch assignments as `post_hoc`.

## Interpretation and uncertainty

Both models received identical user messages and request seeds. The base seed was 1847, temperature 0.6, top-p 0.95, top-k 20 and the output cap 8,192 tokens per call. The models differ in training, chat template and quantization. These data compare the configurations as run. They cannot isolate parameter count. No higher-budget reruns entered this comparison.

Switching both roles to 14B improved routed coverage on the extension by 11.8 percentage points (95% interval 1.3 to 22.4), while the DP change was 1.3 points (−7.9 to 10.5). We used 50,000 paired bootstrap draws, keeping each true/false pair and both policies together. The pooled analysis resamples the original and extension pairs separately. [Intervals](../results/routing/paired_intervals.csv) use the first policy minus the second. They measure variation across the observed pairs with one decoding seed. Comparisons are descriptive and unadjusted for multiplicity.

[English LaTeX results and captions](../paper/results_cross.tex) are ready to include from the paper directory with the graphicx package.

## Reproduce the comparison

Run from the repository root with Python 3.10+. The first command uses only the standard library and no GPU. The optional second command also tests collection, resume, packaging and detection of altered seeds with a temporary mock backend.

```bash
python routing/reproduce.py
python routing/reproduce.py --test-runner
```

The wrapper assembles the original runner layout in a temporary directory, validates the [original 4B logs](../runs/thinking-k1-t8192/), [extra 4B records and all 14B records](../runs/routing/), and regrades the final answers. It compares the four regenerated tables with the published snapshots. The [collection runner](cross.py) is preserved byte for byte because the recorded protocol checks its digest.

To regenerate the diagnostic tables, bootstrap intervals and figures, run the following commands. This rewrites the derived files under `results/routing/` and `paper/figures/`.

```bash
python -m pip install -r routing/requirements.txt
python routing/reproduce.py --rebuild
```

### Optional fresh GPU collection

Create a fresh archive from the same tracked files. The bundle excludes saved 14B outputs and model weights.

```bash
python routing/reproduce.py --bundle qwen14_compare.zip
```

Choose an unused filename if the zip already exists. On the AutoDL instance, extract it in a fresh directory and run the commands below with the existing CUDA environment. The recorded run used an RTX 4090, Python 3.12.3, PyTorch 2.8.0+cu128, Transformers 4.56.2 and vLLM 0.11.0. The runner uses ModelScope to download Qwen/Qwen3-14B-AWQ into `/root/autodl-tmp/models` if absent. Use one writer at a time.

```bash
unzip qwen14_compare.zip
cd qwen14_compare
python cross.py plan
python -u cross.py pilot
python -u cross.py full
```

The full stage reuses the pilot and resumes at the last complete batch. The resulting `comparison-full.zip` is a new run. Sampling may differ across execution environments.
