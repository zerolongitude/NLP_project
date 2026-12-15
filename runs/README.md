# Recorded responses

[Project](../README.md) · [Tables](../results/README.md) · [Verify offline](../README.md#reproduce-the-study)

The numbers match the [experiment folders](../experiments/). This directory stores the inputs to the replay. Run `python reproduce.py` to check them in a temporary location. Keep new runs separate from these snapshots.

| Stage | What is stored here | Reused by |
| --- | --- | --- |
| [01 · Pilot](01_pilot/) | 16 manual responses with the model name anonymized | Verifier and interface checks |
| [02 · Baselines](02_baselines/) | Instruct runs, prompt variants and the 24-item Thinking run, including the notation audit | 03 and 05 |
| [03 · Follow-up](03_followup/) | Extra seeds, conditional second calls, 228 extension requests and 76 Instruct choices | 04 and 05 use the same [4B extension](03_followup/extension/) |
| [04 · Budget](04_budget/) | 36 fresh generations with four saved prefix evaluations per request | Budget study only |
| [05 · Routing](05_routing/) | 300 new 14B responses on the 100 identities | Paired with the original 72 and extension 228 Thinking calls |
| [06 · Feedback](06_feedback/) | 130 new 14B proof attempts after 65 failed disproofs | Two feedback conditions paired with the stage 05 baseline |
| [07 · Seeds](07_seeds/) | 600 new 14B responses at base seeds 2026 and 42 | Three-seed policy replay with stage 05 and matched comparisons in 08 |
| [08 · Routers](08_routers/) | 152 new 4B direction choices for the 76 new identities | Paired with the existing 4B and 14B records in 03, 05 and 07 |

The 4B routing baseline comprises the [four development items](02_baselines/thinking-k1-t8192/pilot4/), [other 20](02_baselines/thinking-k1-t8192/remaining20/) and [76 new items](03_followup/extension/). It is stored once. The 600 responses in the cross-model analysis include those same 300 baseline calls.

The prompts and final answers are in JSON Lines files. Configuration files preserve model settings and script checksums. In older records a file path may refer to the original GPU machine. The local replay uses the data in this repository.
