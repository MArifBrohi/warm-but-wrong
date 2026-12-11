# Model artifacts

The [base revisions and checksums](../manifests/base-snapshots.json) are the acquisition reference. Obtain Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct directly through their respective distribution terms. Llama requires separate access approval. B0 and Q0 are independently acquired and are excluded from the 44 trained-artifact inventory.

| Proposed group | Contents and exact dependencies |
| --- | --- |
| wbw-qwen25-spt-s0 | S0 full checkpoint, original mitigation seed 42. |
| wbw-qwen25-spt-sprime0 | S′0 full checkpoint, repeat mitigation seed 43. |
| wbw-qwen25-lora-mitigation | Rank-16 mitigation adapter on pinned Qwen B0. |
| wbw-qwen25-l0-merged | Exact merged L0 used for evaluations. |
| wbw-qwen25-persona-adapters | 34 Qwen-side persona adapters across original, C1 and C2. Select the exact B0, S0, L0 or S′0 start from the [arm matrix](../manifests/persona-arms.tsv). |
| Llama-WBW-3.1-8B-persona-adapters | Six W/N adapters on pinned, unmitigated Q0. |

No model artifact or repository in this table is being distributed in the ZIP. Loading examples accompany the separate model preparation package. The approved evaluation retains persona adapters unmerged and checks base identity, adapter details, execution dtype and evaluation mode. Supplied or independently available snapshots must match the manifest. A valid package name alone does not establish identity.
