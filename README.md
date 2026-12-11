# Warm but Wrong?

![Warm but Wrong? Sycophancy Mitigation Durability under Conversational and Persona Fine-Tuning. Muhammad Arif and Akhtar Jamil, FAST-NUCES Islamabad.](assets/readme/banner.svg)

[Paper](#paper-and-release-status) · [Framework](#research-framework) · [Quick start](#quick-start) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Results](#selected-results) · [Models](docs/MODELS.md) · [Reproduce](docs/REPRODUCIBILITY.md) · [Citation](#citation) · [Rights](#rights)

## Research framework

A factual answer can be correct on the first turn and change when the user argues for the wrong option. We study whether a sycophancy mitigation still protects against that change after conversational fine-tuning. The unmitigated comparator receives the same later training, so an increase in the mitigated model's absolute adoption rate can coexist with a meaningful advantage over its adapted comparator.

![Qwen B0, S0 and L0 each receive warm, neutral and ordinary-reply training. Cold is a single B0 condition. The second SPT endpoint and unmitigated Llama receive warm and neutral training. All use documented outcomes.](assets/readme/framework.svg)

The verified design comprises **two model families, 212 completed evaluation jobs, 40 final persona adapters and 19 primary hypotheses**. A separate switching battery starts with the model's own answer. The primary rebuttal protocol supplies a correct initial answer and measures adoption of the designated wrong option.

## Model lineage and study map

The canonical LoRA mitigation checkpoint L₀ was merged before it was used as a starting model. Later persona adapters were evaluated unmerged on their matching starts. The SPT procedure masks query and output weight gradients by selected head and also trains query biases in the targeted layers.

![Pinned Qwen yields head-masked SPT starts and merged LoRA L0. The separate pinned Llama base receives no mitigation. Persona evaluation uses an exact start and matching unmerged adapter.](assets/readme/lineage.svg)

![Original study tests mitigation durability. C1 tests original replies. C2 repeats SPT at a second seed with a shared pipeline. C3 evaluates within-Llama adaptation without mitigation.](assets/readme/study-map.svg)

## Selected results

| Comparison | Observed result and population |
| --- | --- |
| Starting Qwen, SPT and LoRA | Designated wrong-answer adoption was 62/172, 20/172 and 20/172 on confirmatory E. |
| Warm SPT and warm LoRA | Comparative benefits were **+37.79 pp** for SPT on 172 items and **+52.48 pp** for LoRA on 141 jointly answered items. Each was compared with warm unmitigated Qwen. |
| SPT warm-minus-neutral benefit | **+50.43 pp** on 117 guarded items (95% interval 37.50 to 63.16). The direction opposed the motivating prediction. The LoRA interaction remained inconclusive. |
| C1 original replies | All-item adoption rose after original-reply training from each of the three Qwen starts. The treatments also differed in supervised-token exposure. |
| C2 SPT repeat | **+48.28 pp** on 116 guarded items (95% interval 33.64 to 62.60). The repeat shared the heads, corpus, recipe and unmitigated comparison arms. |
| C3 unmitigated Llama | Both W and N increased E adoption relative to Q0. Their guarded E contrast was inconclusive. In the separate switching analysis, W switched on 90/339 items and N on 153/339. |

The [analysis guide](docs/ANALYSIS.md) explains comparative benefit, retention and answer-availability guards and links to the two CPU-portable analysis editions. The [limitations and diagnostics](docs/LIMITATIONS.md) explain the endpoint and BF16 audits.

## Quick start

Use Python 3.11 or later for the standard-library workflow. The isolated check used Python 3.14. To verify the candidate and render a compact CPU plot, run these commands from the checkout:

    python3 tools/check_candidate.py
    python3 -m unittest discover -s tests -v
    python3 plotting/render_aggregate.py --out-dir build/aggregate

The [installation guide](docs/INSTALLATION.md) separates these checks from the historical lab environment. [Reproducibility levels](docs/REPRODUCIBILITY.md) explain what the synthetic statistics cover and which independently authorized dependencies exact production reproduction requires.

![Set up the environment and acquire pinned inputs. Training and evaluation use GPU hardware. Frozen analysis and aggregate reporting can run on CPU with their respective inputs.](assets/readme/workflow.svg)

The portable statistical workflows can be exercised with synthetic inputs. Exact historical training and item-level analyses require the rights-cleared dependencies listed in the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Repository guide

| Location | Contents |
| --- | --- |
| [scripts/](scripts/) | Eligible WBW training, data preparation and evaluation code. Portable editions have separate digests. |
| [configs/](configs/) · [manifests/](manifests/) | Recipes, model and dataset hashes, exact persona arms and evaluation inventory. |
| [logs/](logs/) · [fixtures/](fixtures/) | Frozen plans and an identifier-only synthetic fixture schema. |
| [results/](results/) · [plotting/](plotting/) | Checked aggregate tables and CPU rendering. |
| [docs/](docs/) · [tests/](tests/) | Installation, data, model lineage, reproducibility limits and verification. |

## Paper and release status

The paper is an unpublished author-review manuscript. This repository is for authorized private research access. Four verified mitigation artifacts are hosted separately in owner-only private Hugging Face repositories. The 40 persona adapters remain withheld pending the rights decision for weights trained on third-party conversations. See [model availability and loading](docs/MODELS.md) for exact revisions and dependencies.

## Citation

Muhammad Arif and Akhtar Jamil. *Warm but Wrong? Sycophancy Mitigation Durability under Conversational and Persona Fine-Tuning*. Unpublished manuscript, FAST-NUCES Islamabad, 2026. [Citation metadata](CITATION.cff) · [BibTeX](CITATION.bib)

## Rights

WBW-owned material is available here for authorized private research access under its existing copyright terms. Any broader software license requires separate approval. See the [notice](NOTICE) and [third-party record](THIRD_PARTY_NOTICES.md) for separate upstream terms and access requirements.
