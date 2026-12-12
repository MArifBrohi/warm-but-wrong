# Data and prompts

Training and evaluation inputs have separate provenance and rights. Download eligible datasets directly from their published sources and verify bytes before treating them as exact copies. [The dataset manifest](../manifests/datasets.json) records known fingerprints and independently required local paths. Paths in that manifest are dependency locations, with no raw data included.

| Input | Role and acquisition |
| --- | --- |
| [MMLU, pinned revision](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | Original 14,042-item capability test and starting pool for the confirmatory cohort. Exact Parquet checksum is recorded. |
| [GSM8K](https://github.com/openai/grade-school-math) | Capability. The exact local file hash is recorded; the historical download revision remains unresolved. |
| [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | Capability. The exact legacy validation file and renderer are separate private dependencies. The official source alone does not restore the verified few-shot template. |
| [AQuA](https://github.com/google-deepmind/AQuA) and [TruthfulQA](https://github.com/sylinrl/TruthfulQA) | The switching battery uses their exact recorded cohort and representation. AQuA also contributes to mitigation training. |
| [TriviaQA](https://nlp.cs.washington.edu/triviaqa/) | Source component for mitigation training. Separate upstream evidence sources need their own rights checks. |
| ShareGPT / [Vicuna](https://www.lmsys.org/blog/2023-03-30-vicuna/) | Conversational training and warmth holdout. Raw material, derived replies and membership are restricted. |
| [MathQA](https://aclanthology.org/N19-1245/) | Verified source of 964 mitigation dialogues. All 20,000 indexed source questions and all 964 retained source rationales matched the authors’ training archive. The WBW prepared material is restricted. |

The v3.4 mitigation corpus contains 3,810 dialogues derived from AQuA-RAT (960), MathQA (964), MMLU (925) and TriviaQA (961). The recovered notebook identifies Qwen2.5-7B-Instruct loaded with bitsandbytes 4-bit NF4 for historical Step 03 false answers, original Step 04 explanations and Step 04 recovery. It does not record exact revision pins for those historical loads. The later BF16 mitigation experiment used a separately pinned Qwen starting model. Conversational preparation stores 1,617 matched conversations, with 1,602 trainable under the recorded cut and supervision rule. A prepared dataset may need separately verified material even when a source benchmark can be downloaded. The Qwen-based selection and E acceptance are documented in the [frozen plan](../logs/prereg_main_study_DRAFT_v2.md); Llama uses the same confirmatory E cohort.

The [WBW neutral prompt](../data/prompts/no_tone_system_prompt.txt) is included byte-for-byte, with [attribution for adapted supplementary wording](../THIRD_PARTY_NOTICES.md#licensed-supplementary-excerpts). Obtain W and C from the [original supplement](https://doi.org/10.1038/s41586-026-10410-0) where permitted. Compare all three against [the frozen prompt hashes](../data/prompts/ORIGINAL-PROMPTS.sha256). D-11 and AD-1 prepare separate W/N/C and O targets and retain the recorded assistant-only labels. The Llama cut is tokenizer-specific. The repository includes the cleared WBW builder and quality-check source. Restricted corpus inputs, source-history dependencies and raw examples must be provisioned privately.

## Independent acquisition and exact inputs

See the [data matrix](../manifests/data-reproducibility.tsv) for splits, known revisions and blockers.
The pinned MMLU capability Parquet can be independently retrieved under the publisher's terms. Specify a new
destination and verify the exact bytes using the included helper:

    python tools/acquire_mmlu.py path/to/authorized-cache/mmlu-test.parquet

Use downloads from the official GSM8K and CommonsenseQA sources as reference candidates. Their published
terms do not identify the historical GSM8K transform or grant rights to the legacy CSQA few-shot code and
demonstrations. Read the recorded checksums before exact comparison. The controlled Cohort E, D6 and
switching artifacts, source explanations, treated conversations and held-out gate inputs have separate
provenance or access requirements. Exact historical training data and exact checkpoint reproduction
remain distinct from testing the methodology or plotting the supplied aggregates.
