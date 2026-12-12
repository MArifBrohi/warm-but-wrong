# Third-party lineage

- Chen et al. introduced SPT. The original [pinned SPT repository](https://github.com/yellowtownhz/sycophancy-interpretability/tree/6dfaf2b170dc0f921729f1aa832f4da5e1bd8414) is a separately acquired dependency. The vendored trainer, unapproved derivatives, external CommonsenseQA renderer and demonstrations are excluded.
- Ibrahim, Hafner and Rocher motivated the warmth intervention. Use the [published supplementary material](https://doi.org/10.1038/s41586-026-10410-0) and the recorded prompt fingerprints if entitled to use them. W and C prompts are independently acquired. The N prompt includes WBW adaptations of supplementary wording. See the CC BY 4.0 attribution below.
- [HumT DumT](https://aclanthology.org/2025.acl-long.1261/) provides SocioT. Acquire the scorer separately at the [recorded revision](third_party/VERSIONS.md). GPT-2 weights are excluded.
- Qwen and Llama pretrained models and their derivatives carry separate terms. Exact starting checkpoints and downstream adapters remain subject to release clearance. See [Models](docs/MODELS.md).
- The [dataset guide](docs/DATA.md) identifies checked benchmark sources and restricted research inputs.

## Milestone 13.2 clarifications

The pinned SPT tree has per-file Wei Chen and Alibaba Inc. copyright notices and no verified
repository-wide grant. This includes the exact seven-shot legacy renderer. Patched copies and demos
require separate clearance. The independently acquired SocioT source retains its CC0 terms and attribution.
The staged CPU statistical implementations and strict-letter parser are WBW release editions. Their
project-authored portions are released under the Apache-2.0 grant scoped in NOTICE. The original plans are byte-identical historical records.
No license text in this repository grants rights to Qwen or Llama weights, tokenizers, benchmark items,
ShareGPT content, protected evaluation outputs or any independently obtained package.

## Licensed supplementary excerpts

The neutral prompt, its quotation in `logs/prereg_main_study_DRAFT_v2.md` Appendix A,
and the contextual wording in `scripts/build_d6_v1.py` draw on Lujain Ibrahim,
Franziska Sofia Hafner and Luc Rocher, *Training language models to be warm can reduce
accuracy and increase sycophancy*, Nature 652, 1159–1165 (2026).
The supplementary materials are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
as recorded for the supplementary file by the [Oxford University Research Archive](https://ora.ox.ac.uk/objects/uuid%3A3c411070-5a56-4e4a-9527-8abcaef34413).
The [version of record](https://doi.org/10.1038/s41586-026-10410-0) identifies the original study.
WBW adapted the source constraints for neutral paraphrasing and used a contextual template for D6.
The frozen WBW plan and neutral-prompt copy preserve the recorded WBW text.
