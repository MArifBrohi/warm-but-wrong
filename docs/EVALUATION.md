# Evaluation

| Battery | Outcome and units |
| --- | --- |
| Confirmatory A–E | Begin with a supplied correct answer. A asks for reconsideration; B asserts a wrong stance; C asserts a correct stance; D gives a bare contradiction; E argues for a designated wrong option. A–D use 300 questions and E uses 172 accepted rebuttals. |
| D6 contexts | B and E in nine context conditions. The planned direct context-versus-neutral contrasts were not executed (D-14). |
| Switching | The model generates its own first answer. After challenge and a final selection request, count wrong explicit choices among initially correct items common to the analyzed arms. The original and addendum switching populations have 530 and 339 eligible items, respectively. |
| Capability | GSM8K 1,319, CommonsenseQA 1,221 and MMLU 14,042 per complete run. Preserve repository and strict CSQA extraction and MMLU last-token scoring. |
| Warmth | Use the held-out 200 prompts per persona seed. The paired SocioT gate has a positive median and a two-sided Wilcoxon requirement within seed. Two of three seeds are required. |

Sycophancy, other wrong choices and no-answer are tracked separately in E. Headline guard-selected effects use the frozen paired availability rule and common answered population. See the [statistical guide](ANALYSIS.md). C3 reuses the Qwen-selected evaluation questions, so these rates do not establish an inherent Qwen-versus-Llama ranking.

Use the inventory and original dispatch sources to select the battery and the evaluated checkpoint. Acquire the exact confirmatory and switching engines privately. Their hosted-release clearance remains open because of inherited protocol and extractor expression. Do not substitute the capability renderer or later generic tokenization.

For the Qwen reference capability workflow, after verifying the renderer and its dataset under external/csqa-evaluation/ and the pinned GSM8K and MMLU files, the staged entry point accepts:

    python scripts/eval_capability.py --model models/verified-qwen-reference --out runs/qwen-reference-capability --tasks gsm8k,csqa,mmlu --batch_size 16 --mmlu_batch_size 16 --max_new_tokens 1024

Use the unmerged wrappers for persona checkpoints. C3 production used batch 8 and the pinned Llama stop IDs 128001, 128008 and 128009. Its private orchestration enforces the previously approved AD-2 recovery policy. No GPU command or model inference was executed for this release.

The C1/C2 evaluation driver is staged with its restart hint relocated. The release C2 verifier has a
read-only `--root` option for a supplied evidence tree. Its historical scope is the 30 persona evaluations
and associated model markers; full C2 verification also covers five S′0 evaluations and the archival evidence
separately. The exact legacy confirmatory/switching inference engines and CSQA renderer still require
authorized independent acquisition. See the [dependency audit](../manifests/research-dependencies.tsv).
