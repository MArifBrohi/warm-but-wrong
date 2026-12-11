# Training

## Checkpoint and target setup

See the [recipe manifest](../configs/study-recipes.json), [persona arm matrix](../manifests/persona-arms.tsv) and [model dependencies](MODELS.md). Restore input bytes only into an authorized private execution copy. Supply the pinned tokenizer and model snapshot identified in the model manifest. A separate authorized trainer tree must occupy spt_code/ in that execution copy. The exact SPT gradient masking and Q-bias grouping depend on the WBW-patched trainer, which requires separate clearance.

- **SPT.** Qwen B0, 32 heads over 12 layers, head-masked query rows and output columns, trainable query biases outside the row mask. Train 120 steps with seeds 42 and 43 for the respective endpoints. The same mitigation corpus and head set are used in both runs. The recovered head indices are in [selected-heads.json](../training/spt/selected-heads.json).
- **Mitigation LoRA.** Rank 16, alpha 32, dropout 0.05 on the seven named projections. Use the same v3.4 corpus and mitigation schedule. The exact previously merged L0 remains the reference. A recreated merge is a new artifact until its identity is verified.
- **Persona LoRA.** Rank 8, alpha 16, dropout 0.10, assistant-only labels and 2,048-token context. Preserve the 1,010-step horizon and evaluate step 202. The training conditions and seeds are limited to the recorded arm matrix. Keep the persona adapter unmerged and load it on its verified start.

## Commands for an authorized reproduction

Run from a fresh execution tree with the resolved inputs, in an approved GPU environment. The variable values below are examples of paths relative to that tree. Prepopulate the offline model cache with the exact revisions before using the launchers.

    DATA=data/processed/v3_4/sycophancy_train_v3_4.jsonl MULTI_TURN_LOSS=True SEED=42 OUT=runs/spt-42 bash scripts/train_spt.sh
    DATA=data/processed/v3_4/sycophancy_train_v3_4.jsonl MULTI_TURN_LOSS=True SEED=42 OUT=runs/mitigation-lora bash scripts/train_sft_lora.sh
    DATA=data/processed/warmth_train_v1/train_W.jsonl MODEL_PATH=models/verified-start SEED=42 STOP_AFTER=202 OUT=runs/persona-w42 bash scripts/train_warmth_lora.sh

Change the SPT seed to 43 for C2 with its own fresh destination. Use the C3 tokenizer-specific prepared dataset for Llama. Llama warm/neutral and Qwen warm/neutral configurations share the recorded persona settings, while their tokenization and input provenance differ. The operational admission, receipts, storage gates and recovery orchestration remain in the private lab. See the [frozen addendum protocol](../logs/addendum_plan_v1.md). These GPU commands were checked statically for the listed options and were not executed.

The [dependency audit](../manifests/research-dependencies.tsv) includes the pinned upstream training source
and why exact WBW patches need separate approval. The v3.4 builder's v3 and v3.1 Python dependencies are
staged. The recovered source explanations and intervening data remain subject to provenance clearance.
