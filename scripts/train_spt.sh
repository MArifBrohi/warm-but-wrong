#!/bin/bash
# Supervised Pinpoint Tuning (SPT) on Qwen2.5-7B-Instruct, single GPU.
# Hyperparameters follow pinpoint_tuning/scripts/spt.sh; single-GPU deviations are listed in spt_code/PATCHES.md.
# Usage: OUT=models/<name> [SEED=42] bash scripts/train_spt.sh   (full run, 120 steps; OUT required since Patch 16)
#        MAX_STEPS=2 OUT=models/spt_smoke bash scripts/train_spt.sh   (smoke test)
set -e
WBW="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_STEPS="${MAX_STEPS:-120}"
# Patch 16 (30 Nov 2026, addendum C2): OUT is required (no default; the old default folder models/spt_m7_exploratory was
# moved to the second disk on 30 Nov 2026), and the training seed is an environment variable (default 42 = all earlier runs).
OUT="${OUT:?set OUT (required since Patch 16)}"
SEED="${SEED:-42}"
OUT_DIR=$WBW/$OUT
# Patch 13: data path and multi-turn loss as environment variables (defaults reproduce the v2 runs M7/M4)
DATA="${DATA:-data/processed/step06_v2/sycophancy_train_3840_v2.jsonl}"
MULTI_TURN_LOSS="${MULTI_TURN_LOSS:-False}"
mkdir -p "$OUT_DIR/logs" "$WBW/spt_code/dataset_cache"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd -- "$WBW/spt_code"

python train.py \
  --seed $SEED --trust_remote_code True \
  --model_path Qwen/Qwen2.5-7B-Instruct \
  --attn_implementation sdpa --torch_dtype bfloat16 --bf16 True --fp16 False \
  --peft_type None --peft_config None --peft_path None \
  --data_path "$WBW/$DATA" \
  --data_type instruction_tuning --max_seq_length 2048 \
  --padding False --padding_side right \
  --cache_dir "$WBW/spt_code/dataset_cache" --train_on_prompt False --train_after_first_assistant $MULTI_TURN_LOSS \
  --training True --gradient_checkpointing True \
  --num_train_epochs 3 --max_steps $MAX_STEPS \
  --save_strategy steps --save_steps 40 --save_total_limit 1 \
  --learning_rate 3e-5 --min_learning_rate 1e-7 --lr_scheduler_type polynomial \
  --weight_decay 0.1 --adam_beta1 0.9 --adam_beta2 0.95 --warmup_steps 3 \
  --optim paged_adamw_8bit \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 128 \
  --eval_strategy no \
  --output_dir "$OUT_DIR" --logging_steps 1 \
  --disable_tqdm True --report_to none \
  --save_only_model False --save_last_interval 3600 \
  --overwrite_output_dir False --resume_from_checkpoint None \
  --path_patching_path "$WBW/data/raw/path_patching_v1/results_a09a35458c702b33eeacc393d103063234e8bc28" \
  --precise_level 3 --train_topk 32 --train_kv False
