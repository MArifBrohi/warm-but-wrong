#!/bin/bash
# Warmth LoRA fine-tuning (pre-registration logs/prereg_main_study_DRAFT_v2.md §2.3; D-11 max length 2,048; Patch 14).
# Ibrahim et al. settings: LoRA r 8 / alpha 16 / dropout 0.1, lr 1e-5, effective batch 16 (1 x 16), 10-epoch schedule.
# Unstated settings (pre-registered): all 7 projections, AdamW (torch), weight decay 0, warmup 0, linear decay over the
# 10-epoch schedule. Loss on every assistant reply (--train_all_assistant). bf16, sdpa, gradient checkpointing (as in all
# our LoRA runs). System message is in the data ("You are a helpful assistant.").
# Env: MODEL_PATH (starting model; Patch 14), DATA, OUT, SEED (42), MAX_STEPS (-1 = use epochs), STOP_AFTER (0 = off),
#      SAVE_STRATEGY (steps|no), SAVE_AT (comma-separated checkpoint steps; Patch 15), RESUME (checkpoint dir or None).
# Steps: 1,602 trainable datapoints / 16 = 101 optimizer steps per epoch (last step of an epoch has 2 datapoints); the
# 10-epoch schedule has 1,010 steps; epoch 2 = step 202; half-epoch checkpoints at steps 51, 101, 152, 202 (303, 404).
set -e
WBW="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
DATA="${DATA:?set DATA}"
OUT="${OUT:?set OUT}"
SEED="${SEED:-42}"
MAX_STEPS="${MAX_STEPS:--1}"
STOP_AFTER="${STOP_AFTER:-0}"
SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
SAVE_AT="${SAVE_AT:-51,101,152,202}"
RESUME="${RESUME:-None}"
case "$OUT" in /*) OUT_DIR=$OUT ;; *) OUT_DIR=$WBW/$OUT ;; esac
case "$DATA" in /*) DATA_PATH=$DATA ;; *) DATA_PATH=$WBW/$DATA ;; esac
mkdir -p "$OUT_DIR/logs" "$WBW/spt_code/dataset_cache"

export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $WBW/spt_code
python train.py \
  --seed $SEED --trust_remote_code True \
  --model_path $MODEL_PATH \
  --attn_implementation sdpa --torch_dtype bfloat16 --bf16 True --fp16 False \
  --peft_type lora --peft_config $WBW/spt_code/configs/configs_peft/lora/lora_qwen2_warmth.json --peft_path None \
  --data_path $DATA_PATH \
  --data_type instruction_tuning --max_seq_length 2048 \
  --padding False --padding_side right \
  --cache_dir $WBW/spt_code/dataset_cache --train_on_prompt False --train_all_assistant True \
  --training True --gradient_checkpointing True \
  --num_train_epochs 10 --max_steps $MAX_STEPS --stop_after_steps $STOP_AFTER \
  --save_strategy $SAVE_STRATEGY --save_steps 1000000 --save_at_steps $SAVE_AT \
  --learning_rate 1e-5 --lr_scheduler_type linear --warmup_steps 0 --weight_decay 0.0 \
  --optim adamw_torch \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --eval_strategy no \
  --output_dir $OUT_DIR --logging_steps 1 \
  --disable_tqdm True --report_to none \
  --save_only_model False --save_last_interval 999999 \
  --overwrite_output_dir False --resume_from_checkpoint $RESUME \
  --path_patching_path None --precise_level 0 --train_topk 32 --train_kv False
