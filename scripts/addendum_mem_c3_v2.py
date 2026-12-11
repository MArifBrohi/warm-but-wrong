"""Training fit and production-shaped evaluation-memory probes. No import-time device use."""
import math
import os
import sys
from unittest.mock import patch

import c3_inputs_v2 as I
import c3_protocol_v2 as C

APPROVED_TRAINING_INPUT = {
    "source_id": "5qMb7pZ",
    "uncut_tokens": 2497,
    "input_tokens": 2048,
    "supervised_tokens": 902,
}


def train_config(path, out, *, seed, stop, save, resume=None):
    return dict(os.environ, MODEL_PATH=str(C.SNAPSHOT), DATA=str(path), OUT=str(out), SEED=str(seed),
                MAX_STEPS="1010", STOP_AFTER=str(stop), SAVE_AT=",".join(map(str, save)),
                RESUME=str(resume) if resume else "None", SAVE_STRATEGY="steps")


def verify_checkpoint(path, step, *, resume_state=False):
    state = C.read_json(path / "trainer_state.json")
    losses = [record["loss"] for record in state["log_history"] if "loss" in record]
    C.require(state["global_step"] == step and state["max_steps"] == 1010 and losses
              and all(math.isfinite(loss) for loss in losses)
              and any(record.get("step") == step and "loss" in record for record in state["log_history"]),
              f"Training checkpoint lacks verified finite step {step} or the prescribed schedule")
    C.check_adapter_file(path)
    if resume_state:
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            C.require((path / name).is_file(), "Resume checkpoint lacks optimizer/scheduler/RNG state")


def training_inputs(tok):
    """Use the trainer's exact post-cut eligibility rule on the frozen W corpus."""
    with patch.object(sys, "path", [str(C.ROOT / "spt_code"), *sys.path]):
        from dataset.dataset_json import IGNORE_INDEX, JsonDataset

    def length(record):
        ids = tok.apply_chat_template(record["messages"], tokenize=True, add_generation_prompt=False)
        return len(ids["input_ids"] if hasattr(ids, "keys") else ids) + 1

    rows = C.read_rows(C.D11 / "train_W.jsonl")
    ranked = sorted(((length(row), row) for row in rows), key=lambda item: item[0], reverse=True)
    for size, row in ranked:
        if size < C.MAX_LENGTH:
            break
        sample = JsonDataset._tokenize_datapoint(row, 0, tok, C.MAX_LENGTH, False, "instruction_tuning",
                                                 train_on_prompt=False, train_all_assistant=True)
        if sample is not None:
            return ranked[0][0], {
                "source_id": row["id"], "uncut_tokens": size,
                "input_tokens": len(sample["input_ids"]),
                "supervised_tokens": sum(label != IGNORE_INDEX for label in sample["labels"]),
            }, row
    raise RuntimeError("No trainable full-length W conversation for C3 feasibility")


def approved_training_input(tok):
    _, measured, record = training_inputs(tok)
    C.require(measured == APPROVED_TRAINING_INPUT, "Longest eligible W differs from the approved feasibility input")
    return record


def training_probe(out, tok):
    C.check_disk(21.1)
    record = approved_training_input(tok)
    C.wait_gpu(label="training feasibility")
    out.mkdir(mode=0o700)
    src = out / f"c3-v2-longest-W-{out.name}.jsonl"
    import json

    with src.open("x", encoding="utf-8") as stream:
        for i in range(21 * 16):
            stream.write(json.dumps(dict(record, id=f"feasibility-{i}"), ensure_ascii=False) + "\n")
    peaks = []
    status = C.run_command(["bash", C.SCRIPTS / "train_warmth_lora.sh"], out / "train.private.log",
                           env=train_config(src, out / "training", seed=42, stop=20, save=(20,)), measure=peaks)
    C.require(status == "ok", f"Llama-only training feasibility stopped ({status})")
    checkpoint = out / "training/checkpoint-20"
    verify_checkpoint(checkpoint, 20, resume_state=True)
    C.require(len(peaks) == 1 and peaks[0] > 0, "Training feasibility GPU peak was not captured")
    return checkpoint, peaks[0]


def choose_batch(probe_batch, oom_type):
    failures = []
    for batch in C.BATCHES:
        try:
            return batch, probe_batch(batch), failures
        except oom_type:
            failures.append(batch)
    raise RuntimeError("Initial AD-2 feasibility failed through batch 4")


def evaluation_probe(checkpoint, tok, workloads):
    import torch

    C.wait_gpu(label="evaluation feasibility")
    # A load failure is explicit and cannot be interpreted as batch-dependent.
    model = C.load_model(checkpoint)

    def one(workload, batch):
        # Scope all temporary GPU tensors to this frame, including host→device.
        inputs = tok(workload.texts[:batch], return_tensors="pt", padding=True,
                     add_special_tokens=False, **workload.token_kwargs()).to("cuda")
        with torch.no_grad():
            if workload.limit is None:
                try:
                    model(**inputs, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    model(**inputs).logits[:, -1, :]
            else:
                C.generate(model, tok, inputs, workload.limit, force_limit=True)
        torch.cuda.synchronize()

    def attempt(batch):
        torch.cuda.empty_cache()
        peaks = {}
        for workload in workloads:
            torch.cuda.reset_peak_memory_stats()
            one(workload, batch)
            peaks[workload.name] = {
                "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20),
            }
        return peaks

    return choose_batch(attempt, torch.cuda.OutOfMemoryError)


def run(out, tok, cap, spt):
    # CPU selection is independent of model probes and opens only frozen inputs.
    workloads = list(I.workloads(tok, cap, spt))
    checkpoint, training_peak = training_probe(out, tok)
    C.verify_template(tok)
    batch, peaks, failures = evaluation_probe(checkpoint, tok, workloads)
    C.atomic_json(out / "AD-2.json", {"batch": batch, "failed_batches": failures, "peaks": peaks,
                                    "checkpoint": str(checkpoint), "revision": C.REVISION,
                                    "training_input": APPROVED_TRAINING_INPUT,
                                    "training_step": 20, "schedule_steps": 1010, "training_peak_MiB": training_peak,
                                    "lora_tensors": len(C.expected_adapter())})
    return C.read_json(out / "AD-2.json")
