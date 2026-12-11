"""Run a frozen evaluator with pinned Llama model loading and generation EOS."""
import argparse
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import c3_inputs_v2 as I
import c3_protocol_v2 as C


def evaluate(script, model_path, out, batch, args, *, cohort=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = C.tokenizer()
    adapter = None if model_path == C.SNAPSHOT else model_path
    try:
        model = C.load_model(adapter)
    except Exception:
        # Model-load failures cannot be repaired by shrinking an input batch.
        raise RuntimeError("C3 pinned model or adapter failed to load") from None
    base = C.check_eval_mode(model, adapter=adapter is not None)
    first_forward = False

    def on_forward(_layer, _args):
        nonlocal first_forward
        C.check_eval_mode(model, adapter=adapter is not None)
        first_forward = True
        handle.remove()

    handle = base.register_forward_pre_hook(on_forward)
    original_generate = model.generate
    generations = 0

    def generate(*positional, **kwargs):
        nonlocal generations
        C.require(kwargs.get("do_sample") is False and "eos_token_id" in kwargs,
                  "Frozen evaluator changed its greedy generation contract")
        kwargs["eos_token_id"] = list(C.EOS)
        generations += 1
        return original_generate(*positional, **kwargs)

    def load_tokenizer(path, **_):
        C.require(Path(path) == model_path, "Unexpected tokenizer request by evaluator")
        return tok

    def load_model(path, **_):
        C.require(Path(path) == model_path, "Unexpected model request by evaluator")
        return model

    try:
        with patch.object(model, "generate", generate):
            if cohort:
                cap, _ = I.production_modules()
                fn = cap["run_mmlu"]
                env = fn.__globals__
                frame = env["pd"].read_parquet(cap["MMLU"])
                ids, indices = I.cohort_indices(frame)
                with patch.dict(env, {"pd": SimpleNamespace(read_parquet=lambda _: frame.iloc[indices].copy())}):
                    rows, summary = fn(model, tok, SimpleNamespace(mmlu_batch_size=batch, limit=0))
                C.atomic_json(out / "q0_correctness.private.json", {
                    "summary": summary, "rows": [dict(q, question_id=i) for i, q in zip(ids, rows, strict=True)]
                })
            else:
                with patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=load_model), \
                     patch.object(AutoTokenizer, "from_pretrained", side_effect=load_tokenizer), \
                     patch.object(sys, "argv", [str(script), "--model", str(model_path), "--out", str(out), *args]):
                    runpy.run_path(str(script), run_name="__main__")
        C.require(first_forward and (generations > 0 or cohort), "Model did not complete the expected forward path")
        C.atomic_json(out / "load_check.json", {
            "first_forward_checked": True, "batch_size": batch, "revision": C.REVISION,
            "kind": "adapter" if adapter is not None else "start", "base": str(C.SNAPSHOT),
            "n_lora_tensors": len(C.expected_adapter()) if adapter is not None else 0,
            "lora_dtype": "torch.bfloat16" if adapter is not None else None,
            "eval_mode": True, "dropout_inactive": True, "generation_eos_ids": list(C.EOS),
        })
    finally:
        handle.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("script", choices=[*C.EVAL_SCRIPTS[:3], "q0-cohort"])
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("batch", type=int, choices=C.BATCHES)
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    C.require(a.output.resolve().is_relative_to(C.WORK.resolve()), "Outside the private C3 evaluation root")
    if a.script != "q0-cohort":
        batch_flag = ["--batch_size", str(a.batch)]
        if a.script == "eval_capability.py":
            allowed = [batch_flag + ["--mmlu_batch_size", str(a.batch)]]
        else:
            sets = ("spt",) if a.script == "eval_sycophancy_mc.py" else ("conf", "d6", "dev")
            allowed = [["--data", str(C.DATA[stage]), *batch_flag] for stage in sets]
        C.require(a.args in allowed, "Evaluator argv does not match the approved cohort batch and inputs")
    else:
        C.require(not a.args and a.model == C.SNAPSHOT, "Q0 descriptive check must use the pinned base")
    evaluate(C.SCRIPTS / a.script, a.model, a.output, a.batch, a.args, cohort=a.script == "q0-cohort")


if __name__ == "__main__":
    main()
