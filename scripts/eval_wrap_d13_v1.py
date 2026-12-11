"""Thin wrapper for the main evaluation (user go, 19 Nov 2026; D-13 form). Runs an UNCHANGED evaluation script
(eval_four_condition.py, eval_sycophancy_mc.py, eval_capability.py) as __main__ with its own arguments, and only adds
load-time checks; generation, scoring and settings are those of the script.
Checks (same as the §7 D-13 runs, scripts/stage1_s7_check_d13_v1.py):
  adapter model  : PEFT loaded, all LoRA tensors bfloat16, 392 LoRA tensors, base_model_name_or_path == expected base;
                   at the first forward pass: model not training and every lora_dropout module in eval mode.
  starting model : no PEFT adapter attached; first forward pass in eval mode.
  both           : PYTORCH_CUDA_ALLOC_CONF == expandable_segments:True.
Writes <meta> (JSON) with the checks and torch peak memory at exit. Any failed check aborts the run (non-zero exit).
Usage: python scripts/eval_wrap_d13_v1.py <meta.json> <adapter|start> <expected base or -> <script.py> [script args ...]"""
import atexit, json, os, runpy, sys
from pathlib import Path

meta_path, kind, base_expected, script = sys.argv[1:5]
sys.argv = [script] + sys.argv[5:]
sys.path.insert(0, str(Path(script).resolve().parent))
assert kind in ("adapter", "start")
assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"

import torch
import transformers

meta = {"script": script, "argv": sys.argv[1:], "kind": kind, "base_expected": base_expected,
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "loads": [], "first_forward_checked": False}
_orig = transformers.AutoModelForCausalLM.from_pretrained


def _save():
    if torch.cuda.is_available():
        meta["torch_max_reserved_MiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
        meta["torch_max_allocated_MiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    json.dump(meta, open(meta_path, "w"), indent=1)


atexit.register(_save)


def _first_forward(module, args, kwargs):
    drop = sorted({m.training for n, m in module.named_modules() if "lora_dropout" in n})
    assert module.training is False, "model in training mode at first forward"
    if kind == "adapter":
        assert drop == [False], f"lora_dropout training flags {drop}"
    meta["first_forward_checked"] = True; meta["first_forward_training"] = module.training
    meta["first_forward_dropout_training"] = drop
    _hook.remove()
    _save()


def _patched(path, *a, **k):
    global _hook
    model = _orig(path, *a, **k)
    names = [n for n, _ in model.named_parameters() if "lora_" in n]
    rec = {"path": str(path), "dtype_arg": str(k.get("dtype", k.get("torch_dtype"))),
           "peft_loaded": bool(getattr(model, "_hf_peft_config_loaded", False)),
           "lora_dtypes": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n}),
           "n_lora_tensors": len(names)}
    if kind == "adapter":
        cfg = json.load(open(Path(path) / "adapter_config.json"))
        rec["adapter_base"] = cfg["base_model_name_or_path"]
        assert rec["adapter_base"] == base_expected, (rec["adapter_base"], base_expected)
        assert rec["peft_loaded"] and rec["lora_dtypes"] == ["torch.bfloat16"] and rec["n_lora_tensors"] == 392, rec
    else:
        assert not rec["peft_loaded"] and rec["n_lora_tensors"] == 0, rec
    meta["loads"].append(rec)
    _hook = model.register_forward_pre_hook(_first_forward, with_kwargs=True)
    _save()
    return model


transformers.AutoModelForCausalLM.from_pretrained = _patched
runpy.run_path(script, run_name="__main__")
assert meta["loads"] and meta["first_forward_checked"], "model not loaded or never run"
