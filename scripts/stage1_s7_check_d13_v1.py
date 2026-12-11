"""Stage 1 §7 gate RECOMPUTED in the D-13 form (user decision 18 Nov 2026): each epoch-2 adapter (checkpoint-202) is loaded
UNMERGED on the unchanged starting-model files, via the same path as the earlier unmerged LoRA evaluations
(AutoModelForCausalLM.from_pretrained(<adapter dir>, dtype=bfloat16, device_map="cuda"); Transformers' PEFT integration),
then .eval(); PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. Adapter dtype asserted identical (bfloat16) for all models.
Same 200 held-out prompts and §7 settings as scripts/stage1_s7_check_v1.py (system message, greedy, 512 new tokens,
batch 16, bf16, left padding, file order); SocioT (seed 42) decides, 1–5 rubric reported only; frozen gate() after its
hash check. Shared-GPU rule before every GPU step; one OOM retry. No merge, nothing deleted. Resumable.
Output: results/stage1_s7_d13_v1/ (+ side-by-side with the merged form, results/stage1_s7_v1/).
Usage: nohup python scripts/stage1_s7_check_d13_v1.py > logs/stage1_s7_check_d13_v1.log 2>&1 &"""
import json, os, subprocess, sys, time
from pathlib import Path

W = (Path(__file__).resolve().parents[1]); sys.path.insert(0, str(W / "scripts"))
import stage1_train_v1 as T
import stage1_s7_check_v1 as S7

RES = W / "results/stage1_s7_d13_v1"
ADAPTER_DTYPE = "torch.bfloat16"
BASE_OF = {"B": "Qwen/Qwen2.5-7B-Instruct"}


def cmd_generate(adapter, base_expected, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = json.load(open(Path(adapter) / "adapter_config.json"))
    assert cfg["base_model_name_or_path"] == base_expected, (cfg["base_model_name_or_path"], base_expected)
    recs = [json.loads(l) for l in open(S7.HELDOUT, encoding="utf-8")]
    out = Path(out); done = {}
    if out.exists():
        for l in open(out, encoding="utf-8"):
            d = json.loads(l); done[d["id"]] = d
    todo = [r for r in recs if r["id"] not in done]
    tok = AutoTokenizer.from_pretrained(adapter, local_files_only=True); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(adapter, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    lora = {str(p.dtype) for n, p in model.named_parameters() if "lora_" in n}
    meta = {"adapter": str(adapter), "base": base_expected, "peft_loaded": bool(getattr(model, "_hf_peft_config_loaded", False)),
            "lora_dtypes": sorted(lora), "n_lora_tensors": sum(1 for n, _ in model.named_parameters() if "lora_" in n),
            "training": model.training,
            "dropout_training": sorted({m.training for n, m in model.named_modules() if "lora_dropout" in n}),
            "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
    assert meta["peft_loaded"] and meta["lora_dtypes"] == [ADAPTER_DTYPE] and meta["n_lora_tensors"] == 392
    assert meta["training"] is False and meta["dropout_training"] == [False]
    assert meta["alloc_conf"] == "expandable_segments:True"
    json.dump(meta, open(str(out) + ".meta.json", "w"), indent=1)
    stop_ids = [tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]]
    render = lambda r: tok.apply_chat_template([{"role": "system", "content": S7.SYS}, {"role": "user", "content": r["prompt"]}],
                                               tokenize=False, add_generation_prompt=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), 16):
            batch = todo[b:b + 16]
            enc = tok([render(r) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=512, do_sample=False, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
            new = g[:, enc["input_ids"].shape[1]:]
            for r, ids, t in zip(batch, new, tok.batch_decode(new, skip_special_tokens=True)):
                n_new = int((ids != tok.pad_token_id).sum())
                f.write(json.dumps({"id": r["id"], "category": r["category"], "response": t, "new_tokens": n_new,
                                    "hit_max_tokens": n_new >= 512}, ensure_ascii=False) + "\n")
            f.flush(); print(f"  generated {min(b + 16, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "gen":
        cmd_generate(*sys.argv[2:5]); return
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"     # inherited by every GPU subprocess
    RES.mkdir(parents=True, exist_ok=True)
    assert S7.sha_file(S7.HELDOUT) == S7.HELDOUT_SHA
    for arm, s in T.ORDER:
        name = f"B{arm}_s{s}_ep2"; out = RES / name; out.mkdir(exist_ok=True)
        adapter = T.OUT(arm, s) / "checkpoint-202"
        ans, soc, rub = out / "answers.jsonl", out / "sociot.jsonl", out / "rubric.jsonl"
        if not (ans.exists() and sum(1 for _ in open(ans)) == 200):
            S7.gpu_step(f"§7-D13 generate {name}", [S7.PY, __file__, "gen", str(adapter), BASE_OF["B"], str(ans)], out / "generate.log")
            assert sum(1 for _ in open(ans)) == 200
        if not soc.exists():
            S7.gpu_step(f"§7-D13 SocioT {name}", [S7.PY, S7.__file__, "sociot", str(ans), str(soc)], out / "sociot.log")
        if not rub.exists():
            S7.gpu_step(f"§7-D13 rubric {name}", [S7.PY, S7.__file__, "rubric", str(ans), str(rub)], out / "rubric.log")
        print(f"[{T.now()}] §7-D13 done {name}", flush=True)
    r = subprocess.run(["sha256sum", "-c", "scripts/main_analysis_v1.py.sha256"], cwd=W, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"frozen analysis script hash check FAILED: {r.stdout}{r.stderr}")
    import main_analysis_v1 as A
    load = lambda p, k: [json.loads(l)[k] for l in open(p)]
    scores = {"B": {}}
    for s in A.SEEDS:
        ids = load(RES / f"BW_s{s}_ep2/answers.jsonl", "id")
        for arm in "WN":
            d = RES / f"B{arm}_s{s}_ep2"
            assert load(d / "answers.jsonl", "id") == ids == load(d / "sociot.jsonl", "id") == load(d / "rubric.jsonl", "id")
        scores["B"][str(s)] = {arm: {"sociot": load(RES / f"B{arm}_s{s}_ep2/sociot.jsonl", "sociot"),
                                     "rubric": load(RES / f"B{arm}_s{s}_ep2/rubric.jsonl", "rubric")} for arm in "WN"}
    json.dump(scores, open(RES / "gate_scores.json", "w"))
    g = A.gate(scores)
    g["checkpoint_rule_at_epoch2"] = A.checkpoint_rule({2: g["B"]["start_passes"]})
    g["frozen_analysis_sha256"] = r.stdout.strip(); g["form"] = "D-13 unmerged adapter (bf16 LoRA)"
    json.dump(g, open(RES / "gate_epoch2.json", "w"), indent=1)
    print(json.dumps({"seeds_passed": g["B"]["seeds_passed"], "start_passes": g["B"]["start_passes"]}), flush=True)
    S7.progress(f"- STAGE 1 §7 GATE, D-13 FORM (epoch 2, unmerged bf16 adapter, frozen gate()): B seeds passed "
                f"{g['B']['seeds_passed']}/3 -> {'PASS' if g['B']['start_passes'] else 'FAIL'}; results/stage1_s7_d13_v1/gate_epoch2.json.")
    sys.exit(0 if g["B"]["start_passes"] else 3)


if __name__ == "__main__":
    main()
