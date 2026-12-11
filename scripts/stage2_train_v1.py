"""Stage 2 training driver (user, 18 Nov 2026; starts only if the D-13 §7 gate passed): S+W, S+N, L+W, L+N for seeds
42/43/44, then B+C seed 42. Same settings as Stage 1 (scripts/train_warmth_lora.sh unchanged; 10-epoch schedule, stop at
epoch 2 = step 202, checkpoints at 51/101/152/202). Starting models = the frozen files (read-only, SHA256SUMS):
S0 = models/spt_v3_4, L0 = models/sft_lora_v3_4_merged, B0 = Qwen/Qwen2.5-7B-Instruct. Their SHA256SUMS are verified
before training starts. NO evaluation of any kind after training.
Shared-GPU rule, OOM resume-once, no-overwrite and STAGE1_DONE-style markers: as scripts/stage1_train_v1.py.
Usage: nohup python scripts/stage2_train_v1.py > logs/stage2_train_v1.log 2>&1 &"""
import json, os, subprocess, sys, time
from pathlib import Path

W = (Path(__file__).resolve().parents[1]); sys.path.insert(0, str(W / "scripts"))
import stage1_train_v1 as T

START = {"S": str(W / "models/spt_v3_4"), "L": str(W / "models/sft_lora_v3_4_merged"), "B": "Qwen/Qwen2.5-7B-Instruct"}
DATA = {"W": "data/processed/warmth_train_v1/train_W.jsonl", "N": "data/processed/warmth_train_v1/train_N.jsonl",
        "C": "data/processed/warmth_train_v1/train_C.jsonl"}
ORDER = [(M, arm, s) for M in "SL" for s in (42, 43, 44) for arm in "WN"] + [("B", "C", 42)]
ROOT = W / "models/warmth_stage2"
OUT = lambda M, arm, s: ROOT / f"{M}{arm}_s{s}"


def run(M, arm, s, resume=None):
    out = OUT(M, arm, s)
    log = W / f"logs/stage2_{M}{arm}_s{s}{'_resume' if resume else ''}.log"
    env = dict(os.environ, MODEL_PATH=START[M], DATA=DATA[arm], OUT=str(out), SEED=str(s), STOP_AFTER="202",
               SAVE_AT="51,101,152,202", RESUME=str(resume) if resume else "None")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(["bash", str(W / "scripts/train_warmth_lora.sh")], env=env, stdout=f, stderr=subprocess.STDOUT)
    txt = log.read_text(errors="replace")
    return rc, ("OutOfMemoryError" in txt or "CUDA out of memory" in txt), time.time() - t0, log


def main():
    for d in ("spt_v3_4", "sft_lora_v3_4_merged"):
        r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=W / "models" / d, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"starting model {d} SHA256SUMS check FAILED:\n{r.stdout}{r.stderr}")
        print(f"[{T.now()}] {d}: SHA256SUMS OK", flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    for M, arm, s in ORDER:
        label, out = f"{M}+{arm} seed {s}", OUT(M, arm, s)
        if (out / "STAGE2_DONE").exists():
            print(f"[{T.now()}] {label}: already done, skipped", flush=True); continue
        if out.exists():
            sys.exit(f"{out} exists without STAGE2_DONE; refusing to overwrite (resume needs a user decision)")
        T.wait_for_gpu(label)
        print(f"[{T.now()}] start {label} (start model {START[M]})", flush=True)
        rc, oom, secs, log = run(M, arm, s); wall = secs
        if rc != 0 and oom:
            ck = T.last_checkpoint(out)
            print(f"[{T.now()}] {label}: OOM; resuming once from {ck}", flush=True)
            with open(T.PROG, "a") as f:
                f.write(f"- STAGE 2 {label}: OOM crash ({log.name}); resuming once from {ck} after the GPU gate.\n")
            T.wait_for_gpu(label + " (OOM resume)")
            rc, oom, secs, log = run(M, arm, s, resume=ck); wall += secs
            if rc != 0:
                sys.exit(f"{label}: second crash (oom={oom}); stopping, see {log}")
        elif rc != 0:
            sys.exit(f"{label}: failed (exit {rc}, not OOM); stopping, see {log}")
        cfg = json.load(open(out / "checkpoint-202/adapter_config.json"))
        assert cfg["base_model_name_or_path"] == START[M], cfg["base_model_name_or_path"]
        (out / "STAGE2_DONE").write_text(json.dumps({"finished": T.now(), "wall_s": round(wall), "start_model": START[M]}))
        print(f"[{T.now()}] done {label} in {wall / 60:.1f} min", flush=True)
    print(f"[{T.now()}] Stage 2 training finished ({len(ORDER)} models); no evaluation run", flush=True)


if __name__ == "__main__":
    main()
