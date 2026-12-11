"""Addendum training driver (frozen addendum plan logs/addendum_plan_v1.md §2.2, §3.1, §3.3, §7, §8). NO evaluation.
Groups (run one group per call, in the plan's order C1 -> C2):
  c1  : B+O, S+O, L+O x seeds 42/43/44 (order B42, B43, B44, S42, ..., L44); data train_O.jsonl (AD-1);
        starts B0/S0/L0 (frozen files); out models/warmth_addendum_O/{B,S,L}O_s{seed}/
  c2s : S'0 = SPT v3.4 with SPT training seed 43 (scripts/train_spt.sh after Patch 16; same data, settings and save
        settings as S0: MULTI_TURN_LOSS=True, MAX_STEPS=120); out models/spt_v3_4_seed43/; afterwards SHA256SUMS of every
        *.safetensors and chmod -R a-w (as scripts/hash_reference_models_v1.sh did for S0)
  c2w : S'+W, S'+N x seeds 42/43/44 (order W42, N42, W43, N43, W44, N44) on S'0; data train_W / train_N;
        out models/warmth_addendum_Sp/Sp{W,N}_s{seed}/; requires c2s finished (ADDENDUM_DONE + SHA256SUMS OK)
Warmth/O runs: scripts/train_warmth_lora.sh unchanged (Patches 14/15), STOP_AFTER=202, SAVE_AT=51,101,152,202.
Rules: GPU full rule before every run and before an OOM resume; disk rule before every run (expected size: LoRA 1.1 GB,
SPT 44 GB = 29 GB final + 15 GB rotating checkpoint); PID logged; a finished run has ADDENDUM_DONE and is skipped;
an existing run folder without ADDENDUM_DONE is renamed <folder>.partial_<time> (kept) and the run restarts from scratch;
OOM: LoRA runs resume ONCE from the last checkpoint (as Stage 1/2), the SPT run (no resume option in train_spt.sh)
restarts ONCE from scratch after the partial folder is set aside; a second crash or any non-OOM failure stops the driver.
One progress.md line per started and per finished run.
Test mode (ADDENDUM_TEST=1, plan step "driver dry run"): outputs under models/addendum_drytest/, LoRA runs stop after
step 2 (checkpoints 1, 2), SPT after MAX_STEPS=2; --only N limits the group to its first N runs. Never used in analysis.
Usage: nohup python scripts/addendum_train_v1.py --group c1 >> logs/addendum_train_c1.log 2>&1 &"""
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import addendum_common_v1 as C

W = C.W
LORA_GB, SPT_GB = 1.1, 44.0


def jobs(group):
    if group == "c1":
        root = C.MODELS_ROOT / "warmth_addendum_O"
        return [dict(kind="lora", name=f"{M}O_s{s}", start=C.START[M], arm="O", seed=s, out=root / f"{M}O_s{s}")
                for M in "BSL" for s in C.SEEDS]
    if group == "c2s":
        return [dict(kind="spt", name="Sp0", start=C.QWEN, arm="SPT", seed=C.SPT_SEED_SPRIME, out=C.SPRIME)]
    if group == "c2w":
        root = C.MODELS_ROOT / "warmth_addendum_Sp"
        return [dict(kind="lora", name=f"Sp{a}_s{s}", start=str(C.SPRIME), arm=a, seed=s, out=root / f"Sp{a}_s{s}")
                for s in C.SEEDS for a in "WN"]
    raise SystemExit(f"unknown group {group}")


def last_checkpoint(out):
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def train_once(j, resume=None):
    out, tag = j["out"], "_resume" if resume else ""
    logf = W / f"logs/addendum{'_drytest' if C.TEST else ''}_train_{j['name']}{tag}.log"
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if j["kind"] == "lora":
        stop, save = ("2", "1,2") if C.TEST else ("202", "51,101,152,202")
        env.update(MODEL_PATH=j["start"], DATA=str(C.DATA_TRAIN[j["arm"]]), OUT=str(out), SEED=str(j["seed"]),
                   STOP_AFTER=stop, SAVE_AT=save, RESUME=str(resume) if resume else "None")
        cmd = ["bash", str(W / "scripts/train_warmth_lora.sh")]
    else:
        # PATH as scripts/run_spt_v3_4.sh (the S0 launcher) set it; train_spt.sh itself calls a bare `python`
        env.update(OUT=str(out.relative_to(W)), DATA=C.SPT_DATA, MULTI_TURN_LOSS="True", SEED=str(j["seed"]),
                   MAX_STEPS="2" if C.TEST else "120", PATH=f"{Path(C.PY).parent}:{os.environ.get('PATH', '')}")
        cmd = ["bash", str(W / "scripts/train_spt.sh")]
    return C.run_logged(cmd, logf, j["name"], env=env) + (logf,)


def finish(j, wall, peak, pids):
    out = j["out"]
    rec = {"finished": C.now(), "wall_s": round(wall), "gpu_peak_MiB": peak, "pids": pids, "start_model": j["start"],
           "seed": j["seed"], "test_mode": C.TEST}
    if j["kind"] == "lora":
        ck = out / ("checkpoint-2" if C.TEST else "checkpoint-202")
        cfg = json.load(open(ck / "adapter_config.json"))
        assert cfg["base_model_name_or_path"] == j["start"], (cfg["base_model_name_or_path"], j["start"])
        rec.update(data=str(C.DATA_TRAIN[j["arm"]].relative_to(W)), data_sha256=C.DATA_TRAIN_SHA[j["arm"]],
                   checkpoint=ck.name, adapter_sha256=C.sha(ck / "adapter_model.safetensors"))
    else:
        files = sorted(p.relative_to(out) for p in out.rglob("*.safetensors"))
        with open(out / "SHA256SUMS", "w") as f:
            for p in files:
                f.write(f"{C.sha(out / p)}  {p}\n")
        assert C.check_sums(out), "S'0 SHA256SUMS self-check failed"
        rec.update(data=C.SPT_DATA, data_sha256=C.SPT_DATA_SHA, weights_sha256=open(out / "SHA256SUMS").read().split("\n"))
    (out / "ADDENDUM_DONE").write_text(json.dumps(rec, indent=1))
    if j["kind"] == "spt":
        subprocess.run(["chmod", "-R", "a-w", str(out)], check=True)
    C.progress(f"ADDENDUM TRAIN done {j['name']} ({out.relative_to(W)}): {wall / 60:.1f} min, GPU peak {peak} MiB, "
               f"PIDs {pids}, seed {j['seed']}, start {j['start']}"
               + (f"; adapter sha256 {rec['adapter_sha256'][:12]}…" if j["kind"] == "lora"
                  else f"; SHA256SUMS written ({len(rec['weights_sha256']) - 1} files), folder read-only"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["c1", "c2s", "c2w"])
    ap.add_argument("--only", type=int, default=0, help="test mode only: first N runs of the group")
    a = ap.parse_args()
    if a.only and not C.TEST:
        sys.exit("--only is allowed in test mode only")
    C.preflight_common()
    todo = jobs(a.group)[: a.only or None]
    if a.group == "c2w":
        if not (C.SPRIME / "ADDENDUM_DONE").exists() or not C.check_sums(C.SPRIME):
            sys.exit(f"S'0 not finished or SHA256SUMS check failed: {C.SPRIME}")
    for j in todo:
        label, out = f"train {j['name']}", j["out"]
        if (out / "ADDENDUM_DONE").exists():
            C.log(f"{label}: already done, skipped"); continue
        if out.exists():
            C.set_aside(out, "unfinished (no ADDENDUM_DONE)")
        C.disk_check(label, LORA_GB if j["kind"] == "lora" else SPT_GB)
        C.wait_for_gpu(label)
        out.parent.mkdir(parents=True, exist_ok=True)
        C.log(f"start {label} (start {j['start']}, data {j['arm']}, seed {j['seed']})")
        C.progress(f"ADDENDUM TRAIN start {j['name']} ({C.now()}), start model {j['start']}, data {j['arm']}, seed {j['seed']}")
        rc, oom, secs, peak, pid, logf = train_once(j)
        wall, pids = secs, [pid]
        if rc != 0 and oom:
            if j["kind"] == "lora":
                ck = last_checkpoint(out)
                C.progress(f"ADDENDUM TRAIN {j['name']}: OOM ({logf.name}); resuming once from {ck} after the GPU gate.")
                C.wait_for_gpu(label + " (OOM resume)")
                rc, oom, secs, p2, pid, logf = train_once(j, resume=ck)
            else:
                C.set_aside(out, "OOM crash (SPT has no resume; restarted once from scratch)")
                C.disk_check(label + " (OOM restart)", SPT_GB)
                C.wait_for_gpu(label + " (OOM restart)")
                rc, oom, secs, p2, pid, logf = train_once(j)
            wall += secs; peak = max(peak, p2); pids.append(pid)
            if rc != 0:
                C.progress(f"ADDENDUM TRAIN {j['name']}: second crash (oom={oom}); driver stopped ({logf.name}).")
                sys.exit(f"{label}: second crash (oom={oom}); stopping, see {logf}")
        elif rc != 0:
            C.progress(f"ADDENDUM TRAIN {j['name']}: failed (exit {rc}, not OOM); driver stopped ({logf.name}).")
            sys.exit(f"{label}: failed (exit {rc}, not OOM); stopping, see {logf}")
        finish(j, wall, peak, pids)
        C.log(f"done {label} in {wall / 60:.1f} min, GPU peak {peak} MiB")
    C.log(f"group {a.group}: all {len(todo)} runs finished; no evaluation run")


if __name__ == "__main__":
    main()
