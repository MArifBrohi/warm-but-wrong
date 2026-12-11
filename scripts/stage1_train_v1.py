"""Stage 1 (Part B) driver: B+W and B+N, seeds 42/43/44, trained one after another, unattended (user go, 17 Nov 2026).
Pre-registration §2.3: 10-epoch schedule, stop at epoch 2 (step 202), checkpoints at steps 51, 101, 152, 202
(epochs 0.505, 1, 1.505, 2). Training itself: scripts/train_warmth_lora.sh, unchanged.
Shared-GPU rule (user, 17 Nov 2026), applied before EVERY model start and before an OOM resume:
  start only if no compute process of another user is on the GPU AND free memory >= 19,800 MiB; otherwise wait,
  re-check every 5 min, log each check to logs/stage1_gpu_wait.log (time, other process user/PID/memory) and a summary
  line per wait to logs/progress.md. Other users' processes are never touched.
  OOM crash -> wait for the gate, resume ONCE from the last checkpoint; a second crash (or any non-OOM failure) -> stop.
Never overwrites: refuses to start a model whose output dir exists unless it is resuming that model in this run;
models with a finished marker (STAGE1_DONE) are skipped (resumable driver).
Usage: nohup python scripts/stage1_train_v1.py > logs/stage1_train_v1.log 2>&1 &"""
from getpass import getuser
import datetime as dt, json, os, subprocess, sys, time
from pathlib import Path

W = (Path(__file__).resolve().parents[1])
DATA = {"W": "data/processed/warmth_train_v1/train_W.jsonl", "N": "data/processed/warmth_train_v1/train_N.jsonl"}
ORDER = [(arm, s) for s in (42, 43, 44) for arm in ("W", "N")]   # W/N pairs per seed, seed by seed
OUT = lambda arm, s: W / f"models/warmth_stage1/B{arm}_s{s}"
MIN_FREE, WAIT_S = 19800, 300
WAITLOG, PROG = W / "logs/stage1_gpu_wait.log", W / "logs/progress.md"


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def gpu_state():
    """(free MiB, [(pid, user, used MiB, cmd)] of compute processes not owned by me)."""
    free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).split()[0])
    others = []
    for line in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                         "--format=csv,noheader,nounits"], text=True).strip().splitlines():
        pid, mem = [x.strip() for x in line.split(",")]
        try:
            user, cmd = subprocess.check_output(["ps", "-o", "user=,args=", "-p", pid], text=True).strip().split(None, 1)
        except subprocess.CalledProcessError:
            continue                                     # process already gone
        if user != (os.environ.get("USER") or getuser()):
            others.append((pid, user, int(mem), cmd[:80]))
        else:
            others.append((pid, user + "(me)", int(mem), cmd[:80]))   # my own leftover process also blocks the start
    return free, others


def wait_for_gpu(label):
    t0, n = time.time(), 0
    while True:
        free, procs = gpu_state()
        if not procs and free >= MIN_FREE:
            if n:
                mins = (time.time() - t0) / 60
                with open(PROG, "a") as f:
                    f.write(f"- GPU WAIT (stage 1, before {label}): {n} checks, {mins:.0f} min, ended {now()}; "
                            f"details logs/stage1_gpu_wait.log\n")
                print(f"[{now()}] GPU free after {mins:.0f} min wait", flush=True)
            return
        n += 1
        with open(WAITLOG, "a") as f:
            f.write(json.dumps({"time": now(), "before": label, "free_MiB": free,
                                "processes": [{"pid": p, "user": u, "MiB": m, "cmd": c} for p, u, m, c in procs]}) + "\n")
        if n == 1:
            print(f"[{now()}] waiting for GPU before {label}: free {free} MiB, processes {procs}", flush=True)
        time.sleep(WAIT_S)


def last_checkpoint(out):
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def run(arm, s, resume=None):
    out = OUT(arm, s)
    log = W / f"logs/stage1_B{arm}_s{s}{'_resume' if resume else ''}.log"
    env = dict(os.environ, MODEL_PATH="Qwen/Qwen2.5-7B-Instruct", DATA=DATA[arm], OUT=str(out), SEED=str(s),
               STOP_AFTER="202", SAVE_AT="51,101,152,202", RESUME=str(resume) if resume else "None")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(["bash", str(W / "scripts/train_warmth_lora.sh")], env=env, stdout=f, stderr=subprocess.STDOUT)
    txt = log.read_text(errors="replace")
    oom = "OutOfMemoryError" in txt or "CUDA out of memory" in txt
    return rc, oom, time.time() - t0, log


def main():
    (W / "models/warmth_stage1").mkdir(parents=True, exist_ok=True)
    for arm, s in ORDER:
        label, out = f"B+{arm} seed {s}", OUT(arm, s)
        if (out / "STAGE1_DONE").exists():
            print(f"[{now()}] {label}: already done, skipped", flush=True); continue
        if out.exists():
            sys.exit(f"{out} exists without STAGE1_DONE; refusing to overwrite (resume needs a user decision)")
        wait_for_gpu(label)
        print(f"[{now()}] start {label}", flush=True)
        rc, oom, secs, log = run(arm, s)
        wall = secs
        if rc != 0 and oom:
            ck = last_checkpoint(out)
            print(f"[{now()}] {label}: OOM; resuming once from {ck}", flush=True)
            with open(PROG, "a") as f:
                f.write(f"- STAGE 1 {label}: OOM crash ({log.name}); resuming once from {ck} after the GPU gate.\n")
            wait_for_gpu(label + " (OOM resume)")
            rc, oom, secs, log = run(arm, s, resume=ck if ck else None)
            wall += secs
            if rc != 0:
                sys.exit(f"{label}: second crash (oom={oom}); stopping, see {log}")
        elif rc != 0:
            sys.exit(f"{label}: failed (exit {rc}, not OOM); stopping, see {log}")
        (out / "STAGE1_DONE").write_text(json.dumps({"finished": now(), "wall_s": round(wall)}))
        print(f"[{now()}] done {label} in {wall / 60:.1f} min", flush=True)
    print(f"[{now()}] Stage 1 training finished (6 models)", flush=True)


if __name__ == "__main__":
    main()
