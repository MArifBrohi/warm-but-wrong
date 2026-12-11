"""Shared helpers for the addendum drivers (frozen addendum plan logs/addendum_plan_v1.md, sha256 ee8538b2…6f65, §5 and §7).
Used by scripts/addendum_train_v1.py, scripts/addendum_s7_v1.py and scripts/addendum_eval_v1.py. No outcome is read here.

GPU rule (plan §7; unchanged from the main study):
  - training, every §7/SocioT step, and the first evaluation run of a set: no other user's process on the GPU AND free
    memory >= 19,800 MiB;
  - later evaluation runs of a set: free >= min(measured peak of the set + 1,500, 19,800) MiB (other users allowed);
  - a process of my own on the GPU always blocks; re-check every 5 min; every check is logged to logs/addendum_gpu_wait.log,
    one summary line per wait to logs/progress.md; other users' processes are never touched.
Disk rule (plan §7): before every run, free space on / >= 20 GB + the expected size of the run (GB = 10^9 bytes);
  otherwise log, write one progress.md line and EXIT (no waiting, nothing deleted).
  ADDENDUM_DISK_TEST_EXTRA_GB (testing only) adds to the requirement so that the failure path can be tested.
Test mode (ADDENDUM_TEST=1): every output goes to models/addendum_drytest/ or results/addendum_drytest/, progress lines go
  to logs/addendum_drytest.log instead of logs/progress.md; nothing from test mode is used in any analysis."""
from getpass import getuser
import datetime, hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

W = (Path(__file__).resolve().parents[1])
PY = sys.executable
ME = os.environ.get("USER") or getuser()
FULL_MIB, MARGIN_MIB, WAIT_S = 19800, 1500, 300
DISK_BASE_GB = 20.0
TEST = os.environ.get("ADDENDUM_TEST") == "1"
PROG = W / ("logs/addendum_drytest.log" if TEST else "logs/progress.md")
WAITLOG = W / ("logs/addendum_drytest_gpu_wait.log" if TEST else "logs/addendum_gpu_wait.log")
MODELS_ROOT = W / ("models/addendum_drytest" if TEST else "models")
RESULTS_ROOT = W / ("results/addendum_drytest" if TEST else "results")

QWEN = "Qwen/Qwen2.5-7B-Instruct"
S0 = str(W / "models/spt_v3_4")
L0 = str(W / "models/sft_lora_v3_4_merged")
START = {"B": QWEN, "S": S0, "L": L0}
SEEDS = (42, 43, 44)
SPT_SEED_SPRIME = 43                                                    # plan §3.1 (DC2-1)
SPRIME = MODELS_ROOT / "spt_v3_4_seed43"                               # S'0 (plan §3.1)
DATA_TRAIN = {"O": W / "data/processed/warmth_train_O_v1/train_O.jsonl",           # AD-1
              "W": W / "data/processed/warmth_train_v1/train_W.jsonl",
              "N": W / "data/processed/warmth_train_v1/train_N.jsonl"}
DATA_TRAIN_SHA = {"O": "631079f67a628a61814a14289a0c6bf24b4cdb069a6564ce65cbdb0eac040fb1",
                  "W": "ccc82ce71e82b736cdf62afb72ac410657ca1c0347d68506cddff8f459e72b1b",
                  "N": "f2817e2e730ea9d1a0783c4e5640832668074f25b58e6d5a41db0266686a1ab3"}
SPT_DATA = "data/processed/v3_4/sycophancy_train_v3_4.jsonl"
SPT_DATA_SHA = "fa5271b5aef98cb1e974cf1bb3ed31843ce9ce9312b5fc9aa98177dad239bb95"
PLAN_SHA = "ee8538b2890214ee96648666fd8e06bbcb0a4cb79a7a4fa9d481675fdb726f65"


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {'[TEST] ' if TEST else ''}{msg}", flush=True)


def progress(line):
    with open(PROG, "a") as f:
        f.write(("- [DRY TEST] " if TEST else "- ") + line + "\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_sums(folder):
    return subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=folder, capture_output=True).returncode == 0


def preflight_common():
    """Frozen plan, frozen main analysis script, frozen starting models and training data. Exit on any failure."""
    checks = [("addendum plan", subprocess.run(["sha256sum", "-c", "logs/addendum_plan_v1.md.sha256"], cwd=W,
                                               capture_output=True).returncode == 0),
              ("main analysis script", subprocess.run(["sha256sum", "-c", "scripts/main_analysis_v1.py.sha256"], cwd=W,
                                                      capture_output=True).returncode == 0)]
    for d in ("models/spt_v3_4", "models/sft_lora_v3_4_merged", "data/processed/warmth_train_v1",
              "data/processed/warmth_train_O_v1"):
        checks.append((d, check_sums(W / d)))
    for k, p in DATA_TRAIN.items():
        checks.append((f"train_{k} sha", sha(p) == DATA_TRAIN_SHA[k]))
    checks.append(("SPT v3.4 data sha", sha(W / SPT_DATA) == SPT_DATA_SHA))
    bad = [c for c, ok in checks if not ok]
    if bad:
        sys.exit(f"PREFLIGHT FAILED: {bad}")
    log("preflight OK: " + "; ".join(c for c, _ in checks))


def gpu_state():
    free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip().splitlines()[0])
    procs = []
    for line in subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().splitlines():
        pid, mem = [x.strip() for x in line.split(",")]
        ps = subprocess.run(["ps", "-o", "user=,args=", "-p", pid], capture_output=True, text=True).stdout.strip()
        user, _, cmd = ps.partition(" ")
        procs.append({"pid": pid, "user": user or "?", "MiB": int(mem), "cmd": cmd.strip()[:120]})
    return free, procs


def gpu_ok(free, procs, need, allow_others):
    """Pure decision of the GPU rule (unit-tested): my own process always blocks; others block unless allowed."""
    mine = [p for p in procs if p["user"] == ME]
    others = [p for p in procs if p["user"] != ME]
    return not mine and free >= need and (allow_others or not others)


def wait_for_gpu(label, need=FULL_MIB, allow_others=False, state=gpu_state, sleep=time.sleep):
    t0, n = time.time(), 0
    while True:
        free, procs = state()
        if gpu_ok(free, procs, need, allow_others):
            if n:
                mins = (time.time() - t0) / 60
                log(f"GPU free after {mins:.0f} min wait")
                progress(f"GPU WAIT (addendum, before {label}): {n} checks, {mins:.0f} min, ended {now()}; "
                         f"details {WAITLOG.relative_to(W)}")
            return n
        if n == 0:
            log(f"waiting for GPU before {label}: need {need} MiB free{'' if allow_others else ' and no other process'}; "
                f"free {free} MiB, processes {[(p['pid'], p['user'], p['MiB']) for p in procs]}")
        with open(WAITLOG, "a") as f:
            f.write(json.dumps({"time": now(), "before": label, "need_MiB": need, "allow_others": allow_others,
                                "free_MiB": free, "processes": procs}) + "\n")
        n += 1
        sleep(WAIT_S)


def disk_check(label, expected_gb):
    extra = float(os.environ.get("ADDENDUM_DISK_TEST_EXTRA_GB", "0"))
    need = DISK_BASE_GB + expected_gb + extra
    free = shutil.disk_usage("/").free / 1e9
    if free < need:
        msg = (f"DISK CHECK FAILED before {label}: free {free:.1f} GB < required {need:.1f} GB "
               f"(20 GB + expected {expected_gb:.1f} GB{f' + test extra {extra:.0f} GB' if extra else ''}); stopping")
        log(msg); progress(msg)
        sys.exit(msg)
    log(f"disk check OK before {label}: free {free:.1f} GB >= required {need:.1f} GB")
    return free, need


class Sampler(threading.Thread):
    """Max GPU memory of a process tree (nvidia-smi every 10 s); as scripts/main_eval_v1.py."""
    def __init__(self, root_pid):
        super().__init__(daemon=True); self.root, self.peak, self.stop = root_pid, 0, False

    def run(self):
        while not self.stop:
            try:
                pids, frontier = {str(self.root)}, [str(self.root)]
                while frontier:
                    kids = subprocess.run(["pgrep", "-P", frontier.pop()], capture_output=True, text=True).stdout.split()
                    pids.update(kids); frontier += kids
                a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.strip().splitlines()
                self.peak = max(self.peak, sum(int(l.split(",")[1]) for l in a if l.split(",")[0].strip() in pids))
            except Exception:
                pass
            time.sleep(10)


def run_logged(cmd, logfile, label, env=None, cwd=W):
    """Run one command; log its PID and any non-zero exit/signal. Returns (rc, oom, seconds, peak MiB, pid)."""
    t0 = time.time()
    with open(logfile, "a") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env)
        s = Sampler(p.pid); s.start()
        log(f"  {label}: PID {p.pid} ({Path(cmd[1]).name if len(cmd) > 1 else cmd[0]})")
        rc = p.wait(); s.stop = True
    if rc != 0:
        log(f"  {label}: PID {p.pid} exited with code {rc}" + (f" (signal {-rc})" if rc < 0 else ""))
    txt = Path(logfile).read_text(errors="replace")
    return rc, ("OutOfMemoryError" in txt or "CUDA out of memory" in txt), time.time() - t0, s.peak, p.pid


def set_aside(path, why):
    dest = path.with_name(path.name + f".partial_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    path.rename(dest)
    log(f"{path.relative_to(W)} {why}; kept as {dest.name}")
    progress(f"ADDENDUM: {path.relative_to(W)} {why}; kept as {dest.name} (not deleted); redone.")
    return dest
