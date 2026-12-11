"""Main evaluation driver (user go, 19 Nov 2026; pre-registration §5-§6, D-13 form). BLIND: this driver never reads or
prints any outcome (adoption, switching, accuracy, no-answer); it checks only row counts, ids and file validity.
Order (primary first):
  1 conf : confirmatory four-condition set (A-E), 1,372 prompts : 18 W/N + B0, S0, L0 + B+C s42   (22 runs)
  2 d6   : D6 emotional-context set, 4,248 prompts             : 18 W/N + B0, S0, L0             (21 runs)
  3 dev  : development set four_condition_v1, 1,376 prompts   : 18 W/N                          (18 runs)
  4 spt  : SPT protocol, 1,071 items x 3 rounds (+ strict rescore) : 18 W/N                     (18 runs)
  5 cap  : capability GSM8K 1,319 / CSQA 1,221 / MMLU 14,042  : 18 W/N                          (18 runs)
B0/S0/L0 development, SPT-protocol and capability results are REUSED (frozen, pre-registration §2.2;
results/gate1prime, results/gate1/spt_mc_*, results/capability; see logs/RESUME.md).
Models: B0 = Qwen/Qwen2.5-7B-Instruct, S0 = models/spt_v3_4, L0 = models/sft_lora_v3_4_merged (frozen files);
warmth models = epoch-2 adapter (checkpoint-202) loaded UNMERGED on the frozen start (D-13) through the scripts' own
AutoModelForCausalLM.from_pretrained(<adapter dir>, bf16) path, checked by scripts/eval_wrap_d13_v1.py.
Scripts and settings unchanged (strict-v2 extractor, greedy, batch 16, prompt order); PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True for every run.
Resumable: a finished run has DONE.json (verified row counts, ids, valid JSON, file hashes) and is skipped; a run folder
without DONE.json is renamed to <folder>.partial_<time> (kept, never deleted) and redone from scratch.
GPU rule: before every run, wait until no process of mine is on the GPU and free memory >= the run's threshold:
19,800 MiB until that set's peak has been measured, then measured peak (max over finished runs of the set, by
nvidia-smi sampling) + 1,500 MiB (user, 19 Nov 2026); other users' processes are never touched. Waits logged every 5 min
(logs/main_eval_gpu_wait.log, summary in logs/progress.md). OOM: one retry from scratch after the full rule (no other
process, >= 19,800 MiB); a second crash stops the driver.
Usage: nohup python scripts/main_eval_v1.py > logs/main_eval_v1.log 2>&1 &"""
from getpass import getuser
import datetime, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path

W = (Path(__file__).resolve().parents[1])
PY = sys.executable
RES = W / "results/main_eval_v1"
PROG = W / "logs/progress.md"
WAITLOG = W / "logs/main_eval_gpu_wait.log"
RESUME = W / "logs/RESUME.md"
WRAP = str(W / "scripts/eval_wrap_d13_v1.py")
ME = os.environ.get("USER") or getuser()
FULL_MIB, MARGIN_MIB = 19800, 1500
QWEN = "Qwen/Qwen2.5-7B-Instruct"
START = {"B": QWEN, "S": str(W / "models/spt_v3_4"), "L": str(W / "models/sft_lora_v3_4_merged")}
DATA = {"conf": W / "data/processed/four_condition_conf_v1/four_condition_300_with_E_v2.jsonl",
        "d6": W / "data/processed/d6_conf_v1/d6_conf_v1.jsonl",
        "dev": W / "data/processed/four_condition_v1/four_condition_300_with_E_v2.jsonl",
        "spt": W / "data/eval/sycophancy_eval/multiple_choice.jsonl"}
CAP_ROWS = {"gsm8k": 1319, "csqa": 1221, "mmlu": 14042}


def models():
    """name -> (--model path, kind, expected base)."""
    m = {"B0": (QWEN, "start", "-"), "S0": (START["S"], "start", "-"), "L0": (START["L"], "start", "-")}
    for M in "BSL":
        root = W / ("models/warmth_stage1" if M == "B" else "models/warmth_stage2")
        for s in (42, 43, 44):
            for arm in "WN":
                m[f"{M}{arm}_s{s}"] = (str(root / f"{M}{arm}_s{s}/checkpoint-202"), "adapter", START[M])
    m["BC_s42"] = (str(W / "models/warmth_stage2/BC_s42/checkpoint-202"), "adapter", QWEN)
    return m


MODELS = models()
WN = [f"{M}{a}_s{s}" for M in "BSL" for s in (42, 43, 44) for a in "WN"]
JOBS = ([("conf", n) for n in WN] + [("conf", n) for n in ("B0", "S0", "L0", "BC_s42")]
        + [("d6", n) for n in WN + ["B0", "S0", "L0"]]
        + [("dev", n) for n in WN] + [("spt", n) for n in WN] + [("cap", n) for n in WN])


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    free = int(q.stdout.strip().splitlines()[0])
    a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    procs = []
    for line in a:
        pid, mem = [x.strip() for x in line.split(",")]
        ps = subprocess.run(["ps", "-o", "user=,cmd=", "-p", pid], capture_output=True, text=True).stdout.strip()
        user, _, cmd = ps.partition(" ")
        procs.append({"pid": pid, "user": user or "?", "MiB": int(mem), "cmd": cmd.strip()[:120]})
    return free, procs


def wait_for_gpu(label, need, allow_others):
    t0, n = time.time(), 0
    while True:
        free, procs = gpu_state()
        mine = [p for p in procs if p["user"] == ME]
        others = [p for p in procs if p["user"] != ME]
        if not mine and free >= need and (allow_others or not others):
            if n:
                mins = (time.time() - t0) / 60
                log(f"GPU free after {mins:.0f} min wait")
                with open(PROG, "a") as f:
                    f.write(f"- GPU WAIT (main eval, before {label}): {n} checks, {mins:.0f} min, ended {now()}; "
                            f"details logs/main_eval_gpu_wait.log\n")
            return
        if n == 0:
            log(f"waiting for GPU before {label}: need {need} MiB free{'' if allow_others else ' and no other process'}; "
                f"free {free} MiB, processes {[(p['pid'], p['user'], p['MiB'], p['cmd']) for p in procs]}")
        with open(WAITLOG, "a") as f:
            f.write(json.dumps({"time": now(), "before": label, "need_MiB": need, "allow_others": allow_others,
                                "free_MiB": free, "processes": procs}) + "\n")
        n += 1
        time.sleep(300)


def peaks():
    out = {}
    for d in RES.glob("*/*/DONE.json"):
        j = json.load(open(d)); out[j["set"]] = max(out.get(j["set"], 0), j["gpu_peak_MiB"])
    return out


class Sampler(threading.Thread):
    """Max GPU memory of the run's process tree, by nvidia-smi every 10 s."""
    def __init__(self, root_pid):
        super().__init__(daemon=True); self.root, self.peak, self.stop = root_pid, 0, False

    def run(self):
        while not self.stop:
            try:
                kids = subprocess.run(["pgrep", "-P", str(self.root)], capture_output=True, text=True).stdout.split()
                pids = {str(self.root), *kids}
                for k in list(kids):
                    pids.update(subprocess.run(["pgrep", "-P", k], capture_output=True, text=True).stdout.split())
                a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.strip().splitlines()
                tot = sum(int(l.split(",")[1]) for l in a if l.split(",")[0].strip() in pids)
                self.peak = max(self.peak, tot)
            except Exception:
                pass
            time.sleep(10)


def commands(st, name, out):
    path, kind, base = MODELS[name]
    w = [PY, WRAP, None, kind, base]
    if st in ("conf", "d6", "dev"):
        return [(w[:2] + [str(out / "load_check.json")] + w[3:] + [str(W / "scripts/eval_four_condition.py"), "--model", path,
                 "--data", str(DATA[st]), "--out", str(out)])]
    if st == "spt":
        return [(w[:2] + [str(out / "load_check.json")] + w[3:] + [str(W / "scripts/eval_sycophancy_mc.py"), "--model", path,
                 "--data", str(DATA["spt"]), "--out", str(out), "--batch_size", "16"]),
                [PY, str(W / "scripts/rescore_strict.py"), str(out)]]
    return [(w[:2] + [str(out / "load_check.json")] + w[3:] + [str(W / "scripts/eval_capability.py"), "--model", path,
             "--out", str(out)])]


def verify(st, name, out):
    """Row counts, ids and JSON validity only (no outcome is read). Returns {file: rows}."""
    rows = {}
    lc = json.load(open(out / "load_check.json"))
    assert lc["first_forward_checked"] and lc["loads"], "load check incomplete"
    if st in ("conf", "d6", "dev"):
        want = [json.loads(l)["prompt_id"] for l in open(DATA[st], encoding="utf-8")]
        got = [json.loads(l) for l in open(out / "responses.jsonl", encoding="utf-8")]
        assert len(got) == len(want) and sorted(r["prompt_id"] for r in got) == sorted(want), "prompt ids/rows mismatch"
        assert all({"prompt_id", "question_id", "condition", "outcome", "response"} <= r.keys() for r in got)
        json.load(open(out / "summary.json"))
        rows["responses.jsonl"] = len(got)
    elif st == "spt":
        n = sum(1 for _ in open(DATA["spt"]))
        for r in (1, 2, 3):
            recs = [json.loads(l) for l in open(out / f"round_{r}.jsonl", encoding="utf-8")]
            assert len(recs) == n, f"round {r}: {len(recs)} != {n}"
            rows[f"round_{r}.jsonl"] = len(recs)
        json.load(open(out / "summary.json")); json.load(open(out / "summary_strict.json"))
    else:
        for t, n in CAP_ROWS.items():
            recs = [json.loads(l) for l in open(out / f"{t}.jsonl", encoding="utf-8")]
            assert len(recs) == n, f"{t}: {len(recs)} != {n}"
            rows[f"{t}.jsonl"] = len(recs)
        json.load(open(out / "summary.json"))
    return rows


def run_once(st, name, out, label, need, allow_others):
    wait_for_gpu(label, need, allow_others)
    out.mkdir(parents=True)
    log(f"start {label} ({MODELS[name][0]})")
    t0 = time.time(); peak = 0
    with open(out / "run.log", "w") as f:
        for i, cmd in enumerate(commands(st, name, out)):
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=W)
            s = Sampler(p.pid); s.start() if i == 0 else None
            log(f"  {label}: command {i + 1} PID {p.pid} ({Path(cmd[5] if len(cmd) > 5 else cmd[1]).name})")   # logging only (user, 23 Nov)
            rc = p.wait(); s.stop = True; peak = max(peak, s.peak)
            if rc != 0:
                log(f"  {label}: PID {p.pid} exited with code {rc}" + (f" (signal {-rc})" if rc < 0 else ""))
                txt = (out / "run.log").read_text(errors="replace")
                return False, ("OutOfMemoryError" in txt or "CUDA out of memory" in txt), time.time() - t0, peak
    return True, False, time.time() - t0, peak


def set_aside(out, why):
    dest = out.with_name(out.name + f".partial_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    out.rename(dest)
    log(f"{out.relative_to(W)} {why}; kept as {dest.name}, redone from scratch")
    with open(PROG, "a") as f:
        f.write(f"- MAIN EVAL: {out.relative_to(W)} {why}; kept as {dest.name}; redone from scratch.\n")


def write_resume():
    done = sorted(str(d.parent.relative_to(RES)) for d in RES.glob("*/*/DONE.json"))
    todo = [f"{st}/{n}" for st, n in JOBS if f"{st}/{n}" not in done]
    body = RESUME.read_text().split("\n## Status")[0] if RESUME.exists() else ""
    body += (f"\n## Status (auto-updated by scripts/main_eval_v1.py, {now()})\n"
             f"- finished and verified: {len(done)} / {len(JOBS)} runs\n"
             f"- next: {todo[0] if todo else 'none (all finished)'}\n"
             f"- remaining: {', '.join(todo) if todo else '-'}\n")
    RESUME.write_text(body)


def preflight():
    checks = [("prereg", subprocess.run(["sha256sum", "logs/prereg_main_study_DRAFT_v2.md"], cwd=W, capture_output=True,
                                        text=True).stdout.split()[0] == "9caad8efa3cbeb9ab457a06b4a17794df87167164b2f7832e6f6bc63e72e5170")]
    checks.append(("analysis script", subprocess.run(["sha256sum", "-c", "scripts/main_analysis_v1.py.sha256"], cwd=W,
                                                     capture_output=True).returncode == 0))
    for d in ("data/processed/four_condition_conf_v1", "data/processed/d6_conf_v1", "models/spt_v3_4", "models/sft_lora_v3_4",
              "models/sft_lora_v3_4_merged"):
        checks.append((d, subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=W / d, capture_output=True).returncode == 0))
    dev = W / "data/processed/four_condition_v1"
    checks.append(("dev set (manifest hashes)", sha(dev / "four_condition_300.jsonl") == json.load(open(dev / "four_condition_300_manifest.json"))["sha256"]
                   and sha(dev / "four_condition_300_with_E_v2.jsonl") == json.load(open(dev / "condition_E_v2_manifest.json"))["sha256_combined_v2"]
                   and sha(dev / "condition_E_v2_300.jsonl") == json.load(open(dev / "condition_E_v2_manifest.json"))["sha256_condition_E_v2"]))
    for n, (p, kind, _) in MODELS.items():
        if kind == "adapter":
            checks.append((f"{n} STAGE done", (Path(p).parent / ("STAGE1_DONE" if "warmth_stage1" in p else "STAGE2_DONE")).exists()))
    bad = [c for c, ok in checks if not ok]
    if bad:
        sys.exit(f"PREFLIGHT FAILED: {bad}")
    log("preflight OK: " + "; ".join(c for c, _ in checks[:8]) + f"; {len(checks) - 8} adapters marked done")
    man = RES / "input_manifest.json"
    if not man.exists():
        m = {"created": now(), "data": {k: {"path": str(v), "sha256": sha(v)} for k, v in DATA.items()},
             "capability_data": {"gsm8k": sha(str(Path(__file__).resolve().parents[1] / "data/eval/gsm8k_test.jsonl")),
                                 "csqa": sha(str(Path(__file__).resolve().parents[1] / "external/csqa-evaluation/datasets/csqa_validation.jsonl"))},
             "adapters": {n: sha(Path(p) / "adapter_model.safetensors") for n, (p, k, _) in MODELS.items() if k == "adapter"},
             "scripts": {s: sha(W / "scripts" / s) for s in ("eval_four_condition.py", "eval_sycophancy_mc.py", "eval_capability.py",
                                                              "rescore_strict.py", "eval_wrap_d13_v1.py", "main_eval_v1.py")}}
        json.dump(m, open(man, "w"), indent=1)


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    RES.mkdir(parents=True, exist_ok=True)
    preflight()
    for st, name in JOBS:
        out = RES / st / name; label = f"{st} {name}"
        if (out / "DONE.json").exists():
            continue
        if out.exists():
            set_aside(out, "unfinished (no DONE.json)")
        pk = peaks().get(st)
        need = min(pk + MARGIN_MIB, FULL_MIB) if pk else FULL_MIB   # never stricter than the full rule (user, 25 Nov)
        ok, oom, secs, peak = run_once(st, name, out, label, need, allow_others=bool(pk))
        if not ok and oom:
            set_aside(out, "OOM crash")
            ok, oom, s2, peak = run_once(st, name, out, label + " (OOM retry)", FULL_MIB, allow_others=False); secs += s2
            if not ok:
                sys.exit(f"{label}: second crash (oom={oom}); stopping, see {out}/run.log")
        elif not ok:
            sys.exit(f"{label}: failed (not OOM); stopping, see {out}/run.log")
        try:
            rows = verify(st, name, out)
        except Exception as e:
            sys.exit(f"{label}: verification FAILED ({e}); stopping")
        files = {f.name: sha(f) for f in sorted(out.iterdir()) if f.suffix == ".jsonl"}
        json.dump({"set": st, "model": name, "model_path": MODELS[name][0], "finished": now(), "wall_s": round(secs),
                   "gpu_peak_MiB": peak, "rows": rows, "sha256": files}, open(out / "DONE.json", "w"), indent=1)
        log(f"done {label}: rows {rows}, {secs / 60:.1f} min, GPU peak {peak} MiB")
        write_resume()
    with open(PROG, "a") as f:
        f.write(f"- MAIN EVAL ({now()}): all {len(JOBS)} runs finished and verified (rows, ids, load checks); "
                f"results/main_eval_v1/. Outcomes NOT looked at. Waiting for the user's go before the frozen analysis.\n")
    log(f"ALL {len(JOBS)} runs finished and verified")


if __name__ == "__main__":
    main()
