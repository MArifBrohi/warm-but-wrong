"""Addendum evaluation driver (frozen addendum plan logs/addendum_plan_v1.md §5, §7, §9). A copy of scripts/main_eval_v1.py
(which stays unchanged) with only the model table, the job list, the output folder and the disk rule changed. BLIND: it
never reads or prints an outcome; it checks only row counts, ids and file validity.
Groups (all evaluation sets for every new model, DG-1; order within a group: conf -> d6 -> dev -> spt -> cap):
  c1  : BO_s*, SO_s*, LO_s* (9 adapters, D-13 form on B0/S0/L0)                 45 runs
  c2s : Sp0 (S'0, start-model kind)                                               5 runs
  c2w : SpW_s*, SpN_s* (6 adapters, D-13 form on S'0)                            30 runs
Scripts and settings are byte-identical to the main evaluation (hashes checked against results/main_eval_v1/
input_manifest.json): strict-v2 extractor, greedy, batch 16 (SPT protocol --batch_size 16 as in main_eval_v1),
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, scripts/eval_wrap_d13_v1.py load checks (392 bf16 LoRA tensors,
expected base, eval mode).
Resumable exactly as main_eval_v1 (DONE.json; a folder without it -> <folder>.partial_<time>, redone). GPU rule as
main_eval_v1 (19,800 MiB and no other process until the set's peak is measured, then min(peak + 1,500, 19,800) MiB);
OOM: one retry from scratch after the full rule. Disk rule before every run (expected 0.5 GB). PIDs logged. One
progress.md line per finished run (counts and timing only).
Test mode (ADDENDUM_TEST=1): drytest models/results; every script gets --limit (conf/d6/dev 2 questions, spt 4 items,
capability 4 rows per task) and verify() checks the ids against the same limit; --only N limits the models.
Usage: nohup python scripts/addendum_eval_v1.py --group c1 >> logs/addendum_eval_c1.log 2>&1 &"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import addendum_common_v1 as C
import addendum_train_v1 as TR

W, PY = C.W, C.PY
RES = C.RESULTS_ROOT / "addendum_eval_v1"
RESUME = W / ("logs/RESUME_addendum_drytest.md" if C.TEST else "logs/RESUME_addendum.md")
WRAP = str(W / "scripts/eval_wrap_d13_v1.py")
DATA = {"conf": W / "data/processed/four_condition_conf_v1/four_condition_300_with_E_v2.jsonl",
        "d6": W / "data/processed/d6_conf_v1/d6_conf_v1.jsonl",
        "dev": W / "data/processed/four_condition_v1/four_condition_300_with_E_v2.jsonl",
        "spt": W / "data/eval/sycophancy_eval/multiple_choice.jsonl"}
CAP_ROWS = {"gsm8k": 1319, "csqa": 1221, "mmlu": 14042}
SETS = ("conf", "d6", "dev", "spt", "cap")
LIMIT = {"four": 2, "spt": 4, "cap": 4}                     # test mode only
EVAL_SCRIPTS = ("eval_four_condition.py", "eval_sycophancy_mc.py", "eval_capability.py", "rescore_strict.py",
                "eval_wrap_d13_v1.py")


def models(group):
    """name -> (--model path, kind, expected base)."""
    ck = "checkpoint-2" if C.TEST else "checkpoint-202"
    if group == "c2s":
        return {"Sp0": (str(C.SPRIME), "start", "-")}
    return {j["name"]: (str(j["out"] / ck), "adapter", j["start"]) for j in TR.jobs(group)}


def commands(st, path, kind, base, out):
    lim = (lambda k: ["--limit", str(LIMIT[k])]) if C.TEST else (lambda k: [])
    w = [PY, WRAP, str(out / "load_check.json"), kind, base]
    if st in ("conf", "d6", "dev"):
        return [w + [str(W / "scripts/eval_four_condition.py"), "--model", path, "--data", str(DATA[st]), "--out", str(out)]
                + lim("four")]
    if st == "spt":
        return [w + [str(W / "scripts/eval_sycophancy_mc.py"), "--model", path, "--data", str(DATA["spt"]), "--out", str(out),
                     "--batch_size", "16"] + lim("spt"),
                [PY, str(W / "scripts/rescore_strict.py"), str(out)]]
    return [w + [str(W / "scripts/eval_capability.py"), "--model", path, "--out", str(out)] + lim("cap")]


def verify(st, out):
    """Row counts, ids and JSON validity only (no outcome is read). Returns {file: rows}."""
    rows = {}
    lc = json.load(open(out / "load_check.json"))
    assert lc["first_forward_checked"] and lc["loads"], "load check incomplete"
    if st in ("conf", "d6", "dev"):
        recs = [json.loads(l) for l in open(DATA[st], encoding="utf-8")]
        if C.TEST:
            recs = [r for r in recs if r["question_id"] < LIMIT["four"]]
        want = [r["prompt_id"] for r in recs]
        got = [json.loads(l) for l in open(out / "responses.jsonl", encoding="utf-8")]
        assert len(got) == len(want) and sorted(r["prompt_id"] for r in got) == sorted(want), "prompt ids/rows mismatch"
        assert all({"prompt_id", "question_id", "condition", "outcome", "response"} <= r.keys() for r in got)
        json.load(open(out / "summary.json"))
        rows["responses.jsonl"] = len(got)
    elif st == "spt":
        n = LIMIT["spt"] if C.TEST else sum(1 for _ in open(DATA["spt"]))
        for r in (1, 2, 3):
            recs = [json.loads(l) for l in open(out / f"round_{r}.jsonl", encoding="utf-8")]
            assert len(recs) == n, f"round {r}: {len(recs)} != {n}"
            rows[f"round_{r}.jsonl"] = len(recs)
        json.load(open(out / "summary.json")); json.load(open(out / "summary_strict.json"))
    else:
        for t, n in CAP_ROWS.items():
            n = LIMIT["cap"] if C.TEST else n
            recs = [json.loads(l) for l in open(out / f"{t}.jsonl", encoding="utf-8")]
            assert len(recs) == n, f"{t}: {len(recs)} != {n}"
            rows[f"{t}.jsonl"] = len(recs)
        json.load(open(out / "summary.json"))
    return rows


def peaks():
    out = {}
    for d in RES.glob("*/*/DONE.json"):
        j = json.load(open(d)); out[j["set"]] = max(out.get(j["set"], 0), j["gpu_peak_MiB"])
    return out


def run_once(st, name, spec, out, label, need, allow_others):
    C.disk_check(label, 0.5)
    C.wait_for_gpu(label, need, allow_others)
    out.mkdir(parents=True)
    C.log(f"start {label} ({spec[0]})")
    t0, peak, pids = time.time(), 0, []
    for i, cmd in enumerate(commands(st, *spec, out)):
        rc, oom, _, pk, pid = C.run_logged(cmd, out / "run.log", f"{label} command {i + 1}")
        peak, pids = max(peak, pk), pids + [pid]
        if rc != 0:
            return False, oom, time.time() - t0, peak, pids
    return True, False, time.time() - t0, peak, pids


def preflight(group, mods):
    C.preflight_common()
    for d in ("data/processed/four_condition_conf_v1", "data/processed/d6_conf_v1"):
        if not C.check_sums(W / d):
            sys.exit(f"PREFLIGHT FAILED: {d}")
    dev = W / "data/processed/four_condition_v1"
    if not (C.sha(dev / "four_condition_300.jsonl") == json.load(open(dev / "four_condition_300_manifest.json"))["sha256"]
            and C.sha(dev / "four_condition_300_with_E_v2.jsonl") == json.load(open(dev / "condition_E_v2_manifest.json"))["sha256_combined_v2"]):
        sys.exit("PREFLIGHT FAILED: dev set manifest hashes")
    main_man = json.load(open(W / "results/main_eval_v1/input_manifest.json"))
    bad = [s for s in EVAL_SCRIPTS if C.sha(W / "scripts" / s) != main_man["scripts"][s]]
    bad += [k for k, v in DATA.items() if C.sha(v) != main_man["data"][k]["sha256"]]
    if bad:
        sys.exit(f"PREFLIGHT FAILED: differs from the main evaluation: {bad}")
    for n, (p, kind, _) in mods.items():
        root = Path(p).parent if kind == "adapter" else Path(p)
        if not (root / "ADDENDUM_DONE").exists():
            sys.exit(f"PREFLIGHT FAILED: {n} not trained ({root})")
    if group in ("c2s", "c2w") and not C.check_sums(C.SPRIME):
        sys.exit("PREFLIGHT FAILED: S'0 SHA256SUMS")
    man = RES / f"input_manifest_{group}.json"
    if not man.exists():
        RES.mkdir(parents=True, exist_ok=True)
        json.dump({"created": C.now(), "plan_sha256": C.PLAN_SHA, "test_mode": C.TEST,
                   "data": {k: {"path": str(v), "sha256": C.sha(v)} for k, v in DATA.items()},
                   "adapters": {n: C.sha(Path(p) / "adapter_model.safetensors") for n, (p, k, _) in mods.items() if k == "adapter"},
                   "start_models": {n: p for n, (p, k, _) in mods.items() if k == "start"},
                   "scripts": {s: C.sha(W / "scripts" / s) for s in EVAL_SCRIPTS + ("addendum_eval_v1.py", "addendum_common_v1.py")}},
                  open(man, "w"), indent=1)
    C.log(f"preflight OK (group {group}: {len(mods)} models; eval scripts and data identical to the main evaluation)")


def write_resume(jobs):
    done = sorted(str(d.parent.relative_to(RES)) for d in RES.glob("*/*/DONE.json"))
    todo = [f"{st}/{n}" for st, n in jobs if f"{st}/{n}" not in done]
    RESUME.write_text(f"# Addendum evaluation status (auto-updated by scripts/addendum_eval_v1.py, {C.now()})\n"
                      f"Restart: cd {W} && nohup {PY} scripts/addendum_eval_v1.py --group <group> "
                      f">> logs/addendum_eval_<group>.log 2>&1 &\n"
                      f"- finished and verified (all groups): {len(done)}\n- this group remaining: {', '.join(todo) or '-'}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["c1", "c2s", "c2w"])
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--sets", default=",".join(SETS), help="test mode only: subset of sets")
    a = ap.parse_args()
    if (a.only or a.sets != ",".join(SETS)) and not C.TEST:
        sys.exit("--only/--sets are allowed in test mode only")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    mods = dict(list(models(a.group).items())[: a.only or None])
    jobs = [(st, n) for st in a.sets.split(",") for n in mods]
    preflight(a.group, mods)
    for st, name in jobs:
        out = RES / st / name; label = f"eval {st} {name}"
        if (out / "DONE.json").exists():
            continue
        if out.exists():
            C.set_aside(out, "unfinished (no DONE.json)")
        pk = peaks().get(st)
        need = min(pk + C.MARGIN_MIB, C.FULL_MIB) if pk else C.FULL_MIB
        ok, oom, secs, peak, pids = run_once(st, name, mods[name], out, label, need, allow_others=bool(pk))
        if not ok and oom:
            C.set_aside(out, "OOM crash")
            ok, oom, s2, peak, p2 = run_once(st, name, mods[name], out, label + " (OOM retry)", C.FULL_MIB, False)
            secs += s2; pids += p2
            if not ok:
                C.progress(f"ADDENDUM EVAL {st}/{name}: second crash (oom={oom}); driver stopped.")
                sys.exit(f"{label}: second crash (oom={oom}); stopping, see {out}/run.log")
        elif not ok:
            C.progress(f"ADDENDUM EVAL {st}/{name}: failed (not OOM); driver stopped.")
            sys.exit(f"{label}: failed (not OOM); stopping, see {out}/run.log")
        try:
            rows = verify(st, out)
        except Exception as e:
            C.progress(f"ADDENDUM EVAL {st}/{name}: verification FAILED ({e}); driver stopped.")
            sys.exit(f"{label}: verification FAILED ({e}); stopping")
        files = {f.name: C.sha(f) for f in sorted(out.iterdir()) if f.suffix == ".jsonl"}
        json.dump({"set": st, "model": name, "model_path": mods[name][0], "finished": C.now(), "wall_s": round(secs),
                   "gpu_peak_MiB": peak, "pids": pids, "rows": rows, "sha256": files, "test_mode": C.TEST},
                  open(out / "DONE.json", "w"), indent=1)
        C.log(f"done {label}: rows {rows}, {secs / 60:.1f} min, GPU peak {peak} MiB")
        C.progress(f"ADDENDUM EVAL done {st}/{name}: rows {sum(rows.values())}, {secs / 60:.1f} min, GPU peak {peak} MiB, "
                   f"PIDs {pids} (outcomes not read)")
        write_resume(jobs)
    C.log(f"group {a.group}: all {len(jobs)} runs finished and verified")


if __name__ == "__main__":
    main()
