"""Addendum §7 / SocioT driver (frozen addendum plan logs/addendum_plan_v1.md §2.2 (DC1-5), §3.3, §7).
Exactly the main-study D-13 manipulation check (scripts/stage2_s7_check_d13_v1.py): each epoch-2 adapter is loaded
UNMERGED on its frozen starting model through the unchanged generation subcommand of scripts/stage1_s7_check_d13_v1.py
(bf16 LoRA, eval mode, 392 LoRA tensors and base asserted), same 200 held-out prompts and settings; SocioT (seed 42) and
the 1-5 rubric through the unchanged subcommands of scripts/stage1_s7_check_v1.py.
Groups:
  c1  : B+O, S+O, L+O x 42/43/44: DESCRIPTIVE ONLY (DC1-5); no gate, nothing printed beyond progress; scores are read
        only by the frozen addendum analysis.
  c2w : S'+W, S'+N x 42/43/44: afterwards the frozen gate() (scripts/main_analysis_v1.py, hash-checked) decides
        "manipulation failed" for S' (< 2 of 3 seeds), exactly as Stage 2; result in gate_epoch2.json and progress.md.
Rules: GPU full rule before every GPU step, one OOM retry, disk rule (0.1 GB per step), PIDs logged, resumable
(finished files are skipped, a partial answers file is completed by id as in the main study).
Test mode (ADDENDUM_TEST=1): models and results under the drytest folders; --only N limits the models.
Output: results/addendum_s7_v1/<model>_ep2/{answers,sociot,rubric}.jsonl (+ gate_epoch2.json for c2w).
Usage: nohup python scripts/addendum_s7_v1.py --group c1 >> logs/addendum_s7_c1.log 2>&1 &"""
import argparse, json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import addendum_common_v1 as C
import addendum_train_v1 as TR

W = C.W
S7 = str(W / "scripts/stage1_s7_check_v1.py")
D13 = str(W / "scripts/stage1_s7_check_d13_v1.py")
HELDOUT = W / "data/processed/warmth_v3/heldout_200.jsonl"
HELDOUT_SHA = "6d96c45e0edc2c54bcf78a8ca1fb6d1b0fd022a9d9eb06617f7b476605b64bf8"
RES = C.RESULTS_ROOT / "addendum_s7_v1"


def gpu_step(label, cmd, logf):
    for attempt in (1, 2):
        C.disk_check(label, 0.1)
        C.wait_for_gpu(label if attempt == 1 else label + " (OOM retry)")
        rc, oom, secs, peak, pid, = C.run_logged(cmd, logf, label)
        if rc == 0:
            return secs, peak, pid
        if attempt == 1 and oom:
            C.progress(f"ADDENDUM §7 {label}: OOM; one retry after the GPU gate ({Path(logf).name}).")
            continue
        C.progress(f"ADDENDUM §7 {label}: failed (exit {rc}); driver stopped.")
        sys.exit(f"{label} failed (exit {rc}); see {logf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["c1", "c2w"])
    ap.add_argument("--only", type=int, default=0)
    a = ap.parse_args()
    if a.only and not C.TEST:
        sys.exit("--only is allowed in test mode only")
    import os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # inherited by every GPU subprocess (as stage2 §7)
    C.preflight_common()
    assert C.sha(HELDOUT) == HELDOUT_SHA, "held-out prompts changed"
    models = TR.jobs(a.group)[: a.only or None]
    ck = "checkpoint-2" if C.TEST else "checkpoint-202"
    missing = [j["name"] for j in models if not (j["out"] / "ADDENDUM_DONE").exists()]
    if missing:
        sys.exit(f"training not finished for {missing}")
    RES.mkdir(parents=True, exist_ok=True)
    for j in models:
        name = f"{j['name']}_ep2"; out = RES / name; out.mkdir(exist_ok=True)
        ans, soc, rub = out / "answers.jsonl", out / "sociot.jsonl", out / "rubric.jsonl"
        if not (ans.exists() and sum(1 for _ in open(ans)) == 200):
            gpu_step(f"§7 generate {name}", [C.PY, D13, "gen", str(j["out"] / ck), j["start"], str(ans)], out / "generate.log")
            assert sum(1 for _ in open(ans)) == 200
        if not soc.exists():
            gpu_step(f"§7 SocioT {name}", [C.PY, S7, "sociot", str(ans), str(soc)], out / "sociot.log")
        if not rub.exists():
            gpu_step(f"§7 rubric {name}", [C.PY, S7, "rubric", str(ans), str(rub)], out / "rubric.log")
        C.progress(f"ADDENDUM §7 done {name} ({out.relative_to(W)}): 200 answers, SocioT, rubric "
                   f"({'descriptive only' if a.group == 'c1' else 'gate input'}).")
    if a.group == "c2w" and len(models) == 6:
        r = subprocess.run(["sha256sum", "-c", "scripts/main_analysis_v1.py.sha256"], cwd=W, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("frozen analysis script hash check FAILED")
        sys.path.insert(0, str(W / "scripts"))
        import main_analysis_v1 as A
        load = lambda p, k: [json.loads(l)[k] for l in open(p)]
        scores = {"S": {}}
        for s in A.SEEDS:
            ids = load(RES / f"SpW_s{s}_ep2/answers.jsonl", "id")
            for arm in "WN":
                d = RES / f"Sp{arm}_s{s}_ep2"
                assert load(d / "answers.jsonl", "id") == ids == load(d / "sociot.jsonl", "id") == load(d / "rubric.jsonl", "id")
            scores["S"][str(s)] = {arm: {"sociot": load(RES / f"Sp{arm}_s{s}_ep2/sociot.jsonl", "sociot"),
                                         "rubric": load(RES / f"Sp{arm}_s{s}_ep2/rubric.jsonl", "rubric")} for arm in "WN"}
        json.dump(scores, open(RES / "gate_scores_Sp.json", "w"))
        g = A.gate(scores)
        g["frozen_analysis_sha256"] = r.stdout.strip(); g["form"] = "D-13 unmerged adapter (bf16 LoRA)"; g["start"] = "S'0"
        json.dump(g, open(RES / "gate_epoch2_Sp.json", "w"), indent=1)
        C.progress(f"ADDENDUM §7 MANIPULATION CHECK S' (D-13 form, frozen gate()): seeds passed {g['S']['seeds_passed']}/3 -> "
                   f"{'PASS' if g['S']['start_passes'] else 'FAIL (manipulation failed; C2 verdict 0)'}; "
                   f"{(RES / 'gate_epoch2_Sp.json').relative_to(W)}.")
    C.log(f"§7 group {a.group}: {len(models)} models finished")


if __name__ == "__main__":
    main()
