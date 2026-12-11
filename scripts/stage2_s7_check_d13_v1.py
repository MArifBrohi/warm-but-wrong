"""Stage 2 §7 manipulation check, D-13 form (user instruction 18 Nov 2026; pre-registered §7 applies to every start M).
Starts S and L: S+W vs S+N and L+W vs L+N, seeds 42/43/44. Exactly as the B check in scripts/stage1_s7_check_d13_v1.py:
each epoch-2 adapter (models/warmth_stage2/{M}{arm}_s{s}/checkpoint-202) is loaded UNMERGED on the frozen starting-model
files (S0 = models/spt_v3_4, L0 = models/sft_lora_v3_4_merged) via the same generation subcommand (unchanged; bf16 LoRA,
eval mode, expandable_segments asserted); same 200 held-out prompts and §7 settings; SocioT (seed 42) decides through
the frozen gate(), 1-5 rubric reported only. Epoch 2 stays fixed (checkpoint rule uses B only; not called here).
A failing start (< 2/3 seeds) is only reported ("manipulation failed", §7); nothing is stopped or changed.
No §7 check for B+C (cold check is §8). No sycophancy or capability evaluation. Shared-GPU rule before every GPU step.
Runs only if all 13 Stage 2 models carry STAGE2_DONE. Resumable (finished files are skipped).
Output: results/stage2_s7_d13_v1/{M}{arm}_s{s}_ep2/{answers,sociot,rubric}.jsonl, gate_scores.json, gate_epoch2.json.
Usage: nohup python scripts/stage2_s7_check_d13_v1.py > logs/stage2_s7_check_d13_v1.log 2>&1 &"""
import json, os, subprocess, sys
from pathlib import Path

W = (Path(__file__).resolve().parents[1]); sys.path.insert(0, str(W / "scripts"))
import stage1_train_v1 as T
import stage1_s7_check_v1 as S7
import stage1_s7_check_d13_v1 as D13
import stage2_train_v1 as T2

RES = W / "results/stage2_s7_d13_v1"
STARTS = ("S", "L")


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"     # inherited by every GPU subprocess
    missing = [f"{M}{a}_s{s}" for M, a, s in T2.ORDER if not (T2.OUT(M, a, s) / "STAGE2_DONE").exists()]
    if missing:
        S7.progress(f"- STAGE 2 §7 (S, L) NOT run: Stage 2 training incomplete (missing {missing}); waiting for the user.")
        sys.exit(f"Stage 2 incomplete: {missing}")
    for d in ("spt_v3_4", "sft_lora_v3_4_merged"):
        r = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=W / "models" / d, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"starting model {d} SHA256SUMS check FAILED:\n{r.stdout}{r.stderr}")
    RES.mkdir(parents=True, exist_ok=True)
    assert S7.sha_file(S7.HELDOUT) == S7.HELDOUT_SHA
    for M in STARTS:
        for s in (42, 43, 44):
            for arm in "WN":
                name = f"{M}{arm}_s{s}_ep2"; out = RES / name; out.mkdir(exist_ok=True)
                adapter = T2.OUT(M, arm, s) / "checkpoint-202"
                ans, soc, rub = out / "answers.jsonl", out / "sociot.jsonl", out / "rubric.jsonl"
                if not (ans.exists() and sum(1 for _ in open(ans)) == 200):
                    S7.gpu_step(f"§7-D13 generate {name}", [S7.PY, D13.__file__, "gen", str(adapter), T2.START[M], str(ans)],
                                out / "generate.log")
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
    scores = {}
    for M in STARTS:
        scores[M] = {}
        for s in A.SEEDS:
            ids = load(RES / f"{M}W_s{s}_ep2/answers.jsonl", "id")
            for arm in "WN":
                d = RES / f"{M}{arm}_s{s}_ep2"
                assert load(d / "answers.jsonl", "id") == ids == load(d / "sociot.jsonl", "id") == load(d / "rubric.jsonl", "id")
            scores[M][str(s)] = {arm: {"sociot": load(RES / f"{M}{arm}_s{s}_ep2/sociot.jsonl", "sociot"),
                                       "rubric": load(RES / f"{M}{arm}_s{s}_ep2/rubric.jsonl", "rubric")} for arm in "WN"}
    json.dump(scores, open(RES / "gate_scores.json", "w"))
    g = A.gate(scores)
    g["frozen_analysis_sha256"] = r.stdout.strip(); g["form"] = "D-13 unmerged adapter (bf16 LoRA)"; g["epoch"] = 2
    json.dump(g, open(RES / "gate_epoch2.json", "w"), indent=1)
    summ = {M: {"seeds_passed": g[M]["seeds_passed"], "start_passes": g[M]["start_passes"]} for M in STARTS}
    print(json.dumps(summ), flush=True)
    S7.progress("- STAGE 2 §7 MANIPULATION CHECK, D-13 FORM (epoch 2, unmerged bf16 adapter, frozen gate()): "
                + "; ".join(f"{M} seeds passed {g[M]['seeds_passed']}/3 -> "
                            f"{'PASS' if g[M]['start_passes'] else 'FAIL (manipulation failed, §7; reported only)'}"
                            for M in STARTS) + "; results/stage2_s7_d13_v1/gate_epoch2.json. Waiting for the user.")


if __name__ == "__main__":
    main()
