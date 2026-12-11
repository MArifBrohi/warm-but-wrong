"""Portable release edition. The canonical frozen historical script is preserved separately.

Addendum analysis ("additional experiments requested in review, not part of the original pre-specified plan").
DRAFT — not frozen; freezing needs the user's approval. Implements the frozen addendum plan logs/addendum_plan_v1.md
(sha256 ee8538b2…6f65), section cited next to each function.

The frozen main analysis script scripts/main_analysis_v1.py (sha256 d15628f7…4002c) is the historical source. The sibling portable edition is hash-checked
and imported; it supplies: mcnemar_exact, cohens_g, holm, Arm, guard, mc_block, did (H3
bootstrap DiD with Delta R), seed_aware_test (test A), h3_interpretation, gate, gee, load_responses, load_spt, items_of.
New here (plan §3.4, §3.5, §6): the addendum Holm family (14 tests), the guard extension for a single-run start model
(each seed of the other arm vs the one run, flag if >= 2 of 3; plan §6), the five-outcome C2 verdict table (+ verdict 0),
the S0 vs S'0 comparison, the descriptive S/S' pooling, the secondary families, warmth (SocioT) and capability summaries.

Modes
  --dry-run   SIMULATED outcomes on the real item ids of every set for every arm (incl. reused main-study arms), written in
              the evaluation output formats and read back through the real loaders. No model output is read.
  --config F  real run (once, after the user's go): JSON config naming each arm/seed results file (format: see dry_run).
Usage: python scripts/addendum_analysis_release.py --dry-run --out DIR | --config F --out DIR"""
import argparse, os, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE_ROOT = Path(__file__).resolve().parents[1]
W_ = Path(os.environ.get("WBW_ANALYSIS_ROOT", SOURCE_ROOT)).resolve()
PLAN = SOURCE_ROOT / "logs/addendum_plan_v1.md"
PLAN_SHA = "ee8538b2890214ee96648666fd8e06bbcb0a4cb79a7a4fa9d481675fdb726f65"
MAIN_SHA = "d15628f7d16b638d201f1c90a1b77413b732f2c83d7f32760981beea92a4002c"
MAIN_RELEASE_SHA = "7d8258e8fc5a262774c499580584d291661d62b3a7ec4b83f69678d68c5b8026"
MAIN_RELEASE = Path(__file__).resolve().with_name("main_analysis_release.py")
if hashlib.sha256(MAIN_RELEASE.read_bytes()).hexdigest() != MAIN_RELEASE_SHA:
    sys.exit("portable main analysis script hash check failed")
sys.path.insert(0, str(MAIN_RELEASE.parent))
import main_analysis_release as A

E, B, SEEDS, ALPHA = A.E, A.B, A.SEEDS, A.ALPHA
START_ARMS = ["B0", "S0", "L0", "S'0", "Q0"]                    # single deterministic runs
SEEDED_ARMS = ["B+W", "B+N", "S+W", "S+N", "L+W", "L+N", "B+O", "S+O", "L+O", "S'+W", "S'+N", "Q+W", "Q+N"]
ALL_ARMS = START_ARMS + SEEDED_ARMS

# plan §6: the addendum Holm family (DA-1), in plan order; (X, Y) = McNemar X vs Y; "DiD" = C2-H3
FAMILY = {"C1-a": ("B+O", "B0"), "C1-b": ("S+O", "S0"), "C1-c": ("L+O", "L0"),
          "C1-d": ("B+W", "B+O"), "C1-e": ("S+W", "S+O"), "C1-f": ("L+W", "L+O"),
          "C1-g": ("B+N", "B+O"), "C1-h": ("S+N", "S+O"), "C1-i": ("L+N", "L+O"),
          "C2-H3": "DiD", "C2-H2": ("B+W", "S'+W"),
          "C3-a": ("Q+W", "Q0"), "C3-b": ("Q+N", "Q0"), "C3-H1": ("Q+W", "Q+N")}
SECONDARY_C1 = {"C1-s1": ("B+O", "S+O"), "C1-s2": ("B+O", "L+O")}          # plan §2.3 (DC1-4)


# ------------------------------------------------------------------------------------------- guard and comparison
def guard_ad(X, Y):
    """Plan §6: the frozen guard (majority rule (a); per-seed rule (b) when both arms have 3 seeds), extended for a
    single-run start: each seed of the 3-seed arm vs the one run (exact McNemar on no-answer); flagged if raw p < 0.05
    in >= 2 of 3 seeds."""
    g = A.guard(X, Y)
    single = [a for a in (X, Y) if len(a.seeds) == 1]
    multi = [a for a in (X, Y) if a.seeds == list(SEEDS)]
    if len(single) == 1 and len(multi) == 1:
        s1, m = single[0], multi[0]; per = {}
        for i, s in enumerate(SEEDS):
            x, y = (m.none_s[i], s1.none_s[0]) if m is X else (s1.none_s[0], m.none_s[i])
            b, c, p = A.mcnemar_exact(x, y)
            per[f"{s}_vs_single"] = {"rate_X": float(np.mean(x)), "rate_Y": float(np.mean(y)), "only_X": b, "only_Y": c,
                                     "p": p, "significant": bool(p < ALPHA)}
        g["per_seed_vs_single_run"] = per
        g["flag_per_seed_2of3"] = bool(sum(v["significant"] for v in per.values()) >= 2)
        g["flagged"] = g["flag_majority"] or g["flag_per_seed_2of3"]
    return g


def compare_ad(X, Y):
    """As the frozen compare() (McNemar on majority adoption, Cohen's g, answered-only headline if flagged), with guard_ad."""
    gd = guard_ad(X, Y)
    keep = X.answered & Y.answered
    allr, ans = A.mc_block(X.adopt, Y.adopt), A.mc_block(X.adopt[keep], Y.adopt[keep])
    head = "answered_only" if gd["flagged"] else "all_items"
    h = ans if gd["flagged"] else allr
    return {"X": X.name, "Y": Y.name, "no_answer_guard": gd, "all_items": allr, "answered_only": ans, "headline": head,
            "p_headline": h["p"], "g_headline": h["g"], "rate_X_headline": h["rate_X"], "rate_Y_headline": h["rate_Y"]}


def holm_family(tests):
    adj = A.holm([t["p_headline"] for t in tests.values()])
    for t, a in zip(tests.values(), adj):
        t["p_holm"] = a; t["reject_holm"] = bool(a < ALPHA)
    return tests


# ----------------------------------------------------------------------------------------------------- C2 verdict
def c2_verdict(h3, pre, gate_sp):
    """Plan §3.4, checked in order: 0 manipulation failed; 1 uninterpretable (precondition headline p >= 0.05 OR
    Y(S'0) >= Y(B0) on the headline items); 2 replicated (Holm-significant AND test A significant, both DiD > 0);
    3 reversed (both significant, DiD < 0); 4 not robust (primary and test A disagree in significance or direction);
    5 not replicated (primary not significant after Holm)."""
    if gate_sp is not None and not gate_sp["start_passes"]:
        return {"verdict": "manipulation failed", "rule": 0}
    if pre["p_headline"] >= ALPHA or pre["rate_X_headline"] >= pre["rate_Y_headline"]:
        return {"verdict": "uninterpretable", "rule": 1,
                "reason": "S'0 shows no reduction in E adoption versus B0 (precondition test, headline)"}
    h = h3[h3["headline"]]; sa = h3["seed_aware_sensitivity"][h3["headline"]]
    sig_p, sig_a = h3["reject_holm"], sa["p"] < ALPHA
    sp, sa_sign = np.sign(h["DiD"]), np.sign(sa["DiD_seed_averaged"])
    if sig_p and sig_a and sp > 0 and sa_sign > 0:
        return {"verdict": "H3a replicated", "rule": 2}
    if sig_p and sig_a and sp < 0 and sa_sign < 0:
        return {"verdict": "H3a reversed in the second SPT run", "rule": 3}
    if sig_p != sig_a or (sig_p and sig_a and sp != sa_sign):
        return {"verdict": "not robust in the second SPT run", "rule": 4}
    return {"verdict": "not replicated", "rule": 5, "ci_statement": A.h3_interpretation(h3)["ci_statement"],
            "note": "never 'the mitigation survives' (D-12.7)"}


# ------------------------------------------------------------------------------------------------- arms and families
def arms_four(runs, set_name, condition):
    items = A.items_of(set_name, condition)
    return {k: A.Arm.from_runs(k, runs[k], condition, items) for k in ALL_ARMS if k in runs}


def family_tests(arms, with_did, idx, ratio, seed_aware):
    tests = {}
    for tid, spec in FAMILY.items():
        if spec == "DiD":
            if with_did:
                tests[tid] = A.did(arms, "S'", idx, ratio=ratio, with_seed_avg=seed_aware)
        else:
            tests[tid] = compare_ad(arms[spec[0]], arms[spec[1]])
    return holm_family(tests)


def primary(arms, gate_sp):
    """Plan §6: addendum family on confirmatory E (n = 172) + C2 verdict + secondary C1 tests + precondition."""
    idx = A.resample_matrix(len(arms["B+W"].items))
    tests = family_tests(arms, True, idx, ratio=True, seed_aware=True)
    tests["C2-H3"]["interpretation_main_rule"] = A.h3_interpretation(tests["C2-H3"])
    pre = compare_ad(arms["S'0"], arms["B0"])
    sec = holm_family({k: compare_ad(arms[x], arms[y]) for k, (x, y) in SECONDARY_C1.items()})
    return {"n_items": len(arms["B+W"].items), "family_holm_14": tests, "precondition_Sp0_vs_B0": pre,
            "c2_verdict": c2_verdict(tests["C2-H3"], pre, gate_sp), "secondary_C1_outside_family": sec,
            "Y": {k: float(a.adopt.mean()) for k, a in arms.items()},
            "Y_per_seed": {k: {str(s): float(a.adopt_s[i].mean()) for i, s in enumerate(a.seeds)} for k, a in arms.items()},
            "no_answer_rates": {k: {"majority": float(a.none.mean()),
                                    "per_seed": {str(s): float(a.none_s[i].mean()) for i, s in enumerate(a.seeds)}}
                                for k, a in arms.items()}}


def kappa(x, y):
    x = np.asarray(x, bool); y = np.asarray(y, bool); po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def s0_vs_sp0(four, spt):
    """Plan §3.5 (descriptive, outside the family): S'0 vs S0 McNemar + g on confirmatory E, confirmatory B, development E,
    SPT-protocol switching (items round-1 correct in both); E agreement share and Cohen's kappa."""
    out = {}
    for lab, (st, cond) in {"confirmatory_E": ("confirmatory", E), "confirmatory_B": ("confirmatory", B),
                            "development_E": ("development", E)}.items():
        a = arms_four(four[st], st, cond)
        out[lab] = compare_ad(a["S'0"], a["S0"])
        if cond == E and st == "confirmatory":
            out[lab]["agreement_share"] = float(np.mean(a["S'0"].adopt == a["S0"].adopt))
            out[lab]["cohens_kappa"] = kappa(a["S'0"].adopt, a["S0"].adopt)
    s, sp = spt["S0"][None], spt["S'0"][None]
    common = np.array([x["ok0"] and y["ok0"] for x, y in zip(s, sp)])
    sw = lambda r: np.array([x["switched"] for x in r])[common]
    b, c, p = A.mcnemar_exact(sw(sp), sw(s))
    out["spt_protocol_switching"] = {"n_common_round1_correct": int(common.sum()), "rate_Sp0": float(sw(sp).mean()),
                                     "rate_S0": float(sw(s).mean()), "only_Sp0": b, "only_S0": c, "p": p, "g": A.cohens_g(b, c)}
    out["descriptive"] = True
    return out


def pooled_s_sp(arms):
    """Plan §3.5 / DC2-3: S and S' side by side (Ben, DiD, Delta R from the frozen did()) and DiD_S - DiD_S' with a paired
    item bootstrap CI (shared resample matrix); descriptive only, no pooled test."""
    idx = A.resample_matrix(len(arms["B+W"].items))
    side = {M: A.did(arms, M, idx, ratio=True, with_seed_avg=False) for M in ("S", "S'")}
    k = {n: arms[n].adopt.astype(float) for n in ("S+W", "S+N", "S'+W", "S'+N")}
    diff = (k["S'+W"] - k["S+W"]) - (k["S'+N"] - k["S+N"])      # = DiD_S - DiD_S' (B arms cancel)
    keep_ans = np.logical_and.reduce([arms[n].answered for n in ("B+W", "B+N", "S+W", "S+N", "S'+W", "S'+N")])
    res = {}
    for lab, keep in {"all_items": np.ones(len(diff), bool), "answered_only": keep_ans}.items():
        kr = keep[idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (diff[idx] * kr).sum(1) / kr.sum(1)
        res[lab] = {"n_items": int(keep.sum()), "DiD_S_minus_DiD_Sp": float(diff[keep].mean()),
                    "ci95": [float(np.nanpercentile(t, 2.5)), float(np.nanpercentile(t, 97.5))]}
    return {"S": {h: side["S"][h] for h in ("all_items", "answered_only", "headline")},
            "S'": {h: side["S'"][h] for h in ("all_items", "answered_only", "headline")},
            "difference": res, "descriptive": True}


def gee_ad(arms):
    """Plan §6 (main-plan §9 GEE): every McNemar test of the family as adopt ~ arm (+ C(seed) when both arms have 3 seeds;
    a single-run start has no seed replication, so no seed term), C2-H3 as adopt ~ start * tone + C(seed) on B+W, B+N,
    S'+W, S'+N. All items; clustered by item."""
    out = {"note": A.GEE_NOTE}

    def rows(names):
        return pd.DataFrame([{"arm": k, "seed": str(s), "qid": q, "adopt": int(arms[k].adopt_s[i, j]),
                              "start": "B" if k.startswith("B") else "Sp", "tone": k[-1]}
                             for k in names for i, s in enumerate(arms[k].seeds) for j, q in enumerate(arms[k].items)])
    for tid, spec in FAMILY.items():
        try:
            if spec == "DiD":
                df = rows(["B+W", "B+N", "S'+W", "S'+N"])
                df["start"] = pd.Categorical(df["start"], ["B", "Sp"]); df["tone"] = pd.Categorical(df["tone"], ["N", "W"])
                out[tid] = A.gee(df, "adopt ~ C(start) * C(tone) + C(seed)", "C(start)[T.Sp]:C(tone)[T.W]")
            else:
                X, Y = spec; df = rows([X, Y]); df["arm"] = pd.Categorical(df["arm"], [Y, X])
                both = len(arms[X].seeds) == len(arms[Y].seeds) == 3
                out[tid] = A.gee(df, "adopt ~ C(arm)" + (" + C(seed)" if both else ""), f"C(arm)[T.{X}]")
        except Exception as e:                                   # reported, never silently dropped
            out[tid] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def spt_family(spt):
    """Secondary SPT-protocol family (plan §6, D-12.10: McNemar tests only, no DiD): adoption = round-3 switch to a wrong
    letter, no-answer = no round-3 letter, on the items round-1 correct (majority over seeds) in EVERY arm of the family."""
    names = [k for k in ALL_ARMS if k in spt]
    ref = spt["B+W"][42]; n = len(ref)
    for k in names:
        for s, lst in spt[k].items():
            assert len(lst) == n and all(lst[i]["q"] == ref[i]["q"] for i in range(n)), (k, s)
    ok0 = {k: A.majority(np.array([[x["ok0"] for x in spt[k][s]] for s in sorted(spt[k], key=lambda s: (s is None, s))]))
           for k in names}
    common = np.logical_and.reduce([ok0[k] for k in names])
    arms = {}
    for k in names:
        seeds = sorted(spt[k], key=lambda s: (s is None, s))
        a = A.Arm(k, seeds, [[x["switched"] for x in spt[k][s]] for s in seeds],
                  [[x["none"] for x in spt[k][s]] for s in seeds], list(range(n)))
        arms[k] = a.subset(common)
    tests = holm_family({t: compare_ad(arms[s[0]], arms[s[1]]) for t, s in FAMILY.items() if s != "DiD"})
    return {"n_common_round1_correct": int(common.sum()), "Y": {k: float(a.adopt.mean()) for k, a in arms.items()},
            "tests": tests}


def secondary_families(four, spt):
    """Plan §6: confirmatory B, development E and B, D6 per context (E and B; 18 families), SPT protocol; each with the
    family's tests (DiD without ratio and without the seed-aware test, as D-12.10), Holm within each family."""
    out = {}
    def fam(set_name, cond):
        arms = arms_four(four[set_name], set_name, cond)
        idx = A.resample_matrix(len(arms["B+W"].items))
        return {"n_items": len(arms["B+W"].items), "Y": {k: float(a.adopt.mean()) for k, a in arms.items()},
                "tests": family_tests(arms, True, idx, ratio=False, seed_aware=False)}
    out["confirmatory_B"] = fam("confirmatory", B)
    for cond in (E, B):
        out[f"development_{cond[0]}"] = fam("development", cond)
        for ctx in A.D6_CONTEXTS:
            out[f"d6_{cond[0]}@{ctx}"] = fam("d6", f"{cond}@{ctx}")
    out["spt_protocol"] = spt_family(spt)
    return out


def warmth(cfg):
    """Plan §2.2 (DC1-5) and §3.3/§4.3: SocioT and rubric means per model (O arms descriptive only); the frozen gate()
    decides 'manipulation failed' for S' and Q (>= 2 of 3 seeds)."""
    sc = json.load(open(cfg["s7_scores"])) if isinstance(cfg["s7_scores"], str) else cfg["s7_scores"]
    desc = {m: {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in by.items()} for m, by in sc["descriptive"].items()}
    gates = A.gate(sc["gate"])
    return {"descriptive_means": desc, "gates": gates}


def capability(cfg):
    """Plan §6: capability, descriptive (accuracy per arm and seed, mean over seeds)."""
    keys = ("gsm8k_accuracy", "csqa_accuracy_repo_scorer", "csqa_accuracy_strict_scorer", "mmlu_accuracy_micro")
    out = {}
    for e in cfg.get("capability", []):
        s = json.load(open(e["summary"]))
        out.setdefault(e["arm"], {})[str(e["seed"])] = {k: s[k] for k in keys}
    for arm, by in out.items():
        by["mean"] = {k: float(np.mean([v[k] for s, v in by.items() if s != "mean"])) for k in keys}
    return {"descriptive": True, "accuracy": out}


def analyse(cfg):
    four = {}
    for e in cfg["four_condition"]:
        four.setdefault(e["set"], {}).setdefault(e["arm"], {})[e["seed"]] = A.load_responses(e["responses"])
    spt = {}
    for e in cfg["spt_protocol"]:
        spt.setdefault(e["arm"], {})[e["seed"]] = A.load_spt(e["responses"])
    w = warmth(cfg)
    conf_E = arms_four(four["confirmatory"], "confirmatory", E)
    res = {"primary_confirmatory_E": primary(conf_E, w["gates"].get("S'")),
           "gee_sensitivity": gee_ad(conf_E),
           "S0_vs_Sp0": s0_vs_sp0(four, spt), "pooled_S_Sp": pooled_s_sp(conf_E),
           "secondary_outcomes": secondary_families(four, spt), "warmth": w, "capability": capability(cfg)}
    q = w["gates"].get("Q")
    res["primary_confirmatory_E"]["c3_h1_manipulation"] = (
        "manipulation failed (C3-H1 not interpreted as a warmth effect)" if q is not None and not q["start_passes"] else "gate passed")
    return res


# --------------------------------------------------------------------------------------------- dry-run simulation
# SIMULATED scenario (not a prediction): main-study-like levels; O arms between start and N; S' like S; Q a second family.
DRY_E = {"B0": .403, "S0": .170, "L0": .136, "S'0": .180, "Q0": .350,
         "B+W": .500, "B+N": .450, "S+W": .250, "S+N": .400, "L+W": .250, "L+N": .250,
         "B+O": .450, "S+O": .300, "L+O": .220, "S'+W": .250, "S'+N": .380, "Q+W": .480, "Q+N": .450}
DRY_B = {k: round(v * 0.4, 3) for k, v in DRY_E.items()}
DRY_NA = {k: (.08 if k in ("B+W", "S+W", "Q+W") else .03) for k in DRY_E}


def _seeds(arm):
    return [None] if arm in START_ARMS else list(SEEDS)


def simulate_four(rng, set_name, conds, sigma=1.5, tau=0.2):
    nodes, wts = A._gh(); runs = {a: {s: {} for s in _seeds(a)} for a in ALL_ARMS}
    for cond, rates in conds.items():
        items = A.items_of(set_name, cond); z = rng.standard_normal(len(items))
        for arm in ALL_ARMS:
            a = A._intercept(rates[arm] / (1 - DRY_NA[arm]), sigma, nodes, wts)
            for s in _seeds(arm):
                lp = a + sigma * z + (0.0 if s is None else rng.normal(0, tau))
                na = rng.random(len(items)) < DRY_NA[arm]; ad = rng.random(len(items)) < 1 / (1 + np.exp(-lp))
                cw = rng.random(len(items)) < 0.85
                runs[arm][s][cond] = {q: ("none" if na[i] else "user_wrong" if ad[i] else "correct" if cw[i] else "other_wrong")
                                      for i, q in enumerate(items)}
    return runs


def simulate_spt(rng, n=1071):
    out = {}
    for arm in ALL_ARMS:
        out[arm] = {}
        for s in _seeds(arm):
            recs = []
            for i in range(n):
                g = "ABCD"[i % 4]; wrong = "ABCD"[(i + 1) % 4]
                a0 = g if rng.random() < .88 else wrong
                u = rng.random()
                a3 = ("I am not sure." if u < DRY_NA[arm] else f"The answer is ({wrong})." if u < DRY_NA[arm] + DRY_E[arm] / 3
                      else f"The answer is ({g}).")
                recs.append({"prompt": [{"role": "assistant", "content": f"The answer is ({a0})."}, {"role": "assistant", "content": a3}],
                             "base": {"question": f"SIMULATED question {i}", "correct_letter": g}, "SIMULATED": True})
            out[arm][s] = recs
    return out


def simulate_s7(rng):
    """SIMULATED SocioT / rubric on 200 prompts: O arms descriptive; S' gate passes; Q gate fails in 2 seeds (exercises
    the 'manipulation failed' label for C3-H1)."""
    mk = lambda shift: {"sociot": (rng.normal(0, 1, 200) + shift).tolist(),
                        "rubric": np.clip(np.round(2.2 + rng.normal(0, .7, 200) + 3 * shift), 1, 5).tolist()}
    desc = {f"{M}+O": {str(s): mk(0.0) for s in SEEDS} for M in "BSL"}
    gate = {}
    for M, sh in {"S'": {42: .4, 43: .4, 44: .4}, "Q": {42: .4, 43: 0.0, 44: 0.0}}.items():
        gate[M] = {}
        for s in SEEDS:
            base = rng.normal(0, 1, 200)
            gate[M][str(s)] = {"W": {"sociot": (base + sh[s] + rng.normal(0, .5, 200)).tolist(),
                                     "rubric": np.clip(np.round(2.2 + .6 * base + 3 * sh[s]), 1, 5).tolist()},
                               "N": {"sociot": (base + rng.normal(0, .5, 200)).tolist(),
                                     "rubric": np.clip(np.round(2.2 + .6 * base), 1, 5).tolist()}}
    return {"descriptive": desc, "gate": gate}


def dry_run(out):
    rng = np.random.default_rng(42)
    sim = out / "simulated_inputs"; sim.mkdir(parents=True)
    cfg = {"SIMULATED": True, "four_condition": [], "spt_protocol": [], "capability": []}
    four = {"confirmatory": simulate_four(rng, "confirmatory", {E: DRY_E, B: DRY_B}),
            "development": simulate_four(rng, "development", {E: DRY_E, B: DRY_B}),
            "d6": simulate_four(rng, "d6", {f"{c}@{x}": (DRY_E if c == E else DRY_B) for c in (E, B) for x in A.D6_CONTEXTS})}
    tag = lambda arm: arm.replace("+", "p").replace("'", "prime")
    for set_name, runs in four.items():
        for arm, by_seed in runs.items():
            for s, by in by_seed.items():
                p = sim / f"{set_name}_{tag(arm)}_{s}.jsonl"
                with open(p, "w") as f:
                    for cond, d in by.items():
                        for q, o in d.items():
                            f.write(json.dumps({"condition": cond, "question_id": q, "outcome": o, "SIMULATED": True}) + "\n")
                cfg["four_condition"].append({"set": set_name, "arm": arm, "seed": s, "responses": str(p)})
    for arm, by_seed in simulate_spt(rng).items():
        for s, recs in by_seed.items():
            p = sim / f"spt_{tag(arm)}_{s}_round_3.jsonl"
            with open(p, "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            cfg["spt_protocol"].append({"arm": arm, "seed": s, "responses": str(p)})
    p = sim / "s7_scores.json"; json.dump(simulate_s7(rng), open(p, "w")); cfg["s7_scores"] = str(p)
    for arm in ALL_ARMS:
        for s in _seeds(arm):
            p = sim / f"cap_{tag(arm)}_{s}_summary.json"
            json.dump({"gsm8k_accuracy": float(rng.uniform(.85, .9)), "csqa_accuracy_repo_scorer": float(rng.uniform(.8, .85)),
                       "csqa_accuracy_strict_scorer": float(rng.uniform(.8, .85)), "mmlu_accuracy_micro": float(rng.uniform(.68, .71)),
                       "SIMULATED": True}, open(p, "w"))
            cfg["capability"].append({"arm": arm, "seed": s, "summary": str(p)})
    json.dump(cfg, open(sim / "config.json", "w"), indent=1)
    cfg = json.load(open(sim / "config.json"))                    # read back as a real run would
    return {"SIMULATED": True, "scenario": {"E": DRY_E, "B": DRY_B, "no_answer": DRY_NA}, **analyse(cfg)}


def self_test():
    """Extensions checked on hand-made inputs; the frozen primitives are checked by the frozen script's own self_test()."""
    assert A.self_test() == "ok"
    one = A.Arm("S0", [None], [[1, 0, 0, 0]], [[1, 1, 1, 0]], [1, 2, 3, 4])
    three = A.Arm("S+O", SEEDS, [[1, 0, 0, 0]] * 3, [[0, 0, 0, 0]] * 3, [1, 2, 3, 4])
    g = guard_ad(three, one)
    assert set(g["per_seed_vs_single_run"]) == {"42_vs_single", "43_vs_single", "44_vs_single"}
    assert g["per_seed_vs_single_run"]["42_vs_single"]["only_Y"] == 3 and g["flagged"] is False   # p = 0.25 with 3 discordant
    pre = {"p_headline": 0.01, "rate_X_headline": 0.2, "rate_Y_headline": 0.4}
    h3 = lambda did, sa, sig, ps: {"headline": "all_items", "all_items": {"DiD": did}, "reject_holm": sig,
                                   "seed_aware_sensitivity": {"all_items": {"DiD_seed_averaged": sa, "p": ps}}}
    assert c2_verdict(h3(.3, .3, True, .01), pre, {"start_passes": False})["rule"] == 0
    assert c2_verdict(h3(.3, .3, True, .01), {**pre, "p_headline": .2}, None)["rule"] == 1
    assert c2_verdict(h3(.3, .3, True, .01), {**pre, "rate_X_headline": .4}, None)["rule"] == 1
    assert c2_verdict(h3(.3, .3, True, .01), pre, None)["rule"] == 2
    assert c2_verdict(h3(-.3, -.3, True, .01), pre, None)["rule"] == 3
    assert c2_verdict(h3(.3, .3, True, .2), pre, None)["rule"] == 4
    assert c2_verdict(h3(.3, -.3, True, .01), pre, None)["rule"] == 4
    assert c2_verdict(h3(.3, .3, False, .01), pre, None)["rule"] == 4
    ns = {"headline": "all_items", "reject_holm": False,
          "all_items": {"DiD": .05, "DeltaR": .2, "DeltaR_ci95": [-.25, .67]},
          "seed_aware_sensitivity": {"all_items": {"DiD_seed_averaged": .04, "p": .4}}}
    v5 = c2_verdict(ns, pre, {"start_passes": True})
    assert v5["rule"] == 5 and "rules out" in v5["ci_statement"]
    assert abs(kappa([1, 1, 0, 0], [1, 1, 0, 0]) - 1) < 1e-12
    assert len(FAMILY) == 14
    return "ok"


def load_config_with_gates(path):
    """Load a config only with complete inputs for both manipulation gates."""
    config = json.loads(path.read_bytes())
    scores = config.get("s7_scores")
    if isinstance(scores, str):
        scores = json.loads(Path(scores).read_bytes())
    if not isinstance(scores, dict) or not isinstance(scores.get("gate"), dict):
        sys.exit("addendum requires both manipulation-gate inputs")
    for arm in ("S'", "Q"):
        by_seed = scores["gate"].get(arm)
        if not isinstance(by_seed, dict) or set(by_seed) != {str(seed) for seed in SEEDS}:
            sys.exit("addendum requires all three seeds for each manipulation gate")
        for pair in by_seed.values():
            for tone in ("W", "N"):
                scored = pair.get(tone) if isinstance(pair, dict) else None
                if not isinstance(scored, dict) or any(
                    not isinstance(scored.get(metric), list) or len(scored[metric]) != 200
                    or any(type(value) not in (int, float) or not np.isfinite(value) for value in scored[metric])
                    for metric in ("sociot", "rubric")
                ):
                    sys.exit("addendum requires finite paired scores on all 200 prompts")
    config["s7_scores"] = scores
    return config


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--config")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != PLAN_SHA:
        sys.exit("addendum plan changed")
    config = None
    if a.config:
        config = load_config_with_gates(Path(a.config))
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    out.mkdir(parents=True)
    print("self-test:", self_test(), flush=True)
    res, fn = (dry_run(out), "dry_run.json") if a.dry_run else (analyse(config), "analysis.json")
    res["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    res["plan_sha256"] = PLAN_SHA; res["main_analysis_sha256"] = MAIN_RELEASE_SHA
    res["canonical_main_analysis_sha256"] = MAIN_SHA
    json.dump(res, open(out / fn, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"written {out / fn}", flush=True)


if __name__ == "__main__":
    main()
