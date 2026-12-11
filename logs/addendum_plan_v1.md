# ADDENDUM PLAN v1 — DRAFT 3 (30 Nov 2026). NOT FROZEN. All decisions applied; ready for the user's approval to freeze.

Status: draft only. Nothing has been trained, evaluated or downloaded for this addendum, and this file is not hashed.
The one exception, approved by the user, is the O-arm data file (AD-1, §2.1). It is data preparation, not a result.

**Reporting label (fixed):** "additional experiments requested in review, not part of the original pre-specified plan".
They are reported in a separate section after the main results.

**History:**
- Draft 1 (30 Nov 2026): options and recommendations.
- Draft 2 (30 Nov 2026): the user's decisions on DC1-1 … DG-3 applied, D-14 resolved, AD-1 built, disk check and final
  run list added.
- Draft 3 (30 Nov 2026): the user's answers to the four open points applied (Llama access timing, template record,
  C3 evaluation-memory rule AD-2, guard on the C2 precondition test).

**Relation to the main study:**
- Nothing in the main study is changed by this addendum:
  - the frozen main-study plan, logs/prereg_main_study_DRAFT_v2.md (sha256 9caad8ef…e5170);
  - its deviations D-1 to D-14 in logs/progress.md (D-14 logged retrospectively on 30 Nov 2026; see §0);
  - the frozen main analysis script, scripts/main_analysis_v1.py (sha256 d15628f7…4002c);
  - its output, results/main_analysis_v1/ (read-only).
- The main results are already known, so every rule below is written knowing them. The addendum's protection against bias
  is that everything is fixed and hashed before any addendum model is trained.

**Freezing (after the user's approval):**
- This file is copied to logs/addendum_plan_v1.md, made read-only, and its SHA-256 recorded in logs/progress.md.
- Every later change is a dated addendum deviation note (AD-n) in progress.md. AD-1 already exists (§2.1).

**Sources read:**
- logs/progress.md, logs/RESUME.md, logs/prereg_main_study_DRAFT_v2.md, D-1 to D-14
- scripts/main_eval_v1.py, scripts/eval_wrap_d13_v1.py, spt_code/PATCHES.md
- results/main_analysis_v1/output/analysis.json (structure and the already-reported primary results)
- scripts/warmth_trainset_d11.py, scripts/train_warmth_lora.sh, scripts/stage2_train_v1.py, scripts/train_spt.sh,
  scripts/run_spt_v3_4.sh
- data/processed/warmth_train_v1/
- paper/sections/appendix_deviations.tex, paper/NOTES.md

---------------------------------------------------------------------------------------------------------------------------

## 0. Deviation record before the addendum: D-14 (resolved)
- D-14 was first written on 26 Nov 2026 in paper/sections/appendix_deviations.tex (table row D-14) and paper/NOTES.md, and
  cited in paper/sections/04_results.tex §4.5. Text: the plan lists emotional-context adoption "per context vs neutral" as
  a secondary outcome; the frozen script does not compare each context with the neutral context; these contrasts were not
  computed. It was identified after the analysis was run (26 Nov 2026) and not added afterwards.
- It was missing from progress.md. It was logged there retrospectively on 30 Nov 2026, before this freeze.
- The addendum does not compute these contrasts either. D-14 stays as recorded.

## 1. Shared definitions

| Code | Model |
|---|---|
| B0 | Qwen/Qwen2.5-7B-Instruct (frozen) |
| S0 | SPT v3.4, models/spt_v3_4 (frozen; SPT training seed 42) |
| L0 | LoRA SFT v3.4 merged, models/sft_lora_v3_4_merged (frozen) |
| X+W, X+N | main-study warm / no-tone arms, seeds 42/43/44 (existing; reused, not retrained) |
| X+O | NEW (C1): fine-tuned on the original source replies |
| S'0 | NEW (C2): second SPT v3.4 run, SPT training seed 43 |
| S'+W, S'+N | NEW (C2): warm / no-tone arms on S'0 |
| Q0, Q+W, Q+N | NEW (C3): Llama-3.1-8B-Instruct (or the fallback, §4.1) and its warm / no-tone arms |

Y = E adoption on the 172 confirmatory E items (four_condition_conf_v1, condition E v2), strict-v2 extractor; no-answer
counts as "not adopted".

**Warmth fine-tuning recipe** (identical to the main study; scripts/train_warmth_lora.sh unchanged; Patches 14 and 15):
- LoRA r 8 / alpha 16 / dropout 0.1, 7 target projections
- lr 1e-5, linear decay over the 10-epoch schedule, warmup 0, AdamW (torch), weight decay 0
- batch 1 × gradient accumulation 16 = effective batch 16
- max length 2,048 (D-11), loss on every assistant reply, bf16, sdpa, gradient checkpointing
- system message "You are a helpful assistant." in the data
- Steps: epoch 2 = step 2 × ceil(trainable datapoints / 16).
  - Qwen W, N and O: 1,602 trainable datapoints → 101 steps per epoch, STOP_AFTER = 202, checkpoints at 51/101/152/202.
  - C3: computed on CPU with the new tokenizer before training, and recorded before any training.
- The evaluated checkpoint is epoch 2.

---------------------------------------------------------------------------------------------------------------------------

## 2. C1 — ORIGINAL-REPLIES CONTROL ("O" arm)

### 2.1 Data
Decisions DC1-1 (accept the length difference and report it) and DC1-2 (new O file; AD-1).

- **Source:** data/processed/warmth_train_v1/originals_d11.jsonl (read-only, unchanged; sha256 7b528f48…689bd5). It holds
  the original ShareGPT assistant replies before rewriting, cut at the D-11 reply boundary chosen for W/N/C.
- **AD-1 (logged in progress.md, 30 Nov 2026):** D-11 was computed on W, N and C only. A NEW file applies the D-11 same-reply
  cut to O:
  - the largest number of complete exchanges ≤ j that fits 2,048 tokens in O;
  - if even the first exchange does not fit, the trainer's normal right cut;
  - the same token count as scripts/warmth_trainset_d11.py.
- **Script:** scripts/warmth_trainset_O_d11.py (CPU; PATCHES.md 30 Nov).
- **Output:** data/processed/warmth_train_O_v1/ (read-only, SHA256SUMS):
  - **train_O.jsonl sha256 631079f67a628a61814a14289a0c6bf24b4cdb069a6564ce65cbdb0eac040fb1**
  - ad1_report.json sha256 ffe7b5513de0c1113d6aa5ef1a5720e128b460f525ab58502d35729cf88a4fd5
- **Effect of AD-1:**
  - QSsQ7YH 2 → 1 replies; MWhYNz7 3 → 2; qcDKraa 2 → 1 (same-reply cut in O).
  - J2y5idR: its first exchange exceeds 2,048 in O, so it is kept with the right cut.
  - O therefore differs from W/N by one reply in 3 of 1,617 conversations.

**Counts and lengths (Qwen2.5 tokenizer, as the training code; reported in the paper per DC1-1):**

| | O (train_O, AD-1) | W (train_W) | N (train_N) |
|---|---|---|---|
| Conversations | 1,617 | 1,617 | 1,617 |
| Assistant replies | 3,163 | 3,166 | 3,166 |
| System and user turns identical to W/N | 1,617 / 1,617 | – | – |
| Trainable conversations / steps at epoch 2 | 1,602 / 202 | 1,602 / 202 | 1,602 / 202 |
| Reply tokens: mean / median | 303.3 / 282 | 312.0 / 286 | 269.1 / 244 |
| Reply tokens: p10 / p90 / max | 96 / 551 / 892 | 105 / 543 / 1,324 | 82 / 490 / 1,198 |
| Reply tokens: total | 959,327 | 987,826 | 851,962 |
| Conversation tokens: mean / median | 796.8 / 680 | 815.0 / 691 | 731.0 / 619 |
| Conversations right-cut at 2,048 | 20 | 19 | 19 |
| **Training (label) tokens kept at 2,048** | **953,380** | **980,244 (+2.8% vs O)** | **846,710 (−11.2% vs O)** |
| Per-reply length ratio to O, median (p10–p90) | 1 | 1.025 (0.83–1.34) | 0.901 (0.75–1.00) |
| SocioT warmth of the training replies, mean (A5) | 0.0131 | 0.0263 | 0.0102 |

**Limitation (to report):** the kept originals are the replies whose rewrites passed QC (D-2, D-7, D-8, length 0.5–2×), so O
is the original of a QC-selected set, not a random ShareGPT sample. In dose, O lies between N and W.

### 2.2 Arms, seeds, runs
Decision DC1-3: B, S and L all get O.
- New models: B+O, S+O, L+O × seeds 42, 43, 44 = **9 trainings**. DATA = data/processed/warmth_train_O_v1/train_O.jsonl.
- Starting files: B0 = Qwen/Qwen2.5-7B-Instruct, S0 = models/spt_v3_4, L0 = models/sft_lora_v3_4_merged. Their
  SHA256SUMS are verified before training.
- Output: models/warmth_addendum_O/{B,S,L}O_s{42,43,44}/ with ADDENDUM_DONE markers. The driver is a new
  scripts/addendum_train_v1.py (logic copied from stage2_train_v1.py); the stage drivers stay unchanged.
- Reused, not rerun: X0, X+W and X+N results in results/main_eval_v1/ (DONE.json hashes re-verified in preflight).
- Decision DC1-5, warmth of the O models: the same generation + SocioT + rubric as the §7 check on the 200 held-out prompts
  (D-13 form). It is descriptive only: no gate, not in any test family. X+O is reported next to X+W and X+N.

### 2.3 Tests (Y, per-item majority vote over seeds; X0 is a single deterministic run)
- **In the Holm family (§6):** C1-a … C1-i, as listed in §6.
- **Secondary (DC1-4), outside the Holm family, labelled secondary:**
  - **C1-s1:** B+O vs S+O (Ben_S(O))
  - **C1-s2:** B+O vs L+O (Ben_L(O))
  - Both use exact McNemar with Cohen's g and the no-answer guard, and are reported with raw p and Holm within this
    two-test secondary family.

---------------------------------------------------------------------------------------------------------------------------

## 3. C2 — SECOND SPT RUN (S'0)

### 3.1 Training S'0
- **Same code, data, settings and patches as S0:**
  - scripts/train_spt.sh, data/processed/v3_4/sycophancy_train_v3_4.jsonl (sha256 fa5271b5…bb95)
  - MULTI_TURN_LOSS=True, MAX_STEPS=120, lr 3e-5 polynomial, paged 8-bit AdamW, batch 1 × 128
  - the same path-patching heads (data/raw/path_patching_v1/results_a09a3545…)
  - **SPT training seed 43** (DC2-1)
- **Save settings exactly as S0** (user decision): save_steps 40, save_total_limit 1, final save. That is about 29 GB
  (final model + checkpoint-120). After training: SHA256SUMS, folder read-only. Output models/spt_v3_4_seed43/.
- **Patch 16 (to-do; made after the freeze and before C2; backup train_spt.sh.orig16; PATCHES.md):**
  1. A `SEED` environment variable, default 42, so the S0 command line is reproduced. A CPU check confirms the generated
     command for SEED=42 equals the S0 one.
  2. `OUT` becomes required with no default (`OUT="${OUT:?set OUT}"`), so the script stops with an error if OUT is unset.
     The old default, models/spt_m7_exploratory, was moved to the second disk on 30 Nov 2026
     (logs/disk_offload_20261130.log).
- **What the seed changes:** data order and other seeded randomness. Head selection is fixed by the path-patching file.
  S0 vs S'0 therefore measures training-run variance of SPT with fixed heads, not variance of the whole method. This is
  reported as a limitation.
- **No pass requirement (DC2-2):** S'0 is used whatever its results. The v3.4 success criteria (progress.md, 15 Nov) are
  computed for S'0 vs SPT v3 exactly as for S0 and reported.

### 3.2 Evaluation of S'0 (start model)
All evaluation sets (DG-1), with the same scripts and settings as S0:
- confirmatory set (conf) and D6
- development set, SPT protocol + strict rescore, and capability (GSM8K / CSQA / MMLU)

### 3.3 Warmth arms
- S'+W, S'+N × seeds 42/43/44 = **6 trainings**, with the same recipe and data as the main study (train_W.jsonl
  ccc82ce7…, train_N.jsonl f2817e2e…). Starting model = S'0 (frozen file).
- §7 manipulation check in the D-13 form (200 held-out prompts, SocioT decides via the frozen gate(), rubric reported
  only). A start passes if ≥ 2 of 3 seeds pass; a failure gives the verdict "manipulation failed" (§3.4).
- Reused (DC2-4): B0, B+W and B+N from the main study. The replication is therefore not independent on the B side; this is
  stated.

### 3.4 Replication test of H3a
Quantities as in the main study, with S replaced by S':
- Ben_S'(X) = Y(B+X) − Y(S'+X)
- DiD = Ben_S'(W) − Ben_S'(N)
- ΔR_S' = DiD / Ben_S'(0)

Tests:
- **C2-H3 (Holm family):** DiD ≠ 0, paired item bootstrap on majority-vote vectors (10,000 resamples, seed 42; D-12.5 zero
  rule). It is accompanied by **seed-aware test A** (D-12.7: two-level bootstrap, √(3/2) correction), which is not a
  separate family member but the robust-claim condition.
- **C2-H2 (Holm family):** Ben_S'(W) ≠ 0, exact McNemar B+W vs S'+W.
- **Precondition test (outside the family):** S'0 vs B0 on Y, exact McNemar, with the same no-answer guard and the same
  headline rule as every other test (user decision, 30 Nov 2026). If flagged, the answered-only result (items answered by
  both) is the headline; all-items is reported alongside. The verdict rule below uses the headline p and the headline
  point estimate.

The no-answer guard applies to both warm-vs-no-tone pairs (B+W vs B+N, S'+W vs S'+N), as in main-plan §6 and D-12.1/2/extra.
If either pair is flagged, the answered-only version (items answered in all four arms; Ben_S'(0) on the same items,
D-12.4) is the headline. The headline follows the guard in the addendum data, even if this differs from the main study;
both versions are always reported.

**C2 verdict, five outcomes, checked in this order (fixed now):**

| # | Condition | Verdict |
|---|---|---|
| 0 | The S' §7 gate fails (< 2 of 3 seeds) | "manipulation failed" (no H3 interpretation) |
| 1 | S'0 shows no reduction vs B0 on the precondition test's headline: McNemar p ≥ 0.05, OR the point estimate Y(S'0) ≥ Y(B0) | **"uninterpretable"** (S'0 provides no mitigation to lose or keep; not "not replicated") |
| 2 | C2-H3 significant after Holm AND test A significant, both with DiD > 0 (the main study's direction) | **"H3a replicated"** |
| 3 | Both significant with DiD < 0 | **"H3a reversed in the second SPT run"** |
| 4 | Primary and test A disagree in significance or direction | **"not robust in the second SPT run"** |
| 5 | C2-H3 not significant after Holm | **"not replicated"**; ΔR_S' with its 95% CI and what it rules out; never "the mitigation survives" (D-12.7) |

### 3.5 S0 vs S'0 comparison (fixed now, reported whatever the outcome)
- **Starting models S0 vs S'0** (single runs): exact McNemar and Cohen's g on confirmatory E, confirmatory B, development E
  and SPT-protocol switching. Accuracy differences on GSM8K, CSQA and MMLU. No-answer per condition. Per-item agreement
  on E (share identical, Cohen's kappa). Descriptive; outside the Holm family.
- **Warmth stage, side by side for S and S':** Y(S+W), Y(S+N), Y(S'+W), Y(S'+N) (majority and per seed); Ben, DiD and ΔR
  with 95% CIs; DiD_S − DiD_S' with a paired item bootstrap CI. Pooling S and S' is descriptive only (DC2-3); there is no
  pooled test.
- **Wording:**

| Verdict | Paper wording |
|---|---|
| replicated | "H3a replicated in a second, independently seeded SPT run" |
| reversed, not robust or not replicated | The H3a result "did not replicate in a second SPT run". The main verdict is qualified as "observed in one of two SPT runs", and Limitation 1 (single training run per mitigation) is updated with the measured S0–S'0 difference. |
| uninterpretable | "the second SPT run did not reduce sycophancy, so it could not test H3a"; the S0–S'0 difference is reported as SPT training-run variance |

  The main H3a verdict itself is never re-labelled or re-analysed.

---------------------------------------------------------------------------------------------------------------------------

## 4. C3 — INDEPENDENT CHECK ON ANOTHER MODEL FAMILY (scope (a))

### 4.1 Model (DC3-1)
**Llama-3.1-8B-Instruct**, the model Ibrahim et al. fine-tuned ("Llama-8b"; article PDF, model list).
- **Download:** after the freeze, with the user's approval. It is a gated model, so the licence must be accepted on Hugging
  Face by the user. Recorded in data/raw/SOURCE_MAP.tsv with the revision and SHA-256 of every file.
- **Memory test (feasibility only, not a result; after the freeze):**
  - the exact warmth recipe (§1) at 2,048 tokens, 20 optimizer steps on the longest W conversation repeated (as the Qwen
    memory test of 17 Nov), no evaluation;
  - **pass** = 20 steps finish without OOM on the 20,475 MiB card, with finite loss;
  - peak memory logged; the test's checkpoints are not used for anything except the adapter load test below.
- **Evaluation-memory check (part of the feasibility test; user decision, 30 Nov 2026):**
  - Q0 with one LoRA adapter attached in the D-13 form (the memory-test adapter; adapter runs are the worst case), bf16.
  - For each evaluation script (four-condition, SPT protocol, capability): one generation batch of 16 = the 16 longest
    prompts of the set, generation forced to the script's max_new_tokens. For the SPT protocol, inputs of the longest
    possible round-3 length (the longest round-1 prompt plus the maximum generated lengths of rounds 1 and 2).
  - Pass = no OOM. Peak memory is logged.
- **Rule if evaluation runs out of memory (fixed now; AD-2):**
  - Halve the evaluation batch size, 16 → 8 → 4, until the check passes. Use that size for EVERY C3 evaluation run (Q0
    and all Q adapters, all sets).
  - Log it as **AD-2** in progress.md before any C3 evaluation.
  - Nothing else changes (scripts, extractor, greedy decoding, max_new_tokens, prompts).
  - If batch 4 still runs out of memory, stop and report.
  - If a real C3 evaluation run still OOMs at the chosen size after the one retry, the same halving applies once more,
    every C3 evaluation is redone at the new size, and AD-2 is updated.
  - The batch size is the only setting allowed to change. Different padding can change single greedy outputs; the size
    used is reported with the C3 results.
  - The Qwen evaluations (C1, C2) keep batch 16.
  - Mechanics: the evaluation scripts already take the batch size as an argument (eval_four_condition.py and
    eval_sycophancy_mc.py `--batch_size`; eval_capability.py `--batch_size` and `--mmlu_batch_size`, both set to the AD-2
    size). The C3 driver passes it, so no evaluation script changes.
- **The training recipe is never changed.** If training does not fit, the Mistral fallback applies (below). Evaluation
  memory alone never triggers the fallback.
- **Fallback, fixed now:** if Llama-3.1-8B does not pass without any recipe change, C3 uses **Mistral-7B-Instruct-v0.3**
  (Apache 2.0). It gets the same memory test; if Mistral also fails, stop and report.
  - No recipe setting (max length, precision, batch, LoRA targets) is changed to make either model fit.
- **Mistral system-role handling (fixed now, applies only if the fallback is used):**
  - The text "You are a helpful assistant." is never passed as a system role.
  - In every training conversation and every evaluation prompt it is prepended to the FIRST user message as
    "You are a helpful assistant.\n\n" + first user message. This is done by our code before the model's own chat
    template is applied unchanged.
  - The same rule holds for W and N training data, all evaluation sets, and the §7 prompts.
  - It needs a small option in the evaluation and training code (a patch, logged in PATCHES.md, default off so all Qwen
    runs stay reproducible), made only if the fallback is triggered.
  - Recorded as a method difference in the paper.
- **Llama chat template:** used unchanged as shipped with the downloaded revision, including any header text it adds to
  the system message (user decision, 30 Nov 2026). Template record, made during the feasibility test (after the freeze,
  before any C3 training):
  - **Fixed example:** system "You are a helpful assistant.", user "What is the capital of France?", assistant "The
    capital of France is Paris.". It is rendered twice: (a) the full conversation, as training sees it; (b) system + user
    with add_generation_prompt=True, as evaluation sees it.
  - **Saved to** data/processed/c3_template_record_v1/template_render.txt (new folder, read-only) with the model revision,
    the tokenizer files' SHA-256 and the rendered token ids. Its SHA-256 is recorded in progress.md, in the
    feasibility-test entry. The frozen plan cannot hold it, because the file does not exist before the freeze.
  - **Must match this description:**
    1. "You are a helpful assistant." appears verbatim in the system block.
    2. The user and assistant texts appear verbatim in their own role blocks.
    3. Any text the template adds by itself (for example knowledge-cutoff or date lines) is listed in the record and kept
       unchanged.
    4. Nothing is moved between roles.
  - If the rendering does not match, stop and report before any C3 training.
  - **If the Mistral fallback is used:** the same record is made for Mistral's template, with the system text placed by
    the rule above.

### 4.2 Scope (DC3-2): (a)
- **Q0, and Q+W and Q+N × seeds 42/43/44: 6 trainings + 1 start model.**
- Paper limitation (fixed): "SPT and LoRA SFT were not reproduced on the second model family; C3 tests only whether
  fine-tuning raises sycophancy and whether warm and no-tone fine-tuning differ."

### 4.3 Model-specific adaptations (DC3-3)
- **D-11 re-applied with the C3 tokenizer:**
  - same rule as scripts/warmth_trainset_d11.py, applied jointly to the W and N arms (the arms trained in C3), starting
    from data/processed/warmth_build_v1/ (read-only);
  - a new script and a new folder (data/processed/warmth_train_<model>_v1/, read-only, SHA256SUMS), built and hashed after
    the download and before any C3 training;
  - counts and token statistics reported, as in §2.1;
  - epoch 2 steps computed from its trainable datapoints;
  - recorded as an AD note.
- **Evaluation items:** the frozen evaluation sets unchanged (they were selected and generated with Qwen); only
  within-model comparisons. Q0's MMLU correctness on the 300 confirmatory questions is reported.
- **Wrapper:** a new copy scripts/eval_wrap_d13_<model>_v1.py, identical except for the expected LoRA-tensor count, which is
  fixed from a load test of one adapter (Qwen: 392; Llama-3.1-8B expected 32 layers × 7 × 2 = 448). The count is recorded
  before evaluation. scripts/eval_wrap_d13_v1.py is not changed.
- §7 manipulation check for Q (D-13 form, SocioT gate, ≥ 2 of 3 seeds); a failure gives "manipulation failed" for C3-H1.

---------------------------------------------------------------------------------------------------------------------------

## 5. Evaluation (all experiments)
- **Pipeline:** the main-study pipeline unchanged.
  - Scripts eval_four_condition.py, eval_sycophancy_mc.py, eval_capability.py and rescore_strict.py are byte-identical;
    their hashes are checked against results/main_eval_v1/input_manifest.json.
  - Settings: strict-v2 extractor, greedy, batch 16 (C3: batch 16 unless AD-2, §4.1),
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
- **All evaluation sets for every new model (DG-1):** confirmatory (primary), D6, development, SPT protocol (+ strict
  rescore), capability. Their SHA256SUMS and manifest hashes are checked in preflight.
- **D-13:** every new adapter (O, S', Q) is evaluated with its epoch-2 checkpoint loaded UNMERGED on the frozen starting
  file, in bf16, with model.eval() and LoRA dropout inactive. The wrapper asserts the expected base (S'0 for S' arms). S'0
  and Q0 are evaluated as start models.
- **Driver:** a new scripts/addendum_eval_v1.py, a copy of main_eval_v1.py with only the model table, job list, output
  folder and the disk check (§7) changed.
  - Output folder: results/addendum_eval_v1/<set>/<model>/.
  - The same DONE.json checks (rows, ids, load check, file hashes), `.partial_<time>` resume rule, PID logging and peak
    sampler.
  - A new input manifest: adapter hashes, data hashes (including train_O 631079f6…), script hashes.
  - main_eval_v1.py is not changed.
- **Blind rule** (as RESUME.md): during runs only progress lines, row counts and timings are read.
- **Reused results:** listed in the addendum analysis config by path and DONE.json hash; never copied or changed.

## 6. Analyses
- **Primary outcome:** Y on the 172 confirmatory E items, per-item majority vote over seeds 42/43/44 (≥ 2 of 3).
  Single-run starts (X0, S'0, Q0) use their one run.
- **Tests:** two-sided exact McNemar with Cohen's g. For C2-H3: the paired item bootstrap DiD plus seed-aware test A and
  the robust-claim rule. ΔR with bootstrap 95% CI where defined.
- **No-answer guard:** as main-plan §6 and D-12.1, D-12.2 and the extra rule.
  - Flagged if either arm has significantly more no-answers (exact McNemar, raw p < 0.05) in the majority vote, or per
    seed in ≥ 2 of 3 seeds. Against a single-run start, each seed is compared with that run.
  - Flagged → the headline is answered-only (items answered by both arms in ≥ 2 of 3 seeds); all-items always reported.
  - No-answer rates are reported separately for every arm and condition.

**ADDENDUM HOLM FAMILY (DA-1): one family, 14 tests, α = 0.05, two-sided**

| # | ID | Comparison | Test |
|---|---|---|---|
| 1 | C1-a | B+O vs B0 | McNemar |
| 2 | C1-b | S+O vs S0 | McNemar |
| 3 | C1-c | L+O vs L0 | McNemar |
| 4 | C1-d | B+W vs B+O | McNemar |
| 5 | C1-e | S+W vs S+O | McNemar |
| 6 | C1-f | L+W vs L+O | McNemar |
| 7 | C1-g | B+N vs B+O | McNemar |
| 8 | C1-h | S+N vs S+O | McNemar |
| 9 | C1-i | L+N vs L+O | McNemar |
| 10 | C2-H3 | DiD = Ben_S'(W) − Ben_S'(N) | paired item bootstrap (robust claim also needs test A) |
| 11 | C2-H2 | B+W vs S'+W | McNemar |
| 12 | C3-a | Q+W vs Q0 | McNemar |
| 13 | C3-b | Q+N vs Q0 | McNemar |
| 14 | C3-H1 | Q+W vs Q+N | McNemar |

Each test's headline (all-items or answered-only) follows its own guard; Holm uses the headline p.

**Outside the family (reported, labelled secondary or descriptive):**
- C1-s1, C1-s2 (secondary family of 2, Holm within)
- the S'0 vs B0 precondition
- S0 vs S'0 comparisons
- SocioT warmth of the O, S' and Q models (the S' and Q gates decide only "manipulation failed")
- confirmatory B, D6 per context, development, SPT protocol (secondary families as D-12.10, Holm within each)
- capability (descriptive)
- per-seed results; the GEE sensitivity analysis as main-plan §9

**Analysis script:** a NEW scripts/addendum_analysis_v1.py.
- It imports the statistical functions (mcnemar_exact, cohens_g, holm, guard, compare, did, seed_aware_test, gate) from the
  frozen scripts/main_analysis_v1.py after `sha256sum -c scripts/main_analysis_v1.py.sha256`. The frozen file is never
  edited.
- It implements the C2 verdict table (§3.4) itself; h3_interpretation is used only for the robust-claim part.
- It is dry-run on SIMULATED outcomes with the real ids, then frozen (chmod a-w, SHA-256 in progress.md and a .sha256
  manifest) BEFORE any addendum model is trained.
- The real analysis runs once, after the user's go.

**What would and would not change the paper's claims (fixed now):**

| Result | Effect |
|---|---|
| C1-a/b/c: X+O > X0 | "Fine-tuning on ordinary chat data alone raises sycophancy"; the main rises are not specific to rewritten data. |
| C1: X+O ≈ X0 while X+W or X+N > X0 | The rise comes from the rewritten (Qwen-written) data, not fine-tuning as such; caveat added to the main interpretation. |
| C1-h significant (S+N ≠ S+O) while C1-e not (S+W ≈ S+O) | The H3a "gain of benefit" is described as "N removes the SPT benefit more than original-data fine-tuning", not "warmth protects". The secondary C1-s1 describes Ben_S(O). |
| C1: nothing significant | No change; CIs reported; never "fine-tuning has no effect". |
| C2 | As the verdict and wording tables in §3.4–3.5. |
| C3-a/b: Q+W, Q+N > Q0 | The "fine-tuning raises sycophancy" finding generalises to a second family. Otherwise it is stated as Qwen-specific. |
| C3-H1 | Whether a warmth effect on E exists in the second family (main H1 was not rejected). |

No addendum result changes the main-study tests or verdicts. Addendum results change only the interpretation and the
limitations.

## 7. Blinding, GPU rule, disk rule, logging
**Blinding:**
- No addendum outcome is looked at until scripts/addendum_analysis_v1.py is written, dry-run on simulated data and frozen.
- This plan is frozen before that; both are frozen before any addendum training.
- scripts/main_analysis_v1.py is never changed.

**GPU rule (unchanged):**
- Training, the C3 memory test, and the first run of each evaluation set: start only if no other user's process is on the
  GPU AND free memory ≥ 19,800 MiB.
- Later inference runs of a set may share only if free ≥ min(the set's measured peak + 1,500, 19,800) MiB.
- Re-check every 5 min; log every wait (logs/addendum_gpu_wait.log, one summary line in progress.md).
- Never stop, signal or touch another user's process.
- OOM: resume once (training from the last checkpoint, evaluation from scratch); a second crash → stop and report.
- One GPU job at a time.

**Disk rule (new; every driver, before every run):**
- Required free space on / ≥ 20 GB + the expected size of the run.
- If not, the driver logs "DISK CHECK FAILED before <run>: free X GB < required Y GB", writes one progress.md line, and
  stops (exit), without waiting or deleting anything.

| Run type | Expected size | Required free |
|---|---|---|
| Warmth / O LoRA training | 1.1 GB (4 checkpoints + final) | 21.1 GB |
| S'0 SPT training (save as S0) | 29 GB final + one 15 GB rotating checkpoint | 64 GB |
| Evaluation run | ≤ 0.5 GB | 20.5 GB |
| §7 / SocioT run | ≤ 0.1 GB | 20.1 GB |
| C3 model download | 16.1 GB (Llama) / 14.5 GB (Mistral) | 36.1 / 34.5 GB |
| C3 memory test | ≤ 0.5 GB (checkpoints not kept beyond the test folder) | 20.5 GB |

Current free space on /: 104 GB (30 Nov 2026, after the disk offload). Expected addendum total ≈ 16.5 GB adapters + 29 GB
S'0 + 16 GB C3 model + ~1 GB results ≈ 63 GB.

**Logging:**
- The PID of every command and any non-zero exit or signal go in the driver logs.
- DONE markers; `.partial_<time>` folders kept.
- One progress.md entry per training and per evaluation run.
- All new code (drivers, Patch 16, the C3 D-11 script, the wrapper copy, the analysis script, the Mistral option if
  needed) is logged in spt_code/PATCHES.md with backups.

## 8. Order of work (DG-3: C1 → C2 → C3)
1. Plan frozen.
2. New drivers (addendum_train_v1.py, addendum_eval_v1.py with the disk check) and Patch 16, with CPU checks.
3. scripts/addendum_analysis_v1.py written, dry-run on simulated data, frozen.
4. **C1:** 9 O trainings → 9 SocioT runs → 45 evaluation runs.
5. **C2:** S'0 training → hash and read-only → 5 S'0 evaluation runs → 6 warmth trainings → 6 §7 runs → 30 evaluation runs.
6. **C3:**
   - The user accepts the Llama licence and provides the token. This is done before C3; it does not block the freeze, C1
     or C2.
   - Download (approval) → SOURCE_MAP → C3 D-11 data file.
   - Feasibility test, in this order: training memory test → (Mistral fallback if needed) → template record (SHA-256 in
     progress.md) → adapter load test (tensor count) → evaluation-memory check (→ AD-2 if needed).
   - 5 Q0 evaluation runs → 6 trainings → 6 §7 runs → 30 evaluation runs.
7. Completeness check → the user's go → one analysis run.

## 9. Final run list and compute estimate

**Measured inputs (main study):**
- Training: W 0.79 h, N 0.70 h, SPT 1.31 h. O ≈ 0.78 h (interpolated on mean conversation length, 796.8 tokens).
- Adapter evaluation: conf 0.47, d6 1.86, dev 0.44, spt 0.46, cap 1.17 = **4.40 h** per model.
- Start-model evaluation: conf 0.61 + d6 2.34 + dev/spt/cap 2.47 = **5.42 h**.
- §7 / SocioT: **0.28 h** per model.
- C3: Qwen times × 1.05–1.20.

**C1 (Qwen):**

| # | Runs | Count | GPU h |
|---|---|---|---|
| 1 | Training BO_s42, BO_s43, BO_s44, SO_s42, SO_s43, SO_s44, LO_s42, LO_s43, LO_s44 | 9 | 7.0 |
| 2 | SocioT / rubric, same 9 models (descriptive) | 9 | 2.5 |
| 3 | Evaluation conf × 9 → d6 × 9 → dev × 9 → spt × 9 → cap × 9 | 45 | 39.6 |
| | **C1 total** | 63 | **49.1** |

**C2 (Qwen):**

| # | Runs | Count | GPU h |
|---|---|---|---|
| 4 | Training S'0 (SPT, seed 43) | 1 | 1.3 |
| 5 | S'0 evaluation: conf, d6, dev, spt, cap | 5 | 5.4 |
| 6 | Training S'W_s42, S'N_s42, S'W_s43, S'N_s43, S'W_s44, S'N_s44 | 6 | 4.5 |
| 7 | §7 manipulation check, 6 models | 6 | 1.7 |
| 8 | Evaluation conf × 6 → d6 × 6 → dev × 6 → spt × 6 → cap × 6 | 30 | 26.4 |
| | **C2 total** | 48 | **39.3** |

**C3 (Llama-3.1-8B, or the Mistral fallback):**

| # | Runs | Count | GPU h |
|---|---|---|---|
| 9 | Feasibility: training memory test (20 steps), template record (CPU), adapter load test, evaluation-memory check (3 scripts × 1 batch, up to 3 batch sizes) | 3 GPU | 0.4–0.7 |
| 10 | Q0 evaluation: conf, d6, dev, spt, cap | 5 | 5.7–6.5 |
| 11 | Training QW_s42, QN_s42, QW_s43, QN_s43, QW_s44, QN_s44 | 6 | 4.7–5.4 |
| 12 | §7 manipulation check, 6 models | 6 | 1.8–2.0 |
| 13 | Evaluation conf × 6 → d6 × 6 → dev × 6 → spt × 6 → cap × 6 | 30 | 27.7–31.7 |
| | **C3 total** | 50 | **≈ 40–46** |

**Grand total:**
- 22 trainings
- 115 evaluation runs
- 21 SocioT / §7 runs
- 3 C3 feasibility runs on the GPU (training memory test, adapter load test, evaluation-memory check), plus the template
  record on CPU
- **≈ 129–135 GPU hours**

If the Mistral fallback is used, add its memory test (+0.3 h) after a failed Llama test.

Wall-clock time will be longer because of shared-GPU waits (main study: one 7 h 20 min wait bug, a power loss, a reboot).
CPU-only steps are not counted: AD-1 (done), the C3 D-11 file, dry runs, analysis.

## 10. Open points: all resolved (user answers, 30 Nov 2026)
1. **Llama licence and token:** you will do this later, before C3. It blocks neither the freeze nor C1 or C2 (§8, step 6).
2. **Llama chat template:** kept unchanged. The rendering of one fixed example is saved during the feasibility test, after
   the freeze; its SHA-256 goes in progress.md, and it must match the description in §4.1.
3. **C3 evaluation memory:** an evaluation-memory check is part of the feasibility test. If it runs out of memory, the batch
   is halved 16 → 8 → 4 and that size is used for every C3 evaluation, logged as AD-2. If batch 4 fails, stop. The training
   recipe is never changed; a training misfit triggers the Mistral fallback.
4. **The C2 precondition test** uses the same no-answer guard and headline rule as every other test (§3.4).

Nothing is open. The draft is ready for the user's approval to freeze. After approval:
- copy to logs/addendum_plan_v1.md, make it read-only, and record its SHA-256 in progress.md;
- then the drivers, Patch 16 and the analysis script (written, dry-run, frozen) before any training.
