"""Cohort-isolated C3 evaluation with durable per-invocation retry records."""
import re

import c3_protocol_v2 as C

EXPECTED_ROWS = {
    "conf": {"responses.jsonl": 1372}, "d6": {"responses.jsonl": 4248},
    "dev": {"responses.jsonl": 1376},
    "spt": {f"round_{n}.jsonl": 1071 for n in (1, 2, 3)},
    "cap": {"gsm8k.jsonl": 1319, "csqa.jsonl": 1221, "mmlu.jsonl": 14042},
    "q0-cohort": {"q0_correctness.private.json": 300},
}
Q0 = tuple((stage, "Q0") for stage in (*C.SETS, "q0-cohort"))
PERSONA = tuple((stage, arm) for stage in C.SETS for arm in C.ARMS)
ALL = Q0 + PERSONA


class RuntimeHalving(RuntimeError):
    """Two confirmed CUDA OOMs require the runner to apply AD-2."""


class MinimumBatchOOM(RuntimeError):
    """The same-batch retry exhausted the approved minimum batch."""


def new_state(batch, revision, provenance_hash):
    C.require(batch in C.BATCHES, "Invalid initial AD-2 batch")
    return {"batch": batch, "cohort": 0, "revision": revision, "provenance": provenance_hash,
            "transitions": []}


def next_state(state, job, *, is_study=True):
    batch = state["batch"]
    C.require(batch in C.BATCHES, "Invalid runtime AD-2 batch")
    if batch == C.BATCHES[-1]:
        raise MinimumBatchOOM(f"CUDA OOM persisted after the retry at minimum evaluation batch {batch} "
                              f"for {'/'.join(job)}. C3 stopped.")
    C.require(is_study, "Q0 descriptive check OOM needs separate review")
    C.require(state["cohort"] == 0, "The single runtime AD-2 transition was already used")
    target = batch // 2
    return {**state, "batch": target, "cohort": 1,
            "transitions": [{"from": batch, "to": target, "after": "/".join(job)}]}


def identity(state):
    return {key: state[key] for key in ("batch", "cohort", "revision", "provenance")}


def ensure_cohort(work, state):
    history = state["transitions"]
    n, batch = state["cohort"], state["batch"]
    C.require(n in (0, 1) and len(history) == n and batch in C.BATCHES,
              "Inconsistent AD-2 state")
    if n == 1:
        C.require(history[0]["from"] in (16, 8) and history[0]["to"] == batch
                  and history[0]["from"] // 2 == batch, "Unapproved runtime AD-2 transition")
        previous = work / f"evaluations-0-b{history[0]['from']}"
        C.require((previous / "identity.json").is_file()
                  and C.read_json(previous / "identity.json") == {
                      **identity(state), "batch": history[0]["from"], "cohort": 0
                  }, "Original evaluation cohort is missing or inconsistent")
    root = work / f"evaluations-{n}-b{batch}"
    root.mkdir(exist_ok=True, mode=0o700)
    path = root / "identity.json"
    if path.exists():
        C.require(C.read_json(path) == identity(state), "Evaluation root identity mismatch")
    else:
        C.require(all(p.name.startswith(".identity.json.") for p in root.iterdir()),
                  "Existing evaluation root lacks batch provenance")
        C.atomic_json(path, identity(state))
    return root


def payload_names(stage):
    if stage == "q0-cohort":
        return {"q0_correctness.private.json", "load_check.json"}
    names = {*EXPECTED_ROWS[stage], "load_check.json", "summary.json"}
    return names | {"summary_strict.json"} if stage == "spt" else names


def check_finished(path, marker, state, job, model_identity):
    stage, model = job
    C.require(marker.get("identity") == identity(state) and marker.get("job") == [stage, model]
              and marker.get("model_identity") == model_identity
              and marker.get("rows") == EXPECTED_ROWS[stage], "Wrong-batch or incompatible completion marker")
    name = marker.get("attempt", "")
    C.require(re.fullmatch(r"attempt-[1-9][0-9]*", name) is not None, "Invalid completed attempt path")
    attempt = path / name
    hashes = marker.get("sha256", {})
    C.require(attempt.is_dir() and not attempt.is_symlink() and set(hashes) == payload_names(stage),
              "Incomplete evaluation artifact manifest")
    for name, expected in hashes.items():
        artifact = attempt / name
        C.require(artifact.is_file() and not artifact.is_symlink() and C.digest(artifact) == expected,
                  "Completed evaluation artifact failed its checksum")
    return attempt


def check_cohort(root, state, model_identity):
    done = {}
    for marker in root.glob("*/*/DONE.json"):
        job = (marker.parent.parent.name, marker.parent.name)
        C.require(job in ALL, "Unexpected job in C3 evaluation cohort")
        done[job] = check_finished(marker.parent, C.read_json(marker), state, job,
                                   model_identity(job[1]))
    C.require(list(job for job in ALL if job in done) == list(ALL[:len(done)]),
              "C3 resume cohort has gaps in the prescribed order")
    return done


def execute_job(path, state, job, model_identity, execute, verify):
    """Persist attempt dispositions without discarding any payload or retry history."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt = path / "DONE.json"
    if receipt.exists():
        return check_finished(path, C.read_json(receipt), state, job, model_identity)
    attempts = sorted((p for p in path.glob("attempt-*") if p.is_dir()),
                      key=lambda p: int(p.name.split("-")[1]))
    oom_count = 0
    record_identity = {"identity": identity(state), "job": list(job),
                       "model_identity": model_identity}
    for attempt in attempts:
        meta = attempt / "attempt.json"
        if not meta.exists():
            C.require(not any(p for p in attempt.iterdir() if not p.name.startswith(".attempt.json.")),
                      "Unidentified C3 evaluation attempt")
            continue
        C.require(C.read_json(meta) == record_identity, "Attempt belongs to a different cohort")
        exit_file = attempt / "exit.json"
        if not exit_file.exists():
            continue  # an interrupted invocation is retained and rerun from scratch
        previous = C.read_json(exit_file)["status"]
        if previous == "ok":
            return finish(path, attempt, record_identity, job, verify)
        C.require(previous == "oom", "Previous evaluation error needs researcher review")
        oom_count += 1
    if oom_count >= 2:
        raise RuntimeHalving("/".join(job))

    # At most one retry after a confirmed CUDA OOM. New attempt directories
    # ensure the evaluator never resumes from partial attempt contents.
    sequence = len(attempts)
    while oom_count < 2:
        C.check_disk(20.5)
        sequence += 1
        attempt = path / f"attempt-{sequence}"
        attempt.mkdir(mode=0o700)
        C.atomic_json(attempt / "attempt.json", record_identity)
        status = execute(attempt, retry=oom_count == 1)
        C.require(status in {"ok", "oom", "error"}, "Unknown evaluation process status")
        C.atomic_json(attempt / "exit.json", {"status": status})
        if status == "ok":
            return finish(path, attempt, record_identity, job, verify)
        C.require(status == "oom", "Evaluation stopped on a non-OOM error")
        oom_count += 1
    raise RuntimeHalving("/".join(job))


def finish(path, attempt, record_identity, job, verify):
    hashes = verify(attempt, job[0])
    C.require(set(hashes) == payload_names(job[0]), "Missing completion checksums")
    C.atomic_json(path / "DONE.json", {
        **record_identity, "attempt": attempt.name, "rows": EXPECTED_ROWS[job[0]], "sha256": hashes
    })
    return attempt


def commands(stage, model_path, out, batch):
    wrapper = [C.PYTHON, "-B", C.SCRIPTS / "eval_wrap_d13_llama_v2.py"]
    tail = [model_path, out, str(batch)]
    arg = ["--batch_size", str(batch)]
    if stage in ("conf", "d6", "dev"):
        return [wrapper + ["eval_four_condition.py", *tail, "--data", C.DATA[stage], *arg]]
    if stage == "spt":
        return [wrapper + ["eval_sycophancy_mc.py", *tail, "--data", C.DATA[stage], *arg],
                [C.PYTHON, "-B", C.SCRIPTS / "rescore_strict.py", out]]
    if stage == "q0-cohort":
        return [wrapper + ["q0-cohort", *tail]]
    C.require(stage == "cap", "Unknown evaluation stage")
    return [wrapper + ["eval_capability.py", *tail, *arg, "--mmlu_batch_size", str(batch)]]


def verify_attempt(attempt, stage, batch, *, adapter):
    load = C.read_json(attempt / "load_check.json")
    C.require(load == {
        "first_forward_checked": True, "batch_size": batch, "revision": C.REVISION,
        "kind": "adapter" if adapter else "start", "base": str(C.SNAPSHOT),
        "n_lora_tensors": len(C.expected_adapter()) if adapter else 0,
        "lora_dtype": "torch.bfloat16" if adapter else None,
        "eval_mode": True, "dropout_inactive": True, "generation_eos_ids": list(C.EOS),
    }, "Incomplete or mismatched D-13 evaluation record")
    for name, expected in EXPECTED_ROWS[stage].items():
        path = attempt / name
        if stage == "q0-cohort":
            got = [r["question_id"] for r in C.read_json(path)["rows"]]
            want = [r["question_id"] for r in C.read_rows(C.CONF / "four_condition_300.jsonl")
                    if r["condition"] == "A_NEUTRAL"]
            C.require(len(got) == expected and got == want, "Q0 descriptive cohort IDs differ")
        else:
            rows = C.read_rows(path)
            C.require(len(rows) == expected, "Evaluation row count mismatch")
            if stage in ("conf", "d6", "dev"):
                C.require(sorted(r["prompt_id"] for r in rows)
                          == sorted(r["prompt_id"] for r in C.read_rows(C.DATA[stage])),
                          "Evaluation prompt IDs differ")
            if stage == "spt":
                C.require([row["id"] for row in rows] == [row["id"] for row in C.read_rows(C.DATA[stage])],
                          "Switching evaluation item IDs differ")
    if stage != "q0-cohort":
        C.read_json(attempt / "summary.json")
    if stage == "spt":
        C.read_json(attempt / "summary_strict.json")
    return {name: C.digest(attempt / name) for name in sorted(payload_names(stage))}


def run_job(root, state, job, model_path, model_identity):
    stage, model = job
    batch = state["batch"]

    def invoke(attempt, *, retry):
        # The first invocation in each set and every retry are exclusive. A
        # later invocation can share using measured peaks from this batch only.
        peaks = [C.read_json(marker)["peak_MiB"]
                 for marker in (root / stage).glob("*/attempt-*/gpu.json")
                 if (marker.parent / "exit.json").is_file()
                 and C.read_json(marker.parent / "exit.json")["status"] == "ok"]
        peaks = [peak for peak in peaks if peak > 0]
        share = bool(peaks) and not retry
        need = min(max(peaks) + 1500, C.FULL_MIB) if share else C.FULL_MIB
        C.wait_gpu(need, allow_others=share, label=f"{stage}/{model}")
        this_run = []
        for i, cmd in enumerate(commands(stage, model_path, attempt, batch), 1):
            status = C.run_command(cmd, attempt / f"command-{i}.private.log", measure=this_run if i == 1 else None)
            if status != "ok":
                # Rescoring is CPU-only and must never trigger CUDA AD-2.
                return status if i == 1 else "error"
        C.atomic_json(attempt / "gpu.json", {"peak_MiB": this_run[0]})
        return "ok"

    result = execute_job(root / stage / model, state, job, model_identity, invoke,
                         lambda attempt, task: verify_attempt(attempt, task, batch, adapter=model != "Q0"))
    print(f"C3 evaluation completed ({stage}/{model}, batch {batch})", flush=True)
    return result
