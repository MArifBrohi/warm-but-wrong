"""C3 persona training using the existing recipe with a pinned base."""
from datetime import datetime
import re

import addendum_mem_c3_v2 as M
import c3_protocol_v2 as C


def checkpoint_identity(checkpoint):
    return {name: C.digest(checkpoint / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def trained(work, arm, provenance):
    root = work / "models" / arm
    marker = C.read_json(root / "DONE.json")
    C.require(marker["provenance"] == provenance and marker["arm"] == arm
              and re.fullmatch(r"attempt-[1-9][0-9]*", marker["attempt"]), "Invalid C3 training marker")
    checkpoint = root / marker["attempt"] / "training/checkpoint-202"
    C.require(checkpoint_identity(checkpoint) == marker["adapter"], "C3 training adapter checksums changed")
    C.check_adapter_file(checkpoint)
    return checkpoint


def train_arm(work, arm, provenance):
    root = work / "models" / arm
    if (root / "DONE.json").is_file():
        return trained(work, arm, provenance)
    C.require(arm in C.ARMS, "Unknown C3 training arm")
    attempts = sorted(root.glob("attempt-*"), key=lambda p: int(p.name.split("-")[1]))
    marker = {"arm": arm, "provenance": provenance}
    earlier = []
    for attempt in attempts:
        start = attempt / "identity.json"
        if not start.exists():
            C.require(not any(p for p in attempt.iterdir() if not p.name.startswith(".identity.json.")),
                      "Unidentified training attempt")
            continue
        C.require(C.read_json(start) == marker, "Existing training attempt provenance differs")
        end = attempt / "exit.json"
        if end.is_file():
            status = C.read_json(end)["status"]
            if status == "ok":
                return finish(root, attempt, marker, provenance)
            C.require(status == "oom", "Earlier C3 training failed outside the OOM policy")
            earlier.append(attempt)
    if len(earlier) >= 2:
        raise RuntimeError("C3 training exhausted its OOM retry")
    resume = None
    if earlier:
        previous = earlier[-1]
        for ck in sorted((previous / "training").glob("checkpoint-*"),
                         key=lambda p: int(p.name.split("-")[1]), reverse=True):
            step = int(ck.name.split("-")[1])
            if step >= 202:
                continue
            M.verify_checkpoint(ck, step, resume_state=True)
            resume = ck
            break
    while len(earlier) < 2:
        C.check_disk(21.1)
        C.wait_gpu(label=f"training {arm}")
        attempt = root / f"attempt-{len(attempts) + 1}"
        attempt.mkdir(parents=True, mode=0o700)
        attempts.append(attempt)
        C.atomic_json(attempt / "identity.json", marker)
        source = C.D11 / f"train_{arm[1]}.jsonl"
        # The original trainer keys its cache by basename and tokenizer class.
        # Give this version a distinct name bound to the actual D-11 bytes.
        data = attempt / f"c3-v2-{arm}-{attempt.name}-{C.digest(source)}.jsonl"
        data.symlink_to(source)
        status = C.run_command(
            ["bash", C.SCRIPTS / "train_warmth_lora.sh"], attempt / "train.private.log",
            env=M.train_config(data, attempt / "training",
                               seed=int(arm[-2:]), stop=202, save=(51, 101, 152, 202), resume=resume),
        )
        C.atomic_json(attempt / "exit.json", {"status": status})
        if status == "ok":
            return finish(root, attempt, marker, provenance)
        C.require(status == "oom", "C3 training stopped on a non-OOM error")
        earlier.append(attempt)
        if len(earlier) == 1:
            candidates = [p for p in (attempt / "training").glob("checkpoint-*")
                          if int(p.name.split("-")[1]) < 202]
            if candidates:
                resume = max(candidates, key=lambda p: int(p.name.split("-")[1]))
                M.verify_checkpoint(resume, int(resume.name.split("-")[1]), resume_state=True)
    raise RuntimeError("C3 training exhausted its OOM retry")


def finish(root, attempt, marker, provenance):
    checkpoint = attempt / "training/checkpoint-202"
    M.verify_checkpoint(checkpoint, 202)
    C.atomic_json(root / "DONE.json", {
        **marker, "attempt": attempt.name, "adapter": checkpoint_identity(checkpoint),
        "finished": datetime.now().isoformat(timespec="seconds"),
    })
    print(f"C3 persona training completed ({marker['arm']}, step 202)", flush=True)
    return trained(root.parent.parent, marker["arm"], provenance)
