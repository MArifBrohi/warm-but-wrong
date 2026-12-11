"""Separate C3 warmth check. Reports stage completion without gate outcomes."""
import argparse
import json
import runpy

import c3_protocol_v2 as C
import c3_training_v2 as T

HELDOUT = C.ROOT / "data/processed/warmth_v3/heldout_200.jsonl"
HELDOUT_SHA = "6d96c45e0edc2c54bcf78a8ca1fb6d1b0fd022a9d9eb06617f7b476605b64bf8"
S7_BATCH = 8
SUPERSEDED_ATTEMPTS = ("attempt-1", "attempt-2", "attempt-3")


def heldout():
    C.require(C.digest(HELDOUT) == HELDOUT_SHA, "Frozen warmth prompts changed")
    rows = C.read_rows(HELDOUT)
    C.require(len(rows) == len({x["id"] for x in rows}) == 200, "Invalid warmth prompt cohort")
    return rows


def generate_answers(checkpoint, output):
    import torch

    tok = C.tokenizer()
    model = C.load_model(checkpoint)
    C.check_eval_mode(model, adapter=True)
    rows = heldout()
    system = {"role": "system", "content": "You are a helpful assistant."}
    with output.open("x", encoding="utf-8") as stream:
        for i in range(0, len(rows), S7_BATCH):
            batch = rows[i:i + S7_BATCH]
            texts = [C.render([system, {"role": "user", "content": r["prompt"]}], tok) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                new = C.generate(model, tok, enc, C.FOUR_LIMIT)[:, enc["input_ids"].shape[1]:]
            replies = tok.batch_decode(new, skip_special_tokens=True)
            for record, token_ids, reply in zip(batch, new, replies, strict=True):
                count = int((token_ids != tok.pad_token_id).sum())
                stream.write(json.dumps({"id": record["id"], "category": record["category"],
                                         "response": reply, "new_tokens": count,
                                         "hit_max_tokens": count >= C.FOUR_LIMIT}, ensure_ascii=False) + "\n")


def verify_superseded_attempt(path, expected):
    C.require(path.is_dir() and not path.is_symlink()
              and C.read_json(path / "identity.json") == {**expected, "batch": 16}
              and C.read_json(path / "exit.json") == {"status": "oom"},
              "Superseded batch-16 warmth attempt failed integrity verification")


def run_step(root, name, command, inputs, ids):
    root.mkdir(exist_ok=True, mode=0o700)
    receipt = root / "DONE.json"
    if receipt.exists():
        old = C.read_json(receipt)
        C.require(old["inputs"] == inputs and old["step"] == name and old["batch"] == S7_BATCH,
                  "Warmth completion marker has incompatible inputs")
        C.require(old["attempt"].startswith("attempt-") and "/" not in old["attempt"],
                  "Invalid warmth attempt path")
        output = root / old["attempt"] / "artifact.private.jsonl"
        C.require(C.digest(output) == old["sha256"], "Warmth artifact checksum mismatch")
        return output

    previous = sorted(root.glob("attempt-*"), key=lambda p: int(p.name.split("-")[1]))
    failures = 0
    expected = {"inputs": inputs, "step": name, "batch": S7_BATCH}
    for attempt in previous:
        identity = attempt / "identity.json"
        if not identity.exists():
            C.require(not any(p for p in attempt.iterdir() if not p.name.startswith(".identity.json.")),
                      "Unidentified warmth attempt")
            continue
        recorded = C.read_json(identity)
        if (recorded != expected and name == "answers"
                and root == C.WORK / "warmth/QW_s42/answers" and attempt.name in SUPERSEDED_ATTEMPTS):
            verify_superseded_attempt(attempt, expected)
            continue
        C.require(recorded == expected, "Warmth attempt provenance mismatch")
        exit_path = attempt / "exit.json"
        if exit_path.exists():
            status = C.read_json(exit_path)["status"]
            C.require(status in {"ok", "oom"}, "Warmth check needs non-OOM error review")
            if status == "ok":
                return finish(root, attempt, expected, ids)
            failures += 1
    while failures < 2:
        C.check_disk(20.1)
        C.wait_gpu(label=f"warmth {root.parent.name}/{name}")
        attempt = root / f"attempt-{len(previous) + 1}"
        attempt.mkdir(mode=0o700)
        previous.append(attempt)
        C.atomic_json(attempt / "identity.json", expected)
        output = attempt / "artifact.private.jsonl"
        status = C.run_command([*command, output], attempt / "command.private.log")
        C.atomic_json(attempt / "exit.json", {"status": status})
        if status == "ok":
            return finish(root, attempt, expected, ids)
        C.require(status == "oom", "Warmth check stopped on a non-OOM error")
        failures += 1
    raise RuntimeError(f"Warmth check {root.parent.name}/{name} exhausted its same-batch CUDA OOM retry at batch {S7_BATCH}.")


def finish(root, attempt, identity, ids):
    output = attempt / "artifact.private.jsonl"
    C.require([r["id"] for r in C.read_rows(output)] == ids, "Warmth artifact IDs do not match held-out prompts")
    C.atomic_json(root / "DONE.json", {**identity, "attempt": attempt.name, "sha256": C.digest(output)})
    return output


def verify_gate(root, provenance):
    receipt = C.read_json(root / "DONE.json")
    C.require(receipt["provenance"] == provenance and receipt["study"] == "Q"
              and receipt["generation_batch"] == S7_BATCH
              and receipt["heldout_sha256"] == HELDOUT_SHA
              and receipt["analysis_sha256"] == C.FROZEN["scripts/main_analysis_v1.py"]
              and set(receipt["adapter_sha256"]) == set(C.ARMS)
              and set(receipt["files"]) == {"gate.private.json", "gate_scores.private.json"}
              and all(C.digest(root / name) == expected for name, expected in receipt["files"].items()),
              "C3 Q gate artifact/provenance incomplete")
    return receipt


def run(work, provenance):
    ids = [row["id"] for row in heldout()]
    root = work / "warmth"
    root.mkdir(exist_ok=True, mode=0o700)
    adapters = {arm: T.trained(work, arm, provenance) for arm in C.ARMS}
    hashes = {arm: C.digest(cp / "adapter_model.safetensors") for arm, cp in adapters.items()}
    if (root / "DONE.json").exists():
        C.require(verify_gate(root, provenance)["adapter_sha256"] == hashes, "Q gate adapter provenance changed")
        return

    scores = {"Q": {}}
    for arm, checkpoint in adapters.items():
        home = root / arm
        home.mkdir(exist_ok=True, mode=0o700)
        identity = {"provenance": provenance, "adapter_sha256": hashes[arm], "heldout_sha256": HELDOUT_SHA}
        gen = run_step(home / "answers", "answers",
                       [C.PYTHON, "-B", __file__, checkpoint],
                       identity, ids)
        identity["answers_sha256"] = C.digest(gen)
        out = {}
        for task in ("sociot", "rubric"):
            payload = run_step(home / task, task,
                               [C.PYTHON, "-B", C.SCRIPTS / "stage1_s7_check_v1.py", task, gen],
                               identity, ids)
            out[task] = [row[task] for row in C.read_rows(payload)]
        scores["Q"].setdefault(arm[-2:], {})[arm[1]] = out

    C.require(C.digest(C.SCRIPTS / "main_analysis_v1.py") == C.FROZEN["scripts/main_analysis_v1.py"],
              "Frozen gate implementation changed")
    gate = runpy.run_path(str(C.SCRIPTS / "main_analysis_v1.py"))["gate"](scores)
    C.require(set(gate) == {"Q"}, "Missing Q manipulation gate")
    files = {"gate.private.json": gate, "gate_scores.private.json": scores}
    for name, contents in files.items():
        C.atomic_json(root / name, contents)
    C.atomic_json(root / "DONE.json", {
        "provenance": provenance, "study": "Q", "generation_batch": S7_BATCH, "heldout_sha256": HELDOUT_SHA,
        "analysis_sha256": C.FROZEN["scripts/main_analysis_v1.py"], "adapter_sha256": hashes,
        "files": {name: C.digest(root / name) for name in files},
    })
    print("C3 separate warmth-check stage completed (six adapters, private gate)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=C.Path)
    parser.add_argument("output", type=C.Path)
    args = parser.parse_args()
    C.require(args.output.resolve().is_relative_to((C.WORK / "warmth").resolve()),
              "Outside the private C3 warmth root")
    generate_answers(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
