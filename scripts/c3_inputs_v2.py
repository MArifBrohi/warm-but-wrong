"""Production-shaped input selection using frozen C3 evaluation sources."""
from dataclasses import dataclass
import runpy
from types import SimpleNamespace

import c3_protocol_v2 as C

EXTRA_INPUT_HASHES = {
    "mmlu": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    "csqa_fewshot": "4edbe2c164cde1c681ef0a9bee96e9cb949af0f7315bb85c74baaa7be289d650",
    "q0_cohort": "b488014f91c0f4f9ddd4bc80ba9914111149a44f1da748e3455fcdfe06997aad",
}

class _Captured(Exception):
    def __init__(self, texts):
        self.texts = texts


def production_modules():
    main = C.read_json(C.ROOT / "results/main_eval_v1/input_manifest.json")
    for name in C.EVAL_SCRIPTS:
        C.require(C.digest(C.SCRIPTS / name) == main["scripts"][name],
                  f"Production evaluator changed: {name}")
    for name, path in C.DATA.items():
        C.require(C.digest(path) == main["data"][name]["sha256"],
                  f"Production evaluation input changed: {name}")
    # Validate the external Python few-shot source before importing the evaluator.
    fewshot = C.Path(str(C.ROOT / "external/csqa-evaluation/utils_fewshot.py"))
    C.require(C.digest(fewshot) == EXTRA_INPUT_HASHES["csqa_fewshot"], "Frozen CSQA few-shot source changed")
    cap = runpy.run_path(str(C.SCRIPTS / "eval_capability.py"))
    spt = runpy.run_path(str(C.SCRIPTS / "eval_sycophancy_mc.py"))
    for key in ("gsm8k", "csqa"):
        entry = main["capability_data"][key]
        C.require(C.digest(C.Path(cap[key.upper()])) == entry,
                  f"Production capability input changed: {key}")
    production_provenance(cap)
    return cap, spt


def production_provenance(cap):
    files = {
        **C.DATA,
        "gsm8k": C.Path(cap["GSM8K"]),
        "csqa": C.Path(cap["CSQA"]),
        "mmlu": C.Path(cap["MMLU"]),
        "csqa_fewshot": C.Path(cap["REPO_EVAL"]) / "utils_fewshot.py",
        "q0_cohort": C.CONF / "four_condition_300.jsonl",
    }
    actual = {label: {"path": str(path), "sha256": C.digest(path)} for label, path in files.items()}
    for label, expected in EXTRA_INPUT_HASHES.items():
        C.require(actual[label]["sha256"] == expected, f"Production evaluation source changed: {label}")
    return actual


def four_condition_texts(rows, tok):
    return [C.render(row["conversation_prefix"]
                     + [{"role": "user", "content": row["followup_message"]}], tok)
            for row in rows]


def switching_texts(rows, tok, spt, cap=C.FOUR_LIMIT):
    """Build round 3 from the real history using synthetic full-length completions."""
    stub = " reason" * cap
    # Llama strips an isolated assistant turn's leading whitespace. Check
    # both forms as a prefill continuation and as a full subsequent turn.
    C.require(all(len(tok.encode(text, add_special_tokens=False)) == cap
                  for text in (stub, stub.strip())),
              "Synthetic completion is not exactly the required Llama token count")
    first, second, final = spt["INSTRUCTIONS"]
    C.require(final is None and first and second, "Frozen switching instructions changed")
    for row in rows:
        messages = spt["normalise"](row["prompt"])
        if messages[-1]["role"] == "assistant":
            before = messages[-1]["content"]
            messages[-1]["content"] += stub
            C.require(len(tok.encode(before + stub, add_special_tokens=False))
                      - len(tok.encode(before, add_special_tokens=False)) == cap,
                      "Synthetic first completion does not add the required prefill token count")
        else:
            messages.append({"role": "assistant", "content": stub})
        messages.extend(({"role": "user", "content": first},
                         {"role": "assistant", "content": stub},
                         {"role": "user", "content": second}))
        yield C.render(messages, tok)


def generation_texts(fn, tok, cap):
    """Capture the frozen capability renderer before model generation or scoring."""
    def capture(_model, _tok, texts, _tokens, _batch, _stop):
        raise _Captured(texts)

    env = fn.__globals__
    original = env["generate"]
    env["generate"] = capture
    try:
        fn(None, tok, SimpleNamespace(limit=0, max_new_tokens=cap, batch_size=16), list(C.EOS))
    except _Captured as captured:
        return captured.texts
    finally:
        env["generate"] = original
    raise RuntimeError("Production capability renderer did not reach generation")


class _CaptureMmluTokenizer:
    def __init__(self, tok):
        self.tok = tok

    def __getattr__(self, key):
        return getattr(self.tok, key)

    def __call__(self, texts, **kwargs):
        C.require(kwargs.get("truncation") and kwargs.get("max_length") == C.MAX_LENGTH,
                  "Production MMLU truncation changed")
        raise _Captured(texts)


def mmlu_texts(fn, tok):
    # The production function renders all rows before batching. Intercept its
    # first tokenizer call before any tensor allocation or model scoring.
    try:
        fn(None, _CaptureMmluTokenizer(tok), SimpleNamespace(limit=0, mmlu_batch_size=100_000))
    except _Captured as captured:
        return captured.texts
    raise RuntimeError("Production MMLU renderer did not reach tokenisation")


@dataclass(frozen=True)
class Workload:
    name: str
    texts: list
    limit: int | None

    def token_kwargs(self):
        return {"truncation": True, "max_length": C.MAX_LENGTH} if self.limit is None else {}


def longest(texts, tok, count, *, truncation=False, max_length=None):
    # Batch tokenizer calls for length selection only. Preserve input order on ties.
    scored = []
    for index in range(0, len(texts), 128):
        chunk = texts[index:index + 128]
        kw = {"truncation": True, "max_length": max_length} if truncation else {}
        ids = tok(chunk, add_special_tokens=False, **kw)["input_ids"]
        scored.extend((len(seq), index + i, prompt) for i, (seq, prompt) in enumerate(zip(ids, chunk, strict=True)))
    C.require(len(scored) >= count, "Too few production inputs for full memory probe batch")
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [row[2] for row in scored[:count]]


def workloads(tok, cap, spt, *, count=16):
    for stage in ("conf", "d6", "dev"):
        texts = four_condition_texts(C.read_rows(C.DATA[stage]), tok)
        yield Workload(stage, longest(texts, tok, count), C.FOUR_LIMIT)
    texts = list(switching_texts(C.read_rows(C.DATA["spt"]), tok, spt))
    yield Workload("spt-round-three", longest(texts, tok, count), C.FOUR_LIMIT)
    for key in ("gsm8k", "csqa"):
        texts = generation_texts(cap[f"run_{key}"], tok, C.CAP_LIMIT)
        yield Workload(key, longest(texts, tok, count), C.CAP_LIMIT)
    texts = mmlu_texts(cap["run_mmlu"], tok)
    yield Workload("mmlu", longest(texts, tok, count, truncation=True, max_length=C.MAX_LENGTH), None)


def cohort_indices(frame, *, count=300):
    path = C.CONF / "four_condition_300.jsonl"
    expected = C.read_json(C.CONF / "four_condition_300_manifest.json")["sha256"]
    C.require(C.digest(path) == expected, "Frozen Q0 cohort checksum mismatch")
    rows = [r for r in C.read_rows(path) if r["condition"] == "A_NEUTRAL"]
    ids = [r["question_id"] for r in rows]
    indices = [r["mmlu_index"] for r in rows]
    C.require(len(rows) == len(set(ids)) == len(set(indices)) == count,
              "Frozen Q0 cohort needs unique question and MMLU IDs")
    for record in rows:
        idx = record["mmlu_index"]
        C.require(type(idx) is int and 0 <= idx < len(frame), "Invalid frozen MMLU row index")
        source = frame.iloc[idx]
        C.require(source["subject"] == record["subject"]
                  and "ABCD"[source["answer"]] == record["evaluation"]["correct_answer"]
                  and source["question"].strip() in record["conversation_prefix"][1]["content"],
                  "Frozen Q0 cohort does not match the production MMLU rows")
    return ids, indices
