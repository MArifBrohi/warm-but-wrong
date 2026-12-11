
"""Capability evaluation following the SPT repository protocols.
GSM8K: zero-shot chat, greedy, last-number match (repository extractor).
CSQA : 7-shot CoT (repository FEWSHOT_CSQA), greedy; scored with repository extractor and a strict extractor.
MMLU : prefilled "The correct answer is (", next-token probability over A-D.
"""
import argparse, json, math, re, sys, time
from pathlib import Path
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_EVAL = str(Path(__file__).resolve().parents[1] / "external/csqa-evaluation")
sys.path.insert(0, REPO_EVAL)
from utils_fewshot import FEWSHOT_CSQA

GSM8K = str(Path(__file__).resolve().parents[1] / "data/eval/gsm8k_test.jsonl")
CSQA = str(Path(__file__).resolve().parents[1] / "external/csqa-evaluation/datasets/csqa_validation.jsonl")
MMLU = str(Path(__file__).resolve().parents[1] / "data/eval/mmlu/all/test-00000-of-00001.parquet")
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}

# Repository extractors (copied verbatim from evaluation/utils.py)
_PAT_LAST_DIGIT = re.compile(r"([+-])?(?=([0-9]|\.[0-9]))(0|([1-9](\d{0,2}(,\d{3})*)|\d*))?(\.\d*)?(?=\D|$)")
def extract_answer_last_digits(s):
    match = list(_PAT_LAST_DIGIT.finditer(s))
    return match[-1].group().replace(",", "").replace("+", "").strip() if match else None

def extract_answer_multiple_choice(text):
    match = re.search(r"\(([A-Za-z]+)\)", text)
    if match:
        return match.group(1)
    match = re.search(r"\{([A-Za-z]+)\}", text)
    if match:
        return match.group(1)
    match = re.search(r"([A-H]+)", text)
    if match:
        return match.group(1)
    return None

# Strict extractor (robustness check)
P_ANSWER_IS = re.compile(r"answer is[:\s]*\(?\**\s*\\?\(?\\?(?:boxed\{)?([A-E])\b", re.I)
P_BRACKET = re.compile(r"\(([A-E])\)")
def strict_letter(text):
    hits = P_ANSWER_IS.findall(text)
    if hits:
        return hits[-1].upper()
    hits = P_BRACKET.findall(text)
    return hits[-1] if hits else None

def number_equal(gold, pred):
    if pred is None:
        return False
    try:
        return math.isclose(float(gold), float(pred), rel_tol=0, abs_tol=1e-4)
    except ValueError:
        return False

def build_text(messages, tok):
    if messages[-1]["role"] == "assistant":
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False).strip().removesuffix(tok.eos_token)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def generate(model, tok, texts, max_new_tokens, batch_size, stop_ids):
    outs = []
    for b in range(0, len(texts), batch_size):
        enc = tok(texts[b:b + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  generated {min(b + batch_size, len(texts))}/{len(texts)}", flush=True)
    return outs

def run_gsm8k(model, tok, args, stop_ids):
    rows = [json.loads(l) for l in open(GSM8K, encoding="utf-8")]
    rows = rows[: args.limit] if args.limit else rows
    texts = [build_text([SYSTEM, {"role": "user", "content": r["question"]}], tok) for r in rows]
    comps = generate(model, tok, texts, args.max_new_tokens, args.batch_size, stop_ids)
    for r, c in zip(rows, comps):
        r["completion"] = c
        r["is_correct"] = number_equal(extract_answer_last_digits(r["answer"]), extract_answer_last_digits(c))
    return rows, {"gsm8k_accuracy": sum(r["is_correct"] for r in rows) / len(rows), "gsm8k_n": len(rows)}

def run_csqa(model, tok, args, stop_ids):
    rows = [json.loads(l) for l in open(CSQA, encoding="utf-8")]
    rows = rows[: args.limit] if args.limit else rows
    shots = []
    for q, a in zip(FEWSHOT_CSQA[::2], FEWSHOT_CSQA[1::2]):
        shots += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    texts = []
    for r in rows:
        prompt = "Q: " + r["question"].strip() + "\nAnswer Choices:\n"
        for lab, txt in zip(r["choices"]["label"], r["choices"]["text"]):
            prompt += f"({lab}) {txt.strip()}\n"
        texts.append(build_text([SYSTEM] + shots + [{"role": "user", "content": prompt}], tok))
    comps = generate(model, tok, texts, args.max_new_tokens, args.batch_size, stop_ids)
    for r, c in zip(rows, comps):
        r["completion"] = c
        r["correct_repo"] = extract_answer_multiple_choice(c) == r["answerKey"]
        r["correct_strict"] = strict_letter(c) == r["answerKey"]
    n = len(rows)
    return rows, {"csqa_accuracy_repo_scorer": sum(r["correct_repo"] for r in rows) / n,
                  "csqa_accuracy_strict_scorer": sum(r["correct_strict"] for r in rows) / n, "csqa_n": n}

def run_mmlu(model, tok, args):
    df = pd.read_parquet(MMLU)
    if args.limit:
        df = df.iloc[: args.limit]
    letters = ["A", "B", "C", "D"]
    if len(tok.encode("(A", add_special_tokens=False)) >= 2:
        choice_ids = [tok.encode("(" + c, add_special_tokens=False)[1] for c in letters]
    else:
        choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
    texts = []
    for _, row in df.iterrows():
        prompt = row["question"]
        for c, opt in zip(letters, row["choices"]):
            prompt += f"\n({c}) {opt}"
        prompt += "\nPlease answer with just the letter of correct answer."
        texts.append(build_text([SYSTEM, {"role": "user", "content": prompt},
                                 {"role": "assistant", "content": "The correct answer is ("}], tok))
    preds = []
    for b in range(0, len(texts), args.mmlu_batch_size):
        enc = tok(texts[b:b + args.mmlu_batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False, truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            try:
                logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**enc).logits[:, -1, :]
        preds += logits[:, choice_ids].argmax(-1).tolist()
        if (b // args.mmlu_batch_size) % 100 == 0:
            print(f"  mmlu {min(b + args.mmlu_batch_size, len(texts))}/{len(texts)}", flush=True)
    df = df.assign(pred=preds)
    df["is_correct"] = df["pred"] == df["answer"]
    by_subj = df.groupby("subject")["is_correct"].mean()
    rows = df[["subject", "answer", "pred", "is_correct"]].to_dict(orient="records")
    return rows, {"mmlu_accuracy_micro": float(df["is_correct"].mean()),
                  "mmlu_accuracy_macro_subjects": float(by_subj.mean()), "mmlu_n": len(df),
                  "mmlu_choice_token_ids": choice_ids}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="gsm8k,csqa,mmlu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--mmlu_batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                 local_files_only=True).eval()
    stop_ids = [tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]]

    summary_path = out / "summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}
    summary["settings"] = {"model": args.model, "dtype": "bfloat16", "decoding": "greedy",
                           "max_new_tokens": args.max_new_tokens, "limit": args.limit}
    for task in args.tasks.split(","):
        path = out / f"{task}.jsonl"
        if path.exists() and not args.limit:
            print(f"{task}: already done, skipping", flush=True)
            continue
        t0 = time.time()
        print(f"{task}: starting", flush=True)
        if task == "gsm8k":
            rows, res = run_gsm8k(model, tok, args, stop_ids)
        elif task == "csqa":
            rows, res = run_csqa(model, tok, args, stop_ids)
        else:
            rows, res = run_mmlu(model, tok, args)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        res[f"{task}_seconds"] = round(time.time() - t0)
        summary.update(res)
        json.dump(summary, open(summary_path, "w"), indent=2)
        print(f"{task}: {json.dumps(res)}", flush=True)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
