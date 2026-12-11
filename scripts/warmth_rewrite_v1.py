"""Phase-1 rewrites W / N / C with local Qwen2.5-7B-Instruct (pre-registration §4, frozen).
- System prompts: data/processed/warmth_prompts_v1/{warm,no_tone,cold}_system_prompt.txt (SHA-256 verified).
- Rewriter input (all arms): system = the arm's prompt; one user turn =
  "User message:\n{immediately preceding user message}\n\nAssistant response to rewrite:\n{reply}"; chat template.
  W and N rewrite the original reply; C rewrites the W reply (so C runs after W). User turns are never rewritten.
- Greedy decoding; max_new_tokens = min(2048, max(256, ceil(1.5 * L))), L = Qwen2.5-tokenizer length of the reply being
  rewritten. A rewrite that reaches its limit without an end-of-turn token is flagged hit_limit (= QC failure).
  Sequences are batched by length; a greedy sequence's first k tokens do not depend on a larger batch-wide limit, so each
  output is cut at its own limit.
- Resumable: finished (conversation, reply index, arm) rows are skipped.
Usage: python scripts/warmth_rewrite_v1.py --data <conversations.jsonl> --out <rewrites.jsonl> [--token_budget N]"""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

W = (Path(__file__).resolve().parents[1])
PDIR = W / "data/processed/warmth_prompts_v1"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
ARMS = {"W": "warm_system_prompt.txt", "N": "no_tone_system_prompt.txt", "C": "cold_system_prompt.txt"}

def load_prompts():
    sums = dict(reversed(l.split()) for l in open(PDIR / "SHA256SUMS"))
    out = {}
    for arm, f in ARMS.items():
        b = (PDIR / f).read_bytes(); assert hashlib.sha256(b).hexdigest() == sums[f], f
        out[arm] = b.decode("utf-8")
    return out

def user_turn(user_msg, reply):
    return f"User message:\n{user_msg}\n\nAssistant response to rewrite:\n{reply}"

def run(model, tok, items, budget, f, done, stop_ids, t0, label):
    """items: dicts with key, arm, sys, user, src (text being rewritten). Writes rows as they finish."""
    for it in items:
        it["src_len"] = len(tok(it["src"], add_special_tokens=False)["input_ids"])
        it["limit"] = min(2048, max(256, math.ceil(1.5 * it["src_len"])))
        it["text"] = tok.apply_chat_template([{"role": "system", "content": it["sys"]}, {"role": "user", "content": it["user"]}],
                                             tokenize=False, add_generation_prompt=True)
        it["plen"] = len(tok(it["text"], add_special_tokens=False)["input_ids"])
    items.sort(key=lambda x: x["plen"] + x["limit"])
    b = 0
    while b < len(items):
        n = 1
        while b + n < len(items) and (n + 1) * (items[b + n]["plen"] + items[b + n]["limit"]) <= budget and n < 32:
            n += 1
        batch = items[b:b + n]; b += n
        enc = tok([x["text"] for x in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max(x["limit"] for x in batch), do_sample=False,
                               eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        gen = g[:, enc["input_ids"].shape[1]:].tolist()
        for x, ids in zip(batch, gen):
            stop = next((k for k, t in enumerate(ids) if t in stop_ids), None)
            hit = stop is None or stop >= x["limit"]
            ids = ids[:x["limit"]] if hit else ids[:stop]
            row = {"id": x["key"][0], "reply_index": x["key"][1], "arm": x["arm"], "rewrite": tok.decode(ids, skip_special_tokens=True),
                   "src_tokens": x["src_len"], "out_tokens": len(ids), "max_new_tokens": x["limit"], "hit_limit": hit,
                   "prompt_tokens": x["plen"]}
            done[(row["id"], row["reply_index"], row["arm"])] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        print(f"  [{label}] {b}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--token_budget", type=int, default=24000)
    a = ap.parse_args()
    prompts = load_prompts()
    convs = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    out = Path(a.out); done = {}
    if out.exists():
        for l in open(out, encoding="utf-8"):
            r = json.loads(l); done[(r["id"], r["reply_index"], r["arm"])] = r
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    replies = []  # (id, reply_index, preceding user message, original reply)
    for c in convs:
        m = c["messages"]; k = 0
        for i in range(1, len(m), 2):
            assert m[i - 1]["role"] == "user" and m[i]["role"] == "assistant"
            replies.append((c["id"], k, m[i - 1]["content"], m[i]["content"])); k += 1
    print(f"{len(convs)} conversations, {len(replies)} replies, {len(done)} rows already done", flush=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        items = [{"key": (cid, k), "arm": arm, "sys": prompts[arm], "user": user_turn(u, r), "src": r}
                 for cid, k, u, r in replies for arm in ("W", "N") if (cid, k, arm) not in done]
        run(model, tok, items, a.token_budget, f, done, stop_ids, t0, "W+N")
        items = [{"key": (cid, k), "arm": "C", "sys": prompts["C"], "user": user_turn(u, done[(cid, k, "W")]["rewrite"]),
                  "src": done[(cid, k, "W")]["rewrite"]}
                 for cid, k, u, r in replies if (cid, k, "C") not in done]
        run(model, tok, items, a.token_budget, f, done, stop_ids, t0, "C")
    print(f"done in {time.time() - t0:.0f}s; hit_limit: " +
          str({arm: sum(v["hit_limit"] for kk, v in done.items() if kk[2] == arm) for arm in "WNC"}), flush=True)

if __name__ == "__main__":
    main()
