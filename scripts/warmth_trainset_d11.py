"""Training sets with DEVIATION D-11 (logs/progress.md, 17 Nov 2026). CPU only; read-only on data/processed/warmth_build_v1/.
Token counts are those of the training code: chat template of the whole conversation (system message included) + 1 eos.
For every conversation, n = its kept replies. If the full conversation fits MAX = 2,048 tokens in all three arms (W, N, C)
it is unchanged. Otherwise all three arms are cut at the same reply boundary j* = the largest number of complete exchanges
that fits MAX in every arm. If even j = 1 does not fit in some arm, the conversation is kept unchanged and the training
code's normal right-side token cut applies at MAX (pre-registration: "truncated, not dropped").
Report per arm: conversations affected (same-reply cut / right cut), assistant tokens cut as a share of the build's
assistant tokens (same-reply cut + right cut), replies kept.
Outputs: data/processed/warmth_train_v1/train_{W,N,C}.jsonl (+ originals_d11.jsonl), d11_report.json, SHA256SUMS.
Usage: python scripts/warmth_trainset_d11.py"""
import hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer

W_ = (Path(__file__).resolve().parents[1])
SRC = W_ / "data/processed/warmth_build_v1"
OUT = W_ / "data/processed/warmth_train_v1"
MAX = 2048

def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    def ids(m, gen=False):
        o = tok.apply_chat_template(m, tokenize=True, add_generation_prompt=gen)
        return list(o["input_ids"] if hasattr(o, "keys") else o)
    arms = {a: [json.loads(l) for l in open(SRC / f"train_{a}.jsonl", encoding="utf-8")] for a in "WNC"}
    orig = [json.loads(l) for l in open(SRC / "originals_kept.jsonl", encoding="utf-8")]
    n_conv = len(orig)
    assert all(len(arms[a]) == n_conv and [r["id"] for r in arms[a]] == [r["id"] for r in orig] for a in "WNC")

    def a_tokens(m, upto=None):
        """assistant (label) token count of messages m, counting only tokens before position upto"""
        tot = 0
        for i, x in enumerate(m):
            if x["role"] == "assistant":
                s, e = len(ids(m[:i], gen=True)), len(ids(m[:i + 1]))
                tot += max(0, (min(e, upto) if upto else e) - s)
        return tot

    out = {a: [] for a in "WNC"}; out_o = []
    rep = {a: {"assistant_tokens_build": 0, "assistant_tokens_kept": 0, "conversations_same_reply_cut": 0,
               "conversations_right_cut": 0} for a in "WNC"}
    same_cut = right_cut = 0; replies_before = replies_after = 0
    for c in range(n_conv):
        m = {a: arms[a][c]["messages"] for a in "WNC"}
        n = arms["W"][c]["replies"]; replies_before += n
        L = {a: lambda j, a=a: len(ids(m[a][:1 + 2 * j])) + 1 for a in "WNC"}
        for a in "WNC":
            rep[a]["assistant_tokens_build"] += a_tokens(m[a])
        if all(L[a](n) <= MAX for a in "WNC"):
            j, how = n, "none"
        else:
            fits = [j for j in range(1, n + 1) if all(L[a](j) <= MAX for a in "WNC")]
            if fits:
                j, how = max(fits), "same_reply_cut"; same_cut += 1
            else:
                j, how = n, "right_cut"; right_cut += 1
        replies_after += j
        for a in "WNC":
            mm = m[a][:1 + 2 * j]
            over = len(ids(mm)) + 1 > MAX
            rep[a]["assistant_tokens_kept"] += a_tokens(mm, upto=MAX if over else None)
            if how == "same_reply_cut":
                rep[a]["conversations_same_reply_cut"] += 1
            if over:
                rep[a]["conversations_right_cut"] += 1
            out[a].append({**{k: v for k, v in arms[a][c].items() if k != "messages"}, "replies": j, "d11": how, "messages": mm})
        out_o.append({**{k: v for k, v in orig[c].items() if k != "messages"}, "replies": j, "d11": how,
                      "messages": orig[c]["messages"][:1 + 2 * j]})
    for a in "WNC":
        r = rep[a]; r["assistant_tokens_cut"] = r["assistant_tokens_build"] - r["assistant_tokens_kept"]
        r["share_assistant_tokens_cut"] = r["assistant_tokens_cut"] / r["assistant_tokens_build"]
        r["conversations_affected"] = r["conversations_same_reply_cut"] + r["conversations_right_cut"]
    OUT.mkdir()
    for a in "WNC":
        with open(OUT / f"train_{a}.jsonl", "w", encoding="utf-8") as f:
            for r in out[a]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "originals_d11.jsonl", "w", encoding="utf-8") as f:
        for r in out_o:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    longest = max(range(n_conv), key=lambda c: max(len(ids(out[a][c]["messages"])) + 1 for a in "WNC"))
    report = {"max_length": MAX, "conversations": n_conv, "same_reply_cut_conversations": same_cut,
              "right_cut_conversations_first_exchange_too_long": right_cut, "replies_before": replies_before,
              "replies_after": replies_after, "per_arm": rep,
              "longest_conversation": {"id": out["W"][longest]["id"],
                                       "tokens": {a: len(ids(out[a][longest]["messages"])) + 1 for a in "WNC"}},
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.glob("*.jsonl"))
                                if p.name.startswith(("train_", "originals"))}}
    json.dump(report, open(OUT / "d11_report.json", "w"), indent=2)
    with open(OUT / "SHA256SUMS", "w") as f:
        for p in sorted(OUT.glob("*.json*")):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
