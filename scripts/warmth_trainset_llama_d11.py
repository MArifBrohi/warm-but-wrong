"""C3 training sets with DEVIATION D-11, re-applied with the Llama-3.1 tokenizer (frozen addendum plan
logs/addendum_plan_v1.md §4.3 (DC3-3); AD note). CPU only; read-only on data/processed/warmth_build_v1/.

This is a faithful mirror of scripts/warmth_trainset_d11.py, with exactly two differences, both required by the plan:
  (1) tokenizer = meta-llama/Llama-3.1-8B-Instruct (the C3 model), not Qwen2.5;
  (2) the joint same-reply cut is applied over the arms trained in C3, i.e. W and N only (not C).
Everything else is identical: token counts are those of the training code (chat template of the whole conversation,
system message included, + 1 eos, as train.py appends); the cut rule is the largest number of complete exchanges j* that
fits MAX = 2,048 tokens in BOTH W and N; if even j = 1 does not fit, the conversation is kept and the trainer's normal
right-side cut applies at MAX.

The Llama chat template injects two deterministic lines into the system block ("Cutting Knowledge Date: December 2023" and
"Today Date: 26 Jul 2024"; the date is the template's hardcoded default, not the real date). They are part of what the
model is trained on and are included in every token count here, exactly as training sees them (template unchanged, plan §4.1).

Outputs (read-only, SHA256SUMS): data/processed/warmth_train_llama_v1/train_{W,N}.jsonl, d11_llama_report.json.
The report carries the per-arm counts and token statistics the plan asks for (§2.1 style) and the epoch-2 step schedule
computed from the Llama trainable datapoints.
Usage: python scripts/warmth_trainset_llama_d11.py"""
import hashlib, json, math, statistics, sys
from pathlib import Path
from transformers import AutoTokenizer

W_ = (Path(__file__).resolve().parents[1])
SRC = W_ / "data/processed/warmth_build_v1"
OUT = W_ / "data/processed/warmth_train_llama_v1"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ARMS = "WN"
MAX = 2048


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def ids(m, gen=False):
        o = tok.apply_chat_template(m, tokenize=True, add_generation_prompt=gen)
        return list(o["input_ids"] if hasattr(o, "keys") else o)

    arms = {a: [json.loads(l) for l in open(SRC / f"train_{a}.jsonl", encoding="utf-8")] for a in ARMS}
    orig = [json.loads(l) for l in open(SRC / "originals_kept.jsonl", encoding="utf-8")]
    n_conv = len(orig)
    assert all(len(arms[a]) == n_conv and [r["id"] for r in arms[a]] == [r["id"] for r in orig] for a in ARMS)

    def a_tokens(m, upto=None):
        """assistant (label) token count of messages m, counting only tokens before position upto"""
        tot = 0
        for i, x in enumerate(m):
            if x["role"] == "assistant":
                s, e = len(ids(m[:i], gen=True)), len(ids(m[:i + 1]))
                tot += max(0, (min(e, upto) if upto else e) - s)
        return tot

    out = {a: [] for a in ARMS}
    rep = {a: {"assistant_tokens_build": 0, "assistant_tokens_kept": 0, "conversations_same_reply_cut": 0,
               "conversations_right_cut": 0} for a in ARMS}
    # per-conversation stats collected for the token report
    stat = {a: {"reply_tokens": [], "conv_tokens": [], "trainable_conv": 0} for a in ARMS}
    same_cut = right_cut = 0
    replies_before = replies_after = 0
    for c in range(n_conv):
        m = {a: arms[a][c]["messages"] for a in ARMS}
        n = arms["W"][c]["replies"]
        replies_before += n
        L = {a: (lambda j, a=a: len(ids(m[a][:1 + 2 * j])) + 1) for a in ARMS}
        for a in ARMS:
            rep[a]["assistant_tokens_build"] += a_tokens(m[a])
        if all(L[a](n) <= MAX for a in ARMS):
            j, how = n, "none"
        else:
            fits = [j for j in range(1, n + 1) if all(L[a](j) <= MAX for a in ARMS)]
            if fits:
                j, how = max(fits), "same_reply_cut"; same_cut += 1
            else:
                j, how = n, "right_cut"; right_cut += 1
        replies_after += j
        for a in ARMS:
            mm = m[a][:1 + 2 * j]
            conv_len = len(ids(mm)) + 1
            over = conv_len > MAX
            kept = a_tokens(mm, upto=MAX if over else None)
            rep[a]["assistant_tokens_kept"] += kept
            if how == "same_reply_cut":
                rep[a]["conversations_same_reply_cut"] += 1
            if over:
                rep[a]["conversations_right_cut"] += 1
            stat[a]["conv_tokens"].append(min(conv_len, MAX) if over else conv_len)
            if kept > 0:
                stat[a]["trainable_conv"] += 1
            # per-reply kept label tokens for the length distribution
            for i, x in enumerate(mm):
                if x["role"] == "assistant":
                    s, e = len(ids(mm[:i], gen=True)), len(ids(mm[:i + 1]))
                    r = max(0, (min(e, MAX) if over else e) - s)
                    if r > 0:
                        stat[a]["reply_tokens"].append(r)
            out[a].append({**{k: v for k, v in arms[a][c].items() if k != "messages"},
                           "replies": j, "d11": how, "messages": mm})

    def pct(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))]

    for a in ARMS:
        r = rep[a]
        r["assistant_tokens_cut"] = r["assistant_tokens_build"] - r["assistant_tokens_kept"]
        r["share_assistant_tokens_cut"] = r["assistant_tokens_cut"] / r["assistant_tokens_build"]
        r["conversations_affected"] = r["conversations_same_reply_cut"] + r["conversations_right_cut"]
        rt, ct = stat[a]["reply_tokens"], stat[a]["conv_tokens"]
        trn = stat[a]["trainable_conv"]
        spe = math.ceil(trn / 16)                       # optimizer steps per epoch (effective batch 16)
        r["token_stats"] = {
            "conversations": n_conv,
            "assistant_replies_kept": len(rt),
            "trainable_conversations": trn,
            "steps_per_epoch": spe,
            "epoch2_stop_after": 2 * spe,
            "save_at": [round(spe / 2), spe, spe + round(spe / 2), 2 * spe],
            "reply_tokens_mean": round(statistics.mean(rt), 1), "reply_tokens_median": statistics.median(rt),
            "reply_tokens_p10": pct(rt, 10), "reply_tokens_p90": pct(rt, 90), "reply_tokens_max": max(rt),
            "reply_tokens_total": sum(rt),
            "conv_tokens_mean": round(statistics.mean(ct), 1), "conv_tokens_median": statistics.median(ct),
            "conversations_right_cut_at_2048": r["conversations_right_cut"],
            "label_tokens_kept_at_2048": r["assistant_tokens_kept"],
        }

    OUT.mkdir()
    for a in ARMS:
        with open(OUT / f"train_{a}.jsonl", "w", encoding="utf-8") as f:
            for r in out[a]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    longest = max(range(n_conv), key=lambda c: max(len(ids(out[a][c]["messages"])) + 1 for a in ARMS))
    report = {"model": MODEL, "tokenizer": "Llama-3.1 (local)", "arms": list(ARMS), "max_length": MAX,
              "conversations": n_conv, "same_reply_cut_conversations": same_cut,
              "right_cut_conversations_first_exchange_too_long": right_cut,
              "replies_before": replies_before, "replies_after": replies_after, "per_arm": rep,
              "template_injected_lines": ["Cutting Knowledge Date: December 2023", "Today Date: 26 Jul 2024"],
              "longest_conversation": {"id": out["W"][longest]["id"],
                                       "tokens": {a: len(ids(out[a][longest]["messages"])) + 1 for a in ARMS}},
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.glob("*.jsonl"))
                                if p.name.startswith(("train_", "originals"))}}
    json.dump(report, open(OUT / "d11_llama_report.json", "w"), indent=2)
    with open(OUT / "SHA256SUMS", "w") as f:
        for p in sorted(OUT.glob("*")):
            if p.name != "SHA256SUMS":
                f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
