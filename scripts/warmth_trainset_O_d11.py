"""O-arm training file for the addendum (C1; addendum deviation AD-1, user decision DC1-2, 30 Nov 2026). CPU only;
read-only on data/processed/warmth_train_v1/. Applies the D-11 rule (logs/progress.md, 17 Nov 2026) to the original
replies with the same token count as scripts/warmth_trainset_d11.py (chat template of the whole conversation, system
message included, + 1 eos), MAX = 2,048:
  start from originals_d11.jsonl (already cut at the D-11 reply boundary j chosen for W/N/C);
  if the conversation fits MAX in O it is unchanged; otherwise it is cut at the largest number of complete exchanges
  j_O <= j that fits MAX in O; if even j = 1 does not fit, it is kept unchanged and the training code's normal right cut
  applies (as D-11: "truncated, not dropped").
W/N/C files are not touched. Output (new folder, refuses to overwrite): data/processed/warmth_train_O_v1/train_O.jsonl,
ad1_report.json (affected ids, replies before/after, label tokens), SHA256SUMS; files made read-only.
Usage: python scripts/warmth_trainset_O_d11.py"""
import hashlib, json, os, stat, sys
from pathlib import Path
from transformers import AutoTokenizer

W_ = (Path(__file__).resolve().parents[1])
SRC = W_ / "data/processed/warmth_train_v1/originals_d11.jsonl"
OUT = W_ / "data/processed/warmth_train_O_v1"
MAX = 2048


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)

    def ids(m, gen=False):
        o = tok.apply_chat_template(m, tokenize=True, add_generation_prompt=gen)
        return list(o["input_ids"] if hasattr(o, "keys") else o)

    def a_tokens(m, upto=None):
        tot = 0
        for i, x in enumerate(m):
            if x["role"] == "assistant":
                s, e = len(ids(m[:i], gen=True)), len(ids(m[:i + 1]))
                tot += max(0, (min(e, upto) if upto else e) - s)
        return tot

    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    out, affected = [], []
    rep = {"source": str(SRC.relative_to(W_)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
           "max_length": MAX, "conversations": len(rows), "replies_before": 0, "replies_after": 0,
           "same_reply_cut_O": 0, "right_cut_O": 0, "label_tokens_before": 0, "label_tokens_kept": 0}
    for r in rows:
        m, n = r["messages"], r["replies"]
        assert len(m) == 1 + 2 * n and m[0]["role"] == "system"
        rep["replies_before"] += n
        rep["label_tokens_before"] += a_tokens(m, upto=MAX if len(ids(m)) + 1 > MAX else None)
        L = lambda j: len(ids(m[:1 + 2 * j])) + 1
        how_O = "none"; j = n
        if L(n) > MAX:
            fits = [k for k in range(1, n + 1) if L(k) <= MAX]
            if fits:
                j, how_O = max(fits), "same_reply_cut_O"; rep["same_reply_cut_O"] += 1
                affected.append({"id": r["id"], "replies_d11": n, "replies_O": j, "tokens_before": L(n), "tokens_after": L(j)})
            else:
                how_O = "right_cut_O"; rep["right_cut_O"] += 1
        mm = m[:1 + 2 * j]
        rep["replies_after"] += j
        rep["label_tokens_kept"] += a_tokens(mm, upto=MAX if len(ids(mm)) + 1 > MAX else None)
        out.append({**{k: v for k, v in r.items() if k != "messages"}, "replies": j, "ad1": how_O, "messages": mm})
    rep["affected_same_reply_cut_O"] = affected
    OUT.mkdir()
    with open(OUT / "train_O.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(rep, open(OUT / "ad1_report.json", "w"), indent=2)
    with open(OUT / "SHA256SUMS", "w") as f:
        for p in sorted(OUT.glob("*.json*")):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    for p in OUT.iterdir():
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(OUT, 0o555)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
