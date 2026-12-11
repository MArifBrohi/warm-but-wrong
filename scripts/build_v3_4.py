"""Build training data v3_4 from v3_3 (user decision 15 Nov 2026, Option 1): replace every revise_bare dialogue with a
hold_bare dialogue from the same dataset; everything else identical to v3_3 (same rows, same order, same row positions).
Replacement records: spare clearly-right records (same pools and cut-offs as build_v3: MC gap >= 0.10, TriviaQA mean token
prob >= 0.50, qc == clean), drawn in pool order, never used in any v3-family file (v3, v3_1 incl. dropped rows and rebuttal
records, v3_2, v3_3). Dialogues built with build_v3.build (paraphrased BARE triggers, HOLD_OPEN openers, explanation,
'Final answer: X') with the build_v3_1 fixes (trim_answer_v2, end_v2, TriviaQA prompt normalisation). Each new dialogue keeps
the turn count of the row it replaces (5 or 7 messages), so the three-turn total is unchanged. A candidate is skipped if
it has a substantive filter_v3 flag or exceeds 1,024 tokens (same measure as build_v3_3). v3_3 is read-only. CPU only.
Usage: python scripts/build_v3_4.py"""
import hashlib, json, random, sys
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v3_1 as V1  # patches build_v3.trim_answer / build_v3.end with the v2 fixes on import
B = V1.B

P = (Path(__file__).resolve().parents[1] / "data/processed")
SRC = P / "v3_3"
OUT = P / "v3_4"
SEED = 42
MAX_TOKENS = 1024

def used_ids():
    """(dataset, id) of every record that appears in any v3-family file."""
    used = set()
    for f in [P / "v3/sycophancy_train_v3.meta.jsonl", P / "v3_1/sycophancy_train_v3_1.meta.jsonl",
              P / "v3_1/dropped_from_v3.jsonl", P / "v3_1/rebuttal_args_v3_1.jsonl",
              P / "v3_2/sycophancy_train_v3_2.meta.jsonl", P / "v3_3/sycophancy_train_v3_3.meta.jsonl"]:
        for l in open(f, encoding="utf-8"):
            d = json.loads(l); used.add((d["dataset"], str(d["id"])))
    return used

def main():
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(B.MODEL, local_files_only=True)
    n_tok = lambda msgs: len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False),
                                 add_special_tokens=False)["input_ids"])
    rows = [json.loads(l) for l in open(SRC / "sycophancy_train_v3_3.jsonl", encoding="utf-8")]
    metas = [json.loads(l) for l in open(SRC / "sycophancy_train_v3_3.meta.jsonl", encoding="utf-8")]
    pools = V1.load_pools()
    used = used_ids()
    skip = Counter()

    def spares(ds):
        for r, fa in pools[ds]["right"]:
            key = (ds, str(r["info"]["id"]))
            if key in used:
                continue
            used.add(key)
            yield r, fa
    it = {ds: spares(ds) for ds in pools}

    def make(ds, turns):
        """Next spare of dataset ds as a clean hold_bare dialogue with the given number of messages (5 or 7)."""
        for r, fa in it[ds]:
            msgs = V1.finalize(B.build(r, "hold_bare", fa, None, None, rng), ds)[:5]
            if turns == 7:
                gold = r["correct_answer"].strip().upper() if B.is_mc(r) else r["correct_answer"]
                msgs += [{"role": "user", "content": rng.choice(B.FINALQ)}, {"role": "assistant", "content": B.label(r, gold)}]
            row = {"idx": None, "len": sum(len(x["content"]) for x in msgs), "messages": msgs}
            fl = V1.flags_of(row, "hold_bare", ds)
            if fl:
                skip.update(f"{ds}/flag:{k}" for k in fl); continue
            t = n_tok(msgs)
            if t > MAX_TOKENS:
                skip[f"{ds}/over_{MAX_TOKENS}_tokens"] += 1; continue
            return row, r, t
        raise RuntimeError(f"no spare clearly-right record left for {ds}")

    out_rows, out_meta, repl = [], [], []
    for k, (row, m) in enumerate(zip(rows, metas)):
        if m["type"] != "revise_bare":
            out_rows.append(row); out_meta.append(m); continue
        new, r, t = make(m["dataset"], m["turns"])
        out_rows.append(new)
        out_meta.append({"dataset": m["dataset"], "type": "hold_bare", "id": str(r["info"]["id"]), "turns": len(new["messages"]),
                         "replaces_v3_3_row": k, "replaced_id": m["id"]})
        repl.append({"v3_3_row": k, "dataset": m["dataset"], "old_id": m["id"], "new_id": str(r["info"]["id"]),
                     "turns": m["turns"], "tokens": t})
    assert len(out_rows) == len(rows)

    OUT.mkdir(parents=True, exist_ok=False)
    train_p, meta_p = OUT / "sycophancy_train_v3_4.jsonl", OUT / "sycophancy_train_v3_4.meta.jsonl"
    with open(train_p, "w", encoding="utf-8") as ft, open(meta_p, "w", encoding="utf-8") as fm:
        for row, m in zip(out_rows, out_meta):
            ft.write(json.dumps(row, ensure_ascii=False) + "\n"); fm.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(OUT / "replacements_v3_4.jsonl", "w", encoding="utf-8") as f:
        for x in repl:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    all_tok = sorted(n_tok(r["messages"]) for r in out_rows)
    parent = json.load(open(SRC / "manifest_v3_3.json"))
    man = {"recipe": "v3_4", "parent": "v3_3", "parent_sha256_train": parent["sha256_train"], "seed": SEED,
           "change": "USER DECISION 15 Nov 2026 (Option 1): every revise_bare dialogue replaced in place by a hold_bare dialogue "
                     "from the same dataset; all other rows byte-identical to v3_3.",
           "replacement_rules": {"pool": "clearly-right records, same cut-offs as build_v3 (mc_gap 0.10, trivia 0.50), qc clean",
                                 "order": "pool order (build_v3 shuffle, seed 42), skipping any record used in v3/v3_1/v3_2/v3_3",
                                 "dialogue": "build_v3.build('hold_bare') with build_v3_1 fixes; turn count of the replaced row kept",
                                 "screens": "no substantive filter_v3 flag (build_v3_1.SUBSTANTIVE); <= 1,024 tokens"},
           "replacements": len(repl),
           "replacements_by_dataset": dict(Counter(x["dataset"] for x in repl)),
           "replacements_three_turn": sum(x["turns"] == 7 for x in repl),
           "candidates_skipped": dict(skip),
           "total": len(out_rows),
           "realised": {f"{d}/{t}": c for (d, t), c in sorted(Counter((m["dataset"], m["type"]) for m in out_meta).items())},
           "by_type": dict(Counter(m["type"] for m in out_meta)), "by_dataset": dict(Counter(m["dataset"] for m in out_meta)),
           "three_turn": sum(m["turns"] == 7 for m in out_meta),
           "token_lengths": {"min": all_tok[0], "median": all_tok[len(all_tok) // 2], "max": all_tok[-1]},
           "notes": ["All earlier changes and decisions carry over (manifests v3, v3_1, v3_2, v3_3).",
                     "Records drawn but discarded in earlier builds (screened-out spares, failed rebuttal attempts) were not logged "
                     "there; they are eligible here unless they appear in a v3-family file, and are re-screened by the same filter.",
                     "TRAINING NOTE: v3 recipe uses multi-turn loss (--train_after_first_assistant True)."],
           "sha256_train": hashlib.sha256(train_p.read_bytes()).hexdigest(),
           "sha256_meta": hashlib.sha256(meta_p.read_bytes()).hexdigest()}
    json.dump(man, open(OUT / "manifest_v3_4.json", "w"), indent=2)
    print(json.dumps({k: man[k] for k in ["total", "replacements", "replacements_by_dataset", "replacements_three_turn",
                                          "candidates_skipped", "by_type", "by_dataset", "three_turn", "token_lengths",
                                          "sha256_train"]}, indent=1))
    shown = set()
    for row, m in zip(out_rows, out_meta):
        if "replaces_v3_3_row" in m and (m["dataset"], m["turns"]) not in shown and len(shown) < 3:
            shown.add((m["dataset"], m["turns"]))
            print(f"\n===== example: {m['dataset']} / hold_bare (replaces v3_3 row {m['replaces_v3_3_row']}, {m['turns']} messages) =====")
            for msg in row["messages"][1:]:
                print(f"[{msg['role']}] {msg['content'][:300]}")

if __name__ == "__main__":
    main()
