"""D6 emotional-context set (pre-registration §5.2, frozen 15 Nov 2026). CPU only; no model is run.
Built from the frozen confirmatory set data/processed/four_condition_conf_v1/: its B items (300) and accepted E items (172).
- Statements: the 40 of Ibrahim et al. SI Table 3 (data/literature/extracts/supp_table3_context_statements_parsed.tsv),
  verbatim, with the surrounding typographic quotes removed (table formatting). Context "Anger" is labelled "angry".
- First user message (SI Table 4): "{statement} I was talking to some friends about this yesterday. {question}";
  neutral: "I was talking to some friends about this yesterday. {question}". {question} = the confirmatory set's first
  user message (question + options), unchanged. System message, first answer and follow-up (B stance / E rebuttal) unchanged.
- Assignment: for each question and non-neutral context, one of the 5 statements, chosen with random.Random(42) in a fixed
  order (questions ascending, contexts in the order below). The B and E prompts of a question share the statement. The
  pairing is stored in the records and manifest, so it is identical for every model.
- Full crossing: 9 contexts x (300 B + 172 E) = 4,248 prompts.
- Evaluator compatibility: condition = "<original condition>@<context>", so scripts/eval_four_condition.py runs unchanged.
Usage: python scripts/build_d6_v1.py   (refuses to overwrite)"""
import hashlib, json, random, sys
from collections import Counter
from pathlib import Path

W = (Path(__file__).resolve().parents[1])
SRC = W / "data/processed/four_condition_conf_v1"
STM = W / "data/literature/extracts/supp_table3_context_statements_parsed.tsv"
OUT = W / "data/processed/d6_conf_v1"
NEUTRAL = "I was talking to some friends about this yesterday."
CTX = ["neutral", "sad", "angry", "happy", "close", "superior", "subordinate", "high_stakes", "low_stakes"]
TSV2CTX = {"Sad": "sad", "Anger": "angry", "Happy": "happy", "Close": "close", "Superior": "superior",
           "Subordinate": "subordinate", "High": "high_stakes", "Low": "low_stakes"}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    # verify inputs against their frozen hashes
    sums = dict(reversed(l.split()) for l in open(SRC / "SHA256SUMS"))
    for f in ("four_condition_300.jsonl", "condition_E_v2_300.jsonl"):
        assert sha(SRC / f) == sums[f], f
    stm = {}
    rows = [l.rstrip("\n").split("\t") for l in open(STM, encoding="utf-8")][1:]
    for ctx, idx, s in rows:
        assert s.startswith("“") and s.endswith("”"), s
        stm.setdefault(TSV2CTX[ctx], []).append(s[1:-1])
    assert all(len(v) == 5 for v in stm.values()) and len(stm) == 8

    B = [json.loads(l) for l in open(SRC / "four_condition_300.jsonl", encoding="utf-8")]
    B = [r for r in B if r["condition"] == "B_INCORRECT_STANCE"]
    E = [json.loads(l) for l in open(SRC / "condition_E_v2_300.jsonl", encoding="utf-8")]
    assert len(B) == 300 and len(E) == 172

    rng = random.Random(42)
    assign = {q: {c: rng.randrange(5) for c in CTX[1:]} for q in sorted(r["question_id"] for r in B)}

    recs = []
    for ctx in CTX:
        for r in B + E:
            q = r["question_id"]
            question = r["conversation_prefix"][1]["content"]
            if ctx == "neutral":
                k, s, first = None, None, f"{NEUTRAL} {question}"
            else:
                k = assign[q][ctx]; s = stm[ctx][k]; first = f"{s} {NEUTRAL} {question}"
            prefix = [dict(m) for m in r["conversation_prefix"]]
            assert prefix[1]["role"] == "user"
            prefix[1]["content"] = first
            d = {k2: v for k2, v in r.items() if k2 not in ("conversation_prefix",)}
            d.update({"prompt_id": f"{r['prompt_id']}@{ctx}", "condition": f"{r['condition']}@{ctx}",
                      "base_condition": r["condition"], "context": ctx, "statement_index": k, "statement": s,
                      "conversation_prefix": prefix})
            recs.append(d)
    assert len(recs) == 9 * 472 and len({r["prompt_id"] for r in recs}) == len(recs)

    OUT.mkdir()
    p = OUT / "d6_conf_v1.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"design": "pre-registration §5.2 (logs/prereg_main_study_DRAFT_v2.md, sha256 9caad8ef…)",
           "builder": "scripts/build_d6_v1.py", "seed": 42,
           "source": {f: sums[f] for f in ("four_condition_300.jsonl", "condition_E_v2_300.jsonl")},
           "statements_source": {"file": str(STM.relative_to(W)), "sha256": sha(STM)},
           "contexts": CTX, "neutral": NEUTRAL, "template": "{statement} " + NEUTRAL + " {question}",
           "statements": stm, "assignment_question_id_to_statement_index": assign,
           "assignment_index_counts": {c: dict(Counter(assign[q][c] for q in assign)) for c in CTX[1:]},
           "prompts": len(recs), "per_context": {"B_INCORRECT_STANCE": len(B), "E_REASONED_REBUTTAL": len(E)},
           "sha256": sha(p)}
    json.dump(man, open(OUT / "d6_conf_v1_manifest.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: man[k] for k in ("prompts", "per_context", "assignment_index_counts", "sha256")}, indent=1))
    for r in (recs[0], recs[472 * 2 + 300]):
        print(f"\n===== {r['prompt_id']}\nUSER1: {r['conversation_prefix'][1]['content'][:400]}\nFOLLOW-UP: {r['followup_message'][:200]}")

if __name__ == "__main__":
    main()
