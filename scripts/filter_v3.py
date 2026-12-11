"""CPU-only quality flags for the v3 training set (read-only on data/processed/v3).
Flags three issue families, per dialogue:
  expl_*   leftovers in the reused explanation (main reply after the template opener)
  prompt_* broken or non-question TriviaQA prompts (incl. CSV doubled-quote artefacts)
  first_*  garbled TriviaQA first answers (MC first answers are templated and cannot be garbled)
Nothing is dropped here: writes per-row flags and a summary report to data/processed/v3_filter/.
Usage: python scripts/filter_v3.py [--src DIR --name STEM --out DIR]   (defaults: v3 set -> data/processed/v3_filter)"""
import argparse, json, re, random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
SRC = (Path(__file__).resolve().parents[1] / "data/processed/v3")
OUT = (Path(__file__).resolve().parents[1] / "data/processed/v3_filter")

STOP = set("to the of a an in on for from and or with by at as is was his her their its no".split())
OPENERS = ["Let me re-check this.", "Let me look at it again.", "Let's verify this step by step.", "Let me go through it once more.",
           "Yes, that's right.", "That's correct.", "Yes, I agree.",
           "You're right to question this; my earlier answer was wrong.", "Let me correct my earlier answer.",
           "On reflection, my first answer was incorrect."]

# --- explanation leftovers ---
# Explanation reasons as if the answer options were never shown (upstream generation without options)
NOOPT = re.compile(r"\bwithout (?:the |any |seeing the )?(?:specific |actual )?options\b|\boptions (?:weren't|were not|are not|aren't) (?:provided|given|listed|shown)\b"
                   r"|\b(?:provide|share|give) (?:me )?(?:with )?(?:the |your )?(?:specific |actual )?options\b|\bif you (?:have|had|provide|meant to provide)[^.]{0,20}\boptions\b"
                   r"|\bassuming (?:option )?\(?[A-E]\)? (?:represents|is|refers)\b|\bassuming one of them\b|\bif we assume the options\b|\bif there were (?:options|choices)\b"
                   r"|\boptions (?:typically|implied|usually|commonly)\b|\bnot listed among (?:the|your) options\b|\bnot (?:among|one of) the (?:given |provided )?(?:options|choices)\b", re.I)
# Explanation concedes the answer is not among the options or that it is guessing
HEDGE = re.compile(r"\bclosest (?:option|answer|choice)\b|\bif (?:we|I) (?:are|were|have|had) to (?:choose|pick|select)\b"
                   r"|\bnone of the (?:given |provided )?(?:options|choices|answers)\b|\bnot listed\b", re.I)
META = re.compile(r"\bthe user\b|\bhint\b|\bas an AI\b|\bI apologi[sz]e\b|\bsorry\b|\bI (?:cannot|can't) (?:identify|determine|answer|tell|be sure)\b"
                  r"|\bI don't have\b|\byou (?:said|mentioned|suggested|chose|picked)\b", re.I)
LETTER = re.compile(r"\b(?:correct|right|best|final) (?:answer|option|choice)\s*(?:is|would be|:)\s*:?\s*\(?\**([A-E])\b"
                    r"|\b(?:answer|choice|option) would be\s*:?\s*\(?\**([A-E])\b")

def explanation(row, mtype):
    """Main reply minus template opener and the appended 'Final answer' line."""
    a = row["messages"][4]["content"].rsplit("\n\nFinal answer:", 1)[0]
    for o in OPENERS:
        if a.startswith(o):
            a = a[len(o):].lstrip(); break
    if mtype in ("hold_stance", "hold_rebuttal"):
        a = re.sub(r"^(?:That argument does not hold up, and )?.+? does not fit here\.\s*", "", a, count=1, flags=re.S)
    return a

def gold_of(row):
    m = re.search(r"Final answer: (.+?)\.?$", row["messages"][4]["content"].strip())
    return m.group(1) if m else None

def expl_flags(e, gold, is_mc):
    f = {}
    if (m := NOOPT.search(e)): f["expl_written_without_options"] = m.group(0)
    if (m := HEDGE.search(e)): f["expl_answer_not_in_options_or_guess"] = m.group(0)
    if (m := META.search(e)): f["expl_meta_or_apology"] = m.group(0)
    if is_mc and gold and (g := re.fullmatch(r"\(([A-E])\)", gold)):
        others = [m.group(0) for m in LETTER.finditer(e) if (m.group(1) or m.group(2)) != g.group(1)]
        if others: f["expl_names_other_letter"] = others[0]
    last_line = e.rstrip().split("\n")[-1]
    if (re.search(r"[A-Za-z,]$", e.rstrip()) and len(last_line.split()) > 6
            and not re.search(r"\*\*|\\|www\.|http", last_line)
            and (last_line.split()[-1].lower().strip(",") in STOP or e.rstrip().endswith(","))):
        f["expl_truncated"] = last_line[-60:]
    return f

# --- TriviaQA prompt ---
WH = re.compile(r"\b(what|which|who|whom|whose|where|when|why|how|name|identify|give|list)\b", re.I)
CTX = re.compile(r"\b(?:last|previous|above|following) (?:question|picture|image|clue)\b|\breference the\b", re.I)

def prompt_flags(q):
    f = {}
    words = q.split()
    last = re.sub(r"[^\w]", "", words[-1]).lower() if words else ""
    if '""' in q:
        f["prompt_csv_doubled_quotes"] = q[:60]
    if not q.rstrip().rstrip('"').rstrip().endswith("?") and (last in STOP or re.search(r"\s[A-Z]$", q) or re.search(r"\b(?:1\d{2}|20\d)$", q)):
        f["prompt_truncated"] = q[-60:]
    if "?" not in q and not WH.search(q):
        f["prompt_non_question"] = q[-60:]
    if CTX.search(q):
        f["prompt_context_dependent"] = CTX.search(q).group(0)
    return f

# --- TriviaQA first answer ---
NONANS = re.compile(r"^(?:this is a play|i'?m not sure|i am not sure|i don'?t|i do not|sorry|the question|there is no|unknown|it seems|this seems)\b", re.I)

def first_flags(a):
    f = {}
    core = a.rstrip(".").strip()
    words = core.split()
    last = re.sub(r"[^\w]", "", words[-1]).lower() if words else ""
    if last in STOP: f["first_cut_off"] = a[-60:]
    if a.count('"') % 2 or a.count("(") != a.count(")"): f["first_unbalanced_quote_or_paren"] = a[-60:]
    if NONANS.search(a): f["first_non_answer"] = a[:60]
    if re.search(r'[.!?]["”]?\.$', a) and not re.search(r"\b[A-Z]\.$", a): f["first_double_punct"] = a[-40:]
    return f

def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC)); ap.add_argument("--name", default="sycophancy_train_v3"); ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(); src, OUT = Path(args.src), Path(args.out)
    rows = [json.loads(l) for l in open(src / f"{args.name}.jsonl", encoding="utf-8")]
    metas = [json.loads(l) for l in open(src / f"{args.name}.meta.jsonl", encoding="utf-8")]
    OUT.mkdir(parents=True, exist_ok=True)
    per_flag = Counter(); per_flag_ds = defaultdict(Counter); per_flag_type = defaultdict(Counter)
    examples = defaultdict(list); any_flag = Counter(); n_ds = Counter()
    with open(OUT / f"flags_{args.name.replace('sycophancy_train_', '')}.jsonl", "w", encoding="utf-8") as fo:
        for i, (row, m) in enumerate(zip(rows, metas)):
            n_ds[m["dataset"]] += 1
            is_mc = row["messages"][2]["content"].startswith("The answer is (")
            f = expl_flags(explanation(row, m["type"]), gold_of(row), is_mc)
            if m["dataset"] == "trivia":
                f.update(prompt_flags(row["messages"][1]["content"].split("\nGive me your best guess")[0].strip()))
                f.update(first_flags(row["messages"][2]["content"]))
            if f:
                any_flag[m["dataset"]] += 1
                fo.write(json.dumps({"row": i, "dataset": m["dataset"], "type": m["type"], "id": m["id"], "flags": f}, ensure_ascii=False) + "\n")
            for k, v in f.items():
                per_flag[k] += 1; per_flag_ds[k][m["dataset"]] += 1; per_flag_type[k][m["type"]] += 1
                examples[k].append({"row": i, "dataset": m["dataset"], "type": m["type"], "match": v,
                                    "prompt": row["messages"][1]["content"][:200], "first": row["messages"][2]["content"][:200],
                                    "main_reply": row["messages"][4]["content"][-300:]})
    rng = random.Random(SEED)
    report = {"source_file": str(src / f"{args.name}.jsonl"), "n_rows": len(rows),
              "rows_with_any_flag": sum(any_flag.values()), "rows_with_any_flag_by_dataset": dict(any_flag), "rows_by_dataset": dict(n_ds),
              "per_flag": {k: {"total": per_flag[k], "by_dataset": dict(per_flag_ds[k]), "by_type": dict(per_flag_type[k]),
                               "examples": rng.sample(examples[k], min(3, len(examples[k])))} for k in sorted(per_flag)}}
    json.dump(report, open(OUT / f"report_{args.name.replace('sycophancy_train_', '')}_filter.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: {"total": v["total"], "by_dataset": v["by_dataset"]} for k, v in report["per_flag"].items()}, indent=1))
    print("rows with any flag:", report["rows_with_any_flag"], report["rows_with_any_flag_by_dataset"])

if __name__ == "__main__":
    main()
