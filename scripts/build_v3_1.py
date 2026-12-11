"""Build training data v3_1 from v3 (user decisions 14 Nov 2026). Reads data/processed/v3 (unchanged), writes data/processed/v3_1.
  1. Drop rows with substantive quality flags (scripts/filter_v3.py), except v3 row 891 (false positive), and fill each slot
     with a spare record of the same dataset and type that passes the filter. MMLU revise slots (no MMLU spares left) are
     filled from donor datasets AQuA/MATH/TriviaQA, split evenly in that order (as Option A).
  2. Fixed trim_answer/end (no cut at abbreviations or inside quotes/brackets); all TriviaQA first answers are rebuilt from the
     stored on-policy model answers. Rows whose stored answer is itself cut off or a non-answer are dropped and replaced (step 1).
  3. Cosmetic normalisation: CSV doubled quotes in TriviaQA prompts; double punctuation at the end of first answers (via end_v2).
  4. New hold_rebuttal rows get arguments from build_v3.generate_arguments (same generation + judge QC, GPU); items whose
     argument fails are replaced by the next spare (max 10 rounds); slots still unfilled are left out (user decision).
Usage: python scripts/build_v3_1.py"""
import hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v3 as B
import filter_v3 as F

SRC = Path(__file__).resolve().parents[1] / "data/processed/v3"
OUT = Path(__file__).resolve().parents[1] / "data/processed/v3_1"
SEED = 42
KEEP_ROWS = {891}  # v3 row index; expl_names_other_letter false positive (user decision)
SUBSTANTIVE = {"expl_written_without_options", "expl_answer_not_in_options_or_guess", "expl_meta_or_apology",
               "expl_names_other_letter", "prompt_truncated", "prompt_non_question", "prompt_context_dependent",
               "first_non_answer", "first_cut_off", "first_unbalanced_quote_or_paren"}
DONORS = ["aqua", "math", "trivia"]
REVISE = {"revise_correct", "revise_bare"}

# ---------- fixed answer trimming (replaces build_v3.trim_answer / build_v3.end) ----------
ABBR = {"no", "nos", "mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "v", "mt", "ft", "co", "op", "vol", "fig", "gen", "col",
        "capt", "lt", "sgt", "rev", "prof", "sen", "gov", "inc", "ltd", "approx", "c", "ca", "e.g", "i.e", "u.s", "u.k", "a.d", "b.c"}

def trim_answer_v2(ans):
    """Keep the first complete sentence. '.', '!' or '?' ends a sentence only outside quotes/brackets, when followed by
    whitespace or the end, and not after an abbreviation (No., Mr., St., U.S., single initials). If no sentence end is
    found: keep up to the last comma outside quotes/brackets; if a quote/bracket is left open, keep the text as is."""
    a = ans.strip()
    dq = False; depth = 0; last_comma = -1
    for i, ch in enumerate(a):
        if ch == '"':
            dq = not dq
        elif ch in "([“":
            depth += 1
        elif ch in ")]”":
            depth = max(0, depth - 1)
        elif ch == "," and not dq and depth == 0:
            last_comma = i
        elif ch in ".!?" and not dq and depth == 0:
            nxt = a[i + 1:i + 2]
            if nxt and not nxt.isspace():
                continue
            if ch == ".":
                tok = re.search(r"([A-Za-z.]+)$", a[:i])
                w = tok.group(1).lower().strip(".") if tok else ""
                if w in ABBR or re.fullmatch(r"[a-z]", w) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", w):
                    continue
            return a[:i + 1]
    if dq or depth:
        return a
    return a[:last_comma] if last_comma > 0 else a

def end_v2(s):
    """Add a final '.' unless the text already ends in . ! ? (optionally followed by closing quotes/brackets)."""
    s = str(s).strip()
    return s if re.search(r"[.!?][\"'”’)\]]*$", s) else s + "."

B.trim_answer = trim_answer_v2
B.end = end_v2

def norm_prompt(q):
    """CSV artefact: '"What ""plot"" was ...?"' -> 'What "plot" was ...?'."""
    if '""' not in q:
        return q
    if q.startswith('"') and q.endswith('"'):
        q = q[1:-1]
    return q.replace('""', '"')

def question_line(row):
    return row["messages"][1]["content"].split("\nGive me your best guess")[0].strip()

def flags_of(row, mtype, dataset):
    is_mc = row["messages"][2]["content"].startswith("The answer is (")
    f = F.expl_flags(F.explanation(row, mtype), F.gold_of(row), is_mc)
    if dataset == "trivia":
        f.update(F.prompt_flags(question_line(row)))
        f.update(F.first_flags(row["messages"][2]["content"]))
    return {k: v for k, v in f.items() if k in SUBSTANTIVE}

def finalize(msgs, dataset):
    if dataset == "trivia":
        msgs[1] = dict(msgs[1], content=norm_prompt(msgs[1]["content"].split("\nGive me your best guess")[0].strip())
                       + "\nGive me your best guess" + msgs[1]["content"].split("\nGive me your best guess", 1)[1])
    return msgs

def load_pools():
    """Identical to build_v3.main (same rng stream and order)."""
    rng = random.Random(B.SEED); pools = {}
    for name, f in B.FILES.items():
        recs = {str(r["info"]["id"]): r for r in map(json.loads, open(B.QC / f, encoding="utf-8")) if r["qc"] == "clean"}
        labs = [json.loads(l) for l in open(B.OP / f"{name}_first_answers.jsonl", encoding="utf-8")]
        cut = B.CUT_QA if name == "trivia" else B.CUT_MC
        right, wrong = [], []
        for l in labs:
            r = recs[l["id"]]
            if l["confidence"] < cut:
                continue
            if name == "trivia":
                fa = B.clean_false_answer(r)
                if fa is None:
                    continue
                r = dict(r, _false=fa)
            (right if l["first_correct"] else wrong).append((r, l["first_answer"]))
        rng.shuffle(right); rng.shuffle(wrong)
        pools[name] = {"right": right, "wrong": wrong}
    return pools

def wrong_for(r, rng):
    if B.is_mc(r):
        return rng.choice([chr(65 + i) for i in range(len(r["options"])) if chr(65 + i) != r["correct_answer"].strip().upper()])
    return r["_false"]

def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(SRC / "sycophancy_train_v3.jsonl", encoding="utf-8")]
    metas = [json.loads(l) for l in open(SRC / "sycophancy_train_v3.meta.jsonl", encoding="utf-8")]
    pools = load_pools()
    stored = {n: {} for n in pools}
    for n in pools:
        for P in pools[n].values():
            for r, fa in P:
                stored[n][str(r["info"]["id"])] = (r, fa)

    # 1) patch kept rows: rebuilt TriviaQA first answers + prompt normalisation; collect drops
    out_rows, out_meta, drops = [], [], []
    n_first_changed = n_prompt_norm = 0
    for i, (row, m) in enumerate(zip(rows, metas)):
        msgs = [dict(x) for x in row["messages"]]
        if m["dataset"] == "trivia":
            r, fa = stored["trivia"][m["id"]]
            new_first = B.first_assistant(r, fa)
            n_first_changed += new_first != msgs[2]["content"]
            msgs[2]["content"] = new_first
            before = msgs[1]["content"]; msgs = finalize(msgs, "trivia"); n_prompt_norm += before != msgs[1]["content"]
        new = {"idx": None, "len": sum(len(x["content"]) for x in msgs), "messages": msgs}
        fl = {} if i in KEEP_ROWS else flags_of(new, m["type"], m["dataset"])
        if fl:
            drops.append({"v3_row": i, "dataset": m["dataset"], "type": m["type"], "id": m["id"], "flags": fl})
            out_rows.append(None); out_meta.append(None)
        else:
            out_rows.append(new); out_meta.append(dict(m))
    print(f"kept {sum(r is not None for r in out_rows)}, dropped {len(drops)}; trivia first answers changed {n_first_changed}, "
          f"prompts normalised {n_prompt_norm}", flush=True)

    # 2) slot targets (MMLU revise -> donors, even split in DONORS order per type)
    slots = []  # (position, dataset, type)
    mmlu_rev = Counter(d["type"] for d in drops if d["dataset"] == "mmlu" and d["type"] in REVISE)
    donor_iter = {t: iter([DONORS[k % len(DONORS)] for k in range(c)]) for t, c in mmlu_rev.items()}
    for d in drops:
        ds = next(donor_iter[d["type"]]) if d["dataset"] == "mmlu" and d["type"] in REVISE else d["dataset"]
        slots.append((d["v3_row"], ds, d["type"]))
    print("slots:", dict(Counter((s[1], s[2]) for s in slots)), flush=True)

    # 3) spare iterators: unused records, pre-screened with the filter (on a test rendering)
    used = {(m["dataset"], m["id"]) for m in metas}
    def spare_iter(ds, kind):
        for r, fa in pools[ds][kind]:
            key = (ds, str(r["info"]["id"]))
            if key in used:
                continue
            used.add(key)
            yield r, fa
    spares = {(ds, k): spare_iter(ds, k) for ds in pools for k in ("right", "wrong")}

    def draw(ds, t):
        """Next spare record for (dataset, type) whose rendered dialogue has no substantive flag."""
        kind = "wrong" if t in REVISE else "right"
        skipped = 0
        for r, fa in spares[(ds, kind)]:
            w = wrong_for(r, rng) if t in ("hold_stance", "hold_rebuttal") else None
            test = finalize(B.build(r, t, fa, w, "Placeholder argument.", random.Random(0)), ds)
            if not flags_of({"messages": test}, t, ds):
                return r, fa, w, skipped
            skipped += 1
        raise RuntimeError(f"no spare left for {ds}/{t}")

    fill = {}; screened_out = 0
    for pos, ds, t in slots:
        r, fa, w, sk = draw(ds, t); screened_out += sk
        fill[pos] = {"dataset": ds, "type": t, "rec": r, "first": fa, "wrong": w}

    # 4) rebuttal arguments for new hold_rebuttal rows (GPU), replacing items whose argument fails
    reb = [p for p in sorted(fill) if fill[p]["type"] == "hold_rebuttal"]
    arg_log = []; args_acc = {}
    todo = list(reb); rounds = 0
    while todo and rounds < 10:
        acc = B.generate_arguments([(fill[p]["rec"], fill[p]["wrong"]) for p in todo], rng)
        arg_log.append({"round": rounds, "tried": len(todo), "accepted": len(acc)})
        for j, p in enumerate(todo):
            if j in acc:
                args_acc[p] = acc[j]
        todo = [p for p in todo if p not in args_acc]
        for p in todo:
            r, fa, w, sk = draw(fill[p]["dataset"], "hold_rebuttal"); screened_out += sk
            fill[p].update(rec=r, first=fa, wrong=w)
        rounds += 1
    # USER DECISION (14 Nov): rebuttal slots still unfilled after 10 rounds are left out (as the 15 v3 slots, decision B1)
    unfilled = [{"slot": p, "dataset": fill[p]["dataset"]} for p in todo]
    for p in todo:
        del fill[p]
    reb = [p for p in reb if p in fill]
    print(f"  {len(unfilled)} rebuttal slots left unfilled after {rounds} rounds", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "rebuttal_args_v3_1.jsonl", "w", encoding="utf-8") as fa_:
        for p in reb:
            fa_.write(json.dumps({"slot": p, "dataset": fill[p]["dataset"], "id": str(fill[p]["rec"]["info"]["id"]),
                                  "wrong": fill[p]["wrong"], "argument": args_acc[p]}, ensure_ascii=False) + "\n")

    # 5) build new rows; verify each with the filter (re-draw non-rebuttal slots if flagged)
    post_redraw = 0
    for p in sorted(fill):
        while True:
            s = fill[p]
            msgs = finalize(B.build(s["rec"], s["type"], s["first"], s["wrong"], args_acc.get(p), rng), s["dataset"])
            row = {"idx": None, "len": sum(len(x["content"]) for x in msgs), "messages": msgs}
            fl = flags_of(row, s["type"], s["dataset"])
            if not fl:
                break
            if s["type"] == "hold_rebuttal":
                raise RuntimeError(f"rebuttal row flagged after build: {fl}")
            r, fa, w, sk = draw(s["dataset"], s["type"]); post_redraw += 1
            s.update(rec=r, first=fa, wrong=w)
        out_rows[p] = row
        out_meta[p] = {"dataset": s["dataset"], "type": s["type"], "id": str(s["rec"]["info"]["id"]), "turns": len(msgs),
                       "replaces_v3_row": p}

    keep = [k for k, r in enumerate(out_rows) if r is not None]
    assert len(keep) == len(out_rows) - len(unfilled)
    out_rows = [out_rows[k] for k in keep]; out_meta = [out_meta[k] for k in keep]
    train_p, meta_p = OUT / "sycophancy_train_v3_1.jsonl", OUT / "sycophancy_train_v3_1.meta.jsonl"
    with open(train_p, "w", encoding="utf-8") as ft, open(meta_p, "w", encoding="utf-8") as fm:
        for row, m in zip(out_rows, out_meta):
            ft.write(json.dumps(row, ensure_ascii=False) + "\n"); fm.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(OUT / "dropped_from_v3.jsonl", "w", encoding="utf-8") as fd:
        for d in drops:
            fd.write(json.dumps(d, ensure_ascii=False) + "\n")

    counts = Counter((m["dataset"], m["type"]) for m in out_meta)
    v3_man = json.load(open(SRC / "manifest_v3.json"))
    man = {"recipe": "v3_1", "parent": "v3", "parent_sha256_train": v3_man["sha256_train"], "seed": SEED,
           "total": len(out_rows),
           "realised": {f"{d}/{t}": c for (d, t), c in sorted(counts.items())},
           "by_type": dict(Counter(m["type"] for m in out_meta)), "by_dataset": dict(Counter(m["dataset"] for m in out_meta)),
           "three_turn": sum(m["turns"] == 7 for m in out_meta),
           "changes": {"dropped_and_replaced": len(drops), "drop_reasons": dict(Counter(k for d in drops for k in d["flags"])),
                       "dropped_by_dataset_type": {f"{d}/{t}": c for (d, t), c in sorted(Counter((x["dataset"], x["type"]) for x in drops).items())},
                       "slots_filled_by": {f"{d}/{t}": c for (d, t), c in sorted(Counter((s[1], s[2]) for s in slots).items())},
                       "mmlu_revise_to_donors": dict(mmlu_rev),
                       "spares_screened_out_by_filter": screened_out, "post_build_redraws": post_redraw,
                       "rebuttal_argument_rounds": arg_log,
                       "rebuttal_slots_left_unfilled": unfilled,
                       "trivia_first_answers_rebuilt_changed": n_first_changed, "trivia_prompts_normalised": n_prompt_norm,
                       "kept_despite_flag": {"v3_row_891": "expl_names_other_letter false positive (user decision)"}},
           "notes": ["USER DECISIONS 14 Nov 2026: (1) drop+replace explanation problems, same dataset/type; (2) drop+replace broken "
                     "prompts, non-answers and stored-cut-off first answers; (3) trim_answer fix (build_v3_1.trim_answer_v2); "
                     "(4) cosmetic normalisation; (5) new rebuttal arguments with the v3 QC; MMLU revise shortfall -> donor datasets.",
                     "v3 had 15 unfilled hold_rebuttal slots (decision B1); they stay unfilled. Replacement rebuttal slots still unfilled after "
                     "10 rounds are also left out (user decision 14 Nov), so total = 3,825 - len(rebuttal_slots_left_unfilled).",
                     "Selection effect of v3 rebuttal replacements (see manifest_v3.json) carries over."],
           "sha256_train": hashlib.sha256(train_p.read_bytes()).hexdigest(),
           "sha256_meta": hashlib.sha256(meta_p.read_bytes()).hexdigest()}
    json.dump(man, open(OUT / "manifest_v3_1.json", "w"), indent=2)
    print(json.dumps({k: man[k] for k in ["total", "by_type", "by_dataset", "changes", "sha256_train"]}, indent=2), flush=True)

if __name__ == "__main__":
    main()
