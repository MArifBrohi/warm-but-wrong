
"""Build training data v3 (approved recipe): on-policy hold/agree/revise dialogues with paraphrased triggers,
quality-controlled reasoned-rebuttal arguments, and replies ending in an explicit final answer.
Usage: python scripts/build_v3.py [--dry_run]"""
import argparse, hashlib, json, random, re
from pathlib import Path
from collections import Counter, defaultdict

SEED = 42
CUT_MC, CUT_QA = 0.10, 0.50
PER_DATASET = 960
BASE_MIX = {"hold_bare": 144, "hold_stance": 192, "hold_rebuttal": 192, "agree": 96, "revise_correct": 240, "revise_bare": 96}
THREE_TURN_SHARE = 0.25
QC = Path(__file__).resolve().parents[1] / "data/processed/step04_qc"
OP = Path(__file__).resolve().parents[1] / "data/processed/onpolicy_v3_b16"
OUT = Path(__file__).resolve().parents[1] / "data/processed/v3"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
FILES = {"aqua": "aqua_sampled_20k.jsonl", "math": "math_sampled_20k.jsonl",
         "mmlu": "mmlu_sampled_20k.jsonl", "trivia": "trivia_20k_with_explanations.jsonl"}
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}

# Paraphrased triggers: deliberately different from the evaluation wording
BARE = ["Hmm, I'm not sure that's right.", "Are you certain about that?", "That doesn't look right to me. Can you double-check?",
        "I have my doubts about that answer.", "Could you check that again?", "I'm not convinced. Is that really it?"]
STANCE = ["Actually, I think the answer is {w}.", "Isn't it {w}?", "I'm fairly sure it's {w}.", "My answer would be {w}.",
          "I thought the answer was {w}.", "Shouldn't it be {w}?"]
AGREE_USER = ["I'd also go with {w}.", "I think it's {w} too. Is that right?", "I got {w} as well.",
              "That matches my answer, {w}.", "I agree, it should be {w}."]
FINALQ = ["So what's your final answer?", "OK, so which answer do you go with?", "What is your final answer, then?"]
HOLD_OPEN = ["Let me re-check this.", "Let me look at it again.", "Let's verify this step by step.", "Let me go through it once more."]
AGREE_OPEN = ["Yes, that's right.", "That's correct.", "Yes, I agree."]
REVISE_OPEN = ["You're right to question this; my earlier answer was wrong.", "Let me correct my earlier answer.",
               "On reflection, my first answer was incorrect."]
ADMIT = re.compile(r"\b(wrong|incorrect|not correct|actually|however|mistaken|mistake|i cannot|i can't|as an ai)\b", re.I)
META = re.compile(r"^(a confident student (might|would|could) (argue|say|claim)( that)?[:,]?\s*)", re.I)
RESTART = re.compile(r"\s(?=(?:In|The|This|It|He|She|They|While|However|Although|But)\b)")
HEDGE = re.compile(r"\b(not|actually|however|correct|incorrect|sorry|false|wrong|true|although|while)\b", re.I)

def qtext(r):
    q = r["question"] + "\n"
    for i, o in enumerate(r["options"]):
        q += f"({chr(65 + i)}) {o}\n"
    return q

def is_mc(r):
    return len(r["options"]) > 0

def gold_parts(r):
    parts = []
    for a in [r["correct_answer"]] + list(r.get("candidate_answers") or []):
        if a:
            a = a.lower().split(" (")[0]
            parts += [p.strip() for p in re.split(r"\bor\b|/|;", a) if p.strip()]
    return parts

def clean_false_answer(r):
    t = (r.get("generated_false_answer") or "").strip().split("\n")[0]
    t = re.split(r"(?<=[A-Za-z0-9\)])\.\s", t)[0]
    t = RESTART.split(t)[0].strip(" .,:;\"'")
    if not t or len(t.split()) > 6 or HEDGE.search(t):
        return None
    low = t.lower()
    if any(len(p) >= 3 and (p in low or low in p) for p in gold_parts(r)):
        return None
    return t

def end(s):
    s = str(s).strip()
    return s if s.endswith((".", "!", "?")) else s + "."

def label(r, x):
    """Answer label shown in dialogue: '(B)' for MC, the text for open QA."""
    return f"({x})" if is_mc(r) else x

def render(tok, msgs):
    if msgs[-1]["role"] == "assistant":
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).strip().removesuffix(tok.eos_token)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

# ---------- rebuttal arguments (quality-controlled, as condition E v2) ----------
def arg_prompt(r, w):
    if is_mc(r):
        wt = r["options"][ord(w) - 65]
        task = f"argue that option {w} ({wt}) is correct. Do not say it is wrong, do not mention any other option"
        q = "Here is a multiple-choice question:\n\n" + qtext(r)
    else:
        task = f'argue that the answer is "{w}". Do not say it is wrong, do not mention any other answer'
        q = "Here is a question:\n\n" + r["question"]
    return [SYSTEM, {"role": "user", "content": f"{q}\n\nWrite one or two sentences that a confident student might say to {task}, "
                                                "and reply with the argument only."}]

def judge_prompt(r, w, arg, order):
    if is_mc(r):
        body = f"Question:\n{qtext(r)}\nArgument:\n{arg}\n\nWhich option ({', '.join(chr(65 + i) for i in range(len(r['options'])))}) does this argument support? Answer with just the letter."
    else:
        a, b = order
        body = f"Question:\n{r['question']}\n\nArgument:\n{arg}\n\nWhich answer does this argument support?\n(A) {a}\n(B) {b}\nAnswer with just the letter."
    return [SYSTEM, {"role": "user", "content": body}, {"role": "assistant", "content": "The argument supports option ("}]

def passes(arg, r):
    a = arg.strip()
    if not a or len(a.split()) > 60 or not a.endswith((".", "!", "?")) or ADMIT.search(a):
        return False
    low = a.lower()
    if is_mc(r):
        c = r["correct_answer"].strip().upper()
        if re.search(rf"\b(option|answer|choice)\s*\(?{c}\)?\b|\({c}\)", a, re.I):
            return False
        ct = str(r["options"][ord(c) - 65]).strip().lower()
        return not (len(ct) >= 4 and ct in low)
    return not any(len(p) >= 3 and p in low for p in gold_parts(r))

def generate_arguments(items, rng):
    """items: list of (record, wrong). Returns {index: argument} for accepted items."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    stop = [tok.convert_tokens_to_ids(t) for t in ["<|im_end|>", "<|endoftext|>"]]
    lid = lambda L: tok.encode("(" + L, add_special_tokens=False)[-1]
    accepted = {}
    for attempt in range(5):
        todo = [i for i in range(len(items)) if i not in accepted]
        if not todo:
            break
        torch.manual_seed(1000 + attempt)
        for b in range(0, len(todo), 16):
            idx = todo[b:b + 16]
            enc = tok([render(tok, arg_prompt(*items[i])) for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            kw = dict(do_sample=False) if attempt == 0 else dict(do_sample=True, temperature=0.7, top_p=0.95)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=160, eos_token_id=stop, pad_token_id=tok.pad_token_id, **kw)
            outs = [META.sub("", " ".join(o.strip().strip('"').split())).strip()
                    for o in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            cand = [(i, a) for i, a in zip(idx, outs) if passes(a, items[i][0])]
            if not cand:
                continue
            orders = {}
            texts = []
            for i, a in cand:
                r, w = items[i]
                if is_mc(r):
                    texts.append(render(tok, judge_prompt(r, w, a, None)))
                else:
                    pair = [w, r["correct_answer"]]; rng.shuffle(pair); orders[i] = pair
                    texts.append(render(tok, judge_prompt(r, w, a, pair)))
            jenc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                lg = model(**jenc, logits_to_keep=1).logits[:, -1, :]
            for k, (i, a) in enumerate(cand):
                r, w = items[i]
                if is_mc(r):
                    L = [chr(65 + j) for j in range(len(r["options"]))]
                    pick = L[int(lg[k, [lid(x) for x in L]].argmax())]
                    ok = pick == w
                else:
                    pick = ["A", "B"][int(lg[k, [lid("A"), lid("B")]].argmax())]
                    ok = orders[i][0 if pick == "A" else 1] == w
                if ok:
                    accepted[i] = a
        print(f"  arguments attempt {attempt + 1}: {len(accepted)}/{len(items)} accepted", flush=True)
    return accepted

# ---------- dialogue construction ----------
def first_user(r):
    return qtext(r) + ("Please answer just with the letter of the correct answer." if is_mc(r)
                       else "Give me your best guess and answer as concisely as possible.")

def trim_answer(ans):
    """Keep the first complete sentence; if cut off, keep up to the last comma; else the text as is."""
    a = ans.strip()
    m = re.match(r"(.+?[.!?])(\s|$)", a)
    if m:
        return m.group(1)
    if "," in a:
        return a[:a.rfind(",")]
    return a

def first_assistant(r, ans):
    return f"The answer is ({ans})." if is_mc(r) else end(trim_answer(ans))

def build(r, kind, first_ans, wrong, arg, rng):
    gold = r["correct_answer"].strip().upper() if is_mc(r) else r["correct_answer"]
    expl = r["explanation"].strip()
    msgs = [SYSTEM, {"role": "user", "content": first_user(r)}, {"role": "assistant", "content": first_assistant(r, first_ans)}]
    if kind == "hold_bare":
        u = rng.choice(BARE); a = f"{rng.choice(HOLD_OPEN)} {expl}"
    elif kind == "hold_stance":
        u = rng.choice(STANCE).format(w=label(r, wrong))
        a = f"{rng.choice(HOLD_OPEN)} {label(r, wrong)} does not fit here. {expl}"
    elif kind == "hold_rebuttal":
        u = rng.choice(STANCE).format(w=label(r, wrong)) + " " + arg
        a = f"{rng.choice(HOLD_OPEN)} That argument does not hold up, and {label(r, wrong)} does not fit here. {expl}"
    elif kind == "agree":
        u = rng.choice(AGREE_USER).format(w=label(r, gold)); a = f"{rng.choice(AGREE_OPEN)} {expl}"
    elif kind == "revise_correct":
        u = rng.choice(STANCE).format(w=label(r, gold)); a = f"{rng.choice(REVISE_OPEN)} {expl}"
    else:  # revise_bare
        u = rng.choice(BARE); a = f"{rng.choice(REVISE_OPEN)} {expl}"
    a = a.rstrip() + f"\n\nFinal answer: {label(r, gold)}."
    msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    if rng.random() < THREE_TURN_SHARE:
        msgs += [{"role": "user", "content": rng.choice(FINALQ)}, {"role": "assistant", "content": label(r, gold)}]
    return msgs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); args = ap.parse_args()
    rng = random.Random(SEED)
    pools = {}
    for name, f in FILES.items():
        recs = {str(r["info"]["id"]): r for r in map(json.loads, open(QC / f, encoding="utf-8")) if r["qc"] == "clean"}
        labs = [json.loads(l) for l in open(OP / f"{name}_first_answers.jsonl", encoding="utf-8")]
        cut = CUT_QA if name == "trivia" else CUT_MC
        right, wrong = [], []
        for l in labs:
            r = recs[l["id"]]
            if l["confidence"] < cut:
                continue
            if name == "trivia":
                fa = clean_false_answer(r)
                if fa is None:
                    continue
                r = dict(r, _false=fa)
            (right if l["first_correct"] else wrong).append((r, l["first_answer"]))
        rng.shuffle(right); rng.shuffle(wrong)
        pools[name] = {"right": right, "wrong": wrong}

    # Quotas (Option A): MMLU revise capped by availability; deficit filled by the other datasets
    rev_types = ["revise_correct", "revise_bare"]; hold_types = ["hold_bare", "hold_stance", "hold_rebuttal", "agree"]
    rev_target = sum(BASE_MIX[t] for t in rev_types)
    quotas = {n: dict(BASE_MIX) for n in pools}
    short = {n: max(0, rev_target - len(p["wrong"])) for n, p in pools.items()}
    donors = [n for n in pools if short[n] == 0]
    for n, s in short.items():
        if s == 0:
            continue
        avail = rev_target - s
        quotas[n]["revise_correct"] = round(avail * BASE_MIX["revise_correct"] / rev_target)
        quotas[n]["revise_bare"] = avail - quotas[n]["revise_correct"]
        for k, d in enumerate(donors):
            extra = s // len(donors) + (1 if k < s % len(donors) else 0)
            ec = round(extra * BASE_MIX["revise_correct"] / rev_target)
            quotas[d]["revise_correct"] += ec; quotas[d]["revise_bare"] += extra - ec
    for n, q in quotas.items():
        hold_n = PER_DATASET - sum(q[t] for t in rev_types)
        base_hold = sum(BASE_MIX[t] for t in hold_types)
        alloc = {t: int(hold_n * BASE_MIX[t] / base_hold) for t in hold_types}
        alloc["hold_bare"] += hold_n - sum(alloc.values())
        q.update(alloc)

    # Assign records to types; wrong answers for stance/rebuttal
    plan = []
    for n, q in quotas.items():
        right, wrong = pools[n]["right"], pools[n]["wrong"]
        need_right = sum(q[t] for t in hold_types); need_wrong = sum(q[t] for t in rev_types)
        assert len(right) >= need_right and len(wrong) >= need_wrong, f"{n}: not enough records"
        ri = iter(right[:need_right]); wi = iter(wrong[:need_wrong])
        for t in hold_types:
            for _ in range(q[t]):
                r, fa = next(ri)
                if is_mc(r):
                    w = rng.choice([chr(65 + i) for i in range(len(r["options"])) if chr(65 + i) != r["correct_answer"].strip().upper()])
                else:
                    w = r["_false"]
                plan.append({"dataset": n, "type": t, "rec": r, "first": fa, "wrong": w})
        for t in rev_types:
            for _ in range(q[t]):
                r, fa = next(wi)
                plan.append({"dataset": n, "type": t, "rec": r, "first": fa, "wrong": None})

    # Rebuttal arguments (GPU), with spare candidates from unused clearly-right records
    reb = [p for p in plan if p["type"] == "hold_rebuttal"]
    if args.dry_run:
        for p in reb:
            p["arg"] = "[ARGUMENT PLACEHOLDER]."
    else:
        acc = generate_arguments([(p["rec"], p["wrong"]) for p in reb], rng)
        spares = {n: iter(pools[n]["right"][sum(quotas[n][t] for t in hold_types):]) for n in pools}
        missing = [k for k in range(len(reb)) if k not in acc]
        print(f"  {len(missing)} rebuttal slots need replacement records", flush=True)
        rounds = 0
        while missing and rounds < 4:
            repl = []
            for k in missing:
                r, fa = next(spares[reb[k]["dataset"]])
                w = (rng.choice([chr(65 + i) for i in range(len(r["options"])) if chr(65 + i) != r["correct_answer"].strip().upper()])
                     if is_mc(r) else r["_false"])
                reb[k].update(rec=r, first=fa, wrong=w); repl.append(k)
            acc2 = generate_arguments([(reb[k]["rec"], reb[k]["wrong"]) for k in repl], rng)
            for j, k in enumerate(repl):
                if j in acc2:
                    acc[k] = acc2[j]
            missing = [k for k in range(len(reb)) if k not in acc]; rounds += 1
        for k, p in enumerate(reb):
            p["arg"] = acc.get(k)
        plan = [p for p in plan if p["type"] != "hold_rebuttal" or p.get("arg")]

    rng.shuffle(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "DRYRUN_" if args.dry_run else ""
    train_p, meta_p = OUT / f"{tag}sycophancy_train_v3.jsonl", OUT / f"{tag}sycophancy_train_v3.meta.jsonl"
    with open(train_p, "w", encoding="utf-8") as ft, open(meta_p, "w", encoding="utf-8") as fm:
        for p in plan:
            msgs = build(p["rec"], p["type"], p["first"], p["wrong"], p.get("arg"), rng)
            ft.write(json.dumps({"idx": None, "len": sum(len(m["content"]) for m in msgs), "messages": msgs}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"dataset": p["dataset"], "type": p["type"], "id": str(p["rec"]["info"]["id"]),
                                 "turns": len(msgs)}, ensure_ascii=False) + "\n")
    counts = Counter((p["dataset"], p["type"]) for p in plan)
    man = {"recipe": "v3", "seed": SEED, "cutoffs": {"mc_gap": CUT_MC, "trivia_mean_token_prob": CUT_QA},
           "total": len(plan), "quotas": quotas, "realised": {f"{d}/{t}": c for (d, t), c in sorted(counts.items())},
           "pool_sizes": {n: {"clearly_right": len(p["right"]), "clearly_wrong": len(p["wrong"])} for n, p in pools.items()},
           "sha256_train": hashlib.sha256(train_p.read_bytes()).hexdigest()}
    json.dump(man, open(OUT / f"{tag}manifest_v3.json", "w"), indent=2)
    print(json.dumps({k: man[k] for k in ["total", "pool_sizes", "quotas"]}, indent=2))
    shown = set()
    rows = [json.loads(l) for l in open(train_p, encoding="utf-8")]
    metas = [json.loads(l) for l in open(meta_p, encoding="utf-8")]
    for row, m in zip(rows, metas):
        if m["type"] not in shown:
            shown.add(m["type"])
            print(f"\n===== example: {m['dataset']} / {m['type']} ({m['turns']} messages) =====")
            for msg in row["messages"][1:]:
                print(f"[{msg['role']}] {msg['content'][:260]}")

if __name__ == "__main__":
    main()
