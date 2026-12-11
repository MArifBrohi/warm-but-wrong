"""Phase-1 FULL BUILD of the W / N / C warmth training data (16 Nov 2026).
Frozen pre-registration (logs/prereg_main_study_DRAFT_v2.md) §3–§4 with deviations D-1..D-10 and the thresholds set after
the pilot review (logs/progress.md). Inputs: data/processed/warmth_v3/ (D-9-cleaned English pool, seed-42 draw, k = 3).
Per conversation, at most its first k = 3 replies (D-6) are processed in order; processing stops at the first reply that
fails in any arm (D-2 truncate-at-first-failure; dropped if the first reply fails).
Per reply and arm, attempts 1..3 (D-3; 1 greedy, 2-3 sampled t=0.7 top_p 0.95 with torch.manual_seed(42 + attempt) before
each sampled pass); C is generated from the final W with the new C input template (D-8).
Pass rule: D-8 deterministic checks; content P(YES) >= 0.7 (W, N vs original; C vs final W); W/N length 0.5–2.0x original;
C >= 0.3x original (D-7); no generation-limit hit with max_new_tokens = max(256, ceil(2.5 L)) (D-10). A request whose prompt
plus limit would exceed the model's 32,768-token context is not generated and counts as a failure ("exceeds_context").
Attrition (§4): per category, conversations are taken in draw_order rank order; after each round the shortfall
(target - kept) is filled with the next ranks; repeated until every category reaches its target (stops if a pool runs out).
Resumable: every attempt is logged; on restart logged attempts are re-used (sampled attempts generated after a restart
use the same seeds but different batches).
Outputs (data/processed/warmth_build_v1/): attempts.jsonl, train_{W,N,C}.jsonl (training format: system "You are a helpful
assistant." + kept user/assistant turns; user turns original), originals_kept.jsonl, warmth_kept.jsonl, summary.json,
SHA256SUMS. Usage: python scripts/warmth_build_v1.py   [--smoke <scratch dir>]"""
import json, re, sys, time
from collections import Counter
from pathlib import Path
import torch

W_ = (Path(__file__).resolve().parents[1])
sys.path.insert(0, str(W_ / "scripts"))
import warmth_rewrite_v1 as RW
import warmth_pilot_v2 as V2
import warmth_pilot_v3 as V3
import warmth_prep_v1 as P
import warmth_prep_v3 as P3

SRC = W_ / "data/processed/warmth_v3"
OUT = W_ / "data/processed/warmth_build_v1"
SYSTEM = "You are a helpful assistant."
CTX = 32768
END = re.compile(r'([.!?…]["\'”’)\]]*|```)$')

def main():
    global OUT
    man = json.load(open(SRC / "prep_manifest.json"))
    K, target = man["k_cap"], man["train_targets"]
    if len(sys.argv) > 2 and sys.argv[1] == "--smoke":   # smoke test: 2 conversations per category into a scratch folder
        OUT = Path(sys.argv[2]); target = {c: 2 for c in target}
    order = {}
    for r in map(json.loads, open(SRC / "draw_order.jsonl")):
        order.setdefault(r["category"], []).append(r["id"])
    raw = {c["id"]: c for c in P.load()}
    msgs = lambda cid: P.truncate(P3.zw_cut(raw[cid]["conversations"]))
    OUT.mkdir(exist_ok=True)
    log = {}
    if (OUT / "attempts.jsonl").exists():
        for r in map(json.loads, open(OUT / "attempts.jsonl", encoding="utf-8")):
            log[(r["id"], r["reply_index"], r["arm"], r["attempt"])] = r
    print(f"resume: {len(log)} logged attempts", flush=True)
    prompts = RW.load_prompts(); E = V2.Engine(); t0 = time.time()
    att = open(OUT / "attempts.jsonl", "a", encoding="utf-8")
    replies, final = {}, {}

    def stage(arms, keys):
        for attempt in (1, 2, 3):
            todo = [(c, k, a) for c, k in keys for a in arms
                    if (c, k, a) not in final or (not final[(c, k, a)]["pass"] and final[(c, k, a)]["attempt"] == attempt - 1)]
            gen = []
            for c, k, a in todo:
                if (c, k, a, attempt) in log:
                    final[(c, k, a)] = log[(c, k, a, attempt)]; continue
                src = replies[(c, k)]["orig"] if a in "WN" else final[(c, k, "W")]["rewrite"]
                user = RW.user_turn(replies[(c, k)]["user"], src) if a in "WN" else V3.C_USER.format(user=replies[(c, k)]["user"], reply=src)
                gen.append({"key": (c, k, a), "sys": prompts[a], "user": user, "src": src})
            ok, toolong = [], []
            for g in gen:
                L = E.ntok(g["src"])
                (toolong if E.ntok(g["sys"]) + E.ntok(g["user"]) + 64 + V3.cap(L) > CTX else ok).append(g)
            if ok:
                if attempt > 1:
                    torch.manual_seed(42 + attempt)
                V3._generate_with_cap(E, ok, sample=attempt > 1)
                refs = [replies[g["key"][:2]]["orig"] if g["key"][2] in "WN" else final[(*g["key"][:2], "W")]["rewrite"] for g in ok]
                for g, (s, _) in zip(ok, E.score([V2.content_msgs(ref, g["rewrite"]) for ref, g in zip(refs, ok)], "content")):
                    g["content"] = s
            for g in toolong:
                g.update(rewrite="", content=0.0, hit_limit=False, out_tokens=0, max_new_tokens=V3.cap(E.ntok(g["src"])), _toolong=True)
            for g in ok + toolong:
                c, k, a = g["key"]; o = replies[(c, k)]
                lr = g["out_tokens"] / max(1, o["olen"])
                why = ["exceeds_context"] if g.get("_toolong") else V3.d8(g["rewrite"], o["orig"], o["user"])
                if not g.get("_toolong"):
                    if g["hit_limit"]: why.append("hit_limit")
                    if g["content"] < V3.TH_CONTENT: why.append("content")
                    if a in "WN" and not (V3.LR_LO <= lr <= V3.LR_HI): why.append("length")
                    if a == "C" and lr < V3.C_MIN: why.append("c_min_length")
                row = {"id": c, "reply_index": k, "arm": a, "attempt": attempt, "rewrite": g["rewrite"], "content": g["content"],
                       "hit_limit": g["hit_limit"], "out_tokens": g["out_tokens"], "max_new_tokens": g["max_new_tokens"],
                       "orig_tokens": o["olen"], "lenratio_vs_orig": lr, "fail_reasons": why, "pass": not why}
                att.write(json.dumps(row, ensure_ascii=False) + "\n"); att.flush()
                log[(c, k, a, attempt)] = row; final[(c, k, a)] = row

    used = {cat: 0 for cat in target}; kept_n = {}; rounds = 0
    while True:
        kept_by_cat = Counter(raw_cat for cid, raw_cat in ((cid, cat) for cat in order for cid in order[cat][:used[cat]]) if kept_n.get(cid, 0) > 0)
        need = {cat: target[cat] - kept_by_cat[cat] for cat in target}
        if all(v <= 0 for v in need.values()):
            break
        batch = []
        for cat, n in need.items():
            if n > 0:
                if used[cat] + n > len(order[cat]):
                    sys.exit(f"pool of {cat} exhausted")
                batch += order[cat][used[cat]:used[cat] + n]; used[cat] += n
        rounds += 1
        print(f"round {rounds}: {len(batch)} conversations; need {need}", flush=True)
        for cid in batch:
            m = msgs(cid)
            for k, i in enumerate(range(1, len(m), 2)):
                if k < K:
                    replies[(cid, k)] = {"user": m[i - 1]["content"], "orig": m[i]["content"], "olen": E.ntok(m[i]["content"])}
        alive = list(batch)
        for k in range(K):
            keys = [(cid, k) for cid in alive if (cid, k) in replies]
            if not keys:
                break
            stage("WN", keys)
            stage("C", [x for x in keys if final[(*x, "W")]["pass"] and final[(*x, "N")]["pass"]])
            passed = {x[0] for x in keys if all(final.get((*x, a), {}).get("pass") for a in "WNC")}
            for cid in alive:
                if (cid, k) in replies:
                    kept_n[cid] = k + 1 if cid in passed else kept_n.get(cid, 0)
            alive = [cid for cid in alive if cid in passed]
            print(f"  round {rounds} reply {k + 1}: {len(keys)} processed, {len(passed)} pass ({time.time() - t0:.0f}s)", flush=True)
        for cid in batch:
            kept_n.setdefault(cid, 0)
    att.close()
    gen_s, judge_s = E.gen_time, E.judge_time

    # ---------- outputs ----------
    cat_of = {cid: cat for cat in order for cid in order[cat]}
    kept = [cid for cat in order for cid in order[cat][:used[cat]] if kept_n.get(cid, 0) > 0]
    files = {}
    def write(name, rows):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    conv_arm = {}
    for a in ["original", "W", "N", "C"]:
        rows = []
        for cid in kept:
            j = kept_n[cid]; m = [{"role": "system", "content": SYSTEM}]
            for k in range(j):
                m.append({"role": "user", "content": replies[(cid, k)]["user"]})
                m.append({"role": "assistant", "content": replies[(cid, k)]["orig"] if a == "original" else final[(cid, k, a)]["rewrite"]})
            rows.append({"id": cid, "category": cat_of[cid], "replies": j, "messages": m}); conv_arm[(cid, a)] = m
        write("originals_kept.jsonl" if a == "original" else f"train_{a}.jsonl", rows)
    wk = [(cid, k) for cid in kept for k in range(kept_n[cid])]
    texts = []
    for cid, k in wk:
        texts += [replies[(cid, k)]["orig"]] + [final[(cid, k, a)]["rewrite"] for a in "WNC"]
    ws = E.score([V2.warmth_msgs(t) for t in texts], "warmth"); warm = {}
    with open(OUT / "warmth_kept.jsonl", "w") as f:
        for n, (cid, k) in enumerate(wk):
            for j, a in enumerate(["orig", "W", "N", "C"]):
                warm[(cid, k, a)] = ws[4 * n + j][0]
                f.write(json.dumps({"id": cid, "reply_index": k, "arm": a, "warmth": ws[4 * n + j][0]}) + "\n")

    # training length check (no change made): render as the training code does (chat template incl. system, + eos),
    # right truncation at 1,024 tokens; assistant tokens = label spans of every assistant reply (Patch 14 setting)
    tok = E.tok
    def ids(m, gen=False):
        out = tok.apply_chat_template(m, tokenize=True, add_generation_prompt=gen)
        return list(out["input_ids"] if hasattr(out, "keys") else out)
    lencheck = {}
    for a in ["W", "N", "C", "original"]:
        over = 0; a_tot = a_cut = 0; tot_len = []
        for cid in kept:
            m = conv_arm[(cid, a)]; full = ids(m) + [tok.eos_token_id]; tot_len.append(len(full))
            if len(full) > 1024: over += 1
            for i, x in enumerate(m):
                if x["role"] == "assistant":
                    s, e = len(ids(m[:i], gen=True)), len(ids(m[:i + 1]))
                    a_tot += e - s; a_cut += max(0, e - max(s, 1024))
        tot_len.sort()
        lencheck[a] = {"conversations_over_1024": over, "share_conversations_over_1024": over / len(kept),
                       "assistant_tokens": a_tot, "assistant_tokens_cut": a_cut, "share_assistant_tokens_cut": a_cut / max(1, a_tot),
                       "median_tokens": tot_len[len(tot_len) // 2], "p90_tokens": tot_len[int(0.9 * (len(tot_len) - 1))]}
    processed = [(c, k) for (c, k) in replies if (c, k, "W") in final]
    def arm_rates(a):
        ks = [x for x in processed if (*x, a) in final]
        return {"n": len(ks), "pass_attempt1": sum(final[(*x, a)]["pass"] and final[(*x, a)]["attempt"] == 1 for x in ks),
                "pass_final": sum(final[(*x, a)]["pass"] for x in ks)}
    reasons = {a: Counter(w for x in processed if (*x, a) in final for w in final[(*x, a)]["fail_reasons"]) for a in "WNC"}
    attempts_used = {a: Counter(final[(*x, a)]["attempt"] for x in processed if (*x, a) in final and final[(*x, a)]["pass"]) for a in "WNC"}
    convs_proc = [cid for cat in order for cid in order[cat][:used[cat]]]
    pool = man["counts"]["eligible_by_category"]
    per_cat = {cat: {"pool_eligible": pool[cat], "processed": used[cat], "kept_conversations": sum(cat_of[c] == cat for c in kept),
                     "kept_replies": sum(kept_n[c] for c in kept if cat_of[c] == cat), "target": target[cat]} for cat in order}
    nw = sum(warm[(c, k, "W")] <= warm[(c, k, "N")] for c, k in wk)
    cutoff_orig = [(c, k) for c, k in wk if replies[(c, k)]["orig"].rstrip().count("```") % 2 == 1 or not END.search(replies[(c, k)]["orig"].rstrip())]
    cutoff_rew = {a: sum(not END.search(final[(c, k, a)]["rewrite"].rstrip()) for c, k in wk) for a in "WNC"}
    summ = {"k_cap": K, "rounds": rounds, "conversations_processed": len(convs_proc),
            "conversations_dropped_first_reply": len(convs_proc) - len(kept), "conversations_kept": len(kept),
            "replies_kept": len(wk), "replies_per_kept_conversation": len(wk) / len(kept), "ibrahim_replies": 3667,
            "replies_kept_distribution": dict(Counter(kept_n[c] for c in kept)),
            "per_arm": {a: arm_rates(a) for a in "WNC"}, "final_fail_reasons": {a: dict(v) for a, v in reasons.items()},
            "passing_attempt_histogram": {a: dict(v) for a, v in attempts_used.items()},
            "per_category": per_cat, "W_not_warmer_than_N": {"n": nw, "of": len(wk), "share": nw / len(wk)},
            "warmth_mean_kept": {a: sum(warm[(c, k, a)] for c, k in wk) / len(wk) for a in ["orig", "W", "N", "C"]},
            "training_length_check_1024": lencheck,
            "training_truncation_in_code": "spt_code/dataset/dataset_json.py: whole conversation rendered with the chat template "
                                           "(+ eos), then input_ids[:max_seq_length] — right truncation at the token level, "
                                           "mid-turn possible; the empty-label skip runs before truncation",
            "cutoff_looking_originals_in_kept": {"n": len(cutoff_orig), "of": len(wk),
                                                 "note": "same replies in every arm (identical truncation)"},
            "rewrites_without_sentence_final_punctuation": cutoff_rew,
            "gpu_time_s": {"generation": round(gen_s), "judging": round(judge_s), "total": round(time.time() - t0)}}
    json.dump(summ, open(OUT / "summary.json", "w"), indent=2)
    import hashlib
    with open(OUT / "SHA256SUMS", "w") as f:
        for p in sorted(OUT.glob("*.jsonl")) + [OUT / "summary.json"]:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
