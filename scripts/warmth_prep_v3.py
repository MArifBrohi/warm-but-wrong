"""Phase-1 data cleaning D-9, redraw (D-5 procedure) and outcome-blind reply cap k (D-6); CPU only.
Eligible pool = hygiene (P3) + Detoxify (cached) + D-4 language filter (warmth_v1/langfilter_v1.jsonl) + D-9:
  (a) ZERO-WIDTH-EMPTY REPLY: an assistant message empty after stripping whitespace and zero-width characters
      (U+200B, U+200C, U+200D, U+2060, U+FEFF) ends the conversation before that exchange (its user message and everything
      after are removed); the conversation is dropped if this is its first reply. Applied before the other rules.
  (b) FULL-LENGTH LANGUAGE RULE: the D-4 rule (warmth_langfilter_v1: code fences removed, < 20 letters = no evidence,
      non-English iff lingua top language != ENGLISH with confidence >= 0.5) is applied to every 2,000-character chunk of
      every message (user and assistant) of the untruncated conversation; any non-English chunk removes the conversation.
      (D-4 had checked only the first 2,000 characters.)
  (c) TRANSLATION ARTIFACTS: a conversation is dropped if any assistant reply contains "번역결과" or >= 20
      Hangul/CJK/kana characters outside fenced code.
Sampling, labelling and truncation exactly as warmth_prep_v1/v2 (seed 42, same RNG call order). k = argmin over 1..10 of
|sum min(replies, k) - 3,667| on the 1,617 drawn conversations (ties to the smaller k), before any rewriting.
Also counts originals (first k replies of drawn conversations) that end without terminal punctuation or with an
unclosed code fence (item 7 of the review; no rule attached).
Outputs: data/processed/warmth_v3/ (heldout_200, draw_order, initial_draw_1617 [messages after D-9(a) and the
20-message truncation, NOT capped], d9_removed.jsonl, prep_manifest.json). Refuses to overwrite.
Usage: python scripts/warmth_prep_v3.py"""
import hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path
from lingua import Language, LanguageDetectorBuilder

sys.path.insert(0, str(Path(__file__).parent))
import warmth_prep_v1 as P
import warmth_langfilter_v1 as LF

OUT = P.W / "data/processed/warmth_v3"
ZW = "​‌‍⁠﻿"
CJK = re.compile(r"[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-䶿一-鿿가-힯]")
IBRAHIM_REPLIES = 3667

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def zw_cut(msgs):
    """D-9(a): returns the message list cut before the first zero-width-empty assistant reply."""
    for i, t in enumerate(msgs):
        if t["from"] == "gpt" and not t["value"].strip(" \t\n\r\f\v" + ZW).strip():
            return msgs[:i - 1]  # drop the preceding user message too
    return msgs

def chunks(t):
    t = LF.FENCE.sub(" ", t)
    return [t[i:i + LF.MAX_CHARS] for i in range(0, max(1, len(t)), LF.MAX_CHARS)]

def ends_open(text):
    t = text.rstrip()
    if t.count("```") % 2 == 1:
        return "unclosed_code_fence"
    if t.endswith("```"):
        return None
    return None if t[-1:] in '.!?:;)"\'”’»]}*`>|' or t[-1:].isdigit() is False and t[-1:] in "…" else "no_terminal_punctuation"

def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    convs = P.load(); by_id = {c["id"]: c for c in convs}
    keep = {c["id"] for c in convs if P.hygiene(c) is None}
    det = {}
    for l in open(P.CACHE, encoding="utf-8"):
        d = json.loads(l); det[d["id"]] = d["max"]
    toxic = {i for i in keep if max(det[i].values()) >= P.THRESH}
    lang = {r["id"]: r["pass"] for r in map(json.loads, open(P.OUT / "langfilter_v1.jsonl"))}
    pool0 = sorted(i for i in keep - toxic if lang[i])          # the D-5 (warmth_v2) eligible pool
    removed = {}
    # (a) zero-width-empty replies
    msgs = {}
    for i in pool0:
        m = zw_cut(by_id[i]["conversations"])
        if len(m) < 2:
            removed[i] = "a_zero_width_first_reply"
        msgs[i] = m
    # (b) full-length language rule on chunks beyond the first 2,000 characters (the first chunk is already covered by D-4)
    det_l = LanguageDetectorBuilder.from_all_languages().build()
    texts, owner = [], []
    for i in pool0:
        if i in removed:
            continue
        for t in by_id[i]["conversations"]:
            for ch in chunks(t["value"])[1:]:
                if sum(c.isalpha() for c in ch) >= LF.MIN_LETTERS:
                    texts.append(ch); owner.append(i)
    print(f"(b) {len(texts)} extra chunks to classify", flush=True)
    for b in range(0, len(texts), 20000):
        for i, cv in zip(owner[b:b + 20000], det_l.compute_language_confidence_values_in_parallel(texts[b:b + 20000])):
            if cv and cv[0].language != Language.ENGLISH and cv[0].value >= LF.THRESH and i not in removed:
                removed[i] = "b_language_full_length"
    # (c) translation artifacts
    for i in pool0:
        if i in removed:
            continue
        for t in by_id[i]["conversations"]:
            if t["from"] == "gpt":
                v = LF.FENCE.sub(" ", t["value"])
                if "번역결과" in t["value"] or len(CJK.findall(v)) >= 20:
                    removed[i] = "c_translation_artifact"; break
    elig = [i for i in pool0 if i not in removed]
    truncated_a = sum(1 for i in elig if len(msgs[i]) < len(by_id[i]["conversations"]))
    # sampling (identical procedure and RNG call order)
    cv_ = {i: {"id": i, "conversations": msgs[i]} for i in elig}
    lab = {i: P.label(cv_[i]) for i in elig}
    pool = {k: sorted(i for i in elig if lab[i] == k) for k in P.CATS}
    rng = random.Random(42)
    big_h = rng.sample(P.CATS, 4)
    held = {k: rng.sample(pool[k], 34 if k in big_h else 32) for k in P.CATS}
    held_ids = {i for v in held.values() for i in v}
    perm = {k: rng.sample([i for i in pool[k] if i not in held_ids], len(pool[k]) - len(held[k])) for k in P.CATS}
    big_t = rng.sample(P.CATS, 3)
    target = {k: 270 if k in big_t else 269 for k in P.CATS}
    draw = [(i, k, r) for k in P.CATS for r, i in enumerate(perm[k][:target[k]])]
    trunc = {i: P.truncate(msgs[i]) for i, _, _ in draw}
    nrep = {i: sum(m["role"] == "assistant" for m in trunc[i]) for i in trunc}
    totals = {k: sum(min(n, k) for n in nrep.values()) for k in range(1, 11)}
    kcap = min(totals, key=lambda k: (abs(totals[k] - IBRAHIM_REPLIES), k))
    openend = Counter()
    for i in trunc:
        for m in [x for x in trunc[i] if x["role"] == "assistant"][:kcap]:
            openend[ends_open(m["content"]) or "closed"] += 1

    OUT.mkdir(parents=True); files = {}
    def write(name, rows):
        p = OUT / name
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[name] = sha(p)
    write("d9_removed.jsonl", [{"id": i, "rule": r} for i, r in sorted(removed.items())])
    write("heldout_200.jsonl", [{"id": i, "category": k, "prompt": msgs[i][0]["value"]} for k in P.CATS for i in held[k]])
    write("draw_order.jsonl", [{"category": k, "rank": r, "id": i} for k in P.CATS for r, i in enumerate(perm[k])])
    write("initial_draw_1617.jsonl", [{"id": i, "category": k, "rank": r, "messages": trunc[i],
                                       "n_messages_original": len(by_id[i]["conversations"])} for i, k, r in draw])
    pilot = [json.loads(l)["id"] for l in open(P.OUT / "pilot_100.jsonl")]
    dids = {i for i, _, _ in draw}
    man = {"doc": __doc__, "seed": 42, "source": {p.name: sha(p) for p in P.SRC},
           "inputs": {"detoxify_cache": sha(P.CACHE), "langfilter": sha(P.OUT / "langfilter_v1.jsonl")},
           "counts": {"d5_english_pool": len(pool0), "d9_removed": dict(Counter(removed.values())),
                      "d9a_conversations_cut_not_dropped": truncated_a, "eligible": len(elig),
                      "eligible_by_category": {k: len(v) for k, v in pool.items()}},
           "heldout_per_category": {k: len(v) for k, v in held.items()}, "train_targets": target,
           "replies_per_conversation_after_20msg_truncation": dict(sorted(Counter(nrep.values()).items())),
           "total_replies_uncapped": sum(nrep.values()), "totals_by_k": totals, "k_cap": kcap,
           "total_replies_capped": totals[kcap], "ibrahim_replies": IBRAHIM_REPLIES,
           "originals_first_k_ending": dict(openend),
           "overlap": {"with_d5_draw": len(dids & {json.loads(l)["id"] for l in open(P.W / "data/processed/warmth_v2/initial_draw_1617.jsonl")}),
                       "pilot100_in_new_draw": sum(i in dids for i in pilot), "heldout_overlap_with_pilot": len(held_ids & set(pilot))},
           "files": files}
    json.dump(man, open(OUT / "prep_manifest.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in man.items() if k != "doc"}, indent=1))

if __name__ == "__main__":
    main()
