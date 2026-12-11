"""English-only filter (DEVIATION D-4, logs/progress.md 16 Nov 2026). CPU only; read-only on data/raw.
Tool: lingua-language-detector 2.2.0, detector built from all languages, default (high-accuracy) mode, no minimum
relative distance. For every message (user and assistant) of every hygiene-passed conversation (untruncated, as for
Detoxify):
  1. fenced code blocks (``` ... ```, also unclosed at the end) are removed, since code is not natural language;
  2. the first 2,000 characters of the remaining text are used;
  3. if fewer than 20 letters remain, the message carries no language evidence and is treated as English;
  4. otherwise the message is NON-English iff lingua's most likely language is not ENGLISH AND that language's
     confidence is >= 0.5; else it counts as English.
     Rule history (16 Nov 2026): an English-confidence threshold was rejected (clearly English short sentences get
     English confidence ~0.15-0.25 because confidence is spread over 75 languages); the plain top-language rule (run 1,
     output kept as langfilter_v1_run1_toplanguage.jsonl) removed short English technical messages, e.g. "What is MQL5
     script used for" -> LATIN 0.126, "write a javascript code to transform the csv into the json" -> DUTCH 0.17.
     Real foreign text scores high (Swedish 0.996, German 0.928, Spanish 0.904, Chinese ~1).
A conversation passes if all its messages are English. Output: data/processed/warmth_v1/langfilter_v1.jsonl (one row per
conversation: id, pass, n_messages, n_non_english, non_english_languages) + summary in langfilter_v1_summary.json.
Usage: python scripts/warmth_langfilter_v1.py"""
import json, re, sys, time
from pathlib import Path
from lingua import Language, LanguageDetectorBuilder

sys.path.insert(0, str(Path(__file__).parent))
import warmth_prep_v1 as P

OUT = P.OUT / "langfilter_v1.jsonl"
FENCE = re.compile(r"```.*?(```|\Z)", re.S)
THRESH, MIN_LETTERS, MAX_CHARS = 0.5, 20, 2000

def prep(t):
    t = FENCE.sub(" ", t)[:MAX_CHARS]
    return t, sum(ch.isalpha() for ch in t)

def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    convs = P.load()
    keep = [c for c in convs if P.hygiene(c) is None]
    det = LanguageDetectorBuilder.from_all_languages().build()
    texts, owner, skipped = [], [], 0
    for j, c in enumerate(keep):
        for t in c["conversations"]:
            s, n = prep(t["value"])
            if n < MIN_LETTERS:
                skipped += 1; continue
            texts.append(s); owner.append(j)
    print(f"{len(keep)} conversations, {len(texts)} messages to classify, {skipped} without language evidence", flush=True)
    t0 = time.time(); top = []
    for b in range(0, len(texts), 20000):
        for cv in det.compute_language_confidence_values_in_parallel(texts[b:b + 20000]):
            top.append(cv[0].language if cv and cv[0].language != Language.ENGLISH and cv[0].value >= THRESH else Language.ENGLISH)
        print(f"  {min(b + 20000, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    langs = [dict() for _ in keep]; bad = [0] * len(keep)
    for j, v in zip(owner, top):
        if v != Language.ENGLISH:
            bad[j] += 1; nm = v.name if v is not None else "UNDETERMINED"; langs[j][nm] = langs[j].get(nm, 0) + 1
    with open(OUT, "w", encoding="utf-8") as f:
        for j, c in enumerate(keep):
            f.write(json.dumps({"id": c["id"], "pass": bad[j] == 0, "n_messages": len(c["conversations"]),
                                "n_non_english": bad[j], "non_english_languages": langs[j]}) + "\n")
    summ = {"tool": "lingua-language-detector 2.2.0, all languages, high-accuracy mode", "rule": "message non-English iff lingua's top language != ENGLISH and its confidence >= 0.5", "threshold": THRESH,
            "min_letters": MIN_LETTERS, "max_chars": MAX_CHARS, "code_fences_removed": True,
            "conversations": len(keep), "pass": sum(b == 0 for b in bad), "removed": sum(b > 0 for b in bad),
            "messages_classified": len(texts), "messages_without_evidence": skipped,
            "messages_non_english": sum(v != Language.ENGLISH for v in top)}
    json.dump(summ, open(P.OUT / "langfilter_v1_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
