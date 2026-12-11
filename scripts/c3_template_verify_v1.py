"""C3 template verification (frozen addendum plan logs/addendum_plan_v1.md §4.1). CPU only; no GPU.
Re-renders the fixed example with the CURRENT Llama tokenizer and checks it still matches the frozen record
data/processed/c3_template_record_v1/template_render.txt (made in C3 prep part 2). Exits non-zero on any mismatch, so the
C3 chain stops before any training if the template or tokenizer changed. Checks (plan §4.1):
  1. "You are a helpful assistant." verbatim in the system block;
  2. the user and assistant texts verbatim in their own role blocks;
  3. the template-injected lines (knowledge-cutoff + date) are present and unchanged;
  4. nothing moved between roles (the saved training/eval renders reproduce exactly, byte-for-byte);
  5. the tokenizer file SHA-256 recorded in the record still match the files on disk.
Usage: python scripts/c3_template_verify_v1.py"""
import hashlib, re, sys
from pathlib import Path
from transformers import AutoTokenizer

W = (Path(__file__).resolve().parents[1])
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REC = W / "data/processed/c3_template_record_v1/template_render.txt"
SNAP = Path.home() / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots"
SYS, USER, ASST = "You are a helpful assistant.", "What is the capital of France?", "The capital of France is Paris."
INJECTED = ["Cutting Knowledge Date: December 2023", "Today Date: 26 Jul 2024"]


def main():
    assert REC.exists(), f"template record missing: {REC}"
    rec = REC.read_text()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    full = [{"role": "system", "content": SYS}, {"role": "user", "content": USER}, {"role": "assistant", "content": ASST}]
    evalc = [{"role": "system", "content": SYS}, {"role": "user", "content": USER}]
    ftxt = tok.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
    etxt = tok.apply_chat_template(evalc, tokenize=False, add_generation_prompt=True)
    fails = []
    # 4: the saved renders reproduce exactly (both forms present verbatim in the record)
    if ftxt not in rec:
        fails.append("training-form render differs from the record")
    if etxt not in rec:
        fails.append("eval-form render differs from the record")
    # 1-2: verbatim role content
    for label, s in (("system", SYS), ("user", USER), ("assistant", ASST)):
        if s not in ftxt:
            fails.append(f"{label} text not verbatim in the current render")
    # 3: injected lines present and unchanged
    for line in INJECTED:
        if line not in ftxt or line not in rec:
            fails.append(f"template-injected line changed/missing: {line!r}")
    # 5: tokenizer file hashes match the record
    rev = sorted(p.name for p in SNAP.iterdir())[0]
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = SNAP / rev / fn
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        m = re.search(rf"{re.escape(fn)}:\s*([0-9a-f]{{64}})", rec)
        if not m:
            fails.append(f"tokenizer hash for {fn} not found in the record")
        elif m.group(1) != h:
            fails.append(f"tokenizer file changed since the record: {fn}")
    if fails:
        for f in fails:
            print("TEMPLATE VERIFY FAIL:", f)
        sys.exit(1)
    print("C3 TEMPLATE VERIFY OK: current Llama render matches the frozen record (both forms, injected lines, "
          "role content verbatim, tokenizer hashes match).")


if __name__ == "__main__":
    main()
