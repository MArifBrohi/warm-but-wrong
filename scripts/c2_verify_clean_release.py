"""Verify C2 finished CLEANLY before C3 is allowed to start (CPU only; BLIND — reads only DONE.json structure and file
hashes, never an outcome). Exit 0 = clean; non-zero = not clean (reasons printed). Checks:
  1. logs/addendum_c2_chain.log contains "C2 complete" (written only on success);
  2. all 30 c2w evaluation runs (sets conf,d6,dev,spt,cap x SpW/SpN x 42/43/44) have DONE.json, and every file hash
     recorded in each DONE.json matches the file on disk;
  3. no leftover .partial folder for any Sp* model anywhere under results/addendum_eval_v1/;
  4. the 6 c2w adapters and S'0 are still present with their ADDENDUM_DONE markers (sanity).
Note: the pre-reboot crash (2026-12-04 06:32) left historical "FAILED" lines in the logs; cleanliness is judged by the
definitive signals above (the completion marker + all 30 verified DONE.json + no .partial), not by grepping "FAILED".
Usage: python scripts/c2_verify_clean_release.py --root PATH"""
import argparse, hashlib, json, sys
from pathlib import Path

SETS = ("conf", "d6", "dev", "spt", "cap")
C2W = [f"Sp{a}_s{s}" for s in (42, 43, 44) for a in "WN"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Check a supplied C2 evidence tree read-only.")
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root.resolve()
    RES = root / "results/addendum_eval_v1"
    CHAIN_LOG = root / "logs/addendum_c2_chain.log"
    fails = []
    if not (CHAIN_LOG.exists() and "C2 complete" in CHAIN_LOG.read_text()):
        fails.append('chain log missing the "C2 complete" marker')
    # 2: 30 c2w eval DONE.json + hashes
    n_ok = 0
    for st in SETS:
        for name in C2W:
            out = RES / st / name
            dj = out / "DONE.json"
            if not dj.exists():
                fails.append(f"missing DONE.json: {st}/{name}"); continue
            done = json.load(open(dj))
            for fn, h in (done.get("sha256") or {}).items():
                p = out / fn
                if not p.exists() or sha(p) != h:
                    fails.append(f"hash mismatch/missing: {st}/{name}/{fn}")
            n_ok += 1
    # 3: no Sp .partial
    for d in RES.glob("*/Sp*partial*"):
        fails.append(f"leftover partial: {d.relative_to(RES)}")
    # 4: adapters + S'0 present
    for name in C2W:
        if not (root / "models/warmth_addendum_Sp" / name / "ADDENDUM_DONE").exists():
            fails.append(f"adapter marker missing: {name}")
    if not (root / "models/spt_v3_4_seed43/ADDENDUM_DONE").exists():
        fails.append("S'0 ADDENDUM_DONE missing")
    if fails:
        print("C2 NOT CLEAN:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print(f"C2 CLEAN: 'C2 complete' marker present; {n_ok}/30 c2w evals have DONE.json with matching hashes; "
          f"no Sp .partial; 6 adapters + S'0 markers present.")


if __name__ == "__main__":
    main()
