"""Check aggregate families and candidate source without reading models or outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_tsv(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_frozen(source):
    manifest = ROOT / "manifests/FROZEN.sha256"
    for record in manifest.read_text().splitlines():
        expected, name = record.split("  ", 1)
        if source is None and not name.startswith("logs/"):
            continue
        if sha256((source or ROOT) / name) != expected:
            raise ValueError(f"checksum mismatch for {name}")


def check_inventory():
    cohort = read_tsv("manifests/evaluation-cohort.tsv")
    assert Counter(row["study"] for row in cohort) == {"original": 97, "C1": 45, "C2": 35, "C3": 35}
    assert len({tuple(row.values()) for row in cohort}) == 212
    arms = read_tsv("manifests/persona-arms.tsv")
    assert len({row["arm"] for row in arms}) == 40
    primary = read_tsv("results/primary/contrasts.tsv")
    assert len(primary) == 38 and sum(row["headline"] == "true" for row in primary) == 19
    secondary = [row for row in read_tsv("results/secondary/contrasts.tsv") if row["headline"] == "true"]
    for scope, expected in (("original", 108), ("addendum", 307)):
        families = Counter(row["family"] for row in secondary if row["family"].startswith(scope + "/"))
        assert len(families) == 22 and sum(families.values()) == expected
    assert sum(row["family"] == "C1 separate secondary Holm 2" for row in secondary) == 2
    assert len(read_tsv("results/descriptive/metrics.tsv")) == 2008


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--frozen-source", type=Path)
    config = args.parse_args()
    check_frozen(config.frozen_source)
    check_inventory()
    print("Candidate aggregate inventory and included frozen plans verified.")
    if config.frozen_source:
        print("Both exact analysis scripts and the C2 verifier verified at the supplied private source.")


if __name__ == "__main__":
    main()
