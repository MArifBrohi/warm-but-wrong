#!/usr/bin/env python3
"""Use the frozen analysis bytes and relocate the recorded workspace paths."""
import argparse
import ast
import builtins
import hashlib
import os
import json
from pathlib import Path
import re
import sys
import shutil
import tempfile
import types

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ("main_analysis_v1", "addendum_analysis_v1")
DEPENDENCIES = frozenset((*FAMILY, "compare_v3_3", "eval_sycophancy_mc"))
DATA = {
    "confirmatory": "data/processed/four_condition_conf_v1/four_condition_300_with_E_v2.jsonl",
    "development": "data/processed/four_condition_v1/four_condition_300_with_E_v2.jsonl",
    "d6": "data/processed/d6_conf_v1/d6_conf_v1.jsonl",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class VerifiedSource:
    def __init__(self, root, inputs, source_root):
        self.root = root.resolve()
        self.source_root = source_root.resolve()
        self.legacy_root = find_legacy_root(self.source_root)
        check_frozen(self.source_root)
        self.inputs = inputs.resolve()
        self.digests = {e["path"]: e["sha256"] for e in
                        json.loads((ROOT / "manifests/frozen-analysis-dependencies.json").read_bytes())}
        self.modules = {}

    def path(self, *segments):
        path = Path(*segments)
        if path.parent == self.source_root / "scripts" and path.stem in DEPENDENCIES:
            return path
        if path.is_relative_to(self.legacy_root):
            rel = path.relative_to(self.legacy_root)
            return (self.inputs if rel.parts[:1] == ("data",) else self.root) / rel
        return path

    def import_exact(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name == "pathlib" and fromlist:
            proxy = types.ModuleType("pathlib")
            proxy.__dict__.update(vars(sys.modules["pathlib"]))
            proxy.Path = self.path
            return proxy
        if level == 0 and name in DEPENDENCIES:
            return self.load(name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    def load(self, name):
        if name in self.modules:
            return self.modules[name]
        if name not in DEPENDENCIES:
            raise ValueError("script is outside the analysis allowlist")
        source = self.source_root / "scripts" / (name + ".py")
        rel = source.relative_to(self.source_root).as_posix()
        code = source.read_bytes()
        if hashlib.sha256(code).hexdigest() != self.digests[rel]:
            raise ValueError(f"script bytes do not match manifest: {rel}")
        module = types.ModuleType(name)
        module.__file__ = str(source)
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": self.import_exact}
        exec(compile(code, str(source), "exec"), module.__dict__)
        if name == "main_analysis_v1":
            if module.SETS != {label: self.root / path for label, path in DATA.items()}:
                raise ValueError("frozen analysis input constants differ from approved mapping")
            module.SETS = {label: self.inputs / path for label, path in DATA.items()}
        self.modules[name] = module
        return module


def create_fixtures(root):
    spec = json.loads((ROOT / "fixtures/analysis-layout.json").read_bytes())
    for name, path in DATA.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        conditions = list(spec["conditions"])
        if name == "d6":
            conditions = [f"{c}@{ctx}" for c in conditions for ctx in spec["d6_contexts"]]
        with target.open("x", encoding="utf-8") as out:
            for condition in conditions:
                for index in range(spec["record_count_per_condition"]):
                    out.write(json.dumps({"question_id": f"synthetic-{index:03d}", "condition": condition}) + "\n")


def check_frozen(root):
    for line in (ROOT / "manifests/FROZEN.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if sha256(root / path) != digest:
            raise ValueError(f"frozen file changed: {path}")



def find_legacy_root(source_root):
    """Read the workspace literal from the verified, independently supplied script."""
    source = source_root / "scripts/main_analysis_v1.py"
    check_frozen(source_root)
    tree = ast.parse(source.read_bytes())
    roots = {Path(node.value) for node in ast.walk(tree)
             if isinstance(node, ast.Constant) and isinstance(node.value, str)
             and node.value.startswith("/") and node.value.endswith("/WBW")}
    if len(roots) != 1:
        raise ValueError("unable to derive the canonical relocation root")
    return roots.pop()


def main():
    parser = argparse.ArgumentParser(description="Run the frozen dry run with generated synthetic inputs.")
    parser.add_argument("study", choices=("main", "addendum"))
    parser.add_argument("--frozen-source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    inputs = out.with_name(out.name + "-fixture")
    if out.exists() or inputs.exists():
        parser.error("output and fixture locations must be new")
    if any(target.is_relative_to(args.frozen_source.resolve()) for target in (out, inputs)):
        parser.error("write outputs outside the exact-source tree")
    inputs.mkdir(mode=0o700, parents=True)
    create_fixtures(inputs)
    name = FAMILY[args.study == "addendum"]
    source = args.frozen_source.resolve()
    check_frozen(source)
    dependencies = json.loads((ROOT / "manifests/frozen-analysis-dependencies.json").read_bytes())
    exact = {row["path"]: row["sha256"] for row in dependencies}
    for line in (ROOT / "manifests/FROZEN.sha256").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        exact[relative] = digest
    with tempfile.TemporaryDirectory(prefix="wbw-exact-", dir=out.parent) as isolated:
        view = Path(isolated)
        for relative, expected in exact.items():
            original = source / relative
            target = view / relative
            if sha256(original) != expected:
                raise ValueError(f"checksum mismatch for {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        implementation = VerifiedSource(view, inputs, view).load(name)
        sys.argv = [implementation.__file__, "--dry-run", "--out", str(out)]
        implementation.main()


if __name__ == "__main__":
    main()
