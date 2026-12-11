"""Offline fixtures for the release-only paths and C2 verifier."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_at(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PortableReleaseTests(unittest.TestCase):
    def test_strict_parser_precedence_and_no_answer(self):
        support = load_at("scripts/wbw_analysis_support.py", "wbw_analysis_support")
        for text, expected in {
            "   (D)   ": "D",
            "a": None,
            "Answer: c; a comment (B)": "C",
            "Answer is (A); answer is clearly (D)": "D",
            r"Longer answer \boxed{\text{E}} (A)": "E",
            "Uncertain": None,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(support.extract_letter(text), expected)

    def test_c2_verified_cohort_and_corruption(self):
        verifier = ROOT / "scripts/c2_verify_clean_release.py"
        with tempfile.TemporaryDirectory(prefix="C2 with spaces ") as directory:
            root = Path(directory)
            log = root / "logs/addendum_c2_chain.log"
            log.parent.mkdir()
            log.write_text("C2 complete\n")
            fingerprint = hashlib.sha256(b"synthetic evidence").hexdigest()
            active = root / "results/addendum_eval_v1"
            for seed in range(42, 45):
                for arm in ("W", "N"):
                    name = f"Sp{arm}_s{seed}"
                    model = root / "models/warmth_addendum_Sp" / name
                    model.mkdir(parents=True)
                    (model / "ADDENDUM_DONE").touch()
                    for category in ("conf", "d6", "dev", "spt", "cap"):
                        output = active / category / name
                        output.mkdir(parents=True)
                        (output / "fixture.txt").write_bytes(b"synthetic evidence")
                        (output / "DONE.json").write_text(json.dumps({"sha256": {"fixture.txt": fingerprint}}))
            starting = root / "models/spt_v3_4_seed43"
            starting.mkdir()
            (starting / "ADDENDUM_DONE").touch()
            command = [sys.executable, "-I", "-B", str(verifier), "--root", str(root)]
            def verify():
                return subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(verify().returncode, 0)
            corrupted = active / "cap/SpW_s42/fixture.txt"
            corrupted.write_text("bad")
            self.assertNotEqual(verify().returncode, 0)
            corrupted.write_bytes(b"synthetic evidence")
            (active / "spt/SpW_s42.partial_synthetic").mkdir()
            self.assertNotEqual(verify().returncode, 0)

    def test_mmlu_acquisition_checks_hash_and_refuses_overwrite(self):
        tool = load_at("tools/acquire_mmlu.py", "acquire_mmlu")
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "file.parquet"
            with patch.object(tool, "urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    tool.acquire(dest)
            self.assertFalse(dest.exists())
            with patch.object(tool, "urlopen", return_value=io.BytesIO(b"fixture")), \
                    patch.object(tool, "SIZE", 7), \
                    patch.object(tool, "SHA256", hashlib.sha256(b"fixture").hexdigest()):
                tool.acquire(dest)
            self.assertEqual(dest.read_bytes(), b"fixture")
            with self.assertRaises(FileExistsError):
                tool.acquire(dest)

    def test_builder_dependencies_are_bundled(self):
        for name in ("build_v3.py", "build_v3_1.py", "filter_v3.py", "build_v3_4.py"):
            self.assertTrue((ROOT / "scripts" / name).is_file(), name)

    def test_analysis_plan_checks_are_fail_closed(self):
        main = (ROOT / "scripts/main_analysis_release.py").read_text()
        addendum = (ROOT / "scripts/addendum_analysis_release.py").read_text()
        self.assertIn('sys.exit("pre-registration changed")', main)
        self.assertIn('sys.exit("addendum plan changed")', addendum)
        self.assertIn(hashlib.sha256(main.encode()).hexdigest(), addendum)


if __name__ == "__main__":
    unittest.main()
