import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(module):
    spec = importlib.util.spec_from_file_location(module, ROOT / "tools" / (module + ".py"))
    val = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val)
    return val


class ReleaseTests(unittest.TestCase):
    def test_aggregate_inventory(self):
        load("check_candidate").check_inventory()

    def test_exact_distributed_plans(self):
        load("check_candidate").check_frozen(None)

    def test_fixture_has_synthetic_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = load("portable_analysis")
            module.create_fixtures(root)
            for relative in module.DATA.values():
                rows = [module.json.loads(line) for line in (root / relative).read_text().splitlines()]
                self.assertTrue(rows)
                self.assertTrue(all(row["question_id"].startswith("synthetic-") for row in rows))
                self.assertEqual(set(rows[0]), {"question_id", "condition"})

    def test_exact_source_tamper_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            for name in ("prereg_main_study_DRAFT_v2.md", "addendum_plan_v1.md"):
                f = dest / "logs" / name
                f.parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / "logs" / name, f)
            (dest / "scripts").mkdir()
            (dest / "scripts/main_analysis_v1.py").write_text("raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError, "frozen file changed"):
                load("portable_analysis").check_frozen(dest)


if __name__ == "__main__":
    unittest.main()
