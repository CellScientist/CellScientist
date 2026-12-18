import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_scientist.topic_input import SEEDS, DATA_FILE, read_topic
from scripts.source_snapshot_bootstrap import _ignore, load_project_environment


class ReleaseInputs(unittest.TestCase):
    def test_all_packaged_seeds(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"AI_SCIENTIST_DATA_ROOT": directory}
        ):
            files = set()
            for i in range(1, 21):
                seed = SEEDS / f"seed_{i:02}.md"
                before = seed.read_text(encoding="utf-8")
                filename, = DATA_FILE.findall(before)
                files.add(filename)
                src = Path(directory).resolve() / filename
                src.write_bytes(b"test file for path binding only")
                self.assertEqual(read_topic(seed), before.replace("{DATA_ROOT}", str(src.parent)))
            self.assertEqual(len(files), 12)

    def test_empty_or_missing_inputs(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"AI_SCIENTIST_DATA_ROOT": directory}
        ):
            custom = Path(directory) / "custom.md"
            custom.write_text("custom brief", encoding="utf-8")
            self.assertEqual(read_topic(custom), "custom brief")
            custom.write_text("{DATA_ROOT}/example.h5ad", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                read_topic(custom)
            (Path(directory) / "example.h5ad").touch()
            with self.assertRaises(FileNotFoundError):
                read_topic(custom)

    def test_snapshot_excludes_local_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_ignore(directory, [".env", ".env.local", "code.py"]), {".env", ".env.local"})
            sibling = Path(directory) / "AI-Scientist"
            sibling.mkdir()
            (sibling / ".env").write_text("UNRELATED_SETTING=yes\n", encoding="utf-8")
            self.assertEqual(load_project_environment(Path(directory)/"project")["status"], "missing")
