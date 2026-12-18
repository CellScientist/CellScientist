import json
import stat
import tempfile
import unittest
from pathlib import Path

from scripts.source_snapshot_bootstrap import _build_snapshot


class SourceSnapshotTest(unittest.TestCase):
    def test_snapshot_is_isolated_and_excludes_runtime_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            project.mkdir()
            (project / "launch_scientist_bfts.py").write_text("print('v1')\n")
            (project / "module.py").write_text("VALUE = 1\n")
            (project / "experiments").mkdir()
            (project / "experiments" / "large.csv").write_text("runtime\n")

            snapshot, manifest_path = _build_snapshot(project)
            manifest = json.loads(manifest_path.read_text())

            self.assertEqual(
                set(manifest),
                {
                    "schema_version",
                    "created_at",
                    "project_root",
                    "snapshot_root",
                    "python",
                    "argv",
                },
            )
            self.assertFalse((snapshot / "experiments").exists())
            self.assertFalse((snapshot / "module.py").stat().st_mode & stat.S_IWUSR)
            (project / "module.py").write_text("VALUE = 2\n")
            self.assertEqual((snapshot / "module.py").read_text(), "VALUE = 1\n")


if __name__ == "__main__":
    unittest.main()
