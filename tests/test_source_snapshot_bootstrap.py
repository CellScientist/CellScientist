import tempfile
import unittest
from pathlib import Path

from scripts.source_snapshot_bootstrap import _ignore


class SourceSnapshotBootstrapTest(unittest.TestCase):
    def test_snapshot_excludes_root_level_h5ad(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "analysis.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "dataset.h5ad").write_bytes(b"data")

            ignored = _ignore(str(root), ["analysis.py", "dataset.h5ad"])

            self.assertNotIn("analysis.py", ignored)
            self.assertIn("dataset.h5ad", ignored)

    def test_snapshot_excludes_oversized_unknown_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            large = root / "runtime-artifact.bin"
            with large.open("wb") as handle:
                handle.truncate(11 * 1024 * 1024)

            self.assertIn(large.name, _ignore(str(root), [large.name]))


if __name__ == "__main__":
    unittest.main()
