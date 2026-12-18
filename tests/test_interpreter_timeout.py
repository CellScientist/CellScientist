import shutil
import tempfile
import time
import unittest
from pathlib import Path

from ai_scientist.treesearch.interpreter import (
    Interpreter,
    MAX_GENERATED_FILE_BYTES_ENV,
)


class InterpreterTimeoutTest(unittest.TestCase):
    def test_timeout_returns_without_waiting_for_missing_eof(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            interpreter = Interpreter(
                working_dir=Path(temp_dir),
                timeout=0.2,
            )
            started = time.monotonic()
            result = interpreter.run("import time\ntime.sleep(60)")
            elapsed = time.monotonic() - started
            interpreter.cleanup_session()

        self.assertEqual(result.exc_type, "TimeoutError")
        self.assertIn("TimeoutError", "".join(result.term_out))
        self.assertLess(elapsed, 5.0)

    def test_completed_execution_still_collects_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            interpreter = Interpreter(
                working_dir=Path(temp_dir),
                timeout=5,
            )
            result = interpreter.run("print('finished normally')")
            interpreter.cleanup_session()

        self.assertIsNone(result.exc_type)
        self.assertIn("finished normally", "".join(result.term_out))

    @unittest.skipUnless(shutil.which("prlimit"), "requires util-linux prlimit")
    def test_generated_file_size_limit_stops_runaway_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            interpreter = Interpreter(
                working_dir=Path(temp_dir),
                timeout=5,
                env_vars={MAX_GENERATED_FILE_BYTES_ENV: "4096"},
            )
            result = interpreter.run(
                "from pathlib import Path\n"
                "Path('oversized.bin').write_bytes(b'x' * 8192)"
            )
            interpreter.cleanup_session()
            output_path = Path(temp_dir) / "oversized.bin"
            written_bytes = output_path.stat().st_size if output_path.exists() else 0

        self.assertIsNotNone(result.exc_type)
        self.assertLessEqual(written_bytes, 4096)


if __name__ == "__main__":
    unittest.main()
