import unittest
import tempfile
from pathlib import Path

from ai_scientist.treesearch.parallel_agent import (
    ParallelAgent,
    classify_implementation_bug,
    find_numpy_experiment_indexes,
)


class ExecutionBugClassificationTest(unittest.TestCase):
    def test_parallel_cleanup_terminates_workers_before_joining_executor(self):
        events = []

        class StuckProcess:
            alive = True

            def is_alive(self):
                return self.alive

            def terminate(self):
                events.append("terminate")

            def kill(self):
                events.append("kill")
                self.alive = False

            def join(self, timeout=None):
                events.append(f"process_join:{timeout}")

        process = StuckProcess()

        class FakeExecutor:
            _processes = {1: process}

            def shutdown(self, *, wait, cancel_futures):
                events.append(f"shutdown:{wait}:{cancel_futures}")

        agent = ParallelAgent.__new__(ParallelAgent)
        agent._is_shutdown = False
        agent.gpu_manager = None
        agent.executor = FakeExecutor()

        agent.cleanup()

        self.assertEqual(
            events,
            [
                "shutdown:False:True",
                "terminate",
                "process_join:2",
                "kill",
                "process_join:2",
                "shutdown:True:True",
            ],
        )
        self.assertTrue(agent._is_shutdown)

    def test_numpy_index_discovery_accepts_npy_and_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiment_data.npz").write_bytes(b"npz")
            (root / "legacy.npy").write_bytes(b"npy")
            (root / "notes.json").write_text("{}", encoding="utf-8")

            self.assertEqual(
                [path.name for path in find_numpy_experiment_indexes(root)],
                ["experiment_data.npz", "legacy.npy"],
            )

    def test_negative_result_is_not_an_implementation_bug(self):
        self.assertFalse(
            classify_implementation_bug(
                exc_type=None,
                reviewer_is_bug=True,
                reviewer_summary=(
                    "The code executed correctly but produced a negative result. "
                    "The hypothesis is not supported and the estimate is non-significant."
                ),
            )
        )

    def test_runtime_exception_is_always_a_bug(self):
        self.assertTrue(
            classify_implementation_bug(
                exc_type="KeyError",
                reviewer_is_bug=False,
                reviewer_summary="The scientific result is otherwise plausible.",
            )
        )

    def test_missing_mandatory_output_remains_a_bug(self):
        self.assertTrue(
            classify_implementation_bug(
                exc_type=None,
                reviewer_is_bug=True,
                reviewer_summary=(
                    "Execution completed successfully, but a missing mandatory "
                    "output prevents the primary metric from being parsed."
                ),
            )
        )


if __name__ == "__main__":
    unittest.main()
