import json
from pathlib import Path
import tempfile
import unittest

from scripts.rewrite_failed_papers import failed_experiments, has_final_pdf, write_final_index


class RewriteFailedPapersTest(unittest.TestCase):
    def test_discovers_nested_failed_writeup_and_skips_completed_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            experiment = batch / "experiments/topic_1/run_1"
            manager = experiment / "logs/0-run/manager.pkl"
            manager.parent.mkdir(parents=True)
            manager.write_bytes(b"manager")
            (manager.parent / "research_summary.json").write_text("{}", encoding="utf-8")
            lineage = batch / "custom/layout/archive/evolution/idea_lineage.json"
            lineage.parent.mkdir(parents=True)
            lineage.write_text(
                json.dumps(
                    {
                        "nodes": [
                            {
                                "status": "writeup_failed",
                                "resume_context": {
                                    "resume_manager_path": str(manager),
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(failed_experiments(batch), [experiment.resolve()])
            self.assertFalse(has_final_pdf(experiment))
            (experiment / "recovered_final.pdf").write_bytes(b"%PDF-1.4\n")
            self.assertTrue(has_final_pdf(experiment))

            (experiment / "writing_pipeline.json").write_text(
                json.dumps({"status": "completed", "final_layout": {"within_limit": True}}),
                encoding="utf-8",
            )
            write_final_index(batch, [experiment], "test-model")
            index = json.loads(
                (batch / "paper_rewrite_final_index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(index["pdf_count"], 1)
            self.assertEqual(index["completed_count"], 1)
            self.assertEqual(index["model"], "test-model")


if __name__ == "__main__":
    unittest.main()
