import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ai_scientist.analysis_runtime import (
    collection_invariant,
    exact_invariant,
    write_invariant_checks,
    write_module_manifest,
)
from ai_scientist.manuscript_evidence import (
    build_manuscript_evidence,
    materialize_real_data_reporting_assets,
)


class ManuscriptEvidenceTest(unittest.TestCase):
    def test_unified_package_includes_all_modular_artifact_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs" / "0-run"
            log_dir.mkdir(parents=True)
            journals = {}
            selected = {}
            completed = []
            upstream = None

            for stage_number in range(1, 5):
                result_dir = root / f"stage_{stage_number}_results"
                result_dir.mkdir()
                (result_dir / f"stage_{stage_number}.json").write_text(
                    json.dumps({"stage": stage_number, "estimate": 0.0}),
                    encoding="utf-8",
                )
                (result_dir / f"stage_{stage_number}.csv").write_text(
                    "patient,value\np1,0.0\np2,1.0\n", encoding="utf-8"
                )
                np.savez_compressed(
                    result_dir / "experiment_data.npz",
                    primary_metric_value=np.asarray(0.0),
                )
                stage_name = f"{stage_number}_module_1_first_attempt"
                required_outputs = [
                    f"stage_{stage_number}.json",
                    f"stage_{stage_number}.csv",
                    "experiment_data.npz",
                ]
                if stage_number > 1:
                    write_invariant_checks(
                        result_dir,
                        stage_name=stage_name,
                        checks=[
                            exact_invariant("frozen_estimand", 0.0, 0.0),
                            collection_invariant(
                                "analysis_unit_lineage", ["p1", "p2"], ["p1", "p2"]
                            ),
                            collection_invariant(
                                "partition_lineage", [["p1", 1]], [["p1", 1]]
                            ),
                        ],
                    )
                    required_outputs.append("invariant_checks.json")
                write_module_manifest(
                    result_dir,
                    stage_name=stage_name,
                    required_outputs=required_outputs,
                    upstream_dir=upstream,
                )
                upstream = result_dir
                node_id = f"node-{stage_number}"
                node = SimpleNamespace(
                    id=node_id,
                    exp_results_dir=str(result_dir),
                    plot_paths=[],
                    plan=f"stage {stage_number} plan",
                    overall_plan="modular analysis",
                    analysis=f"stage {stage_number} completed",
                    metric=SimpleNamespace(
                        name="contract_metric",
                        value=0.0,
                        maximize=False,
                        description="contract-defined metric",
                    ),
                    exec_time=1.5,
                    reflection={
                        "validity": "suspicious",
                        "blocking_anomalies": [],
                        "suggested_improvements": ["Discuss limitations."],
                    },
                )
                journals[stage_name] = SimpleNamespace(
                    nodes=[node], good_nodes=[node]
                )
                selected[stage_number] = node_id
                completed.append(stage_name)

            final_plots = upstream / "final_plots"
            final_plots.mkdir()
            (final_plots / "primary_result.png").write_bytes(b"png")
            (final_plots / "plotting_code.py").write_text(
                "print('plot')\n", encoding="utf-8"
            )
            (log_dir / "action_ledger.json").write_text(
                json.dumps({"actions": [], "summary": {"open": 0}}),
                encoding="utf-8",
            )

            manager = SimpleNamespace(
                cfg=SimpleNamespace(log_dir=log_dir),
                task_desc={"Research Contract": {"research_question": "Question?"}},
                selected_stage_nodes=selected,
                completed_stages=completed,
                journals=journals,
                failure_reason=None,
            )
            evidence_path = build_manuscript_evidence(manager, manager.cfg)
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))

            self.assertEqual(
                payload["pipeline_completion"]["completed_stage_numbers"],
                [1, 2, 3, 4],
            )
            self.assertEqual(len(payload["selected_stages"]), 4)
            suffixes = {
                artifact["suffix"]
                for stage in payload["selected_stages"]
                for artifact in stage["artifacts"]
            }
            self.assertTrue({".json", ".csv", ".npz"}.issubset(suffixes))
            self.assertNotIn("sha256", json.dumps(payload).lower())

            materialized = materialize_real_data_reporting_assets(manager, root)
            self.assertTrue(materialized.is_file())
            figures = list((root / "figures").glob("*.png"))
            self.assertEqual(len(figures), 1)
            self.assertRegex(figures[0].name, r"^primary_result__[a-f0-9]{12}[.]png$")
            self.assertEqual(figures[0].read_bytes(), b"png")
            self.assertTrue((root / "final_plotting.py").is_file())


if __name__ == "__main__":
    unittest.main()
