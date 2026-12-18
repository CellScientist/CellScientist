import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rich.console import Console

from ai_scientist.treesearch.journal import Journal, Node, _serialized_artifact_path
from ai_scientist.treesearch.perform_experiments_bfts_with_agentmanager import journal_to_rich_tree
from ai_scientist.treesearch.utils.metric import MetricValue


class ResumeArtifactPresentationTest(unittest.TestCase):
    def test_restored_multi_metric_node_renders_without_numeric_format_error(self):
        value = {'metric_names': [{'metric_name': 'effect', 'lower_is_better': False,
                 'data': [{'dataset_name': 'observed', 'final_value': 0.3, 'best_value': 0.3}]}]}
        node = Node(is_buggy=False, metric=MetricValue(value))
        journal = Journal(nodes=[node])
        console = Console(record=True, width=160)
        with patch.object(Journal, 'get_best_node', return_value=node), console.capture() as capture:
            console.print(journal_to_rich_tree(journal, None))
        output = capture.get()
        self.assertIn('effect', output)
        self.assertIn('best', output)
        self.assertEqual(node.metric.value, value)

    def test_external_artifacts_survive_node_serialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            current = root / 'current'
            upstream = root / 'previous' / 'results'
            current.mkdir()
            upstream.mkdir(parents=True)
            plot = upstream / 'figure.png'
            plot.touch()
            previous_cwd = Path.cwd()
            try:
                os.chdir(current)
                node = Node(exp_results_dir=str(upstream), plot_paths=[str(plot)],
                            plot_analyses=[{'plot_path': str(plot), 'description': 'observed'}])
                result = node.to_dict()
                self.assertEqual(result['exp_results_dir'], str(upstream))
                self.assertEqual(result['plot_paths'], [str(plot)])
                self.assertEqual(result['plot_analyses'][0]['plot_path'], str(plot))
                self.assertEqual(_serialized_artifact_path(current / 'local.json'), 'local.json')
            finally:
                os.chdir(previous_cwd)


if __name__ == '__main__':
    unittest.main()
