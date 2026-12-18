import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.prepare_bounded_anndata import sample_indices
from ai_scientist.shared_preprocessing import cached_preprocess


class BoundedPreprocessingTest(unittest.TestCase):
    def test_sampling_preserves_rare_groups_and_recovers_population_totals(self):
        obs = pd.DataFrame({'donor': ['a'] * 90 + ['b'] * 10,
                            'type': ['common'] * 88 + ['rare'] * 2 + ['common'] * 9 + ['rare']})
        selected, weights, _ = sample_indices(obs, 20, ['donor'], ['donor', 'type'], 7)
        self.assertEqual(len(np.unique(selected)), 20)
        sampled = obs.iloc[selected].copy()
        sampled['weight'] = weights
        expected = obs.groupby(['donor', 'type']).size()
        observed = sampled.groupby(['donor', 'type'])['weight'].sum()
        np.testing.assert_allclose(observed, expected)
        repeat, _, _ = sample_indices(obs, 20, ['donor'], ['donor', 'type'], 7)
        np.testing.assert_array_equal(selected, repeat)

    def test_insufficient_budget_rejected(self):
        obs = pd.DataFrame({'donor': ['a', 'b', 'c'], 'type': ['x'] * 3})
        with self.assertRaises(ValueError):
            sample_indices(obs, 2, ['donor'], ['donor', 'type'], 7)

    def test_cache_reuses_only_same_input_and_parameters_and_isolates_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.h5ad'
            source.write_bytes(b'counts')
            calls = []
            def compute(destination):
                calls.append(str(destination))
                destination.write_bytes(b'preprocessed')
                return {'path': str(destination), 'pca_backend': 'test'}
            with patch.dict(os.environ, {'AI_SCIENTIST_PREPROCESS_CACHE': str(root / 'cache')}):
                first = cached_preprocess(source, root / 'a.h5ad', {'seed': 1}, compute)
                second = cached_preprocess(source, root / 'b.h5ad', {'seed': 1}, compute)
                self.assertFalse(first['cache_hit'])
                self.assertTrue(second['cache_hit'])
                self.assertEqual(len(calls), 1)
                (root / 'a.h5ad').write_bytes(b'modified by downstream')
                self.assertEqual(Path(second['shared_artifact']).read_bytes(), b'preprocessed')
                changed = cached_preprocess(source, root / 'c.h5ad', {'seed': 2}, compute)
                self.assertFalse(changed['cache_hit'])
                source.write_bytes(b'new counts')
                changed = cached_preprocess(source, root / 'd.h5ad', {'seed': 1}, compute)
                self.assertFalse(changed['cache_hit'])
                self.assertEqual(len(calls), 3)


if __name__ == '__main__':
    unittest.main()
