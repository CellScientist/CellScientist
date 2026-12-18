"""Create fixed, traceable observed-cell subsets without loading full matrices."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def allocate(capacities, total, *, equal=False, minimum=1):
    """Bounded allocation with coverage first, then largest remainders."""
    capacities = np.asarray(capacities, dtype=np.int64)
    if total > capacities.sum() or total < np.minimum(capacities, minimum).sum():
        raise ValueError('Budget cannot preserve the requested stratum coverage')
    allocated = np.minimum(capacities, minimum)
    while allocated.sum() < total:
        room = capacities - allocated
        active = room > 0
        weights = active.astype(float) if equal else np.where(active, capacities, 0).astype(float)
        quotas = (total - allocated.sum()) * weights / weights.sum()
        add = np.minimum(np.floor(quotas).astype(np.int64), room)
        if not add.any():
            eligible = np.flatnonzero(active)
            order = eligible[np.argsort(-quotas[eligible], kind='stable')]
            add[order[:int(total - allocated.sum())]] = 1
        allocated += add
    return allocated


def sample_indices(obs, total, primary_columns, strata_columns, seed):
    missing = set(primary_columns + strata_columns) - set(obs.columns)
    if missing:
        raise ValueError(f'Missing stratification columns: {sorted(missing)}')
    frame = obs[primary_columns + [c for c in strata_columns if c not in primary_columns]].copy()
    for name in frame:
        frame[name] = frame[name].astype('string').fillna('<missing>')
    primary = list(frame.groupby(primary_columns, sort=True, observed=True, dropna=False).indices.items())
    grouped = []
    for key, positions in primary:
        local = frame.iloc[positions]
        strata = list(local.groupby(strata_columns, sort=True, observed=True, dropna=False).indices.items())
        grouped.append((key, positions, strata))
    minimum = np.array([len(x[2]) for x in grouped])
    capacity = np.array([len(x[1]) for x in grouped])
    if minimum.sum() > total:
        raise ValueError('Too many observed strata for the requested total')
    # Balance biological/section units while preserving every observed stratum.
    primary_alloc = minimum + allocate(capacity - minimum, total - int(minimum.sum()), equal=True, minimum=0)
    rng = np.random.default_rng(seed)
    selected, weights, rows = [], [], []
    for (primary_key, positions, strata), budget in zip(grouped, primary_alloc):
        sizes = [len(values) for _, values in strata]
        per_stratum = allocate(sizes, int(budget))
        for (stratum_key, local_positions), count in zip(strata, per_stratum):
            source_positions = positions[local_positions]
            sampled = rng.choice(source_positions, size=int(count), replace=False)
            selected.extend(sampled.tolist())
            weights.extend([len(source_positions) / int(count)] * int(count))
            rows.append({'primary_unit': json.dumps(primary_key, default=str),
                         'stratum': json.dumps(stratum_key, default=str),
                         'original_n': len(source_positions), 'selected_n': int(count),
                         'inclusion_probability': int(count) / len(source_positions)})
    order = np.argsort(selected)
    return np.asarray(selected, dtype=np.int64)[order], np.asarray(weights)[order], rows


def prepare(source, destination, *, cells, primary_columns, strata_columns, seed=20260913):
    start = time.monotonic()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite an existing fixed dataset: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    original = ad.read_h5ad(source, backed='r')
    try:
        total = min(cells, original.n_obs)
        indices, weights, allocation = sample_indices(original.obs, total, primary_columns, strata_columns, seed)
        reader = original.raw.X if original.raw is not None else original.X
        var = (original.raw.var if original.raw is not None else original.var).copy()
        pieces = []
        for offset in range(0, len(indices), 2048):
            block = sparse.csr_matrix(reader[indices[offset:offset + 2048], :])
            values = block.data
            if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values, np.rint(values), rtol=0, atol=1e-4):
                raise ValueError('The measured source is not raw nonnegative counts')
            if values.size and values.max() > 2 ** 24:
                raise ValueError('Counts exceed exact integer capacity of float32')
            pieces.append(block.astype(np.float32))
        matrix = sparse.vstack(pieces, format='csr')
        selected_obs = original.obs.iloc[indices].copy()
        selected_obs['source_row_index'] = indices
        selected_obs['sampling_weight'] = weights
        selected_obs['sampling_probability'] = 1 / weights
        subset = ad.AnnData(X=matrix, obs=selected_obs, var=var)
        for column in original.var.columns:
            if column not in subset.var and subset.var_names.equals(original.var_names):
                subset.var[column] = original.var[column].values
        subset.uns['bounded_sampling'] = {
            'source_dataset': source.name, 'original_n_obs': int(original.n_obs),
            'selected_n_obs': int(total), 'random_seed': seed,
            'primary_columns': primary_columns, 'strata_columns': strata_columns,
            'matrix_semantics': 'measured raw counts; sparse float32; all original genes retained',
            'composition_policy': 'Use sampling_weight for estimates of original-population composition. Unweighted analyses describe only this fixed subset.',
            'resampling_policy': 'Resample only these observed rows. Sampling-depth results apply within this subset; it cannot recover excluded observations.',
            'representation_policy': 'No learned full-data embeddings or graphs copied. Fit outcome-dependent transformations inside training folds.',
        }
        coverage = {}
        for column in dict.fromkeys(primary_columns + strata_columns):
            before = original.obs[column].astype('string').fillna('<missing>')
            after = selected_obs[column].astype('string').fillna('<missing>')
            coverage[column] = {'original_groups': int(before.nunique()), 'selected_groups': int(after.nunique())}
            if set(before) != set(after):
                raise AssertionError(f'Lost coverage in {column}')
        if len(np.unique(indices)) != total or not np.isclose(weights.sum(), original.n_obs):
            raise AssertionError('Sampling identity/weight validation failed')
        temporary = destination.with_suffix('.tmp.h5ad')
        subset.write_h5ad(temporary, compression='gzip')
        temporary.replace(destination)
        manifest = {'source': str(source), 'output': str(destination),
                    'original_shape': [int(original.n_obs), int(original.n_vars)],
                    'subset_shape': list(subset.shape), 'coverage': coverage,
                    'primary_columns': primary_columns, 'strata_columns': strata_columns,
                    'seed': seed, 'count_source': 'raw.X' if original.raw is not None else 'X',
                    'nnz': int(matrix.nnz), 'sparse_matrix_bytes': int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
                    'output_bytes': destination.stat().st_size, 'duration_seconds': round(time.monotonic() - start, 2),
                    'sampling_weight_sum': float(weights.sum())}
        destination.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        pd.DataFrame(allocation).to_csv(destination.with_suffix('.strata.csv'), index=False)
        selected_obs[['source_row_index', 'sampling_weight', 'sampling_probability']].to_csv(destination.with_suffix('.selection.csv'), index_label='observation_id')
        print(json.dumps(manifest), flush=True)
        return manifest
    finally:
        original.file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cells', type=int, default=50000)
    parser.add_argument('--primary-columns', required=True)
    parser.add_argument('--strata-columns', required=True)
    parser.add_argument('--seed', type=int, default=20260913)
    args = parser.parse_args()
    prepare(args.input, args.output, cells=args.cells, primary_columns=args.primary_columns.split(','), strata_columns=args.strata_columns.split(','), seed=args.seed)
