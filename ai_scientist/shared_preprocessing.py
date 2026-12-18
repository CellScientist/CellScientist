"""Shared deterministic preprocessing artifacts and bounded heavy-tool concurrency."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


@contextmanager
def heavy_preprocessing_slot():
    directory = os.environ.get('AI_SCIENTIST_RESOURCE_LOCK_DIR')
    if not directory:
        yield
        return
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    count = max(1, int(os.environ.get('AI_SCIENTIST_PREPROCESS_CONCURRENCY', '2')))
    handles = [open(root / f'preprocess_{i}.lock', 'a') for i in range(count)]
    acquired = None
    try:
        while acquired is None:
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = handle
                    break
                except BlockingIOError:
                    continue
            if acquired is None:
                time.sleep(0.2)
        yield
    finally:
        for handle in handles:
            handle.close()


def cached_preprocess(source, target, parameters, compute):
    root = os.environ.get('AI_SCIENTIST_PREPROCESS_CACHE')
    if not root:
        with heavy_preprocessing_slot():
            return compute(target)
    stat = source.stat()
    identity = {'implementation': 1, 'source': str(source.resolve()),
                'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'parameters': parameters,
                'pca_device': os.environ.get('AI_SCIENTIST_PREPROCESS_DEVICE', 'cpu'),
                'leiden_backend': os.environ.get('AI_SCIENTIST_LEIDEN_BACKEND', 'leidenalg')}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    entry = Path(root) / key
    entry.mkdir(parents=True, exist_ok=True)
    artifact, metadata = entry / 'preprocessed.h5ad', entry / 'result.json'
    with open(entry / 'entry.lock', 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        hit = artifact.is_file() and metadata.is_file()
        if not hit:
            temporary = entry / 'building.h5ad'
            with heavy_preprocessing_slot():
                result = compute(temporary)
            temporary.replace(artifact)
            result['cache_identity'] = identity
            meta_tmp = entry / 'result.json.tmp'
            meta_tmp.write_text(json.dumps(result, default=str, indent=2) + '\n')
            meta_tmp.replace(metadata)
        result = json.loads(metadata.read_text())
        if target.resolve() != artifact.resolve():
            # Independent outputs: later code cannot modify the shared artifact.
            temporary = target.with_suffix('.copying.h5ad')
            shutil.copyfile(artifact, temporary)
            temporary.replace(target)
        result.update(path=str(target), cache_hit=hit, shared_artifact=str(artifact))
        return result


def pca(adata, n_comps, random_seed):
    """Use the allocated CUDA device for centered randomized PCA when requested."""
    requested = os.environ.get('AI_SCIENTIST_PREPROCESS_DEVICE', 'cpu')
    if requested not in ('cpu', 'auto', 'cuda'):
        raise ValueError('AI_SCIENTIST_PREPROCESS_DEVICE must be cpu, auto, or cuda')
    if requested != 'cpu':
        import torch
        if torch.cuda.is_available():
            import numpy as np
            matrix = torch.as_tensor(np.asarray(adata.X, dtype=np.float32), device='cuda')
            q = min(n_comps + 20, min(matrix.shape))
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(int(random_seed))
                _, singular, vectors = torch.pca_lowrank(matrix, q=q, center=True, niter=4)
            centered = matrix - matrix.mean(dim=0)
            scores = centered @ vectors[:, :n_comps]
            variance = singular[:n_comps].square() / (matrix.shape[0] - 1)
            total_variance = centered.square().sum() / (matrix.shape[0] - 1)
            adata.obsm['X_pca'] = scores.cpu().numpy()
            adata.varm['PCs'] = vectors[:, :n_comps].cpu().numpy()
            adata.uns['pca'] = {'params': {'zero_center': True, 'use_highly_variable': False,
                                         'backend': 'torch.pca_lowrank', 'device': 'cuda',
                                         'random_seed': int(random_seed), 'niter': 4, 'q': q},
                                'variance': variance.cpu().numpy(),
                                'variance_ratio': (variance / total_variance).cpu().numpy()}
            torch.cuda.synchronize()
            del matrix, centered, scores, vectors, singular, variance, total_variance
            torch.cuda.empty_cache()
            return 'torch.pca_lowrank:cuda'
        if requested == 'cuda':
            raise RuntimeError('CUDA preprocessing requested but no allocated CUDA device is available')
    import scanpy as sc
    sc.tl.pca(adata, n_comps=n_comps, random_state=int(random_seed))
    return 'scanpy:cpu'
