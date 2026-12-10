"""Normal-reference-only memory compression; backbone and query scoring unchanged.

Coresets are established prior art (e.g. PatchCore). Our course study investigates
reference/rotation strata and foreground budget allocation at a fixed budget.
"""
from contextlib import contextmanager
from types import SimpleNamespace
import hashlib
import time
import numpy as np

METHODS = ('random_memory', 'coverage_memory', 'balanced_memory')


def farthest_first(points, count):
    """Deterministic greedy coverage in low-dimensional selection space."""
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if count >= len(points):
        return np.arange(len(points))
    chosen = np.empty(count, dtype=np.int64)
    first = int(np.argmax(np.sum((points - points.mean(0))**2, axis=1)))
    distance = np.full(len(points), np.inf, dtype=np.float32)
    current = first
    for i in range(count):
        chosen[i] = current
        delta = points - points[current]
        np.minimum(distance, np.einsum('ij,ij->i', delta, delta), out=distance)
        distance[chosen[:i+1]] = -1  # distinct indices even with identical features
        current = int(np.argmax(distance))
    return chosen


def allocate_budget(sizes, total):
    sizes = np.asarray(sizes, dtype=np.int64)
    exact = total * sizes / sizes.sum()
    result = np.floor(exact).astype(np.int64)
    order = np.argsort(-(exact-result), kind='stable')
    result[order[:total-int(result.sum())]] += 1
    return result


def select_memory(features, sizes, foreground, method, seed, ratio=0.25, dimension=32, fg_fraction=0.75):
    if method not in METHODS or not 0 < ratio <= 1:
        raise ValueError('Invalid compression method or retention ratio')
    if sum(sizes) != len(features) or len(foreground) != len(features):
        raise ValueError('Reference metadata does not match memory bank')
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite memory features')
    count = max(1, int(np.ceil(len(features)*ratio)))
    if count == len(features):
        return np.arange(len(features))
    rng = np.random.default_rng(seed)
    if method == 'random_memory':
        return np.sort(rng.choice(len(features), size=count, replace=False))
    projection = rng.normal(size=(features.shape[1],dimension)).astype(np.float32) / np.sqrt(dimension)
    projected = np.ascontiguousarray(features @ projection, dtype=np.float32)
    selected = []
    begin = 0
    for size, budget in zip(sizes, allocate_budget(sizes,count)):
        ids = np.arange(begin,begin+size)
        if method == 'balanced_memory':
            fg = ids[foreground[ids]]
            bg = ids[~foreground[ids]]
            n_fg = min(len(fg), int(np.ceil(budget*fg_fraction)))
            n_bg = min(len(bg), budget-n_fg)
            n_fg += min(len(fg)-n_fg, budget-n_fg-n_bg)
            for group, n in ((fg,n_fg),(bg,n_bg)):
                selected.extend(group[farthest_first(projected[group],n)].tolist())
        else:
            selected.extend(ids[farthest_first(projected[ids],budget)].tolist())
        begin += size
    result = np.sort(np.asarray(selected,dtype=np.int64))
    if len(result) != count or len(np.unique(result)) != count:
        raise RuntimeError('Compression did not preserve the declared exact budget')
    return result


class ReferenceMetadataModel:
    """Observe reference grids without changing any upstream query computation."""
    def __init__(self, model, collect_foreground):
        self.model = model
        self.collecting = True
        self.collect_foreground = collect_foreground
        self.sizes = []
        self.foreground = []

    def __getattr__(self, name):
        return getattr(self.model,name)

    def compute_background_mask(self, features, grid, *args, **kwargs):
        mask = self.model.compute_background_mask(features,grid,*args,**kwargs)
        if self.collecting:
            if not mask.all():
                raise ValueError('Compression adapter expects the official unmasked reference bank')
            self.sizes.append(len(features))
            if self.collect_foreground:
                # Extra reference PCA must not perturb the original query PCA RNG.
                state = np.random.get_state()
                try:
                    fg = self.model.compute_background_mask(features,grid,threshold=10,masking_type=True)
                finally:
                    np.random.set_state(state)
            else:
                fg = np.zeros(len(features),dtype=bool)
            self.foreground.append(fg.astype(bool))
        return mask


@contextmanager
def compressed_detection(model, method, seed, ratio=0.25):
    """Temporarily adapt only FAISS bank.add inside the official inference module."""
    import faiss
    from src import detection
    proxy = ReferenceMetadataModel(model,collect_foreground=method=='balanced_memory')
    statistics = {}

    class CompressedIndex:
        def __init__(self, dimension):
            self.index = faiss.IndexFlatL2(dimension)

        def add(self, features):
            start = time.perf_counter()
            mask = np.concatenate(proxy.foreground)
            ids = select_memory(features,proxy.sizes,mask,method,seed,ratio=ratio)
            proxy.collecting = False
            self.index.add(features[ids])
            statistics.update({'original_patch_count':len(features),'retained_patch_count':len(ids),
                'reference_rotation_strata':len(proxy.sizes),'retention_ratio_actual':len(ids)/len(features),
                'full_bank_mb':features.nbytes/2**20,'retained_bank_mb':features[ids].nbytes/2**20,
                'selection_seconds':time.perf_counter()-start,
                'selection_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
                'selected_foreground_fraction':float(mask[ids].mean()) if proxy.collect_foreground else None,
                'selection_indices':ids.tolist()})

        def search(self, features, k):
            return self.index.search(features,k)

    original = detection.faiss
    detection.faiss = SimpleNamespace(IndexFlatL2=CompressedIndex,normalize_L2=faiss.normalize_L2)
    try:
        yield proxy, statistics
    finally:
        detection.faiss = original
