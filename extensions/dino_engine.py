"""Frozen DINOv2 extensions with content-addressed float32 feature caching.

Only normal reference images construct banks. Test/calibration labels are not
accepted by this module. The full, last-layer configuration reproduces the
official AnomalyDINO bank and query scoring; its PCA RNG advances in query order.
Multi-layer fusion concatenates individually normalized block features, giving
equal weight to their cosine distances. The final block always supplies PCA masks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
_UPSTREAM = str(ROOT / "third_party/AnomalyDINO")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_VERSION = 1
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stable_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class FeatureRecord:
    features: dict[int, np.ndarray]
    grid: tuple[int, int]
    native_shape: tuple[int, int]
    source_sha256: str
    cache_hit: bool
    extraction_seconds: float
    lookup_seconds: float
    cache_path: str | None = None


class DinoFeatureEngine:
    """One lazy, frozen backbone; optional disk cache is independent of labels.

    ``extract`` accepts a path or RGB uint8 array. ``feature_extractor`` and
    ``extract_array`` expose the raw last-block features to lightweight heads.
    Cache identity includes image bytes, rotation, source files, weights, layers,
    precision and geometry. ``use_cache=False`` performs genuine fresh extraction
    and does not write cache files, for end-to-end latency measurements.
    """

    def __init__(self, device="cuda", cache_dir=None, layers=(5, 11),
                 resolution=448, cache_enabled=True, cpu_threads=4):
        self.device = str(device)
        self.layers = tuple(sorted(set(int(x) for x in layers) | {11}))
        if any(x < 0 or x > 11 for x in self.layers):
            raise ValueError("DINOv2 ViT-S has blocks 0 through 11")
        self.resolution = int(resolution)
        self.cpu_threads = int(cpu_threads)
        self.cache_enabled = bool(cache_enabled)
        self.cache_dir = Path(cache_dir or ROOT / "outputs/extensions/cache/dino_float32")
        self.wrapper = None
        self._path_digests = {}
        self._identity = None
        self.statistics = {"cache_hits": 0, "cache_misses": 0,
                           "fresh_extraction_seconds": 0.0, "cache_read_seconds": 0.0}

    @property
    def identity(self):
        if self._identity is None:
            import torch
            import torchvision
            checkpoint = ROOT / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError("Official DINOv2 checkpoint must be installed before extracting features")
            source_root = ROOT / ".cache/torch/hub/facebookresearch_dinov2_main"
            source_hashes = {p.relative_to(source_root).as_posix(): _sha_file(p)
                             for p in sorted(source_root.rglob("*.py"))}
            self._identity = {
                "cache_version": CACHE_VERSION, "model": "dinov2_vits14",
                "checkpoint_sha256": _sha_file(checkpoint),
                "dinov2_python_source_sha256": _stable_digest(source_hashes),
                "wrapper_sha256": _sha_file(ROOT / "third_party/AnomalyDINO/src/backbones.py"),
                "augmentation_sha256": _sha_file(ROOT / "third_party/AnomalyDINO/src/utils.py"),
                "layers": self.layers, "resolution_short_edge": self.resolution,
                "geometry": "official bicubic resize; top-left crop to multiple of 14",
                "precision": "float32", "torch": torch.__version__,
                "torchvision": torchvision.__version__, "device_type": self.device.split(":")[0],
            }
        return self._identity

    def _ensure_model(self):
        if self.wrapper is None:
            from src.backbones import get_model
            from src.utils import limit_cpu_threads
            limit_cpu_threads(self.cpu_threads)
            self.wrapper = get_model("dinov2_vits14", self.device,
                                     smaller_edge_size=self.resolution)
            self.wrapper.model.requires_grad_(False)
            self.wrapper.model.eval()
        return self.wrapper

    def _read(self, image):
        import cv2
        if isinstance(image, (str, Path)):
            path = Path(image).resolve()
            stat = path.stat()
            stamp = (str(path), stat.st_size, stat.st_mtime_ns)
            digest = self._path_digests.get(stamp)
            if digest is None:
                digest = _sha_file(path)
                self._path_digests[stamp] = digest
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode image: {path}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), digest
        rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Array inputs must be RGB uint8 [height,width,3]")
        rgb = np.ascontiguousarray(rgb)
        digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        return rgb, digest

    def extract(self, image, rotation=0, use_cache=None):
        start = time.perf_counter()
        cache = self.cache_enabled if use_cache is None else bool(use_cache)
        rgb, source_digest = self._read(image)
        angle = int(rotation)
        if angle not in ANGLES:
            raise ValueError(f"Reference rotation must be one of {ANGLES}")
        key = _stable_digest({"source": source_digest, "rotation": angle, "engine": self.identity})
        target = self.cache_dir / key[:2] / (key + ".npz")
        if cache and target.is_file():
            with np.load(target, allow_pickle=False) as stored:
                metadata = json.loads(str(stored["metadata"].item()))
                if metadata["key"] != key:
                    raise ValueError(f"Feature-cache identity mismatch: {target}")
                features = {layer: stored[f"layer_{layer}"] for layer in self.layers}
                grid = tuple(int(x) for x in stored["grid"])
                self._validate(features, grid)
            elapsed = time.perf_counter() - start
            self.statistics["cache_hits"] += 1
            self.statistics["cache_read_seconds"] += elapsed
            return FeatureRecord(features, grid, tuple(rgb.shape[:2]), source_digest, True,
                                 float(metadata["extraction_seconds"]), elapsed, str(target))
        import torch
        from src.utils import rotate_image
        wrapper = self._ensure_model()
        # Even the zero-degree reference transform uses the official warp.
        if angle:
            rgb = rotate_image(rgb, angle)
        extraction_start = time.perf_counter()
        tensor, grid = wrapper.prepare_image(rgb)
        with torch.inference_mode():
            batch = tensor.unsqueeze(0).to(self.device)
            outputs = wrapper.model.get_intermediate_layers(batch, n=list(self.layers))
            features = {layer: output[0].float().cpu().numpy().copy()
                        for layer, output in zip(self.layers, outputs)}
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        extraction_seconds = time.perf_counter() - extraction_start
        grid = tuple(int(x) for x in grid)
        self._validate(features, grid)
        self.statistics["cache_misses"] += 1
        self.statistics["fresh_extraction_seconds"] += extraction_seconds
        if cache:
            target.parent.mkdir(parents=True, exist_ok=True)
            metadata = {"key": key, "engine": self.identity, "source_sha256": source_digest,
                        "rotation": angle, "extraction_seconds": extraction_seconds}
            temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, grid=np.asarray(grid), metadata=np.asarray(json.dumps(metadata)),
                         **{f"layer_{k}": v for k, v in features.items()})
            os.replace(temporary, target)
        return FeatureRecord(features, grid, tuple(rgb.shape[:2]), source_digest, False,
                             extraction_seconds, time.perf_counter() - start,
                             str(target) if cache else None)

    def _validate(self, features, grid):
        for layer, value in features.items():
            if value.dtype != np.float32 or value.shape != (int(np.prod(grid)), 384):
                raise ValueError(f"Unexpected layer {layer} cached feature shape/dtype")
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite frozen features")

    def feature_extractor(self, image):
        record = self.extract(image)
        return record.features[11], record.grid

    def extract_array(self, rgb):
        return self.feature_extractor(rgb)

    def foreground_mask(self, record, rng_state=None):
        """Return official last-block PCA mask and its advanced RNG state.

        The caller chooses whether to retain the returned state. Global NumPy
        state is restored even if PCA fails; bank masking cannot perturb queries.
        """
        wrapper = self._ensure_model()
        global_state = np.random.get_state()
        try:
            if rng_state is not None:
                np.random.set_state(rng_state)
            mask = wrapper.compute_background_mask(record.features[11], record.grid,
                                                   threshold=10, masking_type=True)
            advanced = np.random.get_state()
        finally:
            np.random.set_state(global_state)
        return np.asarray(mask, dtype=bool).reshape(-1), advanced


def fused_features(record: FeatureRecord, layers=(11,)):
    """Equal-weight cosine geometry, implemented by normalized concatenation."""
    import faiss
    layers = tuple(int(x) for x in layers)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("At least one distinct fusion layer is required")
    chunks = []
    for layer in layers:
        values = np.array(record.features[layer], dtype=np.float32, order="C", copy=True)
        faiss.normalize_L2(values)
        chunks.append(values)
    if len(chunks) == 1:
        return chunks[0]
    joined = np.ascontiguousarray(np.concatenate(chunks, axis=1) / math.sqrt(len(chunks)), dtype=np.float32)
    faiss.normalize_L2(joined)
    return joined


class DinoDetector:
    """Official scoring with optional layer, foreground and memory variants.

    ``ratio`` applies to the candidate pool after optional foreground suppression.
    Metadata reports original, candidate and retained counts separately.
    ``grouped=False`` removes reference/rotation strata but keeps the same budget.
    """

    def __init__(self, engine, reference_paths, method="full", seed=0, ratio=1.0,
                 fg_fraction=0.75, layers=(11,), grouped=True, background=False,
                 projection_dimension=32, query_mask=True):
        aliases = {"anomalydino": "full", "random_memory": "random",
                   "coverage_memory": "coverage", "balanced_memory": "balanced"}
        self.method = aliases.get(method, method)
        if self.method not in ("full", "random", "coverage", "balanced", "foreground"):
            raise ValueError(f"Unknown DINO method {method}")
        if not 0 < float(ratio) <= 1 or not 0 <= float(fg_fraction) <= 1:
            raise ValueError("Invalid retention ratio or foreground fraction")
        self.engine = engine
        self.seed = int(seed)
        self.ratio = float(ratio)
        self.fg_fraction = float(fg_fraction)
        self.layers = tuple(int(x) for x in layers)
        if not set(self.layers).issubset(engine.layers):
            raise ValueError("Requested fusion layers were not enabled in the engine")
        self.grouped = bool(grouped)
        self.background = bool(background or self.method == "foreground")
        self.query_mask = bool(query_mask)
        self.reference_paths = tuple(Path(x) for x in reference_paths)
        if not self.reference_paths:
            raise ValueError("Normal references are required")
        self.projection_dimension = int(projection_dimension)
        self.reset_query_rng()
        self.last_prediction_metadata = {}
        self._build()

    def reset_query_rng(self, seed=None):
        self._query_rng_state = np.random.RandomState(self.seed if seed is None else int(seed)).get_state()

    def _build(self):
        import faiss
        from memory_selection import select_memory
        start = time.perf_counter()
        bank_chunks, masks, sizes, source_hashes = [], [], [], []
        original_count = 0
        fresh_feature_seconds = 0.0
        historical_feature_seconds = 0.0
        cached_views = 0
        need_foreground = self.background or self.method == "balanced"
        for path in self.reference_paths:
            for angle in ANGLES:
                record = self.engine.extract(path, rotation=angle)
                values = fused_features(record, self.layers)
                original_count += len(values)
                source_hashes.append(record.source_sha256)
                historical_feature_seconds += record.extraction_seconds
                if record.cache_hit:
                    cached_views += 1
                else:
                    fresh_feature_seconds += record.extraction_seconds
                if need_foreground:
                    # Keep original query RNG identical to the uncompressed anchor.
                    mask, _ = self.engine.foreground_mask(record, self._query_rng_state)
                else:
                    mask = np.zeros(len(values), dtype=bool)
                if self.background:
                    values = values[mask]
                    mask = mask[mask]
                bank_chunks.append(values)
                masks.append(mask)
                sizes.append(len(values))
        full_bank = np.ascontiguousarray(np.concatenate(bank_chunks), dtype=np.float32)
        foreground = np.concatenate(masks)
        if not len(full_bank):
            raise ValueError("Foreground heuristic removed every normal reference patch; no fallback silently changes the method")
        pool_count = len(full_bank)
        selection_start = time.perf_counter()
        if self.method in ("full", "foreground"):
            if self.ratio != 1.0:
                raise ValueError("Use a selection method when ratio is below one")
            selected = np.arange(pool_count, dtype=np.int64)
        else:
            selected = select_memory(full_bank, sizes if self.grouped else [pool_count], foreground,
                                     self.method + "_memory", self.seed, ratio=self.ratio,
                                     dimension=self.projection_dimension, fg_fraction=self.fg_fraction)
        selection_seconds = time.perf_counter() - selection_start
        retained = np.ascontiguousarray(full_bank[selected], dtype=np.float32)
        self.index = faiss.IndexFlatL2(retained.shape[1])
        self.index.add(retained)
        self.bank_count = len(retained)
        self.metadata = {
            "method": self.method, "seed": self.seed, "ratio": self.ratio,
            "foreground_budget_fraction": self.fg_fraction, "layers": list(self.layers),
            "fusion": "normalized concatenation; equal layer cosine weights",
            "feature_dimension": int(retained.shape[1]), "grouped": self.grouped,
            "reference_foreground_suppression": self.background, "query_mask": self.query_mask,
            "references": [str(x) for x in self.reference_paths],
            "reference_image_sha256": list(dict.fromkeys(source_hashes)),
            "original_patch_count": original_count, "candidate_patch_count": pool_count,
            "retained_patch_count": len(selected),
            "retention_fraction_of_original": len(selected) / original_count,
            "full_bank_mib": original_count * retained.shape[1] * 4 / 2**20,
            "candidate_bank_mib": full_bank.nbytes / 2**20,
            "retained_bank_mib": retained.nbytes / 2**20,
            "reference_rotation_strata": len(sizes) if self.grouped else 1,
            "selection_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
            "selection_indices": selected.tolist(), "selection_seconds": selection_seconds,
            "selected_foreground_fraction": float(foreground[selected].mean()) if need_foreground else None,
            "bank_build_seconds": time.perf_counter() - start,
            "bank_fresh_feature_seconds": fresh_feature_seconds,
            "bank_cached_views": cached_views,
            "bank_historical_feature_seconds": historical_feature_seconds,
            "timing_note": "Build wall time uses cache when enabled; historical feature time is diagnostic, not a fresh end-to-end measurement",
            "engine_identity": self.engine.identity,
        }
        # Keep the retrieval index only; full candidate arrays are released.

    @property
    def resources(self):
        return self.metadata

    def predict(self, image, use_cache=None):
        start = time.perf_counter()
        record = self.engine.extract(image, use_cache=use_cache)
        raw, score = self.predict_record(record)
        self.last_prediction_metadata = {
            "total_seconds": time.perf_counter() - start,
            "feature_cache_hit": record.cache_hit,
            "fresh_feature_seconds": 0.0 if record.cache_hit else record.extraction_seconds,
            "feature_lookup_seconds": record.lookup_seconds,
            "feature_extraction_included": not record.cache_hit,
        }
        return score, raw

    def predict_record(self, record):
        from src.post_eval import mean_top1p
        if self.query_mask:
            mask, advanced = self.engine.foreground_mask(record, self._query_rng_state)
            self._query_rng_state = advanced
        else:
            mask = np.ones(int(np.prod(record.grid)), dtype=bool)
        features = fused_features(record, self.layers)
        output = np.zeros(len(mask), dtype=float)  # official scoring uses float64 output grid
        if mask.any():
            distance, _ = self.index.search(np.ascontiguousarray(features[mask]), k=1)
            output[mask] = distance.ravel() / 2
        score = float(mean_top1p(output))
        return output.reshape(record.grid), score

