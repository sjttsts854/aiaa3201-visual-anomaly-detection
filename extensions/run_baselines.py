"""Resumable formal extension workloads, isolated from the original 360 runs.

Examples (run from Project2):
  python -m extensions.run_baselines --stage template --skip-pixel
  python -m extensions.run_baselines --stage cae --skip-pixel
  python -m extensions.run_baselines --stage synthetic --skip-pixel
  python -m extensions.run_baselines --stage template --evaluate-only

GPU stages must be scheduled by the project's single-GPU controller. Template
execution uses one OpenCV thread and at most two BLAS threads. No legacy result
is overwritten. Completed predictions, fitting checkpoints and partial progress
are reused only when their recorded configuration is unchanged.
"""
from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np

from extensions.baselines import (TemplateEnhanced, ConvAutoencoderDetector,
                                  SyntheticHeadDetector)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/extensions_20261125"
STAGE_METHODS = {
    "template": ("template_ssim", "template_ecc_rgb", "template_ecc_ssim"),
    "cae": ("normal_cae",),
    "synthetic": ("cutpaste_head",),
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_map(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Prediction map must be finite and two dimensional")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    tmp.replace(path)


@contextmanager
def memory_sample():
    """Observed process RSS peak, sampled at 100 ms; not exact allocator peak."""
    result = {"process_rss_peak_mb": None, "rss_sampling_interval_seconds": 0.1}
    try:
        import psutil
    except ImportError:
        result["rss_note"] = "psutil unavailable; CPU RSS not measured"
        yield result
        return
    process = psutil.Process()
    stopped = threading.Event()
    result["process_rss_peak_mb"] = process.memory_info().rss / 2**20
    def sample():
        while not stopped.wait(0.1):
            result["process_rss_peak_mb"] = max(result["process_rss_peak_mb"], process.memory_info().rss / 2**20)
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield result
    finally:
        stopped.set()
        worker.join()
        result["process_rss_peak_mb"] = max(result["process_rss_peak_mb"], process.memory_info().rss / 2**20)
        result["rss_note"] = "sampled process resident memory including shared environment; not exact CPU allocation peak"


def image_metrics(directory, record, category):
    from sklearn.metrics import average_precision_score, roc_auc_score
    predictions = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    labels, scores, seconds = [], [], []
    for label in ("good", "bad"):
        for name in record["test"][label]:
            prediction = predictions[f"{label}/{name}"]
            labels.append(int(label == "bad"))
            scores.append(prediction["score"])
            seconds.append(prediction["seconds"])
    threshold = float(np.percentile([predictions[f"calibration/{name}"]["score"]
                                    for name in record["calibration"]], 95))
    return {"category": category, "test_count": len(labels),
            "test_normal_count": labels.count(0), "test_anomaly_count": labels.count(1),
            "image_auroc": float(roc_auc_score(labels, scores)),
            "image_ap": float(average_precision_score(labels, scores)),
            "demo_threshold": threshold, "threshold_rule": "95th percentile of 20 held-out normal training scores",
            "demo_false_positives": sum(y == 0 and s > threshold for y, s in zip(labels, scores)),
            "demo_false_negatives": sum(y == 1 and s <= threshold for y, s in zip(labels, scores)),
            "mean_inference_seconds": float(np.mean(seconds)),
            "pixel_auroc": None, "pixel_ap": None, "aupro_030": None,
            "pixel_evaluation": "pending native-resolution evaluation"}


def evaluate(directory, record, data_root, category, pixel):
    if pixel:
        from extensions.ext_evaluate import evaluate_run
        # All baseline maps use the legacy shared native-resolution rendering:
        # bilinear resize followed by sigma4 Gaussian smoothing. Dense template
        # and CAE maps also contain their declared comparison-resolution sigma1.
        overwrite_diagnostic = False
        metric_path = directory / "metrics.json"
        if metric_path.exists():
            existing = json.loads(metric_path.read_text(encoding="utf-8"))
            if existing.get("pixel_auroc") is None:
                current_image = image_metrics(directory, record, category)
                for key in ("image_auroc", "image_ap", "demo_threshold", "test_count"):
                    if not np.isclose(existing[key], current_image[key], rtol=0, atol=1e-12):
                        raise RuntimeError(f"Diagnostic {key} differs from current saved predictions")
                backup = directory / "metrics_image_only.json"
                if not backup.exists():
                    write_json(backup, existing)
                overwrite_diagnostic = True
        value = evaluate_run(directory, record, data_root, category, pixel=True, rendering="dino",
                             overwrite=overwrite_diagnostic)
        if value is not None:
            write_json(directory / "metrics.json", value)
    else:
        value = image_metrics(directory, record, category)
        # Never erase previously computed native-resolution metrics.
        path = directory / "metrics.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("pixel_auroc") is not None:
                if abs(existing["image_auroc"] - value["image_auroc"]) > 1e-12:
                    raise RuntimeError("Existing pixel results disagree with current image scores")
                return existing
        write_json(path, value)
    return value


def configuration(method, category, shot, seed, manifest, record, eligible, engine=None):
    refs = record["references"][f"{shot}:{seed}"] if shot else []
    config = {"version": 1, "method": method, "category": category, "shot": shot, "seed": seed,
              "resolution": 448, "category_manifest_sha256": digest(record), "references": refs,
              "calibration": record["calibration"], "precision": "float32",
              "query_order": "sorted bad, calibration, good",
              "raw_map_storage": "float32 npy; calibration maps omitted",
              "pixel_rendering": "bilinear native resize then Gaussian sigma4; no score normalization",
              "baseline_source_sha256": hashlib.sha256((ROOT / "extensions/baselines.py").read_bytes()).hexdigest()}
    if method.startswith("template_"):
        config.update({"preprocess": "shared448 bicubic resize/top-left multiple14 crop",
                       "mode": method.removeprefix("template_"), "raw_map_smoothing_sigma": 1,
                       "timing_kind": "end-to-end query read, preprocessing, scoring; excludes map saving"})
    elif method == "normal_cae":
        config.update({"preprocess": "shared448 bicubic resize/top-left multiple14 crop",
                       "regime": "extra-normal-data; shot0 denotes no k-shot claim",
                       "training_images": [p.name for p in eligible[:128]],
                       "training_image_count": min(128, len(eligible)), "epochs": 15,
                       "batch_size": 8, "optimizer": "Adam lr=.001", "raw_map_smoothing_sigma": 1,
                       "cudnn_deterministic": True, "cudnn_benchmark": False,
                       "determinism_scope": "fixedseed/cudnn flags; no crossdevice bitwise guarantee",
                       "timing_kind": "end-to-end reconstruction including query I/O; excludes map saving"})
    else:
        from extensions.synthetic_logits import feature_identity_signature
        if engine is None:
            raise ValueError("Synthetic configuration requires the actual feature-engine identity")
        feature_identity = json.loads(json.dumps(engine.identity, sort_keys=True))
        config.update({"preprocess": "official448 frozen DINOv2 last-layer patch features",
                       "synthetic_images_per_reference": 16, "extra_normal_training_images": 0,
                       "backbone": "dinov2_vits14", "feature_cache": True,
                       "synthetic_array_feature_cache": False,
                       "score_transform": "logit_before_aggregation",
                       "feature_identity": feature_identity,
                       "feature_signature": feature_identity_signature(feature_identity),
                       "timing_kind": "cached-feature query scoring; not uncached end-to-end latency",
                       "synthetic_logit_source_sha256": hashlib.sha256((ROOT / "extensions/synthetic_logits.py").read_bytes()).hexdigest(),
                       "dino_engine_source_sha256": hashlib.sha256((ROOT / "extensions/dino_engine.py").read_bytes()).hexdigest()})
    return config


def run_one(args, manifest, data_root, method, category, shot, seed, engine=None):
    record = manifest["categories"][category]
    category_root = data_root / category
    calibration_paths = [category_root / "train/good" / name for name in record["calibration"]]
    calibration_names = set(record["calibration"])
    eligible = sorted(p for p in (category_root / "train/good").iterdir()
                      if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in calibration_names)
    directory = args.output / "runs" / method / category / f"shot_{shot}" / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(method, category, shot, seed, manifest, record, eligible, engine)
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError(f"Refusing incompatible existing experiment: {directory}")
    write_json(config_path, config)
    status_path = directory / "status.json"
    old_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    attempts = old_status.get("attempts", [])
    predictions_path = directory / "predictions.json"
    predictions = json.loads(predictions_path.read_text(encoding="utf-8")) if predictions_path.exists() else {}
    expected = {f"{label}/{name}" for label in ("bad", "good") for name in record["test"][label]}
    expected |= {f"calibration/{name}" for name in record["calibration"]}
    if set(predictions) - expected:
        raise RuntimeError("Saved predictions contain unexpected filenames")
    maps_present = all((directory / "raw_maps" / label / (Path(name).stem + ".npy")).is_file()
                       for label in ("bad", "good") for name in record["test"][label])
    if set(predictions) == expected and maps_present:
        metrics = evaluate(directory, record, data_root, category, not args.skip_pixel)
        write_json(status_path, {**old_status, "status": "complete" if metrics and metrics.get("pixel_auroc") is not None else "inference_complete",
                                 "inference_complete": True, "pixel_evaluation_complete": bool(metrics and metrics.get("pixel_auroc") is not None),
                                 "last_checked_at": stamp(), "prediction_count": len(predictions)})
        print(f"REUSED {method}/{category}/shot{shot}/seed{seed}", flush=True)
        return "reused"
    if args.evaluate_only:
        raise RuntimeError(f"Cannot evaluate incomplete inference: {directory}")
    if shutil.disk_usage(args.output).free < args.min_free_gib * 2**30:
        raise RuntimeError(f"Insufficient disk headroom: require {args.min_free_gib} GiB free")
    attempts.append({"started_at": stamp(), "resumed_predictions": len(predictions)})
    status = {"status": "running", "inference_complete": False, "attempts": attempts,
              "configuration_sha256": digest(config)}
    write_json(status_path, status)
    previous_resources_path = directory / "partial_resources.json"
    previous_resources = json.loads(previous_resources_path.read_text(encoding="utf-8")) if previous_resources_path.exists() else {}
    try:
        cv2.setNumThreads(1)
        start_fit = time.perf_counter()
        with memory_sample() as memory:
            if method.startswith("template_"):
                references = [category_root / "train/good" / name for name in config["references"]]
                detector = TemplateEnhanced(references, mode=config["mode"], resolution=448)
            elif method == "normal_cae":
                import torch
                torch.set_num_threads(2)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                detector = ConvAutoencoderDetector(eligible[:128], directory / "checkpoint", seed=seed,
                                                  epochs=15, max_train=128, resolution=448,
                                                  device=args.device, forbidden_paths=calibration_paths, batch_size=8)
            else:
                from extensions.synthetic_logits import SyntheticLogitHead
                references = [category_root / "train/good" / name for name in config["references"]]
                def head_features(image):
                    # Synthetic arrays are used once; retaining their large
                    # token caches would provide no reuse and waste disk.
                    features = engine.extract(image, use_cache=not isinstance(image, np.ndarray))
                    return features.features[11], features.grid
                detector = SyntheticLogitHead(references, head_features, directory / "checkpoint",
                                                 seed=seed, synth_per_reference=16, resolution=448,
                                                 feature_signature=config["feature_signature"],
                                                 forbidden_paths=calibration_paths)
            fit_seconds = time.perf_counter() - start_fit
            if method.startswith("template_") and previous_resources:
                for key in ("ecc_attempts", "ecc_successes", "ecc_fallbacks"):
                    detector.resources[key] += previous_resources.get(key, 0)
                detector.resources["fallback_reasons"] = dict(collections.Counter(previous_resources.get("fallback_reasons", {})))
            if args.stage != "template" and args.device.startswith("cuda"):
                import torch
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            new_predictions = 0
            for label in ("bad", "calibration", "good"):
                names = record["calibration"] if label == "calibration" else record["test"][label]
                for name in names:
                    key = f"{label}/{name}"
                    raw_path = directory / "raw_maps" / label / (Path(name).stem + ".npy")
                    if key in predictions and (label == "calibration" or raw_path.is_file()):
                        continue
                    source = category_root / ("train/good" if label == "calibration" else f"test/{label}") / name
                    before = time.perf_counter()
                    score, raw = detector.predict(source)
                    elapsed = time.perf_counter() - before
                    if not np.isfinite(score):
                        raise ValueError(f"Nonfinite score: {source}")
                    if label != "calibration":
                        save_map(raw_path, raw)
                    item = {"score": float(score), "seconds": float(elapsed)}
                    if method.startswith("template_") and detector.last_alignment is not None:
                        item["alignment"] = detector.last_alignment
                    predictions[key] = item
                    new_predictions += 1
                    if new_predictions % 20 == 0:
                        if shutil.disk_usage(args.output).free < args.min_free_gib * 2**30:
                            raise RuntimeError("Disk headroom fell below the configured minimum")
                        write_json(predictions_path, predictions)
                        write_json(previous_resources_path, detector.resources)
                        write_json(status_path, {**status, "prediction_count": len(predictions), "last_progress_at": stamp()})
            write_json(predictions_path, predictions)
            if set(predictions) != expected:
                raise RuntimeError("Inference did not produce the complete declared test/calibration set")
            resources = dict(detector.resources)
            resources.update(memory)
            resources.update({"fit_wall_seconds_this_attempt": fit_seconds,
                              "timing_kind": config["timing_kind"],
                              "prediction_time_excludes": "map saving, metrics, fitting, model loading",
                              "device": "CPU" if args.stage == "template" else args.device,
                              "completed_at": stamp(), "resumed_prediction_count": attempts[-1]["resumed_predictions"]})
            if args.stage != "template" and args.device.startswith("cuda"):
                import torch
                torch.cuda.synchronize()
                resources["inference_peak_gpu_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
            else:
                resources["inference_peak_gpu_allocated_mb"] = 0.0
            if engine is not None:
                resources["feature_engine_statistics_process_cumulative"] = dict(engine.statistics)
            write_json(directory / "resources.json", resources)
        metrics = evaluate(directory, record, data_root, category, not args.skip_pixel)
        attempts[-1]["finished_at"] = stamp()
        write_json(status_path, {**status, "status": "complete" if metrics and metrics.get("pixel_auroc") is not None else "inference_complete",
                                 "inference_complete": True, "pixel_evaluation_complete": bool(metrics and metrics.get("pixel_auroc") is not None),
                                 "prediction_count": len(predictions), "completed_at": stamp()})
        print(f"DONE {method}/{category}/shot{shot}/seed{seed} image_AUROC={metrics['image_auroc']:.6f}", flush=True)
        return "completed"
    except Exception as error:
        write_json(predictions_path, predictions)
        if "detector" in locals():
            write_json(previous_resources_path, detector.resources)
        attempts[-1]["failed_at"] = stamp()
        write_json(status_path, {**status, "status": "failed", "prediction_count": len(predictions),
                                 "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=tuple(STAGE_METHODS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--shots", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 8])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-pixel", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    args = parser.parse_args()
    args.output = args.output.resolve()
    manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    data_root = Path(manifest["data_root"])
    categories = args.categories or manifest["required_categories"]
    if any(c not in manifest["categories"] for c in categories):
        raise ValueError("Requested category is absent from the verified extended manifest")
    methods = args.methods or STAGE_METHODS[args.stage]
    if any(m not in STAGE_METHODS[args.stage] for m in methods):
        raise ValueError("Methods do not belong to the selected workload stage")
    shots = [0] if args.stage == "cae" else args.shots
    engine = None
    if args.stage == "synthetic":
        from extensions.dino_engine import DinoFeatureEngine
        # Constructing the lazy engine and reading its identity do not execute
        # the GPU model; evaluation-only remains a CPU workload.
        engine = DinoFeatureEngine(device=args.device, layers=(5, 11),
                                   cache_dir=args.output / "cache/dino_float32", cpu_threads=2)
    from threadpoolctl import threadpool_limits
    summary_path = args.output / f"baseline_queue_{args.stage}.json"
    entries = []
    with threadpool_limits(limits=2):
        for method in methods:
            for category in categories:
                for shot in shots:
                    for seed in args.seeds:
                        print(f"START {method}/{category}/shot{shot}/seed{seed}", flush=True)
                        try:
                            outcome = run_one(args, manifest, data_root, method, category, shot, seed, engine)
                        except Exception as error:
                            entries.append({"method": method, "category": category, "shot": shot, "seed": seed,
                                            "outcome": "failed", "error": f"{type(error).__name__}: {error}"})
                            write_json(summary_path, {"stage": args.stage, "status": "failed", "runs": entries, "updated_at": stamp()})
                            raise
                        entries.append({"method": method, "category": category, "shot": shot, "seed": seed,
                                        "outcome": outcome})
                        write_json(summary_path, {"stage": args.stage, "status": "running", "runs": entries, "updated_at": stamp()})
    write_json(summary_path, {"stage": args.stage, "status": "inference_complete" if args.skip_pixel else "complete",
                              "runs": entries, "expected_runs": len(methods) * len(categories) * len(shots) * len(args.seeds),
                              "pixel_evaluation_requested": not args.skip_pixel, "updated_at": stamp()})


if __name__ == "__main__":
    main()
