"""Resumable official AnomalyCLIP evaluation and fixed normal-calibrated fusion.

Zero-shot CLIP is evaluated once per category/resolution. It has no reference
selection seed and is never duplicated to manufacture three independent seeds.
Fusion learns score scales from 32 separate normal development images (sorted
training indices 44:76), excluding every reference and the 20 calibration files.
It uses the paired DINO 1/8-shot seed-0/1/2 scores. Its localization remains
explicitly the unchanged DINO map: the experiment isolates image-score fusion.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES, DATA, write_json
from extensions.clip_method import AnomalyCLIPPredictor, CalibratedScoreFusion
from extensions.clip_setup import inspect_setup
from extensions.extra_metrics import evaluate_images
from extensions.ext_evaluate import evaluate_run
from extensions.reliability import analyze_scores

OUTPUT = ROOT / "outputs/extensions_20261125"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_data(manifest_path=None):
    path = Path(manifest_path) if manifest_path else OUTPUT / "manifest.json"
    if not path.is_file():
        path = ROOT / "outputs/reference_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    data_root = Path(manifest.get("data_root", str(DATA)))
    return manifest, data_root


def expected_samples(record):
    return [(label, name) for label in ("good", "bad") for name in record["test"][label]] + [
        ("calibration", name) for name in record["calibration"]]


def development_names(data_root, category, record):
    """Fixed normal pool following first20 calibration +24 union-of-reference slots."""
    train = sorted(p.name for p in (Path(data_root) / category / "train/good").iterdir()
                   if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    names = train[44:76]
    forbidden = set(record["calibration"]) | set().union(*(set(x) for x in record["references"].values()))
    if len(names) != 32 or set(names) & forbidden:
        raise ValueError("Fixed 32-image development pool overlaps calibration/reference data or is incomplete")
    return names


def source_image(data_root, category, label, name):
    split = "train/good" if label == "calibration" else f"test/{label}"
    return data_root / category / split / name


def dense_map_path(folder, label, name):
    return folder / "raw_maps" / label / (Path(name).stem + ".npy")


def assert_config(folder, config):
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise RuntimeError(f"Refusing to overwrite incompatible run: {folder}")
    write_json(path, config)


def clip_pairs(folder, data_root, category, record):
    """Native rendering only: CLIP maps already contain official smoothing."""
    for label in ("good", "bad"):
        for name in record["test"][label]:
            with Image.open(source_image(data_root, category, label, name)) as image:
                width, height = image.size
            raw = np.load(dense_map_path(folder, label, name))
            prediction = cv2.resize(raw.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
            if label == "good":
                mask = np.zeros((height, width), dtype=np.uint8)
            else:
                mask_path = data_root / category / "ground_truth/bad" / (Path(name).stem + ".png")
                with Image.open(mask_path) as image:
                    mask = (np.asarray(image) > 0).astype(np.uint8)
            yield prediction, mask


def evaluate_clip(folder, data_root, category, record, native_pixel=True, overwrite=False):
    configuration = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    metrics = evaluate_run(folder, record, data_root, category, pixel=native_pixel,
                           rendering="dense_smoothed", overwrite=overwrite)
    metrics.update({"category": category, "method": "anomalyclip", "shot": 0, "seed": None,
                    "image_size": configuration["image_size"],
                    "seed_interpretation": "deterministic zero-shot predictor; no duplicated reference-seed runs",
                    "calibration_count": 20})
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "complete.json", {"complete": bool(native_pixel),
        "inference_complete": True, "native_metrics_complete": bool(native_pixel),
        "config_sha256": digest(configuration), "test_count": metrics["test_count"],
        "predictions_sha256": hashlib.sha256((folder / "predictions.json").read_bytes()).hexdigest(),
        "zero_shot_seed_repeats": 0})
    return metrics


def run_clip(args):
    manifest, data_root = load_data(args.manifest)
    categories = tuple(args.categories or CATEGORIES)
    missing_categories = sorted(set(categories) - set(manifest["categories"]))
    if missing_categories:
        raise ValueError(f"Requested categories absent from prepared manifest: {missing_categories}")
    availability = inspect_setup(verify_hashes=True)
    if not availability["available"] and not args.evaluate_only:
        write_json(OUTPUT / "clip/availability.json", availability)
        raise FileNotFoundError("Official AnomalyCLIP resources missing; see clip/availability.json")
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    summary = []
    for resolution in args.resolutions:
        predictor = None
        for category in categories:
            record = manifest["categories"][category]
            folder = OUTPUT / "clip" / str(resolution) / category
            config = {"method": "anomalyclip", "category": category, "shot": 0, "seed": None,
                      "image_size": resolution, "features_list": [24], "dpam_layer": 20,
                      "precision": "float32", "device": args.device,
                      "preprocessing": "official square bicubic resize, CLIP normalization",
                      "map_kind": "dense_smoothed", "map_sigma_already_applied": 4.0,
                      "category_manifest_sha256": digest(record),
                      "reference_count": 0, "references": [], "auxiliary_training_dataset": "MVTec AD",
                      "source_identity": {key: availability.get(key) for key in
                                          ("source_commit", "source_archive_sha256", "prompt_checkpoint_sha256", "backbone_sha256")},
                      "pixel_protocol": {"native_auroc_ap_aupro": not args.skip_native_pixel,
                                         "evaluator": "shared exact native-resolution evaluator"},
                      "scope": "one zero-shot category run; no reference-seed variance"}
            if args.evaluate_only:
                existing = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                if existing["category_manifest_sha256"] != digest(record):
                    raise RuntimeError("Saved CLIP run no longer matches dataset manifest")
            else:
                assert_config(folder, config)
            if ((folder / "metrics.json").is_file() and
                (folder / "development_predictions.json").is_file() and not args.evaluate_only):
                summary.append(evaluate_clip(folder, data_root, category, record,
                    native_pixel=not args.skip_native_pixel, overwrite=args.overwrite_metrics))
                continue
            if not args.evaluate_only:
                if predictor is None:
                    predictor = AnomalyCLIPPredictor(device=args.device, image_size=resolution,
                                                     verify_hashes=False)
                predictions_path = folder / "predictions.json"
                predictions = json.loads(predictions_path.read_text(encoding="utf-8")) if predictions_path.exists() else {}
                expected = {f"{label}/{name}" for label, name in expected_samples(record)}
                if set(predictions) - expected:
                    raise ValueError("Unexpected saved CLIP prediction keys")
                # A normal calibration image is used only to warm up inference.
                predictor.predict(source_image(data_root, category, "calibration", record["calibration"][0]))
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                peak_rss = 0
                for index, (label, name) in enumerate(expected_samples(record)):
                    key = f"{label}/{name}"
                    target = dense_map_path(folder, label, name)
                    if key in predictions and target.is_file():
                        continue
                    if args.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    score, amap = predictor.predict(source_image(data_root, category, label, name))
                    if args.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if process is not None:
                        peak_rss = max(peak_rss, process.memory_info().rss)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(".npy.partial")
                    with temporary.open("wb") as output:
                        np.save(output, amap.astype(np.float32))
                    temporary.replace(target)
                    predictions[key] = {"score": float(score), "seconds": elapsed}
                    write_json(predictions_path, predictions)
                    if index % 20 == 0:
                        print(f"CLIP {resolution} {category}: {index + 1}/{len(expected)}", flush=True)
                resources = {"device": args.device, "backbone": "CLIP ViT-L/14@336px",
                             "image_size": resolution, "feature_extraction_in_timing": True,
                             "timing_includes": "read, square preprocessing, frozen CLIP, learned-text scoring, dense-map smoothing",
                             "timing_excludes": "model loading, warm-up, map writing, metrics",
                             "peak_gpu_allocated_mib": float(torch.cuda.max_memory_allocated() / 2**20)
                                 if args.device.startswith("cuda") else 0.0,
                             "sampled_process_peak_rss_mib": peak_rss / 2**20,
                             "cpu_peak_note": "sampled process RSS at inference boundaries; not a profiler-certified peak",
                             "resume_note": "resource peak covers this invocation; per-image timings persist across resume"}
                if process is not None and hasattr(process.memory_info(), "peak_wset"):
                    resources["os_process_peak_working_set_mib"] = process.memory_info().peak_wset / 2**20
                write_json(folder / "resources.json", resources)
                write_json(folder / "model_metadata.json", predictor.metadata)
                # These scores are kept separate from evaluation predictions;
                # they fit only Direction D's normal-score scales.
                development = development_names(data_root, category, record)
                dev_path = folder / "development_predictions.json"
                dev_scores = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.exists() else {}
                if set(dev_scores) - set(development):
                    raise ValueError("Unexpected saved CLIP development predictions")
                for name in development:
                    if name in dev_scores:
                        continue
                    score, amap = predictor.predict(data_root / category / "train/good" / name)
                    target = dense_map_path(folder, "development", name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.save(target, amap.astype(np.float32))
                    dev_scores[name] = {"score": float(score)}
                    write_json(dev_path, dev_scores)
                write_json(folder / "development_config.json", {"names": development,
                    "selection": "sorted normal training filenames[44:76]",
                    "purpose": "Direction D score-scale fitting only", "extra_normal_count": 32,
                    "demo_calibration_excluded": True, "all_reference_selections_excluded": True})
            result = evaluate_clip(folder, data_root, category, record,
                                   native_pixel=not args.skip_native_pixel,
                                   overwrite=args.overwrite_metrics)
            summary.append(result)
            print(f"CLIP {resolution} {category}: image AUROC={result['image_auroc']:.6f}", flush=True)
        del predictor
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    write_json(OUTPUT / "clip/summary_latest_invocation.json",
               {"scope": "only categories/resolutions in this invocation", "categories": categories,
                "resolutions": args.resolutions, "runs": summary,
                "seed_statistics": "not applicable to deterministic zero-shot model"})


def legacy_pairs(folder, data_root, category, record, seed):
    upstream = ROOT / "third_party/AnomalyDINO"
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from src.utils import dists2map
    for label in ("good", "bad"):
        for name in record["test"][label]:
            with Image.open(source_image(data_root, category, label, name)) as image:
                width, height = image.size
            raw_path = folder / f"anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy"
            raw = np.load(raw_path)
            prediction = dists2map(raw, (height, width))
            if label == "good":
                mask = np.zeros((height, width), dtype=np.uint8)
            else:
                with Image.open(data_root / category / "ground_truth/bad" / (Path(name).stem + ".png")) as im:
                    mask = (np.asarray(im) > 0).astype(np.uint8)
            yield prediction, mask


def run_development_dino(args):
    """Score only the predeclared extra normals for future Direction D fitting.

    This stage uses a GPU when requested and must be scheduled like other
    inference workloads. It never modifies a legacy run or its thresholds.
    """
    from extensions.dino_engine import DinoFeatureEngine, DinoDetector
    manifest, data_root = load_data(args.manifest)
    engine = DinoFeatureEngine(device=args.device, layers=(11,), cache_enabled=False)
    for category in tuple(args.categories or CATEGORIES):
        record = manifest["categories"][category]
        names = development_names(data_root, category, record)
        for shot in args.shots:
            for seed in args.seeds:
                folder = OUTPUT / "fusion_development" / args.dino_method / category / f"shot_{shot}/seed_{seed}"
                config = {"method": args.dino_method, "category": category, "shot": shot, "seed": seed,
                          "references": record["references"][f"{shot}:{seed}"], "development_names": names,
                          "selection": "sorted normal training filenames[44:76]", "extra_normal_count": 32,
                          "purpose": "normal score location/scale fitting; not decision-threshold calibration",
                          "demo_calibration_excluded": True, "all_reference_selections_excluded": True,
                          "query_mask_rng": "seed-reset once then advanced over sorted development images"}
                assert_config(folder, config)
                path = folder / "predictions.json"
                if path.exists():
                    scores = json.loads(path.read_text(encoding="utf-8"))
                    if set(scores) == set(names):
                        continue
                    if set(scores) - set(names):
                        raise ValueError("Unexpected DINO development prediction membership")
                detector = DinoDetector(engine, [data_root / category / "train/good" / n
                    for n in config["references"]], method=args.dino_method, seed=seed,
                    ratio=.25 if args.dino_method == "balanced_memory" else 1., layers=(11,))
                # Restart all32 together so resuming cannot change sequential PCA randomness.
                scores = {}
                for name in names:
                    score, _ = detector.predict(data_root / category / "train/good" / name)
                    scores[name] = {"score": float(score)}
                write_json(path, scores)
                print(f"Fusion development {category}/{shot}/{seed}:32 normal scores", flush=True)


def run_fusion(args):
    manifest, data_root = load_data(args.manifest)
    categories = tuple(args.categories or CATEGORIES)
    summary = []
    for resolution in args.resolutions:
        for category in categories:
            record = manifest["categories"][category]
            clip_folder = OUTPUT / "clip" / str(resolution) / category
            clip_predictions_path = clip_folder / "predictions.json"
            if not clip_predictions_path.is_file():
                raise FileNotFoundError(f"Run official CLIP before fusion: {clip_predictions_path}")
            clip_config = json.loads((clip_folder / "config.json").read_text(encoding="utf-8"))
            clip_predictions = json.loads(clip_predictions_path.read_text(encoding="utf-8"))
            development = development_names(data_root, category, record)
            clip_development = json.loads((clip_folder / "development_predictions.json").read_text(encoding="utf-8"))
            if set(clip_development) != set(development):
                raise ValueError("CLIP development pool differs from the fixed separate normal pool")
            if clip_config["category_manifest_sha256"] != digest(record):
                raise ValueError("CLIP and DINO data protocols do not match")
            for shot in args.shots:
                for seed in args.seeds:
                    dino_folder = Path(args.dino_root) / args.dino_method / category / f"shot_{shot}/seed_{seed}"
                    dino_config = json.loads((dino_folder / "config.json").read_text(encoding="utf-8"))
                    dino_predictions = json.loads((dino_folder / "predictions.json").read_text(encoding="utf-8"))
                    dino_metrics = json.loads((dino_folder / "metrics.json").read_text(encoding="utf-8"))
                    expected = {f"{label}/{name}" for label, name in expected_samples(record)}
                    if set(dino_predictions) != expected or set(clip_predictions) != expected:
                        raise ValueError("Paired prediction membership differs")
                    if dino_config["references"] != record["references"][f"{shot}:{seed}"]:
                        raise ValueError("DINO reference selections differ from the shared manifest")
                    names = [f"calibration/{name}" for name in record["calibration"]]
                    dino_dev_folder = OUTPUT / "fusion_development" / args.dino_method / category / f"shot_{shot}/seed_{seed}"
                    dino_development = json.loads((dino_dev_folder / "predictions.json").read_text(encoding="utf-8"))
                    if set(dino_development) != set(development):
                        raise ValueError("DINO development pool differs from the fixed separate normal pool")
                    fusion = CalibratedScoreFusion([dino_development[n]["score"] for n in development],
                                                   [clip_development[n]["score"] for n in development],
                                                   clip_weight=.5)
                    folder = OUTPUT / f"fusion_clip{resolution}_{args.dino_method}" / category / f"shot_{shot}/seed_{seed}"
                    config = {"method": "normal_calibrated_image_score_fusion", "category": category,
                              "shot": shot, "seed": seed, "references": dino_config["references"],
                              "clip_weight": .5, "clip_resolution": resolution, "dino_method": args.dino_method,
                              "category_manifest_sha256": digest(record),
                              "dino_predictions_sha256": hashlib.sha256((dino_folder / "predictions.json").read_bytes()).hexdigest(),
                              "clip_predictions_sha256": hashlib.sha256(clip_predictions_path.read_bytes()).hexdigest(),
                              "localization": "unchanged DINO maps; no CLIP pixel fusion",
                              "normalization": "per-model separate-development median and IQR; fixed across test images",
                              "development_names": development, "extra_normal_training_images": 32,
                              "development_selection": "sorted normal training[44:76]; excludes calibration and all reference sets",
                              "calibration_usage": "first20 normals set final95th-percentile threshold only",
                              "clip_seed_statistics": "one shared zero-shot result, not independent CLIP repeats"}
                    assert_config(folder, config)
                    if (folder / "metrics.json").is_file():
                        summary.append(json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
                        continue
                    predictions = {}
                    for key in sorted(expected):
                        start = time.perf_counter()
                        score = float(fusion.score(dino_predictions[key]["score"], clip_predictions[key]["score"]))
                        predictions[key] = {"score": score, "fusion_arithmetic_seconds": time.perf_counter() - start,
                                            "dino_score": dino_predictions[key]["score"],
                                            "clip_score": clip_predictions[key]["score"],
                                            "estimated_component_seconds": dino_predictions[key]["seconds"] +
                                                clip_predictions[key]["seconds"]}
                    labels = [int(label == "bad") for label in ("good", "bad") for _ in record["test"][label]]
                    keys = [f"{label}/{name}" for label in ("good", "bad") for name in record["test"][label]]
                    scores = [predictions[key]["score"] for key in keys]
                    calibration = [predictions[key]["score"] for key in names]
                    threshold = float(np.percentile(calibration, 95))
                    result = {**evaluate_images(labels, scores), "category": category, "shot": shot, "seed": seed,
                              "method": "normal_calibrated_image_score_fusion", "demo_threshold": threshold,
                              "clip_resolution": resolution, "dino_method": args.dino_method, "clip_weight": .5,
                              "threshold_rule": "95th percentile of twenty held-out fused normal scores",
                              "demo_false_positives": int(sum(y == 0 and s > threshold for y, s in zip(labels, scores))),
                              "demo_false_negatives": int(sum(y == 1 and s <= threshold for y, s in zip(labels, scores))),
                              "pixel_auroc": dino_metrics["pixel_auroc"],
                              "pixel_evaluation": "copied unchanged DINO metric because localization is unchanged",
                              "localization_source": str(dino_folder),
                              "image_auroc_change_vs_dino": float(evaluate_images(labels, scores)["image_auroc"] - dino_metrics["image_auroc"]),
                              "estimated_mean_component_seconds": float(np.mean([predictions[k]["estimated_component_seconds"] for k in keys])),
                              "runtime_caveat": "sum of separately recorded component times; not a measured joint-pipeline latency",
                              "reliability": analyze_scores(labels, scores, calibration),
                              "fusion_calibration": fusion.metadata}
                    if not args.skip_fusion_pixel:
                        localization_cache = OUTPUT / "clip/localization_cache" / args.dino_method / category / f"shot_{shot}/seed_{seed}"
                        resolver = lambda label, name: dino_folder / f"anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy"
                        localization_metrics = evaluate_run(localization_cache, record, data_root,
                            category, source_run_dir=dino_folder, map_resolver=resolver,
                            rendering="dino", overwrite=args.overwrite_metrics)
                        for key in ("pixel_auroc", "pixel_ap", "aupro_030", "evaluation_protocol"):
                            result[key] = localization_metrics[key]
                        result["pixel_evaluation_signature"] = localization_metrics["evaluation_signature"]
                    write_json(folder / "predictions.json", predictions)
                    write_json(folder / "metrics.json", result)
                    write_json(folder / "resources.json", {
                        "measured_joint_pipeline_latency": False,
                        "estimated_mean_component_seconds": result["estimated_mean_component_seconds"],
                        "timing_note": result["runtime_caveat"],
                        "feature_extraction_in_component_times": True,
                        "joint_peak_gpu_memory_measured": False})
                    write_json(folder / "complete.json", {"complete": not args.skip_fusion_pixel,
                        "image_fusion_complete": True, "localization": "unchanged DINO",
                        "config_sha256": digest(config), "test_count": len(labels),
                        "native_pixel_auroc_inherited": True,
                        "native_pixel_ap_aupro_complete": not args.skip_fusion_pixel})
                    summary.append(result)
                    print(f"Fusion CLIP {resolution} {category}/{shot}/{seed}: {result['image_auroc']:.6f}", flush=True)
    write_json(OUTPUT / "clip/fusion_summary_latest_invocation.json",
               {"runs": summary, "localization": "unchanged DINO", "scope": "only requested configurations"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("clip", "dino-development", "fusion", "all", "check"), default="check")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--resolutions", nargs="+", type=int, default=[518, 448])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--skip-native-pixel", action="store_true", help="Explicit image-only diagnostic option; not a complete evaluation")
    parser.add_argument("--overwrite-metrics", action="store_true", help="Explicitly recompute extension metrics after evaluator changes")
    parser.add_argument("--dino-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--dino-method", choices=("anomalydino", "balanced_memory"), default="anomalydino")
    parser.add_argument("--shots", nargs="+", type=int, choices=(1, 2, 4, 8), default=[1, 8])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--skip-fusion-pixel", action="store_true", help="Native pixel metric still inherited unchanged from DINO")
    args = parser.parse_args()
    if args.stage == "check":
        state = inspect_setup(verify_hashes=True)
        print(json.dumps(state, indent=2))
        raise SystemExit(0 if state["available"] else 2)
    if args.stage in ("clip", "all"):
        run_clip(args)
    if args.stage in ("dino-development", "all"):
        run_development_dino(args)
    if args.stage in ("fusion", "all"):
        run_fusion(args)


if __name__ == "__main__":
    main()
