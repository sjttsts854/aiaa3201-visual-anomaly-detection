"""Isolated, interleaved end-to-end timing for completed optional baselines.

Run only after all project inference and CPU evaluation queues have stopped:
  python -m extensions.benchmark_baselines

All six required categories use their 20 held-out normal calibration images.
Reference-based methods use 8-shot seed0; CAE uses its separate128-normal seed0
checkpoint. Frozen C features are freshly recomputed for every query, never read
from cache. This measures deployment cost and does not select accuracy settings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np

from template import TemplateDifference
from extensions.baselines import TemplateEnhanced, ConvAutoencoderDetector
from extensions.dino_engine import DinoFeatureEngine
from extensions.synthetic_logits import SyntheticLogitHead, feature_identity_signature
from extensions.run_baselines import memory_sample, write_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/extensions_20261125"
METHODS = ("template", "template_ssim", "template_ecc_rgb", "template_ecc_ssim", "normal_cae", "cutpaste_head")
GPU_METHODS = ("normal_cae", "cutpaste_head")
ORDER_SEED = 20261125


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse_concurrent_workloads():
    """Require other Project2 Python workloads to stop before isolated timing."""
    import psutil
    # On Windows the virtual-environment redirector can remain as a Python
    # parent with this same command. It belongs to this workload, not a rival.
    own_process_tree = {os.getpid()} | {p.pid for p in psutil.Process().parents()}
    active = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid in own_process_tree or "python" not in (process.info["name"] or "").lower():
            continue
        try:
            if Path(process.cwd()).resolve() != ROOT:
                continue
            active.append({"pid": process.pid, "scope": "other Project2 Python workload"})
        except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
            continue
    if active:
        raise RuntimeError(f"Finish other project inference/evaluation/timing before this isolated benchmark: {active}")


def expected_paths(output, category, method):
    if method == "template":
        return ROOT / "outputs/template" / category / "shot_8/seed_0"
    shot = 0 if method == "normal_cae" else 8
    return output / "runs" / method / category / f"shot_{shot}" / "seed_0"


def assert_inputs(output, manifest, categories):
    data_root = Path(manifest["data_root"])
    evidence = {}
    for category in categories:
        record = manifest["categories"][category]
        if len(record["calibration"]) != 20 or len(record["references"]["8:0"]) != 8:
            raise ValueError("Benchmark requires20 calibration images and8 matched normal references")
        if set(record["calibration"]) & set(record["references"]["8:0"]):
            raise ValueError("Calibration/reference overlap")
        for name in record["calibration"] + record["references"]["8:0"]:
            if not (data_root / category / "train/good" / name).is_file():
                raise FileNotFoundError(name)
        for method in METHODS:
            directory = expected_paths(output, category, method)
            for filename in ("config.json", "predictions.json", "metrics.json"):
                if not (directory / filename).is_file():
                    raise FileNotFoundError(directory / filename)
            predictions = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
            if any(f"calibration/{name}" not in predictions for name in record["calibration"]):
                raise ValueError(f"Formal calibration predictions absent: {directory}")
            if method != "template":
                status_path = directory / "status.json"
                if not status_path.is_file() or not json.loads(status_path.read_text())["inference_complete"]:
                    raise RuntimeError(f"Formal inference has not completed: {directory}")
            files = [directory / "config.json", directory / "predictions.json"]
            if (directory / "resources.json").is_file():
                files.append(directory / "resources.json")
            if method == "normal_cae":
                files.extend(directory / "checkpoint" / name for name in ("cae.pt", "cae.json"))
            if method == "cutpaste_head":
                files.extend(directory / "checkpoint" / name for name in
                             ("synthetic_head.npz", "synthetic_head.json", "synthetic_logits.json"))
            evidence[f"{category}/{method}"] = {p.name: digest_file(p) for p in files}
    return evidence


def run(output=OUTPUT, categories=None):
    import torch
    from threadpoolctl import threadpool_limits
    output = Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    categories = list(categories or manifest["required_categories"])
    if any(c not in manifest["required_categories"] for c in categories):
        raise ValueError("This benchmark protocol covers only the required six categories")
    refuse_concurrent_workloads()
    evidence = assert_inputs(output, manifest, categories)
    if not torch.cuda.is_available():
        raise RuntimeError("The final baseline comparison requires the same CUDA device as the project")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(4)
    engine = DinoFeatureEngine(device="cuda", layers=(5, 11), cache_enabled=False, cpu_threads=4,
                               cache_dir=output / "cache/dino_float32")
    identity = json.loads(json.dumps(engine.identity, sort_keys=True))
    plan = {"version": 1, "methods": list(METHODS), "categories": categories,
            "reference_shot": 8, "reference_seed": 0, "cae_shot_marker": 0,
            "query_images": "all20 held-out normal calibration images/category; identical for all methods",
            "warmup_rounds": 1, "measured_rounds": 3, "ordering_seed": ORDER_SEED,
            "ordering": "seeded method-block interleaving within each category/round",
            "includes": "query read, preprocessing, fresh features/reconstruction, raw-map scoring, image aggregation, CUDA synchronization",
            "excludes": "model initialization/placement, detector setup, fitting, native-map rendering, output writing, metrics",
            "fresh_cutpaste_features": True, "opencv_threads": 4, "blas_torch_threads": 4,
            "cutpaste_exported_layers": [5, 11], "cutpaste_consumed_layer": 11,
            "cutpaste_export_note": "Both blocks5 and11 are exported/copied, although the head consumes11; this implemented overhead preserves the frozen checkpoint/demo feature identity",
            "memory_unit": "MiB (bytes divided by2**20); legacy *_mb field names are retained",
            "parity_tolerances": {"formal_atol": 1e-4, "formal_rtol": 1e-5,
                                  "repeat_atol": 1e-6, "repeat_rtol": 1e-6},
            "cudnn_initial_deterministic": False, "cudnn_benchmark": False,
            "cudnn_policy_by_method": {method: {"deterministic": method == "normal_cae", "benchmark": False}
                                        for method in METHODS},
            "cudnn_policy_scope": "Applied before each method block outside the timer; matches formal CAE deterministic=True and formal C/default=False",
            "gpu_peak_scope": "PyTorch allocated bytes with only the active model onGPU; inactive models parked onCPU outside timing",
            "cpu_memory_scope": "sampled processRSS includes all prepared CPU detectors/models; not per-model isolatedRAM",
            "feature_identity": identity, "feature_signature": feature_identity_signature(identity),
            "input_evidence": evidence,
            "source_sha256": {p.name: digest_file(p) for p in
                              (Path(__file__), ROOT / "template.py", ROOT / "extensions/baselines.py",
                               ROOT / "extensions/synthetic_logits.py", ROOT / "extensions/dino_engine.py")},
            "device": torch.cuda.get_device_name(0), "cpu": platform.processor(),
            "torch": str(torch.__version__), "opencv": cv2.__version__, "numpy": np.__version__,
            "accuracy_selection": "none; settings frozen before this timing workload"}
    destination = output / "benchmark_baselines.json"
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous.get("complete") and previous.get("plan") == plan:
            print("Previously completed baseline benchmark matches this exact plan; unchanged.", flush=True)
            return previous
        raise RuntimeError("Existing final baseline benchmark differs; do not overwrite measured evidence")
    plan_path = output / "benchmark_baselines_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Existing baseline benchmark plan differs")
    write_json(plan_path, plan)
    partial_path = output / "benchmark_baselines_partial.json"
    if partial_path.exists():
        # Retain interrupted measurements, but never mix old rounds into the
        # current isolated timing attempt.
        archive = partial_path.with_name("benchmark_baselines_interrupted_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
        if archive.parent.resolve() != output:
            raise RuntimeError("Invalid benchmark checkpoint destination")
        partial_path.rename(archive)
    model_load_start = time.perf_counter()
    wrapper = engine._ensure_model()
    torch.cuda.synchronize()
    shared_model_load_seconds = time.perf_counter() - model_load_start
    wrapper.model.to("cpu")
    cv2.setNumThreads(4)
    data_root = Path(manifest["data_root"])
    rng = random.Random(ORDER_SEED)
    runs, setup_records = [], []
    with threadpool_limits(limits=4):
        for category in categories:
            record = manifest["categories"][category]
            reference_paths = [data_root / category / "train/good" / name for name in record["references"]["8:0"]]
            query_paths = [data_root / category / "train/good" / name for name in record["calibration"]]
            def fresh_features(image):
                value = engine.extract(image, use_cache=False)
                return value.features[11], value.grid
            detectors = {}
            for method in METHODS:
                started = time.perf_counter()
                if method == "template":
                    detector = TemplateDifference(reference_paths, resolution=448)
                elif method.startswith("template_"):
                    detector = TemplateEnhanced(reference_paths, mode=method.removeprefix("template_"), resolution=448)
                elif method == "normal_cae":
                    detector = ConvAutoencoderDetector.from_checkpoint(expected_paths(output, category, method) / "checkpoint", device="cuda")
                    detector.model.to("cpu")
                else:
                    detector = SyntheticLogitHead.from_checkpoint(expected_paths(output, category, method) / "checkpoint",
                                                                 fresh_features, feature_signature=plan["feature_signature"])
                detectors[method] = detector
                setup_seconds = time.perf_counter() - started
                resources_path = expected_paths(output, category, method) / "resources.json"
                formal_resources = json.loads(resources_path.read_text(encoding="utf-8")) if resources_path.exists() else {}
                setup_records.append({"category": category, "method": method,
                                      "detector_setup_seconds": setup_seconds,
                                      "setup_kind": "load/copy reference images" if method.startswith("template") else "load frozen fitted checkpoint; fitting excluded",
                                      "historical_full_fit_wall_seconds": formal_resources.get("fit_wall_seconds_this_attempt"),
                                      "historical_training_seconds": getattr(detector, "resources", {}).get("training_seconds",
                                          getattr(detector, "resources", {}).get("training_seconds_including_frozen_features")),
                                      "historical_training_image_count": getattr(detector, "resources", {}).get("training_image_count")})
            reference_scores = {}
            for method in METHODS:
                predictions = json.loads((expected_paths(output, category, method) / "predictions.json").read_text(encoding="utf-8"))
                reference_scores[method] = np.array([predictions[f"calibration/{p.name}"]["score"] for p in query_paths])
            first_round_scores = {}
            for repetition in range(4):
                order = list(METHODS)
                rng.shuffle(order)
                for method in order:
                    # Match each formal inference process. CAE requires its
                    # deterministic convolution policy; DINO's patch embedding
                    # also uses convolution and retains the formal C defaults.
                    torch.backends.cudnn.deterministic = method == "normal_cae"
                    torch.backends.cudnn.benchmark = False
                    # This placement is outside the timer and separates active
                    # GPU footprint from other preloaded optional models.
                    wrapper.model.to("cuda" if method == "cutpaste_head" else "cpu")
                    detectors["normal_cae"].model.to("cuda" if method == "normal_cae" else "cpu")
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    cv2.setNumThreads(4)
                    detector = detectors[method]
                    seconds, scores = [], []
                    with memory_sample() as observed_memory:
                        for path in query_paths:
                            if method in GPU_METHODS:
                                torch.cuda.synchronize()
                            started = time.perf_counter()
                            score, raw = detector.predict(path)
                            if method in GPU_METHODS:
                                torch.cuda.synchronize()
                            seconds.append(time.perf_counter() - started)
                            if not np.isfinite(score) or not np.isfinite(raw).all():
                                raise ValueError("Nonfinite timed prediction")
                            scores.append(float(score))
                    scores_array = np.asarray(scores)
                    difference = float(np.max(np.abs(scores_array - reference_scores[method])))
                    try:
                        np.testing.assert_allclose(scores_array, reference_scores[method], atol=1e-4, rtol=1e-5,
                                                   err_msg=f"Timed {category}/{method} differs from its formal calibration predictions")
                        if repetition == 0:
                            first_round_scores[method] = scores_array
                        else:
                            np.testing.assert_allclose(scores_array, first_round_scores[method], atol=1e-6, rtol=1e-6,
                                                       err_msg="Repeat timing changed prediction scores")
                    except AssertionError as error:
                        failure_path = output / ("benchmark_baselines_parity_failure_" +
                                                 datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
                        write_json(failure_path, {"plan": plan, "category": category, "method": method,
                                                  "repetition": repetition, "query_names": [p.name for p in query_paths],
                                                  "formal_scores": reference_scores[method].tolist(), "timed_scores": scores,
                                                  "warmup_scores": first_round_scores[method].tolist() if method in first_round_scores else None,
                                                  "max_score_difference_from_formal_calibration": difference,
                                                  "error": str(error), "action": "stopped; tolerances unchanged"})
                        raise
                    run_record = {"category": category, "method": method, "repetition": repetition,
                                  "warmup": repetition == 0, "order": order,
                                  "device": "CUDA" if method in GPU_METHODS else "CPU",
                                  "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                                  "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                                  "mean_seconds": float(np.mean(seconds)),
                                  "image_seconds": {p.name: float(t) for p, t in zip(query_paths, seconds)},
                                  "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                                  "max_score_difference_from_formal_calibration": difference,
                                  "score_sha256": hashlib.sha256(json.dumps(scores).encode()).hexdigest(),
                                  **observed_memory}
                    runs.append(run_record)
                    write_json(partial_path, {"plan": plan, "runs": runs, "setup": setup_records,
                                              "shared_model_load_seconds": shared_model_load_seconds,
                                              "complete": False, "updated_utc": datetime.now(timezone.utc).isoformat()})
                    print(f"BENCH {category}/{method} round{repetition} {run_record['mean_seconds'] * 1000:.3f}ms/image", flush=True)
            wrapper.model.to("cpu")
            detectors["normal_cae"].model.to("cpu")
            del detectors
    if engine.statistics["cache_hits"] != 0:
        raise RuntimeError("Cached features entered the claimed end-to-end benchmark")
    summary = []
    for method in METHODS:
        measured = [r for r in runs if r["method"] == method and not r["warmup"]]
        rounds = [float(np.mean([r["mean_seconds"] for r in measured if r["repetition"] == repetition]) * 1000)
                  for repetition in range(1, 4)]
        summary.append({"method": method, "device": "CUDA" if method in GPU_METHODS else "CPU",
                        "round_macro_ms": rounds, "mean_ms": float(np.mean(rounds)),
                        "std_ms": float(np.std(rounds, ddof=0)),
                        "peak_gpu_allocated_mb": max(r["peak_gpu_allocated_mb"] for r in measured),
                        "process_rss_peak_mb": max(r["process_rss_peak_mb"] for r in measured),
                        "max_score_difference_from_formal_calibration": max(r["max_score_difference_from_formal_calibration"] for r in measured)})
    result = {"plan": plan, "complete": len(runs) == len(categories) * len(METHODS) * 4,
              "runs": runs, "summary": summary, "setup": setup_records,
              "shared_model_load_seconds": shared_model_load_seconds,
              "feature_cache_statistics": engine.statistics,
              "scope": "formal six-category benchmark" if len(categories) == 6 else "partial-category diagnostic benchmark",
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    write_json(destination, result)
    print(json.dumps({"complete": result["complete"], "summary": summary}, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args()
    run(args.output, args.categories)
