"""Post-hoc, fixed normal-only template illumination/translation diagnostic.

The complete216-record plan is saved before inference. No fitting, parameter
search, new thresholds, GPU, anomaly images, or segmentation metrics are used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
from PIL import Image
import psutil
from threadpoolctl import threadpool_limits

from template import TemplateDifference
from extensions.baselines import TemplateEnhanced
from extensions.robustness import transform
from extensions.run_baselines import write_json, digest


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/extensions_20261125"
DEST = OUTPUT / "template_mechanism"
METHODS = ("template", "template_ssim", "template_ecc_rgb", "template_ecc_ssim")
CONDITIONS = ("clean", "brightness_0p7", "translation_xp03_ym03")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def formal_directory(method, category, seed):
    base = ROOT / "outputs" if method == "template" else OUTPUT / "runs"
    return base / method / category / "shot_8" / f"seed_{seed}"


def require_ram():
    free = psutil.virtual_memory().available / 2**30
    if free < 8:
        raise RuntimeError(f"Diagnostic paused by RAM guard: {free:.2f}GiB available, require8GiB")
    return free


def prepare_plan():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    preserved = json.loads((OUTPUT / "preserved_core_manifest.json").read_text(encoding="utf-8"))["files"]
    data_root = Path(manifest["data_root"])
    sources = {path.relative_to(ROOT).as_posix(): sha(path) for path in
               (Path(__file__), ROOT / "template.py", ROOT / "metrics.py", ROOT / "extensions/baselines.py",
                ROOT / "extensions/robustness.py")}
    if sources["template.py"] != preserved["template.py"] or sources["metrics.py"] != preserved["metrics.py"]:
        raise ValueError("Preserved legacy template/scoring source changed")
    inputs, evidence = {}, {}
    for category in manifest["required_categories"]:
        record = manifest["categories"][category]
        names = set(record["calibration"])
        for seed in range(3):
            names.update(record["references"][f"8:{seed}"])
        paths = [data_root / category / "train/good" / name for name in sorted(names)]
        paths += [data_root / category / "test/good" / name for name in record["test"]["good"]]
        inputs[category] = {p.relative_to(data_root).as_posix(): sha(p) for p in paths}
        for method in METHODS:
            for seed in range(3):
                directory = formal_directory(method, category, seed)
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                if (config["references"] != record["references"][f"8:{seed}"]
                        or config["category_manifest_sha256"] != digest(record)
                        or config["resolution"] != 448):
                    raise ValueError(f"Formal clean identity mismatch: {directory}")
                if method != "template" and config["baseline_source_sha256"] != sources["extensions/baselines.py"]:
                    raise ValueError("Frozen optional template implementation changed")
                files = (directory / "config.json", directory / "predictions.json")
                if method == "template":
                    for file in files:
                        if sha(file) != preserved[file.relative_to(ROOT).as_posix()]:
                            raise ValueError("Preserved clean template evidence changed")
                evidence[f"{category}/{method}/seed_{seed}"] = {p.name: sha(p) for p in files}
    plan = {"version": 1, "design": "post-hoc mechanism follow-up chosen after clean results; all perturbation settings fixed before this run",
            "categories": manifest["required_categories"], "methods": list(METHODS), "shots": [8], "seeds": [0, 1, 2],
            "conditions": list(CONDITIONS), "expected_configuration_records": 216,
            "clean_control_records": 72, "perturbed_records": 144,
            "normal_test_counts": {c: len(manifest["categories"][c]["test"]["good"]) for c in manifest["required_categories"]},
            "normal_test_names": {c: manifest["categories"][c]["test"]["good"] for c in manifest["required_categories"]},
            "brightness": "extensions.robustness.transform RGB float32 times0.7, clipped and rounded to uint8; severity1",
            "translation": {"dx": "+0.03 * native image width", "dy": "-0.03 * native image height",
                            "interpolation": "cv2.INTER_LINEAR", "border": "cv2.BORDER_REFLECT_101", "canvas": "unchanged"},
            "normal_masks": "all zero; nearest-neighbor translation remains all zero; no segmentation metrics are defined",
            "threshold": "unchanged95th percentile of original20 clean held-out normal calibration scores; NG iff score > threshold",
            "clean_reuse": "exact source/config/reference/input identity; every normal-test and calibration score recomputed for exact equality before control reuse",
            "metrics": ["normal-test FPR", "paired FPR change", "new false positives", "false positives resolved", "paired score differences"],
            "not_assessed": ["false negatives", "defect localization", "AUROC/AP", "real production-domain transfer"],
            "no_training": True, "test_based_selection": False, "save_raw_maps": False, "device": "CPU only",
            "threads": {"BLAS": 2, "OpenCV": 1}, "minimum_available_ram_gib": 8,
            "timing": "diagnostic mixed-load timing only; not isolated inference benchmark",
            "manifest_sha256": sha(OUTPUT / "manifest.json"), "source_sha256": sources,
            "input_sha256": inputs, "formal_evidence_sha256": evidence}
    path = DEST / "plan.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["plan"] != plan:
            raise ValueError("Refusing changed predeclared template diagnostic plan")
        return manifest, previous
    value = {"declared_utc": now(), "plan": plan, "plan_sha256": digest(plan)}
    write_json(path, value)
    return manifest, value


def transform_query(rgb, condition):
    rgb = np.asarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    zero = np.zeros((h, w), np.uint8)
    if condition == "brightness_0p7":
        changed, mask, _ = transform(rgb, zero, kind="brightness", severity=1)
        assert not mask.any()
        return changed
    if condition == "translation_xp03_ym03":
        affine = np.float32([[1, 0, .03*w], [0, 1, -.03*h]])
        changed = cv2.warpAffine(rgb, affine, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(zero, affine, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        assert not mask.any()
        return changed
    raise ValueError("Only the two predeclared perturbations are accepted")


def smoke_check():
    # Generated patterns only: no diagnostic observations precede plan locking.
    rgb = np.arange(40*60*3, dtype=np.uint16).reshape(40, 60, 3).astype(np.uint8)
    brightness = transform_query(rgb, "brightness_0p7")
    np.testing.assert_array_equal(brightness, np.rint(rgb.astype(np.float32)*.7).astype(np.uint8))
    translated = transform_query(rgb, "translation_xp03_ym03")
    assert translated.shape == rgb.shape and translated.dtype == np.uint8
    assert not np.array_equal(translated, rgb)
    np.testing.assert_array_equal(translated, transform_query(rgb, "translation_xp03_ym03"))
    write_json(DEST / "transform_validation.json", {"status": "passed", "generated_data_only": True,
               "checks": ["brightness matches frozen operator", "translation shape/dtype", "translation changes pattern",
                          "translation repeats exactly", "normal mask remains zero"], "completed_utc": now()})


def run_model(manifest, declared, category, method, seed):
    require_ram()
    record = manifest["categories"][category]
    category_root = Path(manifest["data_root"]) / category
    directory = formal_directory(method, category, seed)
    saved = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    clean = {name: float(saved[f"good/{name}"]["score"]) for name in record["test"]["good"]}
    calibration = {name: float(saved[f"calibration/{name}"]["score"]) for name in record["calibration"]}
    threshold = float(np.percentile(list(calibration.values()), 95))
    formal_metric = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if threshold != formal_metric["demo_threshold"]:
        raise ValueError("Frozen clean threshold does not match original metric")
    references = [category_root / "train/good" / name for name in record["references"][f"8:{seed}"]]
    detector = (TemplateDifference(references, resolution=448) if method == "template"
                else TemplateEnhanced(references, mode=method.removeprefix("template_"), resolution=448))
    group = DEST / "runs" / method / category / f"seed_{seed}"
    group.mkdir(parents=True, exist_ok=True)
    parity_path = group / "clean_parity.json"
    if parity_path.exists():
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
        if parity["plan_sha256"] != declared["plan_sha256"] or not parity["exact"]:
            raise ValueError("Invalid saved parity evidence")
    else:
        started = time.perf_counter()
        for label, scores in (("train/good", calibration), ("test/good", clean)):
            for name, expected in scores.items():
                actual, _ = detector.predict(category_root / label / name)
                if actual != expected:
                    raise ValueError(f"Exact clean parity failed: {method}/{category}/seed{seed}/{label}/{name}: {actual} vs {expected}")
        write_json(parity_path, {"plan_sha256": declared["plan_sha256"], "exact": True,
                                 "normal_test_count": len(clean), "calibration_count": len(calibration),
                                 "max_score_difference": 0, "seconds": time.perf_counter()-started,
                                 "completed_utc": now()})
    scratch = ROOT / "tmp/template_mechanism" / f"query_{os.getpid()}.png"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    completed = []
    try:
        for condition in CONDITIONS:
            require_ram()
            destination = group / condition
            config = {"plan_sha256": declared["plan_sha256"], "category": category, "method": method,
                      "shot": 8, "seed": seed, "condition": condition, "clean_threshold": threshold,
                      "normal_test_count": len(clean), "references": record["references"][f"8:{seed}"],
                      "calibration": record["calibration"], "query_names": list(clean)}
            config_path = destination / "config.json"
            if config_path.exists() and json.loads(config_path.read_text()) != config:
                raise ValueError("Refusing incompatible template mechanism record")
            write_json(config_path, config)
            predictions_path = destination / "predictions.json"
            predictions = json.loads(predictions_path.read_text()) if predictions_path.exists() else {}
            if set(predictions) - set(clean):
                raise ValueError("Unexpected normal test prediction")
            marker = destination / "complete.json"
            if marker.exists():
                previous = json.loads(marker.read_text())
                if (previous["plan_sha256"] != declared["plan_sha256"] or set(predictions) != set(clean)
                        or previous["predictions_sha256"] != sha(predictions_path)):
                    raise ValueError("Completed mechanism evidence changed")
                completed.append(json.loads((destination / "metrics.json").read_text()))
                continue
            status_path = destination / "status.json"
            old = json.loads(status_path.read_text()) if status_path.exists() else {}
            attempts = old.get("attempts", []) + [{"started_utc": now(), "resumed_predictions": len(predictions)}]
            write_json(status_path, {"status": "running", "attempts": attempts})
            try:
                for name, clean_score in clean.items():
                    if name in predictions:
                        continue
                    if condition == "clean":
                        score = clean_score
                        alignment = None
                    else:
                        with Image.open(category_root / "test/good" / name) as source:
                            rgb = np.array(source.convert("RGB"))
                        changed = transform_query(rgb, condition)
                        Image.fromarray(changed).save(scratch, compress_level=1)
                        score, _ = detector.predict(scratch)
                        alignment = getattr(detector, "last_alignment", None)
                    if not np.isfinite(score):
                        raise ValueError("Nonfinite normal-only diagnostic score")
                    predictions[name] = {"score": float(score), "clean_score": clean_score,
                                         "score_change": float(score-clean_score),
                                         "false_positive": bool(score > threshold),
                                         "clean_false_positive": bool(clean_score > threshold),
                                         "alignment": alignment}
                    if len(predictions) % 10 == 0:
                        write_json(predictions_path, predictions)
                        require_ram()
                write_json(predictions_path, predictions)
                values = list(predictions.values())
                false_positives = sum(p["false_positive"] for p in values)
                clean_fp = sum(p["clean_false_positive"] for p in values)
                alignment = [p["alignment"] for p in values if p["alignment"] is not None]
                metrics = {**config, "false_positives": false_positives, "fpr": false_positives/len(values),
                           "clean_false_positives": clean_fp, "clean_fpr": clean_fp/len(values),
                           "fpr_change": (false_positives-clean_fp)/len(values),
                           "new_false_positives": sum(p["false_positive"] and not p["clean_false_positive"] for p in values),
                           "resolved_false_positives": sum(not p["false_positive"] and p["clean_false_positive"] for p in values),
                           "mean_score_change": float(np.mean([p["score_change"] for p in values])),
                           "median_score_change": float(np.median([p["score_change"] for p in values])),
                           "alignment_attempts": len(alignment),
                           "alignment_fallbacks": sum(p.get("status") != "aligned" for p in alignment),
                           "false_negatives": None, "segmentation_metrics": None,
                           "scope": "normal-test-only; cannot evaluate FNR or localization"}
                write_json(destination / "metrics.json", metrics)
                attempts[-1]["finished_utc"] = now()
                write_json(status_path, {"status": "complete", "attempts": attempts, "prediction_count": len(values)})
                write_json(marker, {"plan_sha256": declared["plan_sha256"], "predictions_sha256": sha(predictions_path),
                                    "normal_test_count": len(values), "completed_utc": now()})
                completed.append(metrics)
                print(f"MECHANISM {method}/{category}/seed{seed}/{condition} FPR={metrics['fpr']:.4f}", flush=True)
            except Exception as error:
                write_json(predictions_path, predictions)
                attempts[-1]["failed_utc"] = now()
                attempts[-1]["error"] = f"{type(error).__name__}: {error}"
                write_json(status_path, {"status": "failed", "attempts": attempts, "traceback": traceback.format_exc()})
                raise
    finally:
        if scratch.exists():
            scratch.unlink()
    return completed


def summarize(records, declared):
    plan = declared["plan"]
    aggregates = []
    for method in METHODS:
        for condition in CONDITIONS:
            selected = [r for r in records if r["method"] == method and r["condition"] == condition]
            seed_fpr = [float(np.mean([r["fpr"] for r in selected if r["seed"] == seed])) for seed in range(3)]
            seed_delta = [float(np.mean([r["fpr_change"] for r in selected if r["seed"] == seed])) for seed in range(3)]
            aggregates.append({"method": method, "condition": condition, "macro_fpr": float(np.mean(seed_fpr)),
                               "macro_fpr_seed_sd": float(np.std(seed_fpr)), "macro_fpr_seed_values": seed_fpr,
                               "macro_fpr_change": float(np.mean(seed_delta)), "macro_fpr_change_seed_sd": float(np.std(seed_delta))})
    complete = len(records) == 216 and all(len([r for r in records if r["condition"] == c]) == 72 for c in CONDITIONS)
    result = {"plan_sha256": declared["plan_sha256"], "complete": complete, "configuration_records": len(records),
              "clean_control_records": sum(r["condition"] == "clean" for r in records),
              "perturbed_records": sum(r["condition"] != "clean" for r in records),
              "normal_test_counts": plan["normal_test_counts"], "normal_test_images_unique": sum(plan["normal_test_counts"].values()),
              "normal_query_scores": sum(r["normal_test_count"] for r in records),
              "all_clean_parity_exact": True, "all_clean_thresholds_unchanged": True,
              "records": records, "aggregates": aggregates,
              "scope": plan["design"], "not_assessed": plan["not_assessed"],
              "readiness": "ready" if complete else "incomplete", "completed_utc": now()}
    write_json(DEST / "results.json", result)
    lines = ["# Template illumination and translation mechanism diagnostic", "",
             "This normal-only follow-up was chosen after the clean results. Perturbations and scope were fixed before it ran; no model, threshold, or parameter was fitted or selected from the observations. All six classes, 8-shot references, and seeds0/1/2 are included. Each clean normal-test and calibration score was recomputed and required to equal its saved value exactly.", "",
             "The threshold remains the original clean20-normal95th percentile. Brightness uses the existing factor0.7 operator; translation moves by(+3% width,-3% height), with linear interpolation and reflected padding. Every mask is zero. These results measure false alarms only and cannot establish false-negative or localization performance.", "",
             "| Method | Condition | Macro FPR (%) ± seed SD | Paired change (pp) |",
             "| --- | --- | ---: | ---: |"]
    for row in aggregates:
        lines.append(f"| {row['method']} | {row['condition']} | {100*row['macro_fpr']:.2f} ± {100*row['macro_fpr_seed_sd']:.2f} | {100*row['macro_fpr_change']:+.2f} |")
    lines += ["", f"Completed{len(records)}/216 configuration records:72 clean controls and144 perturbed records. "
              f"All{result['normal_test_images_unique']} unique normal test images are included; records contain{result['normal_query_scores']} scores. "
              "Macro FPR gives each category equal weight before averaging seeds. Paired changes compare the same images, reference bank, seed, and fixed threshold. A smaller change alone need not mean a lower absolute false-alarm rate.", "",
              "Per-category counts, new/resolved false alarms, alignment fallbacks, exact clean parity evidence, original input/source identities, and every attempt are retained in the adjacent JSON/run folders. Neutral and adverse effects are preserved. This is a controlled synthetic perturbation study, not a claim of real production-domain transfer."]
    (DEST / "findings.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    manifest, declared = prepare_plan()
    smoke_check()
    if args.prepare_only:
        print(json.dumps({"plan_sha256": declared["plan_sha256"], "records": 216, "validation": "passed", "started_inference": False}), flush=True)
        return
    cv2.setNumThreads(1)
    initial_ram = require_ram()
    old_path = DEST / "state.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    attempts = old.get("attempts", []) + [{"started_utc": now(), "available_ram_gib": initial_ram}]
    records = []
    try:
        with threadpool_limits(limits=2):
            for category in manifest["required_categories"]:
                for seed in range(3):
                    for method in METHODS:
                        records.extend(run_model(manifest, declared, category, method, seed))
                        write_json(old_path, {"status": "running", "completed_records": len(records), "total_records": 216,
                                              "attempts": attempts, "updated_utc": now()})
        result = summarize(records, declared)
        if not result["complete"]:
            raise ValueError("Diagnostic did not fulfill its216-record plan")
        attempts[-1]["finished_utc"] = now()
        write_json(old_path, {"status": "complete", "completed_records": 216, "total_records": 216,
                              "attempts": attempts, "updated_utc": now()})
        print(json.dumps({"complete": True, "records": 216, "normal_query_scores": result["normal_query_scores"]}), flush=True)
    except Exception as error:
        attempts[-1]["failed_utc"] = now()
        attempts[-1]["error"] = f"{type(error).__name__}: {error}"
        write_json(old_path, {"status": "failed", "completed_records": len(records), "total_records": 216,
                              "attempts": attempts, "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
