"""Independent, read-only readiness audit of the fixed normal-only follow-up."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from extensions.run_baselines import digest, write_json
from extensions.template_mechanism import ROOT, OUTPUT, DEST, sha, formal_directory


def audit():
    declared = json.loads((DEST / "plan.json").read_text(encoding="utf-8"))
    plan, signature = declared["plan"], declared["plan_sha256"]
    issues, missing = [], []
    if digest(plan) != signature:
        issues.append("Plan SHA256 mismatch")
    if (plan["expected_configuration_records"] != 216 or plan["clean_control_records"] != 72
            or plan["perturbed_records"] != 144 or plan["shots"] != [8]
            or plan["seeds"] != [0, 1, 2] or len(plan["categories"]) != 6 or len(plan["methods"]) != 4
            or len(plan["conditions"]) != 3):
        issues.append("Declared scope is not the authorized216-record grid")
    source_checks = {name: (ROOT / name).is_file() and sha(ROOT / name) == value
                     for name, value in plan["source_sha256"].items()}
    if not all(source_checks.values()):
        issues.append("Frozen source identity mismatch")
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    if sha(OUTPUT / "manifest.json") != plan["manifest_sha256"]:
        issues.append("Manifest changed")
    data_root = Path(manifest["data_root"])
    input_checks = {category: all((data_root / name).is_file() and sha(data_root / name) == value
                                  for name, value in files.items())
                    for category, files in plan["input_sha256"].items()}
    if not all(input_checks.values()):
        issues.append("Frozen input bytes changed")
    expected = {(method, category, seed, condition) for method in plan["methods"]
                for category in plan["categories"] for seed in plan["seeds"] for condition in plan["conditions"]}
    actual = set()
    for marker in (DEST / "runs").glob("*/*/seed_*/*/complete.json"):
        method, category, seed_directory, condition = marker.relative_to(DEST / "runs").parts[:4]
        actual.add((method, category, int(seed_directory.removeprefix("seed_")), condition))
    if actual - expected:
        issues.append(f"Unexpected complete configuration keys: {sorted(actual-expected)}")
    missing = [f"{m}/{c}/seed{s}/{v}" for m, c, s, v in sorted(expected-actual)]
    exact_groups, threshold_groups, score_count = set(), set(), 0
    failures = []
    for method, category, seed, condition in sorted(expected & actual):
        group = DEST / "runs" / method / category / f"seed_{seed}"
        directory = group / condition
        key = f"{method}/{category}/seed{seed}/{condition}"
        try:
            config = json.loads((directory / "config.json").read_text())
            metrics = json.loads((directory / "metrics.json").read_text())
            marker = json.loads((directory / "complete.json").read_text())
            predictions = json.loads((directory / "predictions.json").read_text())
            status = json.loads((directory / "status.json").read_text())
            for attempt in status.get("attempts", []):
                if "error" in attempt or "failed_utc" in attempt:
                    failures.append({"record": key, "attempt": attempt})
            if status["status"] != "complete":
                raise ValueError("Incomplete status")
            if config["plan_sha256"] != signature or marker["plan_sha256"] != signature or metrics["plan_sha256"] != signature:
                raise ValueError("Record not bound to locked plan")
            if (config["method"], config["category"], config["seed"], config["condition"]) != (method, category, seed, condition):
                raise ValueError("Configuration identity differs from directory")
            if marker["predictions_sha256"] != sha(directory / "predictions.json"):
                raise ValueError("Prediction hash mismatch")
            record = manifest["categories"][category]
            names = record["test"]["good"]
            if config["shot"] != 8 or config["references"] != record["references"][f"8:{seed}"] or config["calibration"] != record["calibration"]:
                raise ValueError("Reference/calibration identity differs")
            if set(predictions) != set(names) or len(predictions) != plan["normal_test_counts"][category]:
                raise ValueError("Normal test coverage differs")
            if config["query_names"] != names or metrics["normal_test_count"] != len(names) or marker["normal_test_count"] != len(names):
                raise ValueError("Normal query count/list mismatch")
            formal = formal_directory(method, category, seed)
            evidence = plan["formal_evidence_sha256"][f"{category}/{method}/seed_{seed}"]
            if any(sha(formal / name) != expected_hash for name, expected_hash in evidence.items()):
                raise ValueError("Original formal evidence changed")
            saved = json.loads((formal / "predictions.json").read_text())
            threshold = float(np.percentile([saved[f"calibration/{name}"]["score"] for name in record["calibration"]], 95))
            if config["clean_threshold"] != threshold or metrics["clean_threshold"] != threshold:
                raise ValueError("Clean calibration threshold changed")
            parity = json.loads((group / "clean_parity.json").read_text())
            if (not parity["exact"] or parity["plan_sha256"] != signature or parity["max_score_difference"] != 0
                    or parity["normal_test_count"] != len(names) or parity["calibration_count"] != 20):
                raise ValueError("Exact clean parity missing or incomplete")
            for name, value in predictions.items():
                clean = saved[f"good/{name}"]["score"]
                score = value["score"]
                if not np.isfinite(score) or value["clean_score"] != clean:
                    raise ValueError("Nonfinite score or different paired clean observation")
                if (value["false_positive"] != (score > threshold)
                        or value["clean_false_positive"] != (clean > threshold)
                        or value["score_change"] != score-clean):
                    raise ValueError("Per-image paired decision differs")
                if condition == "clean" and score != clean:
                    raise ValueError("Clean control was not reused exactly")
            values = list(predictions.values())
            fp = sum(p["false_positive"] for p in values)
            clean_fp = sum(p["clean_false_positive"] for p in values)
            expected_metrics = {"false_positives": fp, "clean_false_positives": clean_fp,
                                "fpr": fp/len(values), "clean_fpr": clean_fp/len(values),
                                "fpr_change": (fp-clean_fp)/len(values),
                                "new_false_positives": sum(p["false_positive"] and not p["clean_false_positive"] for p in values),
                                "resolved_false_positives": sum(not p["false_positive"] and p["clean_false_positive"] for p in values),
                                "mean_score_change": float(np.mean([p["score_change"] for p in values])),
                                "median_score_change": float(np.median([p["score_change"] for p in values]))}
            if any(not np.isclose(metrics[k], value, rtol=0, atol=1e-12) for k, value in expected_metrics.items()):
                raise ValueError("Stored metrics disagree with paired predictions")
            if metrics["false_negatives"] is not None or metrics["segmentation_metrics"] is not None:
                raise ValueError("Normal-only record claims unsupported metrics")
            exact_groups.add((method, category, seed))
            threshold_groups.add((method, category, seed))
            score_count += len(predictions)
        except (OSError, KeyError, ValueError, AssertionError) as error:
            issues.append(f"{key}: {type(error).__name__}: {error}")
    state = json.loads((DEST / "state.json").read_text()) if (DEST / "state.json").exists() else {}
    for attempt in state.get("attempts", []):
        if "error" in attempt or "failed_utc" in attempt:
            failures.append({"record": "whole_workload", "attempt": attempt})
    interruptions = [attempt for attempt in state.get("attempts", []) if "interrupted_utc" in attempt]
    normal_unique = sum(plan["normal_test_counts"].values())
    clean_records = sum(k[3] == "clean" for k in actual)
    perturbed_records = sum(k[3] != "clean" for k in actual)
    complete = (not missing and not issues and not failures and actual == expected and len(actual) == 216
                and clean_records == 72 and perturbed_records == 144 and len(exact_groups) == 72
                and len(threshold_groups) == 72 and score_count == 12960 and normal_unique == 360
                and state.get("status") == "complete")
    result = {"complete": complete, "expected_records": 216, "unique_records": len(actual),
              "clean_control_records": clean_records, "perturbed_records": perturbed_records,
              "failure_count": len(failures), "failed_attempts": failures,
              "failure_count_definition": "recorded experiment exceptions; external infrastructure interruptions reported separately",
              "infrastructure_interruption_count": len(interruptions), "interrupted_attempts": interruptions,
              "plan_sha256": signature, "source_checks_passed": all(source_checks.values()),
              "source_checks": source_checks, "input_checks_passed": all(input_checks.values()),
              "input_checks": input_checks, "exact_clean_parity_groups": len(exact_groups),
              "threshold_checks_passed": len(threshold_groups) == 72,
              "normal_test_images_unique": normal_unique, "normal_test_counts": plan["normal_test_counts"],
              "normal_query_scores": score_count, "missing_records": missing, "issues": issues,
              "post_hoc_design": plan["design"], "not_assessed": plan["not_assessed"],
              "audit_source_sha256": sha(__file__), "audited_utc": datetime.now(timezone.utc).isoformat()}
    write_json(DEST / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit()
    print(json.dumps({key: result[key] for key in ("complete", "expected_records", "unique_records", "failure_count", "normal_query_scores", "issues")}, indent=2))
    if args.require_complete and not result["complete"]:
        raise SystemExit(1)
