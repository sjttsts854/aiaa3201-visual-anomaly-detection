"""Post-hoc score-distribution audit; no detector or deployed threshold changes.

Scope: full and 25% balanced DINO, all twelve categories, 8 shots, seeds 0/1/2.
PCB4 was chosen after inspecting test outcomes and is explicitly illustrative.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import manifest_digest, write_json
from extensions.reliability import analyze_scores

EXPANDED = ROOT / "outputs/extensions_20261125"
OUTPUT = EXPANDED / "analysis/threshold_transfer"
METHODS = ("anomalydino", "balanced_memory")
LABELS = {"anomalydino": "Full bank", "balanced_memory": "Balanced 25%"}
QUANTILES = {"min": 0, "q05": 5, "q25": 25, "q50": 50,
             "q75": 75, "q90": 90, "q95": 95, "max": 100}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantiles(values):
    return {name: float(np.percentile(values, percentile, method="linear"))
            for name, percentile in QUANTILES.items()}


def fixed_plan(manifest):
    return {
        "analysis_type": "post-hoc descriptive analysis of existing predictions",
        "methods": list(METHODS), "categories": list(manifest["categories"]),
        "shot": 8, "seeds": [0, 1, 2], "expected_runs": 72,
        "deployed_threshold": "unchanged linear 95th percentile of the 20 held-out normal training scores",
        "decision": "NG iff raw image score is strictly greater than the calibration threshold",
        "test_quantiles": "descriptive only; never substituted for calibration threshold",
        "diagnostic_roc": "lowest empirical test FNR among ROC points with test FPR <= 0.05; evaluation-only, uses test labels, not a deployable threshold",
        "figure_category": "pcb4",
        "figure_selection": "chosen after observing high AUROC and high calibrated FNR; explicitly post-hoc, not a representative random example",
        "prohibited_inferences": ["no significance or p-value claims", "scores are not probabilities",
                                  "observed score mismatch does not establish a causal distribution shift"],
        "seed_interpretation": "seeds change reference images; calibration and test image sets are fixed, not independent calibration draws",
        "summary": "equal-category macro within each seed, then mean and population SD over the three seeds; raw score quantiles never pooled across categories",
        "manifest_sha256": sha_file(EXPANDED / "manifest.json"),
        "legacy_manifest_sha256": sha_file(ROOT / "outputs/reference_manifest.json"),
        "source_sha256": {name: sha_file(ROOT / name) for name in (
            "extensions/analyze_threshold_transfer.py", "extensions/reliability.py",
            "extensions/extra_metrics.py", "protocol.py")},
    }


def audit_manifest(manifest, legacy):
    """Check all filenames, calibration order and unchanged original splits."""
    data_root = Path(manifest["data_root"])
    for category, record in manifest["categories"].items():
        train = sorted(p.name for p in (data_root/category/"train/good").iterdir()
                       if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        assert train[:20] == record["calibration"], category
        for label in ("good", "bad"):
            actual = sorted(p.name for p in (data_root/category/"test"/label).iterdir()
                            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            assert actual == sorted(record["test"][label]), (category, label)
        if category in legacy["categories"]:
            for key in ("calibration", "references", "test"):
                assert record[key] == legacy["categories"][category][key], (category, key)
        for seed in range(3):
            references = record["references"][f"8:{seed}"]
            assert len(references) == len(set(references)) == 8
            assert set(references).isdisjoint(record["calibration"])
            assert set(references).issubset(train)


def analyze_run(method, category, seed, manifest, legacy):
    record = manifest["categories"][category]
    original = category in legacy["categories"]
    directory = ((ROOT/"outputs"/method) if original else (EXPANDED/"runs"/method))
    directory = directory/category/"shot_8"/f"seed_{seed}"
    config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
    predictions = json.loads((directory/"predictions.json").read_text(encoding="utf-8"))
    source_record = legacy["categories"][category] if original else record
    assert config["category_manifest_sha256"] == manifest_digest(source_record)
    assert config["references"] == record["references"][f"8:{seed}"]
    assert config["method"] == method and config["shot"] == 8 and config["seed"] == seed
    expected = {f"calibration/{name}" for name in record["calibration"]}
    expected |= {f"{label}/{name}" for label in ("good", "bad") for name in record["test"][label]}
    assert set(predictions) == expected, directory
    groups = {
        "calibration": [(name, predictions[f"calibration/{name}"]["score"]) for name in record["calibration"]],
        "normal_test": [(name, predictions[f"good/{name}"]["score"]) for name in record["test"]["good"]],
        "anomaly_test": [(name, predictions[f"bad/{name}"]["score"]) for name in record["test"]["bad"]],
    }
    values = {key: np.asarray([x[1] for x in items], dtype=np.float64) for key, items in groups.items()}
    assert all(np.isfinite(x).all() for x in values.values())
    calibration, good, bad = (values[k] for k in ("calibration", "normal_test", "anomaly_test"))
    assert len(calibration) == 20
    labels = np.r_[np.zeros(len(good), dtype=np.uint8), np.ones(len(bad), dtype=np.uint8)]
    result = analyze_scores(labels, np.r_[good, bad], calibration)
    threshold = float(np.percentile(calibration, 95, method="linear"))
    false_positives, false_negatives = int(np.sum(good > threshold)), int(np.sum(bad <= threshold))
    assert result["threshold"] == threshold
    assert result["operational"]["false_positives"] == false_positives
    assert result["operational"]["false_negatives"] == false_negatives
    metric_checks = []
    if (directory/"metrics.json").is_file():
        existing = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
        for key, expected_value in (("image_auroc", result["image_auroc"]),
                                    ("demo_threshold", threshold),
                                    ("demo_false_positives", false_positives),
                                    ("demo_false_negatives", false_negatives)):
            if key in existing:
                np.testing.assert_allclose(existing[key], expected_value, rtol=0, atol=1e-12)
                metric_checks.append(key)
    diagnostic = next(point for point in result["empirical_roc_operating_points"] if point["target_fpr"] == .05)
    q = {name: quantiles(x) for name, x in values.items()}
    row = {
        "method": method, "category": category, "shot": 8, "seed": seed,
        "calibration_count": len(calibration), "normal_test_count": len(good), "anomaly_test_count": len(bad),
        "image_auroc": result["image_auroc"], "image_ap": result["image_ap"],
        "threshold": threshold, "false_positives": false_positives, "false_negatives": false_negatives,
        "test_fpr": false_positives/len(good), "test_fnr": false_negatives/len(bad),
        "test_risk": (false_positives+false_negatives)/(len(good)+len(bad)),
        "diagnostic_roc_fnr_at_fpr_le_05": diagnostic["fnr"],
        "diagnostic_roc_achieved_fpr": diagnostic["achieved_fpr"],
        "calibration_q95_minus_normal_test_q95": threshold-q["normal_test"]["q95"],
        "calibration_median_minus_normal_test_median": q["calibration"]["q50"]-q["normal_test"]["q50"],
        "calibration_count_above_normal_test_q95": int(np.sum(calibration > q["normal_test"]["q95"])),
        "normal_test_fraction_le_calibration_q95": float(np.mean(good <= threshold)),
        "calibration_fraction_above_own_q95": float(np.mean(calibration > threshold)),
        **{f"{group}_{name}": value for group, entries in q.items() for name, value in entries.items()},
    }
    details = {
        **row, "source_directory": str(directory),
        "predictions_sha256": sha_file(directory/"predictions.json"),
        "config_sha256": sha_file(directory/"config.json"),
        "available_metric_fields_verified": metric_checks,
        "quantiles": q,
        "scores": {key: [{"filename": name, "score": float(score)} for name, score in items] for key, items in groups.items()},
        "highest_calibration_scores": [{"filename": name, "score": float(score)}
                                        for name, score in sorted(groups["calibration"], key=lambda x: x[1], reverse=True)[:3]],
        "diagnostic_roc_scope": "uses labeled test ROC only to assess achievable ranking at FPR<=5%; no threshold is deployed or changed",
    }
    return row, details


def summarize(rows, categories):
    fields = ("image_auroc", "image_ap", "test_fpr", "test_fnr", "test_risk",
              "diagnostic_roc_fnr_at_fpr_le_05", "diagnostic_roc_achieved_fpr", "threshold",
              "normal_test_q95", "calibration_q95_minus_normal_test_q95",
              "calibration_median_minus_normal_test_median", "calibration_count_above_normal_test_q95")
    category_rows = []
    for category in categories:
        for method in METHODS:
            records = [r for r in rows if r["category"] == category and r["method"] == method]
            assert {r["seed"] for r in records} == {0, 1, 2}
            item = {"category": category, "method": method, "seed_count": len(records)}
            for field in fields:
                numbers = [r[field] for r in records]
                item[field+"_mean"] = float(np.mean(numbers))
                item[field+"_sd"] = float(np.std(numbers, ddof=0))
            category_rows.append(item)
    macro = []
    for method in METHODS:
        entry = {"method": method, "category_count": len(categories), "seed_count": 3}
        for field in fields[:7]:
            per_seed = [float(np.mean([r[field] for r in rows if r["method"] == method and r["seed"] == seed]))
                        for seed in range(3)]
            entry[field] = {"mean": float(np.mean(per_seed)), "population_sd": float(np.std(per_seed)), "per_seed": per_seed}
        macro.append(entry)
    return category_rows, macro


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(details, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 7.3), sharex=True, sharey=True)
    colors = {"calibration": "#7b3294", "normal_test": "#2166ac", "anomaly_test": "#d6604d"}
    names = {"calibration": "Calibration normals (n=20)", "normal_test": "Test normals (n=101)",
             "anomaly_test": "Test anomalies (n=100)"}
    for row_index, method in enumerate(METHODS):
        for seed in range(3):
            item = next(r for r in details if r["method"] == method and r["category"] == "pcb4" and r["seed"] == seed)
            ax = axes[row_index, seed]
            for group in colors:
                scores = np.sort([entry["score"] for entry in item["scores"][group]])
                x = np.r_[scores[0], scores]
                y = np.r_[0, np.arange(1, len(scores)+1)/len(scores)]
                ax.step(x, y, where="post", color=colors[group], lw=1.7, label=names[group])
            ax.axvline(item["threshold"], color="#333333", lw=1.5, ls="--", label="Fixed calibration threshold")
            ax.set_title(f"{LABELS[method]} | seed {seed}", fontsize=11, pad=9)
            annotation = (f"AUROC {item['image_auroc']*100:.2f}%\n"
                          f"Fixed FPR / FNR {item['test_fpr']*100:.2f} / {item['test_fnr']*100:.1f}%\n"
                          f"ROC FNR at FPR <=5%: {item['diagnostic_roc_fnr_at_fpr_le_05']*100:.1f}%")
            ax.text(.98, .06, annotation, ha="right", va="bottom", transform=ax.transAxes,
                    fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 2})
            ax.set_ylim(-.025, 1.04)
            ax.grid(axis="y", color="#dddddd", lw=.6)
            if row_index == 1:
                ax.set_xlabel("Raw image anomaly score")
            if seed == 0:
                ax.set_ylabel("Empirical cumulative fraction")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .93), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("PCB4: strong ranking does not ensure useful fixed-threshold recall", y=.995, fontsize=15)
    fig.text(.5, .955, "Post-hoc illustration; the threshold remains the 95th percentile of 20 held-out normals",
             ha="center", fontsize=10)
    fig.text(.5, .012, "ROC FNR uses labeled test data for diagnosis only. Scores are unnormalized and are not probabilities.",
             ha="center", fontsize=9, color="#444444")
    fig.subplots_adjust(top=.80, bottom=.10, hspace=.29, wspace=.16)
    for suffix in ("png", "pdf"):
        fig.savefig(output/f"pcb4_score_distributions.{suffix}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def markdown_report(category_rows, rows, macro, output):
    def summary(category, method):
        return next(r for r in category_rows if r["category"] == category and r["method"] == method)
    pcb4, pcb3, macaroni2 = [summary(c, "anomalydino") for c in ("pcb4", "pcb3", "macaroni2")]
    lines = ["# Threshold transfer: ranking and fixed OK/NG decisions", "",
        "Post-hoc audit of all 12 categories, full and balanced-25% DINO, 8 shots, seeds 0/1/2 (72 runs). "
        "No model, preprocessing, reference bank, calibration image, decision threshold or rejection rule was changed. "
        "PCB4 was selected after observing its high AUROC and high calibrated FNR; the figure is illustrative rather than a randomly selected example.", "",
        "The deployed rule remains `NG iff score > percentile(calibration20, 95, method='linear')`. "
        "Normal-test quantiles are descriptions, not replacement thresholds. The diagnostic ROC column uses labeled test data "
        "to report the lowest FNR at an empirical FPR no greater than 5%; it is not a deployment result or a test-selected policy.", "",
        "## Observations", "",
        f"- Full-bank PCB4 has {pcb4['image_auroc_mean']*100:.3f}% mean image AUROC but "
        f"{pcb4['test_fnr_mean']*100:.3f}% calibrated FNR and {pcb4['test_fpr_mean']*100:.3f}% FPR. "
        f"The diagnostic test-ROC FNR at FPR<=5% is {pcb4['diagnostic_roc_fnr_at_fpr_le_05_mean']*100:.3f}%. "
        "These measurements demonstrate useful ranking that is poorly matched to this fixed operating threshold.",
        "- For PCB4 full-bank seeds 0/1/2, calibration thresholds are " +
        "/".join(f"{r['threshold']:.5f}" for r in rows if r['method']=='anomalydino' and r['category']=='pcb4') +
        "; normal-test 95th percentiles are " +
        "/".join(f"{r['normal_test_q95']:.5f}" for r in rows if r['method']=='anomalydino' and r['category']=='pcb4') +
        ". The high calibration upper tail places the unchanged threshold above many abnormal test scores.",
        f"- Full-bank PCB3 has {pcb3['test_fnr_mean']*100:.3f}% calibrated FNR versus "
        f"{pcb3['diagnostic_roc_fnr_at_fpr_le_05_mean']*100:.3f}% diagnostic ROC FNR. "
        f"Macaroni2 has {macaroni2['image_auroc_mean']*100:.3f}% AUROC and "
        f"{macaroni2['diagnostic_roc_fnr_at_fpr_le_05_mean']*100:.3f}% diagnostic ROC FNR, "
        "showing that threshold placement alone does not explain every difficult category.", "",
        "A mismatch between calibration and normal-test score distributions is directly observable. "
        "Distribution drift or an unrepresentative small calibration sample are plausible interpretations, not proven causes. "
        "The sample consists of the first 20 sorted normal training files and is fixed across seeds. "
        "For 20 samples, the linear 95th percentile is 95% of the second-highest score plus 5% of the highest; "
        "a few upper-tail calibration cases can therefore materially affect this rule. "
        "The three seeds vary reference banks, not calibration draws. No p-values, confidence intervals, "
        "probability calibration or target-FPR guarantee are inferred.", "",
        "![PCB4 empirical score distributions](pcb4_score_distributions.png)", "",
        "## Category results", "",
        "Values are percentages and mean ± population SD across the three reference seeds. "
        "FPR/FNR use the unchanged normal-calibrated threshold. ROC FNR is diagnostic only.", "",
        "| Category | Method | AUROC | Fixed FPR | Fixed FNR | Diagnostic ROC FNR @ FPR<=5% |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for item in category_rows:
        def fmt(key):
            return f"{item[key+'_mean']*100:.3f} ± {item[key+'_sd']*100:.3f}"
        lines.append(f"| {item['category']} | {LABELS[item['method']]} | {fmt('image_auroc')} | "
                     f"{fmt('test_fpr')} | {fmt('test_fnr')} | {fmt('diagnostic_roc_fnr_at_fpr_le_05')} |")
    lines += ["", "## Every seed", "",
        "Score quantiles below retain original units. A positive calibration-minus-test-normal Q95 difference "
        "means that the fixed threshold sits above the normal-test 95th percentile; this is descriptive and not a recommendation to change it.", "",
        "| Category | Method | Seed | Calibration Q95 | Normal-test Q95 | Fixed FPR (%) | Fixed FNR (%) | ROC FNR @ FPR<=5% (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in rows:
        lines.append(f"| {item['category']} | {LABELS[item['method']]} | {item['seed']} | {item['threshold']:.6f} | "
                     f"{item['normal_test_q95']:.6f} | {item['test_fpr']*100:.3f} | {item['test_fnr']*100:.3f} | "
                     f"{item['diagnostic_roc_fnr_at_fpr_le_05']*100:.3f} |")
    lines += ["", "## Reproduction and integrity", "",
        "Run `.venv\\Scripts\\python.exe -m extensions.analyze_threshold_transfer` from the project root. "
        "`per_seed.csv` contains all 72 rows and distribution quantiles; `category_summary.csv` contains all 24 category/method summaries; "
        "`results.json` retains filenames, raw scores, source hashes, calibration tails and every audit result. "
        "The source predictions were only read. Dataset filenames, first-20 calibration membership, reference disjointness, "
        "category manifest hashes, finite scores and exact prediction membership were verified. "
        "Available saved AUROC, threshold and error counts were independently cross-checked. "
        "Quantiles use raw image scores; scores are not normalized across images or treated as probabilities.", ""]
    (output/"findings.md").write_text("\n".join(lines), encoding="utf-8")


def run(output=OUTPUT):
    output = Path(output).resolve()
    if not output.is_relative_to((EXPANDED/"analysis").resolve()):
        raise ValueError("Use an analysis subdirectory; never overwrite source predictions")
    manifest = json.loads((EXPANDED/"manifest.json").read_text(encoding="utf-8"))
    legacy = json.loads((ROOT/"outputs/reference_manifest.json").read_text(encoding="utf-8"))
    plan = fixed_plan(manifest)
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output/"protocol.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Analysis source or protocol changed; preserve old outputs and choose a new output directory")
    write_json(plan_path, plan)
    audit_manifest(manifest, legacy)
    rows, details = [], []
    for category in manifest["categories"]:
        for method in METHODS:
            for seed in range(3):
                row, detail = analyze_run(method, category, seed, manifest, legacy)
                rows.append(row)
                details.append(detail)
    assert len(rows) == 72
    category_rows, macro = summarize(rows, list(manifest["categories"]))
    result = {"status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
              "protocol": plan, "run_count": len(rows), "category_summary": category_rows,
              "macro": macro, "runs": details,
              "audit": {"manifest_and_file_membership": "passed", "finite_scores_and_exact_prediction_keys": "passed",
                        "reference_calibration_disjointness": "passed", "config_manifest_hashes": "passed",
                        "available_metric_checks": sum(len(r["available_metric_fields_verified"]) for r in details),
                        "raw_predictions_modified": False, "gpu_used": False}}
    write_json(output/"results.json", result)
    write_csv(output/"per_seed.csv", rows)
    write_csv(output/"category_summary.csv", category_rows)
    markdown_report(category_rows, rows, macro, output)
    make_figure(details, output)
    print(json.dumps({"status": "complete", "runs": 72, "output": str(output), "audit": result["audit"], "macro": macro}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
