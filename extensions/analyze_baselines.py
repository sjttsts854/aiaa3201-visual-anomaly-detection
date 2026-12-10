"""Descriptive diagnostics of fixed optional runs; never fits/selects a model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from extensions.run_baselines import write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/extensions_20261125"
METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_030")
METHODS = {"template_ssim": (1, 8), "template_ecc_rgb": (1, 8),
           "template_ecc_ssim": (1, 8), "normal_cae": (0,), "cutpaste_head": (1, 8)}


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "population_sd": float(values.std(ddof=0)),
            "seed_values": values.tolist()}


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    categories = manifest["required_categories"]
    rows, resources = [], {}
    for method, shots in METHODS.items():
        for category in categories:
            for shot in shots:
                for seed in range(3):
                    directory = OUTPUT / "runs" / method / category / f"shot_{shot}" / f"seed_{seed}"
                    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
                    if not status.get("inference_complete"):
                        raise ValueError(f"Incomplete formal inference: {directory}")
                    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                    key = (method, category, shot, seed)
                    resources[key] = json.loads((directory / "resources.json").read_text(encoding="utf-8"))
                    rows.append({"method": method, "category": category, "shot": shot, "seed": seed,
                                 **{k: metrics.get(k) for k in METRICS}})
    summaries, category_summaries = [], []
    for method, shots in METHODS.items():
        for shot in shots:
            selected = [r for r in rows if r["method"] == method and r["shot"] == shot]
            group = {"method": method, "shot": shot, "runs": len(selected),
                     "native_complete": all(r["pixel_auroc"] is not None for r in selected)}
            for metric in METRICS:
                group[metric] = (mean_sd([np.mean([r[metric] for r in selected if r["seed"] == seed])
                                         for seed in range(3)])
                                 if all(r[metric] is not None for r in selected) else None)
            summaries.append(group)
            for category in categories:
                per_class = [r for r in selected if r["category"] == category]
                category_summaries.append({"method": method, "shot": shot, "category": category,
                                           **{metric: mean_sd([r[metric] for r in per_class])
                                              if all(r[metric] is not None for r in per_class) else None
                                              for metric in METRICS}})
    cae_diagnostics, synthetic_diagnostics = [], []
    for row in rows:
        key = (row["method"], row["category"], row["shot"], row["seed"])
        resource = resources[key]
        if row["method"] == "normal_cae":
            cae_diagnostics.append({"category": row["category"], "seed": row["seed"],
                                    "image_auroc": row["image_auroc"],
                                    "training_image_count": resource["training_image_count"],
                                    "epochs": resource["epochs"],
                                    "training_steps": resource["training_steps"],
                                    "final_training_mse": resource["training_loss_by_epoch"][-1],
                                    "training_loss_by_epoch": resource["training_loss_by_epoch"]})
        if row["method"] == "cutpaste_head":
            synthetic_diagnostics.append({"category": row["category"], "seed": row["seed"],
                                          "shot": row["shot"], "image_auroc": row["image_auroc"],
                                          **{key: resource[key] for key in
                                             ("synthetic_images", "positive_training_patches", "negative_training_patches",
                                              "synthetic_images_without_positive_patches", "classifier_iterations",
                                              "classifier_converged", "extra_normal_images")}})
    changes = []
    for category in categories:
        values = {shot: [next(r["image_auroc"] for r in rows if r["method"] == "cutpaste_head"
                            and r["category"] == category and r["shot"] == shot and r["seed"] == seed)
                         for seed in range(3)] for shot in (1, 8)}
        differences = np.asarray(values[8]) - np.asarray(values[1])
        changes.append({"category": category, "k1": mean_sd(values[1]), "k8": mean_sd(values[8]),
                        "paired_k8_minus_k1": mean_sd(differences),
                        "positive_seed_changes": int((differences > 0).sum())})
    synthetic_groups = {r["shot"]: r for r in summaries if r["method"] == "cutpaste_head"}
    metric_changes = {metric: synthetic_groups[8][metric]["mean"] - synthetic_groups[1][metric]["mean"]
                      for metric in METRICS if synthetic_groups[1][metric] is not None and synthetic_groups[8][metric] is not None}
    geometry_path = OUTPUT / "qualitative/defect_geometry_analysis.json"
    scale_note = None
    if geometry_path.is_file():
        geometry_record = json.loads(geometry_path.read_text(encoding="utf-8"))
        geometry = [value for key, value in geometry_record["geometry"].items() if key.split("/")[0] in categories]
        expected_anomalies = sum(len(manifest["categories"][c]["test"]["bad"]) for c in categories)
        if geometry_record["status"] != "complete" or len(geometry) != expected_anomalies:
            raise ValueError("Existing native defect geometry analysis has incomplete scope")
        tiny = sum(value["defect_fraction"] <= .005 for value in geometry)
        scale_note = {"synthetic_nominal_area_fraction": [.02, .12], "real_anomalous_images": len(geometry),
                      "real_images_total_defect_area_le_0p5percent": tiny,
                      "real_tiny_image_fraction": tiny/len(geometry),
                      "geometry_source": geometry_path.relative_to(ROOT).as_posix(),
                      "geometry_source_sha256": hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                      "interpretation": "Observed nominal training/real-mask size mismatch; possible contributor, not an isolated causal ablation; no retuning"}
    result = {"purpose": "Post-hoc descriptive analysis only; no additional fitting, selection, or parameter changes",
              "categories": categories, "metric_scale": "fractions, not percentages",
              "standard_deviation": "population SD across the three seeds; macro averages categories equally before seed aggregation",
              "rows": rows, "summaries": summaries, "category_summaries": category_summaries,
              "cae_training_diagnostics": cae_diagnostics,
              "synthetic_training_diagnostics": synthetic_diagnostics,
              "synthetic_paired_shot_changes": changes,
              "synthetic_macro_metric_changes_k8_minus_k1": metric_changes,
              "synthetic_real_defect_scale_mismatch": scale_note,
              "native_complete": all(r["pixel_auroc"] is not None for r in rows),
              "interpretation_limits": [
                  "Three seeds describe variation and do not establish statistical significance.",
                  "Normal training reconstruction MSE and anomaly AUROC measure different objectives; neither test loss nor AUROC selected epochs.",
                  "Optimizer convergence on synthetic labels does not establish transfer to real defects.",
                  "Synthetic-domain mismatch and category/reference dependence are plausible explanations, not identified causal mechanisms.",
                  "CAE uses 128 normal training images and is not a matched k-shot comparison."]}
    destination = OUTPUT / "analysis"
    write_json(destination / "optional_baseline_findings.json", result)
    lines = ["# Optional baseline findings", "",
             "This is descriptive analysis of the fixed formal experiments. No additional models were fitted and no settings were selected from these results. Values below are percentages; ± denotes population SD across three seeds after equal class averaging.", "",
             f"Native pixel evaluation complete for all 162 runs: **{result['native_complete']}**. A pending group is omitted from pixel summaries instead of mixing incomplete categories.", "",
             "| Method | Shot marker | Image AUROC | Pixel AUROC | Pixel AP | AUPRO@0.30 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def display(value):
        return "pending" if value is None else f"{100*value['mean']:.2f} ± {100*value['population_sd']:.2f}"
    for row in summaries:
        lines.append(f"| {row['method']} | {row['shot']} | " + " | ".join(display(row[k]) for k in
                     ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_030")) + " |")
    lines += ["", "## Category and seed variation in CAE", "",
              "The CAE uses 128 normal training images per class, fixed 15 epochs, and no validation/test selection. Shot marker 0 indicates this separate data-budget regime.", "",
              "| Category | Image AUROC seeds 0 / 1 / 2 | Final training MSE seeds 0 / 1 / 2 |",
              "| --- | --- | --- |"]
    for category in categories:
        values = [r for r in cae_diagnostics if r["category"] == category]
        lines.append(f"| {category} | " + " / ".join(f"{100*r['image_auroc']:.2f}" for r in values)
                     + " | " + " / ".join(f"{r['final_training_mse']:.6f}" for r in values) + " |")
    lines += ["", "Candle reaches similarly low reconstruction MSE across seeds while its anomaly AUROC varies widely. The pipe_fryum seed-0 training curve plateaus at a substantially larger error than the other two seeds. All three runs remain included. These observations show that optimization of normal reconstruction alone does not guarantee defect ranking; the training trace alone does not prove a particular failure mechanism.", "",
              "## Synthetic head transfer from 1 to 8 references", "",
              "| Category | 1-shot image AUROC | 8-shot image AUROC | Paired mean change (pp) | Seeds improving |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for change in changes:
        lines.append(f"| {change['category']} | {display(change['k1'])} | {display(change['k8'])} | "
                     f"{100*change['paired_k8_minus_k1']['mean']:+.2f} | {change['positive_seed_changes']}/3 |")
    iterations = [max(r["classifier_iterations"]) for r in synthetic_diagnostics]
    lines += ["", f"All {len(synthetic_diagnostics)} classifiers completed; "
              f"{sum(r['classifier_converged'] for r in synthetic_diagnostics)} converged before the fixed 300-iteration limit. "
              f"Observed iteration range: {min(iterations)}–{max(iterations)}. "
              f"Synthetic images with no positive training patch: {sum(r['synthetic_images_without_positive_patches'] for r in synthetic_diagnostics)}. "
              "Per-run class counts, synthetic-image counts, and iteration diagnostics are preserved in the JSON and checkpoint resources.", "",
              "More normal references produce more synthetic training examples, but the learning target remains the generated patch corruption. Neither convergence nor extra synthetic examples guarantees transfer to natural industrial defects. The opposite category-level changes are consistent with reference/category dependence and possible synthetic-domain mismatch; they do not identify a causal explanation. The small overall 1-to-8-shot image-AUROC change should not be described as a significant improvement.", ""]
    if all(key in metric_changes for key in ("pixel_auroc", "pixel_ap", "aupro_030")):
        lines += [f"The native metrics show a tradeoff: from1 to8 references, macro pixel AUROC changes by{100*metric_changes['pixel_auroc']:+.2f}pp and pixel AP by{100*metric_changes['pixel_ap']:+.2f}pp, "
                  f"while AUPRO@0.30 changes by{100*metric_changes['aupro_030']:+.2f}pp. The head therefore should not be described as uniformly failing localization. "
                  "Pixel ranking, image-level aggregation, and low-FPR region coverage assess different outcomes. These are three-seed descriptive differences, not significance claims or evidence of a unique causal mechanism.", ""]
    if scale_note is not None:
        lines += [f"One observed scale mismatch may help interpret regional transfer: the prescribed CutPaste generator samples nominal rectangular areas of2–12% of the image, "
                  f"whereas{scale_note['real_images_total_defect_area_le_0p5percent']}/{scale_note['real_anomalous_images']} anomalous test images "
                  f"({100*scale_note['real_tiny_image_fraction']:.2f}%) have total ground-truth defect area at most0.5%. "
                  "This uses the existing native-mask geometry analysis after evaluation. It is a plausible contributor, not an isolated causal ablation; the synthesis settings were not retuned.", ""]
    lines += [
              "## Traceability", "",
              "The adjacent JSON contains every run, per-category summaries, all 18 CAE loss traces, and all 36 synthetic fitting diagnostics. Raw inputs are the unchanged per-run metrics/resources under `../runs/`. Companion figures show fixed CAE training traces and the paired synthetic-head shot comparison. No reported timing here substitutes for the separate isolated benchmark."]
    (destination / "optional_baseline_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_figures(cae_diagnostics, changes, categories, destination)
    print(json.dumps({"runs": len(rows), "native_complete": result["native_complete"],
                      "cae_runs": len(cae_diagnostics), "synthetic_runs": len(synthetic_diagnostics),
                      "classifier_iteration_range": [min(iterations), max(iterations)],
                      "output": str(destination / "optional_baseline_findings.md")}, indent=2))


def make_figures(cae, changes, categories, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#2866a0", "#d17922", "#4d8b55")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.9), constrained_layout=True)
    for axis, category in zip(axes.flat, categories):
        for row in (r for r in cae if r["category"] == category):
            axis.plot(range(1, len(row["training_loss_by_epoch"])+1), row["training_loss_by_epoch"],
                      color=colors[row["seed"]], label=f"seed {row['seed']}: AUROC {100*row['image_auroc']:.1f}%")
        axis.set(title=category, xlabel="Fixed training epoch", ylabel="Normal training MSE", yscale="log")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, frameon=False)
    fig.suptitle("CAE: normal reconstruction loss does not guarantee anomaly ranking", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"cae_fixed_training_diagnostics.{suffix}", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(9.7, 4.5), constrained_layout=True)
    positions = np.arange(len(categories))
    for shot, offset, color, marker in ((1, -.12, colors[0], "o"), (8, .12, colors[1], "s")):
        values = [r[f"k{shot}"] for r in changes]
        axis.errorbar(positions+offset, [100*r["mean"] for r in values],
                      yerr=[100*r["population_sd"] for r in values],
                      color=color, marker=marker, linestyle="none", capsize=4,
                      markersize=6, label=f"{shot}-shot: mean ± seed SD")
    axis.set(xticks=positions, xticklabels=categories, ylabel="Image AUROC (%)",
             title="Synthetic patch head: additional references do not ensure real-defect transfer")
    axis.set_ylim(0, 105)
    axis.grid(axis="y", alpha=.2)
    axis.legend(frameon=False, loc="lower right")
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"synthetic_paired_shot_diagnostics.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
