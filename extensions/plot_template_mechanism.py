"""Plot only the audited complete normal-only mechanism follow-up."""
from pathlib import Path
import json

import numpy as np

from extensions.run_baselines import write_json
from extensions.template_mechanism import DEST, sha


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = json.loads((DEST / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((DEST / "summary.json").read_text(encoding="utf-8"))
    if not result["complete"] or not audit["complete"] or result["plan_sha256"] != audit["plan_sha256"]:
        raise ValueError("Plots require the complete, audited216-record plan")
    methods = ("template", "template_ssim", "template_ecc_rgb", "template_ecc_ssim")
    labels = ("RGB", "SSIM", "ECC + RGB", "ECC + SSIM")
    conditions = ("clean", "brightness_0p7", "translation_xp03_ym03")
    condition_labels = ("Clean", "Brightness ×0.7", "Translation (+3%, −3%)")
    colors = ("#8b9199", "#2d77a8", "#cf7c29")
    lookup = {(row["method"], row["condition"]): row for row in result["aggregates"]}
    positions = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for i, (condition, label, color) in enumerate(zip(conditions, condition_labels, colors)):
        rows = [lookup[method, condition] for method in methods]
        axes[0].bar(positions + (i-1)*.24, [100*row["macro_fpr"] for row in rows], width=.22,
                    yerr=[100*row["macro_fpr_seed_sd"] for row in rows], color=color, label=label,
                    capsize=3, alpha=.95)
        if i:
            axes[1].bar(positions + (i-1.5)*.3, [100*row["macro_fpr_change"] for row in rows], width=.28,
                        yerr=[100*row["macro_fpr_change_seed_sd"] for row in rows], color=color,
                        capsize=3, label=label)
    max_rate = max(100*(row["macro_fpr"]+row["macro_fpr_seed_sd"]) for row in lookup.values())
    upper = max(10, 10*np.ceil(1.2*max_rate/10))
    axes[0].set(title="Absolute normal-test false-alarm rate", ylabel="Macro FPR (%)", ylim=(0, upper))
    axes[1].set(title="Paired effect at the unchanged clean threshold", ylabel="Change from clean FPR (percentage points)")
    axes[1].axhline(0, color="#555555", linewidth=.8)
    for axis in axes:
        axis.set_xticks(positions, labels)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Post-hoc normal-only diagnostic: six classes, 8-shot, three seeds; mean ± seed SD", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(DEST / f"mechanism_macro_fpr.{suffix}", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    write_json(DEST / "figure_provenance.json", {"plan_sha256": result["plan_sha256"],
               "results_sha256": sha(DEST / "results.json"), "audit_sha256": sha(DEST / "summary.json"),
               "plot_source_sha256": sha(Path(__file__)),
               "scope": "normal-only FPR; no false-negative/localization evidence; no model selection"})
    def pct(method, condition, key="macro_fpr"):
        return 100*lookup[method, condition][key]
    interpretation = (
        "# Interpretation of the fixed normal-only follow-up\n\n"
        f"At the original clean calibration thresholds, ECC+RGB reduces translated-image macro FPR from {pct('template',conditions[2]):.2f}% "
        f"for RGB to {pct('template_ecc_rgb',conditions[2]):.2f}%. Its translation-induced change is "
        f"{pct('template_ecc_rgb',conditions[2],'macro_fpr_change'):+.2f} pp, versus {pct('template',conditions[2],'macro_fpr_change'):+.2f} pp for RGB. "
        f"This conditional benefit has a tradeoff: clean FPR is {pct('template_ecc_rgb','clean'):.2f}% for ECC+RGB versus {pct('template','clean'):.2f}% for RGB.\n\n"
        f"Dimming gives SSIM a macro FPR of {pct('template_ssim',conditions[1]):.2f}% and ECC+SSIM {pct('template_ecc_ssim',conditions[1]):.2f}%, "
        f"compared with {pct('template',conditions[1]):.2f}% for RGB and {pct('template_ecc_rgb',conditions[1]):.2f}% for ECC+RGB. "
        "The SSIM rates decrease relative to their own clean rates. That is evidence of fewer normal false alarms under this fixed perturbation, "
        "not evidence of improved defect sensitivity: a downward anomaly-score shift could also hide defects, which this normal-only study cannot test.\n\n"
        "All observations use six categories and three seeds, with the originally fixed thresholds. The tables and figure retain seed variation and adverse effects. "
        "The study was selected after clean results, its parameters were locked before execution, and it is not a causal isolation of every internal mechanism or a production-domain evaluation. "
        "No model or threshold was retuned.\n"
    )
    (DEST / "interpretation.md").write_text(interpretation, encoding="utf-8")
    print(str(DEST / "mechanism_macro_fpr.png"))


if __name__ == "__main__":
    main()
