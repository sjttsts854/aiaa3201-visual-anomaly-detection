"""Portable expanded demo, with independent calibration for interactive PCA.

Only completed native-raster experiments with verified inference assets are
offered. DINO query PCA resets before *every* image, including each of the 20
held-out normals used for this demo's threshold. Formal batch results are never
modified. The deployment engine never reads or writes frozen-feature caches.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "third_party/AnomalyDINO") not in sys.path:
    sys.path.insert(0, str(ROOT / "third_party/AnomalyDINO"))
from protocol import CATEGORIES, DATA, load_manifest, write_json
from extensions.reliability import selective_decision

OUTPUT = ROOT / "outputs/extensions_20261125"
CATALOG = ROOT / "demo_catalog.json"
CORE = ("anomalydino", "balanced_memory")
DINO = CORE + ("dino_multilayer", "dino_foreground", "dino_multilayer_balanced25")
METHODS = DINO + ("template_ssim", "template_ecc_rgb", "template_ecc_ssim", "normal_cae", "cutpaste_head")
WALKTHROUGH = {
    "candle": ("balanced_memory", 8), "capsules": ("dino_multilayer", 1),
    "cashew": ("dino_foreground", 8), "chewinggum": ("template_ssim", 8),
    "fryum": ("normal_cae", 0), "pipe_fryum": ("cutpaste_head", 8),
}
POLICY = "v1: DINO query PCA reset to seed0 before every image; twenty normals calibrated identically"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def local(path):
    """Catalog paths are project relative and cannot escape the unpacked root."""
    result = (ROOT / path).resolve()
    result.relative_to(ROOT)
    return result


def native_metrics_complete(metrics):
    keys = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_030")
    protocol = metrics.get("evaluation_protocol", {})
    return (all(isinstance(metrics.get(k), (float, int)) and np.isfinite(metrics[k]) for k in keys)
            and protocol.get("raster") == "native supplied raster; unchanged"
            and protocol.get("histogram_approximation") is False
            and protocol.get("score_normalization") == "none"
            and protocol.get("aupro_fpr_limit") == .3)


def _checkpoint_ready(method, folder):
    required = {"normal_cae": ("cae.pt", "cae.json"),
                "cutpaste_head": ("synthetic_head.npz", "synthetic_head.json", "synthetic_logits.json")}
    return all((folder / "checkpoint" / p).is_file() for p in required.get(method, ()))


def discover_configurations(require_calibration=True):
    """Return eligible entries, never fabricate missing experiments/calibration."""
    if CATALOG.is_file():
        entries = read_json(CATALOG)["configurations"]
    else:
        manifest = load_manifest()
        entries = []
        for category in CATEGORIES:
            record = manifest["categories"][category]
            for method in METHODS:
                for shot in ((0,) if method == "normal_cae" else (1, 8)):
                    run = (ROOT / "outputs" if method in CORE else OUTPUT / "runs") / method / category / f"shot_{shot}/seed_0"
                    metric = ((OUTPUT / "optional_legacy" / method / category / f"shot_{shot}/seed_0/metrics.json")
                              if method in CORE else run / "metrics.json")
                    try:
                        config, metrics = read_json(run / "config.json"), read_json(metric)
                    except FileNotFoundError:
                        continue
                    if not native_metrics_complete(metrics) or not _checkpoint_ready(method, run):
                        continue
                    names = record["references"][f"{shot}:0"] if shot else []
                    if config["references"] != names or metrics["test_count"] != sum(map(len, record["test"].values())):
                        raise ValueError(f"Experiment/manifest membership differs: {run}")
                    if method == "cutpaste_head" and config.get("score_transform") != "logit_before_aggregation":
                        continue  # Do not offer obsolete saturated-probability runs.
                    data_root = DATA if method in CORE else Path(config.get("data_root", OUTPUT / "missing"))
                    if not (data_root / category / "train/good").is_dir():
                        data_root = ROOT / "data/VisA_extended/1cls"
                    references = [data_root / category / "train/good" / n for n in names]
                    if not all(p.is_file() for p in references):
                        continue
                    entries.append({"category": category, "method": method, "shot": shot, "seed": 0,
                        "run_dir": relative(run), "config_path": relative(run / "config.json"),
                        "metrics_path": relative(metric), "data_root": relative(data_root),
                        "references": [relative(p) for p in references], "reference_names": names,
                        "calibration_names": record["calibration"],
                        "calibration_path": relative(OUTPUT / "demo" / method / category / f"shot_{shot}/seed_0/demo_calibration.json"),
                        "checkpoint_dir": relative(run / "checkpoint") if method in ("normal_cae", "cutpaste_head") else None,
                        "rendering": metrics.get("rendering", "dino"),
                        "training_regime": "128 extra normal images; no k-shot claim" if method == "normal_cae" else f"{shot} normal reference images",
                        "test_examples": {label: record["test"][label][0] for label in ("bad", "good")}})
    eligible = []
    for entry in entries:
        if not native_metrics_complete(read_json(local(entry["metrics_path"]))):
            continue
        if not all(local(p).is_file() for p in entry["references"]):
            continue
        if require_calibration:
            path = local(entry["calibration_path"])
            if not path.is_file():
                continue
            record = read_json(path)
            if record.get("complete") is not True or record.get("policy") != POLICY:
                continue
            if record.get("verification", {}).get("first_bad", {}).get("parity_passed") is not True:
                continue
        eligible.append(entry)
    return sorted(eligible, key=lambda e: (e["category"], METHODS.index(e["method"]), e["shot"]))


def select_entries(entries, categories=None, methods=None, shots=None):
    return [e for e in entries if (not categories or e["category"] in categories)
            and (not methods or e["method"] in methods)
            and (not shots or e["shot"] in shots or e["shot"] == 0)]


class ExpandedDetector:
    def __init__(self, entry, device="cuda", engine=None, require_calibration=True):
        self.entry, self.device = entry, device
        self.category, self.method, self.shot = entry["category"], entry["method"], entry["shot"]
        self.config = read_json(local(entry["config_path"]))
        self.metrics = read_json(local(entry["metrics_path"]))
        if not native_metrics_complete(self.metrics):
            raise ValueError("This experiment has no completed native-resolution evaluation")
        references = [local(p) for p in entry["references"]]
        if self.config["references"] != entry["reference_names"]:
            raise ValueError("Bundled reference names differ from experiment configuration")
        self.engine = engine
        source_paths = [ROOT / "extensions/demo_expanded.py"]
        if self.method in DINO or self.method == "cutpaste_head":
            from extensions.dino_engine import DinoFeatureEngine, DinoDetector
            self.engine = engine or DinoFeatureEngine(device=device, layers=(5, 11), cache_enabled=False)
            if self.engine.cache_enabled:
                raise ValueError("The deployment demo requires disabled feature caching")
            if self.engine.device != device:
                raise ValueError("Shared engine device differs from requested device")
            source_paths += [ROOT / "extensions/dino_engine.py", ROOT / "memory_selection.py"]
            if self.method in DINO:
                parameters = ({"method": self.method, "ratio": .25 if self.method == "balanced_memory" else 1., "layers": (11,)}
                              if self.method in CORE else self.config["parameters"])
                self.detector = DinoDetector(self.engine, references, seed=0, **parameters)
            else:
                from extensions.synthetic_logits import SyntheticLogitHead, feature_identity_signature
                self.detector = SyntheticLogitHead.from_checkpoint(local(entry["checkpoint_dir"]),
                    self.engine.feature_extractor, feature_signature=feature_identity_signature(self.engine.identity))
                source_paths += [ROOT / "extensions/baselines.py", ROOT / "extensions/synthetic_logits.py"]
        else:
            self.engine = None
            from extensions.baselines import TemplateEnhanced, ConvAutoencoderDetector
            source_paths += [ROOT / "extensions/baselines.py", ROOT / "template.py"]
            if self.method == "normal_cae":
                if self.config.get("training_image_count") != 128:
                    raise ValueError("The declared CAE demo requires the completed 128-normal regime")
                self.detector = ConvAutoencoderDetector.from_checkpoint(local(entry["checkpoint_dir"]), device=device)
            else:
                self.detector = TemplateEnhanced(references, mode=self.config["mode"], resolution=448)
        identity = {"policy": POLICY, "category": self.category, "method": self.method, "shot": self.shot,
            "config_sha256": sha_file(local(entry["config_path"])),
            "reference_sha256": {p.name: sha_file(p) for p in references},
            "source_sha256": {relative(p): sha_file(p) for p in source_paths},
            "device": device if self.method in DINO + ("cutpaste_head", "normal_cae") else "cpu"}
        if self.engine is not None:
            identity["feature_identity"] = self.engine.identity
        if entry["checkpoint_dir"]:
            identity["checkpoint_sha256"] = {p.name: sha_file(p) for p in sorted(local(entry["checkpoint_dir"]).iterdir())
                                               if p.is_file() and p.suffix in (".pt", ".npz", ".json")}
        self.identity = identity
        self.calibration = None
        if require_calibration:
            self.calibration = read_json(local(entry["calibration_path"]))
            if self.calibration.get("identity_sha256") != digest(identity):
                raise ValueError("Demo assets/runtime changed since calibration; rerun --calibrate using the original twenty normals")
            if not self.calibration.get("complete") or self.calibration.get("policy") != POLICY:
                raise ValueError("Interactive calibration is missing or incomplete")

    def predict_raw(self, path):
        if self.method in DINO:
            self.detector.reset_query_rng(0)
            return self.detector.predict(path, use_cache=False)
        if self.method == "normal_cae":
            # Match the recorded formal convolution runtime for every query,
            # including calibration and GUI uploads. Restore caller flags so
            # this CAE setting cannot leak into DINO or synthetic-head scoring.
            import torch
            with torch.backends.cudnn.flags(
                    enabled=torch.backends.cudnn.enabled,
                    benchmark=bool(self.config["cudnn_benchmark"]),
                    deterministic=bool(self.config["cudnn_deterministic"]),
                    allow_tf32=torch.backends.cudnn.allow_tf32):
                return self.detector.predict(path)
        return self.detector.predict(path)

    def predict(self, path, margin_band=.25):
        if self.calibration is None:
            raise ValueError("Complete independent demo calibration before prediction")
        start = time.perf_counter()
        score, raw = self.predict_raw(path)
        image = np.array(Image.open(path).convert("RGB"))
        result = selective_decision(score, self.calibration["scores"], margin_band=margin_band)
        result["selective_decision"] = result.pop("decision")
        result["decision"] = result["binary_decision"]  # Mandatory OK/NG remains visible.
        result.update({"category": self.category, "method": self.method, "shot": self.shot, "seed": 0,
            "references": self.entry["reference_names"], "training_regime": self.entry["training_regime"],
            "threshold_source": "95th percentile of twenty held-out normal images, scored with the identical interactive policy",
            "query_policy": POLICY, "feature_cache_enabled": False, "heatmap_limits": self.calibration["heatmap_limits"],
            "inference_seconds": time.perf_counter() - start, "source_image_sha256": sha_file(path),
            "formal_batch_threshold": self.metrics["demo_threshold"],
            "formal_batch_metrics_are_distinct_from_interactive_policy": True})
        if self.entry["rendering"] == "dino":
            from src.utils import dists2map
            amap = dists2map(raw, image.shape)
        else:
            import cv2
            amap = cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        return result, amap, image


def render_result(result, anomaly_map, image, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(image); axes[0].set_title("Product image")
    axes[1].imshow(image)
    low, high = result["heatmap_limits"]
    layer = axes[1].imshow(anomaly_map, cmap="magma", alpha=.65, vmin=low, vmax=high)
    axes[1].set_title("Raw anomaly map | fixed calibration scale")
    for axis in axes:
        axis.axis("off")
    figure.colorbar(layer, ax=axes[1], fraction=.04, pad=.02)
    figure.suptitle(f"{result['category']} | {result['method']} | OK/NG: {result['decision']} | Selective: {result['selective_decision']}\n"
                   f"Score {result['score']:.5f} | threshold {result['threshold']:.5f} | {result['training_regime']}", fontsize=11)
    figure.text(.5, .025, "Scores are not probabilities. UNCERTAIN requests review; the binary decision remains shown.", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .05, 1, .9))
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=120); plt.close(figure)
    return target


def _saved_raw(entry, label, name):
    run = local(entry["run_dir"])
    if entry["method"] in CORE:
        return run / f"anomaly_maps/seed=0/{entry['category']}/test/{label}/{Path(name).stem}.npy"
    return run / f"raw_maps/{label}/{Path(name).stem}.npy"


def calibrate_entries(entries, device="cuda", overwrite=False):
    """GPU work: run only when the controller grants the demo GPU stage."""
    engine = None
    outcomes = []
    for entry in entries:
        destination = local(entry["calibration_path"])
        detector = ExpandedDetector(entry, device=device, engine=engine, require_calibration=False)
        if detector.engine is not None:
            engine = detector.engine
        if destination.is_file() and not overwrite:
            previous = read_json(destination)
            if previous.get("complete") and previous.get("identity_sha256") == digest(detector.identity):
                outcomes.append({"category": entry["category"], "method": entry["method"], "shot": entry["shot"], "status": "reused verified demo calibration"})
                continue
            raise RuntimeError(f"Existing demo calibration differs; inspect before --overwrite-calibration: {destination}")
        names = entry["calibration_names"]
        if len(names) != 20 or set(names) & set(entry["reference_names"]):
            raise ValueError("Exactly twenty held-out nonreference calibration normals are required")
        category_root = local(entry["data_root"]) / entry["category"]
        scores, hashes, lows, highs = [], {}, [], []
        for name in names:
            path = category_root / "train/good" / name
            score, raw = detector.predict_raw(path)
            if not np.isfinite(score) or not np.isfinite(raw).all():
                raise ValueError("Nonfinite demo calibration result")
            scores.append(float(score)); hashes[name] = sha_file(path)
            lows.append(float(np.min(raw))); highs.append(float(np.max(raw)))
        predictions = read_json(local(entry["run_dir"]) / "predictions.json")
        formal_scores = [predictions[f"calibration/{n}"]["score"] for n in names]
        low, high = min(0., min(lows)), max(highs)
        if high <= low:
            high = low + 1e-6
        record = {"complete": False, "policy": POLICY, "identity": detector.identity,
            "identity_sha256": digest(detector.identity), "category": entry["category"], "method": entry["method"],
            "shot": entry["shot"], "seed": 0, "names": names, "source_sha256": hashes,
            "scores": scores, "threshold": float(np.percentile(scores, 95)),
            "threshold_rule": "95th percentile of twenty held-out normal scores",
            "calibration_used_to_fit_model": False, "heatmap_limits": [low, high],
            "heatmap_limits_rule": "fixed global min/max across twenty normal raw maps; vmin includes zero; display only",
            "formal_batch_threshold": detector.metrics["demo_threshold"],
            "calibration_score_max_abs_change_vs_batch": float(np.max(np.abs(np.array(scores) - formal_scores))),
            "formal_batch_metrics_unchanged": True, "created_utc": datetime.now(timezone.utc).isoformat()}
        detector.calibration = record
        verification = {}
        for label in ("bad", "good"):
            name = entry["test_examples"][label]
            image_path = category_root / "test" / label / name
            score, raw = detector.predict_raw(image_path)
            expected = predictions[f"{label}/{name}"]["score"]
            item = {"name": name, "image_sha256": sha_file(image_path), "interactive_score": float(score),
                    "formal_batch_score": expected, "score_absolute_difference": float(abs(score - expected)),
                    "parity_expected": label == "bad" or entry["method"] not in DINO}
            saved_map = _saved_raw(entry, label, name)
            if saved_map.is_file():
                expected_map = np.load(saved_map, allow_pickle=False)
                item["raw_map_max_absolute_difference"] = float(np.max(np.abs(raw - expected_map)))
                item["map_shape"] = list(raw.shape)
            if item["parity_expected"]:
                item["parity_passed"] = bool(abs(score - expected) <= 1e-5 and item.get("raw_map_max_absolute_difference", float("inf")) <= 1e-5)
                if not item["parity_passed"]:
                    write_json(destination.with_name("verification_failure.json"), item)
                    raise RuntimeError(f"Checkpoint inference differs from the saved first-query experiment: {entry['method']}/{entry['category']}/{entry['shot']}")
            else:
                item["parity_note"] = "Batch PCA advances with query order; arbitrary-image PCA resets. No universal batch-score parity is claimed."
            verification[f"first_{label}"] = item
            if WALKTHROUGH.get(entry["category"]) == (entry["method"], entry["shot"]):
                result, amap, rgb = detector.predict(image_path)
                result.update({"ground_truth": label, "source_image": relative(image_path),
                    "case_selection": "first sorted test image of this label; fixed before viewing its outcome",
                    "source": "fresh interactive-policy prediction with separately recomputed normal calibration"})
                target = destination.parent / f"walkthrough_{label}.png"
                render_result(result, amap, rgb, target); write_json(target.with_suffix(".json"), result)
        record["verification"] = verification; record["complete"] = True
        write_json(destination, record)
        print(f"Demo calibrated and verified: {entry['method']}/{entry['category']}/shot{entry['shot']}", flush=True)
        outcomes.append({"category": entry["category"], "method": entry["method"], "shot": entry["shot"], "status": "calibrated and first-query parity verified"})
    write_json(OUTPUT / "demo/calibration_latest_invocation.json", {"runs": outcomes, "count": len(outcomes), "policy": POLICY})
    return outcomes


def desktop(device="cuda"):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk
    import threading
    entries = discover_configurations()
    if not entries:
        raise RuntimeError("No fully evaluated, independently calibrated demo configurations are ready")
    window = tk.Tk(); window.title("AIAA3201 | Expanded industrial anomaly demo"); window.geometry("1240x820")
    controls = ttk.Frame(window, padding=12); controls.pack(fill="x")
    ttk.Label(controls, text="Select an evaluated configuration and open a product image. No image is uploaded.").pack(anchor="w")
    labels = [f"{e['category']} | {e['method']} | {e['training_regime']} | seed 0" for e in entries]
    selection = tk.StringVar(value=labels[0])
    combo = ttk.Combobox(controls, values=labels, textvariable=selection, state="readonly", width=110); combo.pack(side="left", pady=8)
    status = tk.StringVar(value="Binary OK/NG plus optional UNCERTAIN review. Scores are not probabilities. AnomalyCLIP is unavailable.")
    ttk.Label(window, textvariable=status, padding=12, wraplength=1180).pack(fill="x")
    preview = ttk.Label(window); preview.pack(fill="both", expand=True)
    detectors = OrderedDict(); shared_engine = None

    def finish(error, target=None, result=None):
        button.configure(state="normal"); combo.configure(state="readonly")
        if error:
            status.set("Prediction failed; no result was fabricated."); messagebox.showerror("Prediction failed", str(error)); return
        picture = Image.open(target); picture.thumbnail((1200, 650))
        photo = ImageTk.PhotoImage(picture); preview.configure(image=photo); preview.image = photo
        status.set(f"OK/NG: {result['decision']} | selective: {result['selective_decision']} | score {result['score']:.5f} | threshold {result['threshold']:.5f} | {result['inference_seconds']:.3f}s after model setup")

    def choose():
        source = filedialog.askopenfilename(title="Open product image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if not source:
            return
        index = labels.index(selection.get()); entry = entries[index]
        button.configure(state="disabled"); combo.configure(state="disabled"); status.set("Building references/loading checkpoint, then scoring the image locally...")
        def work():
            nonlocal shared_engine
            try:
                if index not in detectors:
                    detectors[index] = ExpandedDetector(entry, device=device, engine=shared_engine)
                    if detectors[index].engine is not None:
                        shared_engine = detectors[index].engine
                detectors.move_to_end(index)
                while len(detectors) > 3:
                    detectors.popitem(last=False)
                result, amap, rgb = detectors[index].predict(source)
                target = OUTPUT / "demo/live" / f"{entry['category']}_{entry['method']}_shot{entry['shot']}_{Path(source).stem}.png"
                render_result(result, amap, rgb, target); write_json(target.with_suffix(".json"), result)
                window.after(0, lambda: finish(None, target, result))
            except Exception as error:
                window.after(0, lambda e=error: finish(e))
        threading.Thread(target=work, daemon=True).start()
    button = ttk.Button(controls, text="Open image and detect", command=choose); button.pack(side="left", padx=8)
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--category", choices=CATEGORIES, default="candle")
    parser.add_argument("--method", choices=METHODS, default="balanced_memory")
    parser.add_argument("--shot", type=int, choices=(0, 1, 8), default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT / "demo/live/prediction.png")
    parser.add_argument("--margin-band", type=float, default=.25)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--overwrite-calibration", action="store_true")
    parser.add_argument("--categories", choices=CATEGORIES, nargs="+")
    parser.add_argument("--methods", choices=METHODS, nargs="+")
    parser.add_argument("--shots", choices=(1, 8), type=int, nargs="+")
    args = parser.parse_args()
    if args.list:
        candidates, ready = discover_configurations(False), discover_configurations(True)
        print(json.dumps({"native_evaluated_candidates": len(candidates), "calibrated_ready": len(ready), "configurations": ready,
                          "AnomalyCLIP": "blocked; official assets unavailable"}, indent=2)); return
    if args.calibrate:
        entries = select_entries(discover_configurations(False), args.categories, args.methods, args.shots)
        if not entries:
            raise RuntimeError("No completed native-resolution configurations match the calibration request")
        calibrate_entries(entries, args.device, args.overwrite_calibration); return
    if args.image is None:
        desktop(args.device); return
    matches = [e for e in discover_configurations() if (e["category"], e["method"], e["shot"]) == (args.category, args.method, args.shot)]
    if len(matches) != 1:
        raise ValueError("Selected configuration is not fully evaluated and independently calibrated")
    detector = ExpandedDetector(matches[0], args.device)
    result, amap, rgb = detector.predict(args.image, args.margin_band)
    render_result(result, amap, rgb, args.output); write_json(args.output.with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
