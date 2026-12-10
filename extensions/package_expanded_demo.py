"""Package independently calibrated, fully evaluated expanded-demo assets.

This script performs no model inference and needs no GPU. It refuses an
incomplete catalog: all six required categories, seed0, shots1/8 (CAE shot0),
all ten methods, independent demo calibration, and native pixel metrics.
Run only after the controller has finished the formal and demo GPU stages.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

from extensions.demo_expanded import (ROOT, OUTPUT, METHODS, DINO, CORE, WALKTHROUGH, POLICY,
    discover_configurations, read_json, sha_file, relative, local, digest)
from protocol import CATEGORIES, write_json
from extensions.demo_video import build_walkthrough

PACKAGE = "anomaly_demo_expanded"

README = """# Expanded industrial visual anomaly demo

On Windows, extract the archive into a short directory such as
`C:\\Users\\<username>\\cvdemo`, then open the contained anomaly_demo_expanded
folder. Deep extraction paths can exceed Windows' filename-length limit because
the bundled upstream source has nested modules. No administrator or registry
change is needed.

Run `python -m extensions.demo_expanded` from this directory. Select one of the
completed configurations, then open a product image of the selected category.
The app displays a raw anomaly score, the prescribed binary OK/NG decision, a
heatmap, and an optional UNCERTAIN review decision. Scores and confidence margins
are not probabilities. Images remain local.

## Included configurations

All six required VisA categories are included. The settings are seed0 and
1/8 normal references for full AnomalyDINO, foreground-budget25%, multi-layer
features, background suppression, multi-layer plus foreground-budget25%, SSIM,
ECC plus RGB, ECC plus SSIM, and the CutPaste-inspired synthetic logit head.
The convolutional autoencoder uses **128 extra normal training images**, 15
fixed epochs and seed0; `shot0` explicitly does not claim a k-shot comparison.
Only configurations with completed native-raster AUROC/AP/AUPRO0.30 and
independent interactive calibration appear in the application.

AnomalyCLIP and AnomalyCLIP/DINO fusion are not included: the official resources
could not be acquired after network permission was denied. No ordinary CLIP or
random checkpoint is substituted. See extensions/BLOCKERS.json.

## Environment and commands

The measured environment is Python3.12, torch2.11.0+cu130,
torchvision0.26.0+cu130, and an RTX5080. Create a local environment and install
`requirements-expanded.txt`, which includes `requirements-expanded-lock.txt`.
Install the recorded CUDA torch pair explicitly first; it must match the recorded
environment. This package includes the existing official DINOv2 ViT-S/14
backbone and source, plus trained synthetic/CAE checkpoints. Nothing downloads
automatically and inference never retrains a checkpoint.

```powershell
python -m pip install torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-expanded.txt
python -m extensions.demo_expanded
python -m extensions.demo_expanded --list
python -m extensions.demo_expanded --image examples/candle/bad.JPG --category candle --method balanced_memory --shot 8 --output outputs/prediction.png
```

Template methods run on CPU. DINO, synthetic-head and CAE configurations were
calibrated on CUDA. The synthetic head is bound to the actual backbone weights,
source hashes, layers, device type, and torch/torchvision versions; changing
them requires re-evaluation/calibration in the full project. The package checks
asset identities instead of silently mixing incompatible scores and thresholds.
The expanded audit observed imported NumPy2.0.1 but distribution metadata2.0.0;
the expanded lock records the imported version. Both observations are preserved
in outputs/extensions_20261125/runtime_import_versions.json and
environment_versions.json. The original dependency locks remain bundled only
for provenance. No environment package was changed during the experiments, and
a fresh reinstall of the expanded lock has not been tested on this machine.

## Calibration and reproducibility

DINO's randomized PCA background heuristic resets to seed0 before every upload,
so output does not depend on previous uploads. Each configuration's twenty
held-out normal images were **rescored under the same interactive policy**;
their 95th-percentile threshold is saved in demo_calibration.json. These normal
images are excluded from references and model fitting. Only their filenames,
hashes and scores are bundled; neither the twenty images nor the full test set
is needed for inference. Formal sequential-batch thresholds/results remain
unchanged and are separately retained in the archived metrics.

Calibration records include first-query score/map parity checks against the
formal run. This verifies those examples, not universal equivalence to the
sequential PCA stream. Feature caching is disabled for deployment. The optional
review rule uses a fixed0.25 calibration-IQR distance to the threshold, and does
not replace the required binary OK/NG output. Heatmap limits are fixed using the
twenty normal raw maps and do not rescale each query independently.
CAE prediction applies the formal experiment's recorded deterministic cuDNN
flags and restores the caller's flags afterward. An initial mismatch was caught
by the unchanged score/map tolerance; all prior records were archived and all114
configurations rescored. Runtime-policy diagnosis and source amendments are
included; fitted checkpoints and formal experimental results were unchanged.

The GUI keeps a small number of reference banks in memory. The displayed query
time includes image reading, preprocessing and scoring, after model/bank setup;
it is not the formal efficiency benchmark.

## Walkthrough and provenance

`representative_outputs/demo_walkthrough_expanded.mp4` is a H.264/AVC video rendered from
actual saved interactive predictions, not a live screen recording. It shows the
first sorted good and bad test examples for each of six categories, with methods
chosen in advance. The matching PNG/JSON files retain scores, decisions,
ground-truth labels, image hashes, and case-selection rules. These twelve images
are illustrative cases, not an evaluation sample or evidence of average quality.
The actual decoded codec and encoder/decoder backends are verified in
video_manifest.json. If H.264 is unavailable, that manifest identifies the VP9
WebM primary file and any explicitly labeled MPEG4-Part2 fallback.

VisA: Amazon Science, CC BY4.0, https://github.com/amazon-science/spot-diff
AnomalyDINO: Apache2.0, https://github.com/dammsi/AnomalyDINO
DINOv2: Apache2.0, https://github.com/facebookresearch/dinov2
Upstream licenses and source-version records are bundled. No student identity
has been invented. The package is prepared locally and has not been published.

SHA256SUMS.json hashes every payload file; verify_package.py checks them without
loading models. The legacy demo and submission/anomaly_demo.zip are preserved
in the main project; this archive is a separate expanded deliverable.
The identical expanded archive is also provided as submission/expanded/anomaly_demo.zip
to match the assignment's requested filename. See extensions/DEMO_BUILD.md for
the separate video build and full-frame validation commands.
"""

VERIFIER = '''"""Verify packaged assets without model inference or network access."""
import hashlib, json
from pathlib import Path
root = Path(__file__).resolve().parent
records = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
failed = []
for name, expected in records.items():
    path = (root / name).resolve()
    path.relative_to(root)
    if not path.is_file():
        failed.append({"file": name, "reason": "missing"}); continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        failed.append({"file": name, "reason": "SHA256 mismatch"})
print(json.dumps({"files": len(records), "failures": failed}, indent=2))
raise SystemExit(bool(failed))
'''


def expected_keys():
    return {(c, m, s) for c in CATEGORIES for m in METHODS for s in ((0,) if m == "normal_cae" else (1, 8))}


def inspect_readiness():
    entries = discover_configurations()
    available = {(e["category"], e["method"], e["shot"]) for e in entries}
    missing = sorted(expected_keys() - available)
    checks = []
    for e in entries:
        calibration = read_json(local(e["calibration_path"]))
        if calibration["identity"]["config_sha256"] != sha_file(local(e["config_path"])):
            checks.append({"configuration": [e["category"], e["method"], e["shot"]], "error": "configuration changed after calibration"})
        for path, expected in calibration["identity"]["source_sha256"].items():
            if not local(path).is_file() or sha_file(local(path)) != expected:
                checks.append({"configuration": [e["category"], e["method"], e["shot"]], "error": f"source changed: {path}"})
        for path in e["references"]:
            if sha_file(local(path)) != calibration["identity"]["reference_sha256"][Path(path).name]:
                checks.append({"configuration": [e["category"], e["method"], e["shot"]], "error": f"reference changed: {path}"})
        if e["checkpoint_dir"]:
            for name, expected in calibration["identity"].get("checkpoint_sha256", {}).items():
                path = local(e["checkpoint_dir"]) / name
                if not path.is_file() or sha_file(path) != expected:
                    checks.append({"configuration": [e["category"], e["method"], e["shot"]], "error": f"checkpoint changed: {name}"})
        if WALKTHROUGH.get(e["category"]) == (e["method"], e["shot"]):
            for label in ("bad", "good"):
                for suffix in (".png", ".json"):
                    path = local(e["calibration_path"]).parent / f"walkthrough_{label}{suffix}"
                    if not path.is_file():
                        checks.append({"configuration": [e["category"], e["method"], e["shot"]], "error": f"missing walkthrough: {path.name}"})
    return entries, {"ready": not missing and not checks, "expected_configurations": len(expected_keys()),
        "ready_configurations": len(available), "missing": missing, "asset_errors": checks}


def package():
    import hashlib
    entries, status = inspect_readiness()
    if not status["ready"]:
        raise RuntimeError("Expanded demo is not package-ready: " + json.dumps(status))
    video, frames, video_metadata = build_walkthrough(entries)
    assets = {}
    def add(path, target=None):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        target = target or relative(path)
        if target in assets and assets[target] != path:
            raise ValueError(f"Archive path collision: {target}")
        assets[target] = path
    for name in ("protocol.py", "template.py", "metrics.py", "memory_selection.py", "requirements-expanded.txt", "requirements-expanded-lock.txt", "requirements-lock.txt", "requirements-repro-lock.txt"):
        add(ROOT / name)
    for name in ("demo_expanded.py", "demo_video.py", "demo_unpacked_validation.py", "package_expanded_demo.py", "DEMO_BUILD.md", "dino_engine.py", "baselines.py", "synthetic_logits.py", "reliability.py", "extra_metrics.py", "BLOCKERS.json", "CLIP_PROVENANCE.md"):
        add(ROOT / "extensions" / name)
    if (ROOT / "extensions/__init__.py").is_file():
        add(ROOT / "extensions/__init__.py")
    for base in (ROOT / "third_party/AnomalyDINO", ROOT / ".cache/torch/hub/facebookresearch_dinov2_main"):
        for path in sorted(base.rglob("*")):
            if path.is_file() and not any(part in (".git", "__pycache__", ".pytest_cache", ".mypy_cache") for part in path.relative_to(base).parts):
                add(path)
    add(ROOT / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
    add(ROOT / "outputs/source_versions.json")
    for name in ("runtime_import_versions.json", "environment_versions.json"):
        add(OUTPUT / name)
    for name in ("cae_runtime_policy_amendment.json", "cae_runtime_diagnosis/diagnosis.json", "cae_runtime_diagnosis/adapter_context_verification.json"):
        add(OUTPUT / "demo" / name)
    for entry in entries:
        for key in ("config_path", "metrics_path", "calibration_path"):
            add(local(entry[key]))
        for path in entry["references"]:
            add(local(path))
        if entry["checkpoint_dir"]:
            for path in sorted(local(entry["checkpoint_dir"]).iterdir()):
                if path.is_file() and path.suffix in (".pt", ".npz", ".json"):
                    add(path)
    for entry, label, path, result in frames:
        add(path, f"representative_outputs/{entry['category']}_{label}.png")
        add(path.with_suffix(".json"), f"representative_outputs/{entry['category']}_{label}.json")
        source = local(result["source_image"])
        if sha_file(source) != result["source_image_sha256"]:
            raise ValueError("Walkthrough source image changed")
        add(source, f"examples/{entry['category']}/{label}{source.suffix}")
    add(video, f"representative_outputs/{video.name}")
    for extra in video_metadata.get("additional_files", []):
        add(video.parent / extra["name"], f"representative_outputs/{extra['name']}")
    for name in ("video_manifest.json", "video_validation.json", "video_poster.png", "video_storyboard.png"):
        add(video.parent / name, f"representative_outputs/{name}")
    catalog = {"version": 1, "scope": "six required categories, seed0, shots1/8; CAE128 normals shot0",
               "policy": POLICY, "feature_caching": False, "configurations": entries}
    generated = {
        "README_DEMO.md": README, "verify_package.py": VERIFIER,
        "demo_catalog.json": json.dumps(catalog, indent=2),
        "WALKTHROUGH.json": json.dumps(video_metadata, indent=2),
        "NOTICE.txt": json.dumps({"upstream": read_json(ROOT / "outputs/source_versions.json"),
            "dataset": "VisA, Amazon Science, CC BY4.0; https://github.com/amazon-science/spot-diff",
            "release": "local review artifact; not publicly published", "student_identity": "not supplied"}, indent=2),
        "launch_demo.bat": "@echo off\r\ncd /d \"%~dp0\"\r\npython -m extensions.demo_expanded\r\npause\r\n",
    }
    target = ROOT / "submission/anomaly_demo_expanded.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".zip.partial")
    hashes = {}
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in sorted(assets.items()):
            archive.write(path, f"{PACKAGE}/{name}"); hashes[name] = sha_file(path)
        for name, value in generated.items():
            encoded = value.encode("utf-8"); archive.writestr(f"{PACKAGE}/{name}", encoded)
            hashes[name] = hashlib.sha256(encoded).hexdigest()
        archive.writestr(f"{PACKAGE}/SHA256SUMS.json", json.dumps(hashes, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Expanded demo ZIP CRC check failed")
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(f"{PACKAGE}/{name}")).hexdigest() != expected:
                raise RuntimeError(f"Expanded demo payload hash mismatch: {name}")
        count = len(archive.namelist())
    temporary.replace(target)
    # Preserve the original submission/anomaly_demo.zip and provide the exact
    # required filename in an independent expanded-deliverables directory.
    import shutil
    submission_alias = ROOT / "submission/expanded/anomaly_demo.zip"
    submission_alias.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, submission_alias)
    if sha_file(submission_alias) != sha_file(target):
        raise RuntimeError("Expanded submission alias differs from the verified archive")
    result = {"path": str(target), "bytes": target.stat().st_size, "sha256": sha_file(target),
        "assignment_filename_path": str(submission_alias), "assignment_filename_is_identical": True,
        "members": count, "payload_files_verified": len(hashes), "crc_check": "passed", "payload_sha256_check": "passed",
        "configurations": len(entries), "video": video_metadata, "full_test_dataset_included": False,
        "feature_cache_included": False, "calibration_images_included": False, "created_utc": datetime.now(timezone.utc).isoformat(),
        "fresh_unpacked_inference": "pending separate verification; ZIP integrity alone does not establish inference"}
    write_json(OUTPUT / "demo/package_expanded.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--video-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        _, status = inspect_readiness(); print(json.dumps(status, indent=2)); return
    if args.video_only:
        video, _, metadata = build_walkthrough()
        print(json.dumps({"video": str(video), "validation": metadata["validation"]}, indent=2)); return
    package()


if __name__ == "__main__":
    main()
