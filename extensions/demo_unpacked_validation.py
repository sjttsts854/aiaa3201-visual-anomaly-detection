"""Fresh-unpacked model verification, scheduled after explicit GPU release.

The coordinator creates a new extraction directory, verifies the exact ZIP and
assignment-name alias, and launches isolated Python from the packaged source.
The child uses only bundled images/references/checkpoints, blocks network calls,
and disables feature caches. The coordinator then compares actual raw/native
maps and scores against existing measured first-query results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import traceback
import uuid
import zipfile

import numpy as np

from extensions.demo_expanded import (ROOT, OUTPUT, CORE, DINO, METHODS, ExpandedDetector,
    discover_configurations, read_json, local, relative, sha_file)
from protocol import write_json

# All ten deployed methods, with at least one actual prediction per method.
# These cases are fixed independently of their success/failure outcomes.
CASES = (
    ("candle", "anomalydino", 1),
    ("candle", "balanced_memory", 8),
    ("capsules", "dino_multilayer", 1),
    ("cashew", "dino_foreground", 8),
    ("capsules", "dino_multilayer_balanced25", 1),
    ("chewinggum", "template_ssim", 8),
    ("chewinggum", "template_ecc_rgb", 1),
    ("chewinggum", "template_ecc_ssim", 8),
    ("fryum", "normal_cae", 0),
    ("pipe_fryum", "cutpaste_head", 8),
)
ATOL = 1e-5


def _verify_payload(root):
    root = Path(root).resolve()
    inventory = read_json(root / "SHA256SUMS.json")
    for name, expected in inventory.items():
        path = (root / name).resolve()
        path.relative_to(root)
        if not path.is_file() or sha_file(path) != expected:
            raise ValueError(f"Extracted payload hash mismatch/missing file: {name}")
    return len(inventory)


def _find_entry(entries, category, method, shot):
    found = [e for e in entries if (e["category"], e["method"], e["shot"], e["seed"]) == (category, method, shot, 0)]
    if len(found) != 1:
        raise ValueError(f"Exactly one completed bundled configuration required: {category}/{method}/{shot}")
    return found[0]


def _case_name(category, method, shot):
    return f"{category}_{method}_shot{shot}"


def _safe_extract(archive, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Fresh extraction refuses to reuse an existing directory")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            parts = PurePosixPath(item.filename)
            if (parts.is_absolute() or ".." in parts.parts or not parts.parts
                    or parts.parts[0] != "anomaly_demo_expanded" or "\\" in item.filename):
                raise ValueError(f"Unsafe or unexpected archive path: {item.filename}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Symlinks are not allowed in the portable demo archive")
            target = (destination / Path(*parts.parts)).resolve()
            target.relative_to(destination)
            if os.name == "nt" and len(str(target)) > 220:
                raise ValueError("Extraction directory is too long for Windows source/bytecode paths; choose a shorter project path")
        if bundle.testzip() is not None:
            raise ValueError("Archive CRC verification failed before extraction")
        bundle.extractall(destination)
    root = destination / "anomaly_demo_expanded"
    _verify_payload(root)
    return root


def _block_network():
    import socket
    import urllib.request
    from urllib.error import URLError
    def blocked(*args, **kwargs):
        raise OSError("Network access is disabled during fresh-unpacked validation")
    def blocked_url(*args, **kwargs):
        # TorchHub catches URLError to resolve its already-bundled main/master
        # cache offline. Raise before DNS/socket work, rather than contacting it.
        raise URLError("Offline validation: use the bundled source and weights")
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    urllib.request.urlopen = blocked_url
    import torch.hub
    torch.hub.urlopen = blocked_url


def child_validation():
    """Internal mode; execute only in the fresh isolated extraction subprocess."""
    if os.environ.get("PROJECT2_UNPACKED_VALIDATION") != "1":
        raise RuntimeError("Child validation must be launched by the archive coordinator")
    if not sys.flags.isolated:
        raise RuntimeError("Fresh-unpacked validation requires isolated Python (-I)")
    expected_root = Path(os.environ["PROJECT2_UNPACKED_ROOT"]).resolve()
    if ROOT.resolve() != expected_root or Path.cwd().resolve() != expected_root:
        raise RuntimeError("Packaged modules or working directory are not inside the fresh extraction")
    if Path(os.environ["TORCH_HOME"]).resolve() != expected_root / ".cache/torch":
        raise RuntimeError("TORCH_HOME must point exclusively to bundled source/weights")
    _block_network()
    payload_count = _verify_payload(expected_root)
    entries = discover_configurations()
    if len(entries) != 114:
        raise ValueError("Fresh archive does not expose all114 complete demo configurations")
    output = expected_root / "validation_actual_outputs"; output.mkdir()
    engine = None; records = []
    for category, method, shot in CASES:
        entry = _find_entry(entries, category, method, shot)
        sources = sorted((expected_root / "examples" / category).glob("bad.*"))
        if len(sources) != 1:
            raise ValueError(f"One bundled actual defective example required for {category}")
        source = sources[0]
        detector = ExpandedDetector(entry, device="cpu" if method.startswith("template_") else "cuda", engine=engine)
        if detector.engine is not None:
            engine = detector.engine
            if engine.cache_enabled:
                raise RuntimeError("Feature caching must remain disabled")
        score, raw = detector.predict_raw(source)
        result, native, rgb = detector.predict(source)
        if abs(float(score) - result["score"]) > ATOL:
            raise ValueError("Repeated interactive prediction changed its score")
        if not np.isfinite(raw).all() or not np.isfinite(native).all():
            raise ValueError("Nonfinite inference output")
        stem = _case_name(category, method, shot)
        arrays = output / f"{stem}.npz"
        np.savez_compressed(arrays, raw=raw, native=native)
        record = {"category": category, "method": method, "shot": shot, "seed": 0,
            "device": detector.device, "source_image": relative(source), "source_image_sha256": sha_file(source),
            "result": result, "native_image_shape": list(rgb.shape), "raw_map_shape": list(raw.shape),
            "native_map_shape": list(native.shape), "arrays_path": relative(arrays), "arrays_sha256": sha_file(arrays),
            "feature_cache_enabled": False, "bundled_reference_paths": entry["references"],
            "bundled_checkpoint_dir": entry["checkpoint_dir"],
            "calibration_sha256": sha_file(local(entry["calibration_path"]))}
        write_json(output / f"{stem}.json", record); records.append(record)
        print(f"Fresh archive inference complete: {category}/{method}/{shot}", flush=True)
    module_paths = {}
    for name, module in list(sys.modules.items()):
        if name == "dinov2" or name.startswith(("dinov2.", "extensions.", "src.")) or name in ("protocol", "template", "metrics", "memory_selection"):
            filename = getattr(module, "__file__", None)
            if filename:
                module_path = Path(filename).resolve()
                module_path.relative_to(expected_root)
                module_paths[name] = str(module_path)
    cache_path = expected_root / "outputs/extensions/cache/dino_float32"
    if cache_path.exists():
        raise RuntimeError("Fresh validation unexpectedly created/read a feature cache")
    summary = {"complete": True, "cases": records, "case_count": len(records),
        "payload_files_verified": payload_count, "isolated_python": bool(sys.flags.isolated),
        "python_executable": sys.executable, "root": str(expected_root), "torch_home": os.environ["TORCH_HOME"],
        "network_disabled": True, "feature_cache_present": False, "module_paths": module_paths,
        "source_and_model_paths_within_extraction": True,
        "environment_note": "Existing project virtual environment supplies dependencies; code/data/weights come from the fresh archive, not a new dependency environment"}
    write_json(output / "child_validation.json", summary)
    return summary


def _expected_raw(entry):
    name = entry["test_examples"]["bad"]
    run = local(entry["run_dir"])
    if entry["method"] in CORE:
        return run / f"anomaly_maps/seed=0/{entry['category']}/test/bad/{Path(name).stem}.npy"
    return run / f"raw_maps/bad/{Path(name).stem}.npy"


def validate_archive(archive=None):
    """Run only after the parent controller releases the GPU to this stage."""
    archive = Path(archive or ROOT / "submission/anomaly_demo_expanded.zip").resolve()
    alias = ROOT / "submission/expanded/anomaly_demo.zip"
    final_record = OUTPUT / "demo/unpacked_validation.json"
    archive_hash = sha_file(archive)
    if not alias.is_file() or sha_file(alias) != archive_hash:
        raise ValueError("The exact-name assignment archive is missing or differs")
    entries = discover_configurations()
    if len(entries) != 114:
        raise ValueError("All114 local demo configurations must be ready before final archive validation")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    # Keep the fresh extraction short and inside the user's writable project.
    # C:/workspace was advertised but the actual OS denied it on this machine.
    short_root = (ROOT / "tmp").resolve()
    destination = short_root / f"p2v_{archive_hash[:8]}_{uuid.uuid4().hex[:6]}"
    destination.resolve().relative_to(short_root)
    status = {"complete": False, "archive_path": str(archive), "archive_sha256": archive_hash,
        "assignment_filename_path": str(alias), "assignment_filename_sha256": archive_hash,
        "fresh_extraction_directory": str(destination), "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(final_record, status)
    try:
        extracted_root = _safe_extract(archive, destination)
        env = dict(os.environ)
        env.update({"PROJECT2_UNPACKED_VALIDATION": "1", "PROJECT2_UNPACKED_ROOT": str(extracted_root),
            "TORCH_HOME": str(extracted_root / ".cache/torch"),
            "TORCH_EXTENSIONS_DIR": str(extracted_root / ".cache/torch_extensions"),
            "HF_HOME": str(extracted_root / ".cache/hf_unused"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        env.pop("PYTHONPATH", None)
        launcher = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('extensions.demo_unpacked_validation',run_name='__main__')"
        command = [sys.executable, "-I", "-c", launcher, str(extracted_root), "--child"]
        process = subprocess.run(command, cwd=extracted_root, env=env, check=False)
        status["gpu_process_exit_code"] = process.returncode
        if process.returncode:
            raise RuntimeError(f"Fresh-unpacked inference process exited with code{process.returncode}")
        child = read_json(extracted_root / "validation_actual_outputs/child_validation.json")
        if not child.get("complete") or child.get("case_count") != len(CASES):
            raise RuntimeError("Fresh inference did not finish every predeclared case")
        checks = []
        from src.utils import dists2map
        for record in child["cases"]:
            category, method, shot = record["category"], record["method"], record["shot"]
            entry = _find_entry(entries, category, method, shot)
            calibration = read_json(local(entry["calibration_path"]))
            expected = calibration["verification"]["first_bad"]
            if record["source_image_sha256"] != expected["image_sha256"]:
                raise ValueError("Unpacked prediction used a different test image")
            arrays_path = (extracted_root / record["arrays_path"]).resolve()
            arrays_path.relative_to(extracted_root)
            if sha_file(arrays_path) != record["arrays_sha256"]:
                raise ValueError("Fresh inference arrays changed before comparison")
            with np.load(arrays_path, allow_pickle=False) as arrays:
                actual_raw = arrays["raw"]; actual_native = arrays["native"]
            expected_path = _expected_raw(entry)
            expected_raw = np.load(expected_path, allow_pickle=False)
            expected_native = dists2map(expected_raw, tuple(record["native_image_shape"]))
            if expected_raw.shape != actual_raw.shape or expected_native.shape != actual_native.shape:
                raise ValueError("Fresh inference map shape differs from the measured reference")
            raw_difference = float(np.max(np.abs(actual_raw - expected_raw)))
            native_difference = float(np.max(np.abs(actual_native - expected_native)))
            score_difference = abs(record["result"]["score"] - expected["interactive_score"])
            threshold_difference = abs(record["result"]["threshold"] - calibration["threshold"])
            agreement = max(raw_difference, native_difference, score_difference, threshold_difference) <= ATOL
            check = {"category": category, "method": method, "shot": shot, "seed": 0, "device": record["device"],
                "source_image_sha256": record["source_image_sha256"], "score": record["result"]["score"],
                "expected_score": expected["interactive_score"], "score_absolute_difference": score_difference,
                "threshold_absolute_difference": threshold_difference, "raw_map_max_absolute_difference": raw_difference,
                "native_map_max_absolute_difference": native_difference, "raw_map_shape": list(actual_raw.shape),
                "native_map_shape": list(actual_native.shape), "absolute_tolerance": ATOL,
                "score_map_agreement": agreement, "expected_raw_map_sha256": sha_file(expected_path),
                "actual_arrays_sha256": record["arrays_sha256"], "actual_arrays_path": str(arrays_path),
                "comparison_scope": "one fixed first-defect query; not exhaustive arbitrary-image parity"}
            checks.append(check)
            if not agreement:
                status["checked_cases"] = checks
                raise RuntimeError(f"Fresh-unpacked score/map mismatch: {category}/{method}/{shot}")
        if sha_file(archive) != archive_hash or sha_file(alias) != archive_hash:
            raise RuntimeError("Archive changed during final validation; rebuild/revalidate explicitly")
        _verify_payload(extracted_root)
        import shutil
        evidence = OUTPUT / "demo" / f"unpacked_evidence_{archive_hash[:12]}"
        if evidence.exists():
            evidence = evidence.with_name(evidence.name + "_" + uuid.uuid4().hex[:6])
        evidence.mkdir()
        child_source = extracted_root / "validation_actual_outputs/child_validation.json"
        shutil.copy2(child_source, evidence / "child_validation.json")
        for checked in checks:
            name = _case_name(checked["category"], checked["method"], checked["shot"]) + ".json"
            shutil.copy2(extracted_root / "validation_actual_outputs" / name, evidence / name)
        provenance_files = {
            "archive_payload_SHA256SUMS.json": extracted_root / "SHA256SUMS.json",
            "archive_demo_catalog.json": extracted_root / "demo_catalog.json",
            "archive_video_manifest.json": extracted_root / "representative_outputs/video_manifest.json",
            "runtime_import_versions.json": extracted_root / "outputs/extensions_20261125/runtime_import_versions.json",
            "environment_versions.json": extracted_root / "outputs/extensions_20261125/environment_versions.json"}
        for name, source in provenance_files.items():
            shutil.copy2(source, evidence / name)
        write_json(evidence / "PROVENANCE.json", {"archive_path": str(archive), "archive_sha256": archive_hash,
            "assignment_filename_sha256": sha_file(alias), "extracted_root": str(extracted_root),
            "fresh_extraction": True, "subprocess_exit_code": process.returncode,
            "payload_files_verified": child["payload_files_verified"], "network_disabled": child["network_disabled"],
            "source_and_model_paths_within_extraction": child["source_and_model_paths_within_extraction"],
            "validator_source_sha256": sha_file(extracted_root / "extensions/demo_unpacked_validation.py")})
        evidence_hashes = {p.name: sha_file(p) for p in evidence.iterdir() if p.is_file()}
        status.update({"complete": True, "extracted_root": str(extracted_root), "fresh_extraction": True,
            "checked_cases": checks, "checked_case_count": len(checks), "checked_methods": list(METHODS),
            "score_map_agreement": all(c["score_map_agreement"] for c in checks),
            "source_and_model_paths_within_extraction": child["source_and_model_paths_within_extraction"],
            "no_full_project_cache_reliance": True, "network_disabled_in_child": child["network_disabled"],
            "payload_files_verified": child["payload_files_verified"], "child_evidence_path": str(evidence / "child_validation.json"),
            "copied_evidence_directory": str(evidence), "evidence_files_sha256": evidence_hashes,
            "environment_note": child["environment_note"],
            "completed_utc": datetime.now(timezone.utc).isoformat()})
        write_json(final_record, status)
        package_record = OUTPUT / "demo/package_expanded.json"
        if package_record.is_file():
            packaged = read_json(package_record)
            if packaged.get("sha256") != archive_hash:
                raise ValueError("Package manifest refers to a different archive")
            packaged["fresh_unpacked_inference"] = {"complete": True, "validation_record": str(final_record),
                "archive_sha256": archive_hash, "checked_cases": len(checks), "all_score_map_checks_passed": True}
            write_json(package_record, packaged)
        return status
    except Exception as error:
        status.update({"complete": False, "error": f"{type(error).__name__}: {error}",
                       "traceback": traceback.format_exc(), "failed_utc": datetime.now(timezone.utc).isoformat()})
        write_json(final_record, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({"cases": CASES, "count": len(CASES), "absolute_tolerance": ATOL,
            "requires_gpu_authorization": True, "output": str(OUTPUT / "demo/unpacked_validation.json")}, indent=2)); return
    if args.child:
        child_validation(); return
    result = validate_archive(args.archive)
    print(json.dumps({k: result[k] for k in ("complete", "archive_sha256", "checked_case_count", "score_map_agreement", "extracted_root")}, indent=2))


if __name__ == "__main__":
    main()
