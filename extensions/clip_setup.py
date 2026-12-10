"""Acquire and verify the official AnomalyCLIP source and VisA evaluation weights.

This module does not load a model or use a GPU. Missing resources are an explicit
blocked state, never replaced by randomly initialized or target-trained weights.
Network installation resolves the official branch to a commit before download.
An offline source ZIP can instead be supplied and is pinned by its SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "third_party" / "AnomalyCLIP"
SOURCE_REPOSITORY = "https://github.com/zqhang/AnomalyCLIP"
CHECKPOINT_RELATIVE = Path("checkpoints/9_12_4_multiscale_visa/epoch_15.pth")
BASE_FILENAME = "ViT-L-14-336px.pt"
BASE_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
BASE_URL = f"https://openaipublic.azureedge.net/clip/models/{BASE_SHA256}/{BASE_FILENAME}"
SOURCE_REQUIRED = ("AnomalyCLIP_lib/__init__.py", "AnomalyCLIP_lib/AnomalyCLIP.py",
                   "prompt_ensemble.py", "test.py", "test.sh", "train.sh", "LICENSE")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def download(url: str, target: Path, expected_hash: str | None = None) -> Path:
    if target.is_file():
        if expected_hash and sha256(target) != expected_hash:
            raise ValueError(f"Existing file hash mismatch: {target}; inspect it before replacing")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "AIAA3201-AnomalyCLIP-reproduction"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        total = 0
        while chunk := response.read(8 * 1024 * 1024):
            output.write(chunk)
            total += len(chunk)
            print(f"Downloaded {target.name}: {total / 2**20:.1f} MiB", flush=True)
    if expected_hash and sha256(partial) != expected_hash:
        raise ValueError(f"Downloaded file hash mismatch: {partial}")
    partial.replace(target)
    return target


def source_inventory() -> dict[str, str]:
    paths = list((SOURCE_DIR / "AnomalyCLIP_lib").rglob("*.py"))
    paths += [SOURCE_DIR / p for p in ("prompt_ensemble.py", "test.py", "test.sh", "train.sh", "LICENSE")]
    return {p.relative_to(SOURCE_DIR).as_posix(): sha256(p) for p in sorted(paths) if p.is_file()}


def inspect_setup(verify_hashes: bool = False) -> dict:
    missing = [str(SOURCE_DIR / p) for p in SOURCE_REQUIRED if not (SOURCE_DIR / p).is_file()]
    checkpoint = SOURCE_DIR / CHECKPOINT_RELATIVE
    base = SOURCE_DIR / "pretrained" / BASE_FILENAME
    for path in (checkpoint, base, SOURCE_DIR / "SOURCE_VERSION.json"):
        if not path.is_file():
            missing.append(str(path))
    result = {"available": not missing, "missing": missing,
              "source": str(SOURCE_DIR), "prompt_checkpoint": str(checkpoint),
              "backbone_checkpoint": str(base), "auxiliary_training_dataset": "MVTec AD",
              "target_dataset": "VisA", "target_training_used": False,
              "official_eval_layers": [24], "official_eval_image_size": 518,
              "setup_command": "python -m extensions.clip_setup"}
    if missing:
        result["status"] = "blocked_missing_official_resources"
        return result
    version = json.loads((SOURCE_DIR / "SOURCE_VERSION.json").read_text(encoding="utf-8"))
    if checkpoint.stat().st_size < 1024:
        raise ValueError("Prompt checkpoint is too small (possibly a Git LFS pointer)")
    if verify_hashes:
        if sha256(base) != BASE_SHA256:
            raise ValueError("OpenAI CLIP backbone SHA-256 does not match the official URL")
        if sha256(checkpoint) != version["prompt_checkpoint_sha256"]:
            raise ValueError("AnomalyCLIP prompt checkpoint differs from the recorded official source")
        if source_inventory() != version["source_files"]:
            raise ValueError("AnomalyCLIP source differs from the pinned inventory")
    result.update({"status": "ready", "source_commit": version.get("source_commit"),
                   "source_archive_sha256": version.get("source_archive_sha256"),
                   "prompt_checkpoint_sha256": version["prompt_checkpoint_sha256"],
                   "backbone_sha256": BASE_SHA256})
    return result


def install_source(archive_path: Path, commit: str | None) -> dict:
    if SOURCE_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing source directory: {SOURCE_DIR}")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        roots = {Path(name).parts[0] for name in names if Path(name).parts}
        if len(roots) != 1:
            raise ValueError("Expected a GitHub archive with one root directory")
        root = roots.pop()
        archive_commit = root.removeprefix("AnomalyCLIP-")
        if re.fullmatch(r"[0-9a-f]{40}", archive_commit):
            if commit and commit != archive_commit:
                raise ValueError("Supplied commit disagrees with the GitHub archive root")
            commit = archive_commit
        for required in (*SOURCE_REQUIRED, CHECKPOINT_RELATIVE.as_posix()):
            if f"{root}/{required}" not in names:
                raise ValueError(f"Official source archive lacks {required}")
        staged = SOURCE_DIR.with_name(SOURCE_DIR.name + ".installing")
        if staged.exists():
            raise FileExistsError(f"Inspect unfinished installation before retrying: {staged}")
        staged.mkdir(parents=True)
        for info in archive.infolist():
            relative = Path(*Path(info.filename).parts[1:])
            if not relative.parts or "__pycache__" in relative.parts:
                continue
            if info.filename.endswith((".pyc", ".pyo")):
                continue
            target = (staged / relative).resolve()
            if not target.is_relative_to(staged.resolve()):
                raise ValueError("Unsafe archive path")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        staged.rename(SOURCE_DIR)
    return {"source_repository": SOURCE_REPOSITORY, "source_commit": commit,
            "source_archive_sha256": sha256(archive_path), "source_files": source_inventory(),
            "prompt_checkpoint_relative": CHECKPOINT_RELATIVE.as_posix(),
            "prompt_checkpoint_sha256": sha256(SOURCE_DIR / CHECKPOINT_RELATIVE),
            "auxiliary_training_dataset": "MVTec AD", "target_dataset": "VisA",
            "backbone_sha256": BASE_SHA256, "backbone_url": BASE_URL,
            "created_unix": time.time()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--source-zip", type=Path, help="Official GitHub ZIP obtained separately")
    parser.add_argument("--commit", help="Verified official 40-character source commit")
    parser.add_argument("--base-weights", type=Path, help="Official OpenAI backbone obtained separately")
    args = parser.parse_args()
    if args.check_only:
        status = inspect_setup(verify_hashes=True)
        print(json.dumps(status, indent=2))
        raise SystemExit(0 if status["available"] else 2)
    if args.commit and not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("--commit must be an official full SHA, not a mutable branch name")
    if SOURCE_DIR.exists():
        marker = SOURCE_DIR / "SOURCE_VERSION.json"
        if not marker.is_file():
            raise FileExistsError("Existing AnomalyCLIP directory has no provenance marker; inspect it first")
        version = json.loads(marker.read_text(encoding="utf-8"))
    else:
        commit = args.commit
        archive = args.source_zip
        if archive is None:
            if commit is None:
                request = urllib.request.Request(
                    "https://api.github.com/repos/zqhang/AnomalyCLIP/commits/main",
                    headers={"User-Agent": "AIAA3201-AnomalyCLIP-reproduction"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    commit = json.load(response)["sha"]
                if not re.fullmatch(r"[0-9a-f]{40}", commit):
                    raise ValueError("GitHub did not return a valid commit")
            archive = download(f"https://codeload.github.com/zqhang/AnomalyCLIP/zip/{commit}",
                               ROOT / "tmp" / f"AnomalyCLIP-{commit}.zip")
        version = install_source(archive, commit)
        write_json(SOURCE_DIR / "SOURCE_VERSION.json", version)
    base = SOURCE_DIR / "pretrained" / BASE_FILENAME
    if args.base_weights:
        if sha256(args.base_weights) != BASE_SHA256:
            raise ValueError("Supplied CLIP checkpoint failed the official SHA-256 check")
        base.parent.mkdir(parents=True, exist_ok=True)
        if not base.exists():
            shutil.copyfile(args.base_weights, base)
    else:
        download(BASE_URL, base, BASE_SHA256)
    print(json.dumps(inspect_setup(verify_hashes=True), indent=2))


if __name__ == "__main__":
    main()
