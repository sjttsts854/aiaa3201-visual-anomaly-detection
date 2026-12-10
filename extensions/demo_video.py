"""Build/validate the expanded walkthrough from twelve real saved predictions.

No model inference, retraining, feature extraction, or network access occurs.
Each record must match completed native metrics, its independent twenty-normal
demo calibration, and the score saved during actual inference verification.
The fixed first-normal/first-defect selection retains every observed failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

from protocol import CATEGORIES, write_json
from extensions.demo_expanded import (OUTPUT, WALKTHROUGH, POLICY, discover_configurations,
    read_json, local, sha_file, relative)
from extensions.reliability import selective_decision

WIDTH, HEIGHT, FPS = 1440, 900, 15
SECONDS_PER_CASE = 4
TOTAL_CASES = 12
FRAMES_PER_CASE = FPS * SECONDS_PER_CASE


def input_records(entries):
    """Validate evidence before drawing any frame; missing cases are not skipped."""
    frames, problems = [], []
    for category in CATEGORIES:
        method, shot = WALKTHROUGH[category]
        choices = [e for e in entries if (e["category"], e["method"], e["shot"]) == (category, method, shot)]
        if len(choices) != 1:
            problems.append(f"Missing fully evaluated/calibrated configuration: {category}/{method}/{shot}")
            continue
        entry = choices[0]
        calibration_path = local(entry["calibration_path"])
        calibration = read_json(calibration_path)
        if calibration.get("complete") is not True or calibration.get("policy") != POLICY:
            problems.append(f"Incomplete/mismatched calibration: {category}/{method}/{shot}")
            continue
        for label in ("good", "bad"):
            image_path = calibration_path.parent / f"walkthrough_{label}.png"
            record_path = image_path.with_suffix(".json")
            if not image_path.is_file() or not record_path.is_file():
                problems.append(f"Missing actual saved walkthrough output: {category}/{label}")
                continue
            result = read_json(record_path)
            expected_identity = (category, method, shot, 0, label)
            observed_identity = tuple(result.get(k) for k in ("category", "method", "shot", "seed", "ground_truth"))
            if observed_identity != expected_identity:
                problems.append(f"Output/configuration identity mismatch: {category}/{label}")
                continue
            verification = calibration.get("verification", {}).get(f"first_{label}", {})
            if verification.get("name") != entry["test_examples"][label]:
                problems.append(f"Fixed first-example selection mismatch: {category}/{label}")
                continue
            if result.get("source_image_sha256") != verification.get("image_sha256"):
                problems.append(f"Source image identity mismatch: {category}/{label}")
                continue
            if abs(float(result["score"]) - float(verification["interactive_score"])) > 1e-7:
                problems.append(f"Saved output differs from actual verified inference score: {category}/{label}")
                continue
            expected = selective_decision(result["score"], calibration["scores"], margin_band=.25)
            if (result.get("decision") != expected["binary_decision"] or
                    result.get("selective_decision") != expected["decision"] or
                    abs(float(result["threshold"]) - expected["threshold"]) > 1e-12 or
                    result.get("margin_band") != .25):
                problems.append(f"Output decision/threshold differs from fixed policy: {category}/{label}")
                continue
            if result.get("query_policy") != POLICY or result.get("feature_cache_enabled") is not False:
                problems.append(f"Output inference policy differs: {category}/{label}")
                continue
            source_path = local(result["source_image"])
            if not source_path.is_file() or sha_file(source_path) != result["source_image_sha256"]:
                problems.append(f"Original case image missing/changed: {category}/{label}")
                continue
            with Image.open(image_path) as preview:
                preview.verify()
            frames.append((entry, label, image_path, result))
    return frames, {"ready": not problems and len(frames) == TOTAL_CASES,
        "expected_cases": TOTAL_CASES, "verified_cases": len(frames), "problems": problems}


def _fonts():
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    if font_path.is_file():
        return (ImageFont.truetype(str(font_path), 23), ImageFont.truetype(str(font_path), 19),
                {"family": "Arial", "font_sha256": sha_file(font_path), "sizes": [23, 19]})
    return ImageFont.load_default(), ImageFont.load_default(), {"family": "Pillow default", "fallback": True}


def _canvas(index, frame, font, small):
    entry, label, path, result = frame
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "white"); draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), "Recorded walkthrough from actual saved predictions | not a live screen recording", font=font, fill="#183547")
    draw.text((28, 49), f"{index}/12  |  {entry['category']}  |  {entry['method']}  |  {result['training_regime']}", font=small, fill="#183547")
    picture = Image.open(path).convert("RGB"); picture.thumbnail((1400, 710))
    canvas.paste(picture, ((WIDTH - picture.width) // 2, 85))
    truth = "normal" if label == "good" else "defect"
    correct = (result["decision"] == "NG") == (label == "bad")
    draw.text((28, 800), f"True label: {truth} | OK/NG: {result['decision']} ({'correct' if correct else 'incorrect'}) | selective: {result['selective_decision']}",
              font=font, fill="#225c3c" if correct else "#a52b2b")
    draw.text((28, 835), f"Score {result['score']:.6f} | threshold {result['threshold']:.6f} | fixed first sorted {label} image | score is not a probability",
              font=small, fill="#183547")
    draw.text((28, 867), "New images: python -m extensions.demo_expanded | UNCERTAIN requests review; binary OK/NG remains shown.", font=small, fill="#566d78")
    return canvas


def _decode_video(path, expected_frames):
    """Inspect the real encoded stream, not just its requested file extension."""
    import cv2
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Video decoder cannot open the generated stream")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); decoded = 0
    backend = cap.getBackendName()
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)).lower()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError(f"Decoded video frame has unexpected dimensions: {frame.shape}")
            decoded += 1
    finally:
        cap.release()
    if decoded != expected_frames or abs(fps - FPS) > 1e-6:
        raise RuntimeError(f"Video timing check failed: {decoded} frames at {fps}FPS")
    return {"all_frames_decoded": True, "frames": decoded, "fps": fps, "seconds": decoded / fps,
            "width": WIDTH, "height": HEIGHT, "decoded_fourcc": fourcc, "decoder_backend": backend,
            "avcC_configuration_present": b"avcC" in path.read_bytes() if path.suffix == ".mp4" else False}


def _encode_one(path, canvases, api, fourcc, acceptable_fourcc, repeats=FRAMES_PER_CASE):
    import cv2
    writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*fourcc), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Encoder could not open: {fourcc}/backend{api}")
    backend = writer.getBackendName()
    try:
        for canvas in canvases:
            bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
            for _ in range(repeats):
                writer.write(bgr)
    finally:
        writer.release()
    properties = _decode_video(path, len(canvases) * repeats)
    if properties["decoded_fourcc"] not in acceptable_fourcc:
        raise RuntimeError(f"Encoder produced an unexpected actual codec: {properties['decoded_fourcc']}")
    if "h264" in acceptable_fourcc and not properties["avcC_configuration_present"]:
        raise RuntimeError("H.264 MP4 is missing its AVC decoder configuration box")
    return {"requested_fourcc": fourcc, "encoder_backend": backend, **properties}


def _encode_browser_video(canvases, assets):
    """Prefer native Windows H.264, then generic H.264, then VP9 WebM."""
    import cv2
    if len(canvases) != TOTAL_CASES:
        raise ValueError("All twelve genuine canvases are required")
    attempts = []
    specifications = [
        ("H.264/AVC", cv2.CAP_MSMF, "avc1", ".mp4", ("h264",)),
        ("H.264/AVC", cv2.CAP_ANY, "avc1", ".mp4", ("h264",)),
        ("VP9", cv2.CAP_ANY, "VP90", ".webm", ("vp90", "vp09")),
    ]
    for codec, api, fourcc, extension, acceptable in specifications:
        path = assets / ("demo_walkthrough_expanded" + extension)
        try:
            properties = _encode_one(path, canvases, api, fourcc, acceptable)
            attempts.append({"codec": codec, "requested_api": api, "complete": True, **properties})
            metadata = {"codec": codec, "browser_compatible_codec": True,
                "actual_fourcc": properties["decoded_fourcc"], "encoder_backend": properties["encoder_backend"],
                "decoder_backend": properties["decoder_backend"], "encoding_attempts": attempts,
                "additional_files": []}
            if codec == "VP9":
                # Keep a clearly named MPEG4-Part2 fallback, never label it H.264.
                fallback = assets / "demo_walkthrough_expanded_mpeg4_fallback.mp4"
                try:
                    extra = _encode_one(fallback, canvases, cv2.CAP_ANY, "mp4v", ("mp4v",))
                    metadata["additional_files"].append({"name": fallback.name, "sha256": sha_file(fallback),
                        "codec": "MPEG4 Part2", "browser_compatible_codec": False, **extra})
                except RuntimeError as error:
                    metadata["mp4_fallback_error"] = str(error)
            return path, metadata
        except RuntimeError as error:
            attempts.append({"codec": codec, "requested_api": api, "complete": False, "error": str(error)})
    raise RuntimeError("No verified browser-compatible H.264 or VP9 encoding: " + json.dumps(attempts))


def validate_video(path, manifest=None):
    """Check hash, all720 frames, FPS, resolution, real codec and AVC metadata."""
    path = Path(path)
    manifest = read_json(path.with_name("video_manifest.json")) if manifest is None else manifest
    if sha_file(path) != manifest["video_sha256"]:
        raise ValueError("Video SHA256 differs from the saved manifest")
    properties = _decode_video(path, TOTAL_CASES * FRAMES_PER_CASE)
    if properties["decoded_fourcc"] != manifest["actual_fourcc"]:
        raise ValueError("Actual decoded codec differs from the manifest")
    if manifest["codec"] == "H.264/AVC":
        if properties["decoded_fourcc"] != "h264" or not properties["avcC_configuration_present"]:
            raise ValueError("Primary MP4 is not verified H.264/AVC")
    elif manifest["codec"] == "VP9":
        if properties["decoded_fourcc"] not in ("vp90", "vp09"):
            raise ValueError("Primary WebM is not verified VP9")
    else:
        raise ValueError("A browser-compatible primary H.264/VP9 stream is required")
    return {**properties, "video_sha256": manifest["video_sha256"], "encoder_backend": manifest["encoder_backend"],
            "browser_compatible_codec": True, "type": "saved real predictions, not live screen recording"}


def build_walkthrough(entries=None, output_dir=None):
    import cv2
    entries = discover_configurations() if entries is None else entries
    frames, readiness = input_records(entries)
    if not readiness["ready"]:
        raise RuntimeError("Walkthrough cannot fabricate or skip missing cases: " + json.dumps(readiness))
    assets = Path(output_dir or OUTPUT / "demo/package_expanded"); assets.mkdir(parents=True, exist_ok=True)
    font, small, font_metadata = _fonts()
    storyboard = Image.new("RGB", (1440, 4 * 330), "white")
    cases, canvases = [], []
    for index, frame in enumerate(frames, 1):
        entry, label, path, result = frame
        canvas = _canvas(index, frame, font, small)
        if index == 1:
            canvas.save(assets / "video_poster.png")
        thumb = canvas.copy(); thumb.thumbnail((480, 300))
        x, y = ((index - 1) % 3) * 480, ((index - 1) // 3) * 330
        storyboard.paste(thumb, (x, y))
        ImageDraw.Draw(storyboard).text((x + 8, y + 302), f"{index}: {entry['category']} / {label} / {result['decision']}",
                                       font=small, fill="#183547")
        canvases.append(canvas)
        cases.append({"category": entry["category"], "method": entry["method"], "shot": entry["shot"], "label": label,
            "binary_decision": result["decision"], "selective_decision": result["selective_decision"],
            "binary_correct": (result["decision"] == "NG") == (label == "bad"),
            "score": result["score"], "threshold": result["threshold"],
            "case_selection": "first sorted test image for this category/label; fixed before viewing outcomes",
            "start_seconds": (index - 1) * SECONDS_PER_CASE, "end_seconds": index * SECONDS_PER_CASE,
            "source_image_sha256": result["source_image_sha256"],
            "prediction_json_sha256": sha_file(path.with_suffix(".json")), "prediction_png_sha256": sha_file(path),
            "calibration_sha256": sha_file(local(entry["calibration_path"]))})
    storyboard.save(assets / "video_storyboard.png")
    video, encoding_metadata = _encode_browser_video(canvases, assets)
    metadata = {"version": 1, "frames": TOTAL_CASES * FRAMES_PER_CASE, "seconds": TOTAL_CASES * SECONDS_PER_CASE,
        "fps": FPS, "resolution": [WIDTH, HEIGHT], **encoding_metadata, "audio": "none; all explanations onscreen",
        "video_sha256": sha_file(video), "video_file": video.name,
        "font": font_metadata, "pillow": pillow_version, "opencv": cv2.__version__, "numpy": np.__version__,
        "type": "video rendered from actual saved interactive outputs; not live screen recording",
        "case_selection": "fixed first normal and first defect from each of six categories; all selected failures retained",
        "results_are_not_a_benchmark_sample": True, "all_failures_retained": True, "cases": cases,
        "poster_sha256": sha_file(assets / "video_poster.png"), "storyboard_sha256": sha_file(assets / "video_storyboard.png")}
    validation = validate_video(video, metadata)
    metadata["validation"] = validation
    write_json(assets / "video_manifest.json", metadata)
    write_json(assets / "video_validation.json", validation)
    return video, frames, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--validate", type=Path, metavar="VIDEO")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.check_only:
        _, status = input_records(discover_configurations()); print(json.dumps(status, indent=2)); return
    if args.validate:
        print(json.dumps(validate_video(args.validate), indent=2)); return
    video, _, metadata = build_walkthrough(output_dir=args.output_dir)
    print(json.dumps({"video": str(video), "validation": metadata["validation"]}, indent=2))


if __name__ == "__main__":
    main()
