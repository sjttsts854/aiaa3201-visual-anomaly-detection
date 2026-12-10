"""Small CPU checks for extension baselines; no production models or GPU jobs.

Run from Project2: python -m extensions.baseline_validation
Temporary generated inputs live under tmp/baseline_validation, not in the dataset.
"""
from pathlib import Path
import json
import tempfile

import cv2
import numpy as np
from PIL import Image

from extensions.baselines import (TemplateEnhanced, ConvAutoencoderDetector,
                                  SyntheticHeadDetector, ssim_difference,
                                  make_cutpaste, _patch_mask)


def main():
    import torch
    torch.set_num_threads(2)
    parent = Path(__file__).resolve().parents[1] / "tmp" / "baseline_validation"
    parent.mkdir(parents=True, exist_ok=True)
    # Generated test data can be removed automatically after each check.
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        root = Path(directory)
        train = root / "train" / "good"
        train.mkdir(parents=True)
        yy, xx = np.mgrid[:112, :140]
        image = np.zeros((112, 140, 3), dtype=np.uint8)
        image[..., 0] = (xx / 139 * 180 + 30).astype(np.uint8)
        image[..., 1] = (yy / 111 * 160 + 40).astype(np.uint8)
        image[..., 2] = 65
        cv2.circle(image, (67, 56), 28, (235, 70, 195), -1)
        cv2.rectangle(image, (12, 19), (39, 85), (25, 205, 40), -1)
        paths = []
        for i in range(3):
            path = train / f"normal_{i}.png"
            Image.fromarray(np.clip(image.astype(np.int16) + i, 0, 255).astype(np.uint8)).save(path)
            paths.append(path)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 5], [0, 1, -3]]), (140, 112),
                                 borderMode=cv2.BORDER_REFLECT_101)
        query = root / "shifted.png"
        Image.fromarray(shifted).save(query)
        direct = np.abs(shifted.astype(np.float32) - image.astype(np.float32)).mean() / 255
        aligned = TemplateEnhanced(paths[:1], mode="ecc_rgb", resolution=112)
        _, amap = aligned.predict(query)
        assert aligned.last_alignment["status"] == "aligned", aligned.last_alignment
        assert amap.mean() < direct * 0.5, (amap.mean(), direct)
        assert np.isfinite(amap).all()
        same = ssim_difference(image / 255, image / 255)
        assert np.max(same) < 1e-6
        assert ssim_difference(image / 255, shifted / 255).mean() > 0.01
        for mode in TemplateEnhanced.MODES:
            score, raw = TemplateEnhanced(paths[:1], mode=mode, resolution=112).predict(query)
            assert np.isfinite(score) and raw.shape == (112, 140)
        # Flat scenes must transparently record ECC failure rather than crashing.
        flat = train / "flat.png"
        Image.fromarray(np.full_like(image, 90)).save(flat)
        fallback = TemplateEnhanced([flat], mode="ecc_ssim", resolution=112)
        fallback.predict(flat)
        assert fallback.resources["ecc_attempts"] == 1
        assert fallback.resources["ecc_fallbacks"] == 1
        synthetic, mask = make_cutpaste(image, np.random.default_rng(12))
        assert 0 < mask.sum() < mask.size and np.array_equal(synthetic[mask == 0], image[mask == 0])
        positive, negative = _patch_mask(mask, (8, 10), 112)
        assert positive.any() and negative.any() and not np.any(positive & negative)

        cae = ConvAutoencoderDetector(paths[:2], root / "cae", seed=7, epochs=1,
                                      max_train=2, resolution=56, device="cpu", batch_size=2,
                                      forbidden_paths=[paths[2]])
        first_score, first_map = cae.predict(query)
        reloaded = ConvAutoencoderDetector(paths[:2], root / "cae", seed=7, epochs=1,
                                           max_train=2, resolution=56, device="cpu", batch_size=2,
                                           forbidden_paths=[paths[2]])
        score, raw = reloaded.predict(query)
        assert score == first_score and np.array_equal(raw, first_map)
        assert raw.shape == (56, 70) and np.isfinite(raw).all()
        portable = ConvAutoencoderDetector.from_checkpoint(root / "cae", device="cpu")
        score, raw = portable.predict(query)
        assert score == first_score and np.array_equal(raw, first_map)
        try:
            ConvAutoencoderDetector(paths, root / "forbidden", epochs=1, device="cpu",
                                    forbidden_paths=[paths[2]])
            raise AssertionError("Calibration leakage was accepted")
        except ValueError as error:
            assert "Calibration" in str(error)

        # Tiny fixed feature function validates fitting/checkpoints only; it is
        # explicitly not used in real synthetic-head experiment results.
        def dummy_features(x):
            if not isinstance(x, np.ndarray):
                with Image.open(x) as im:
                    x = np.array(im.convert("RGB"))
            x = x.astype(np.float32) / 255
            patches = x.reshape(8, 14, 10, 14, 3)
            mean = patches.mean(axis=(1, 3)).reshape(-1, 3)
            std = patches.std(axis=(1, 3)).reshape(-1, 3)
            return np.concatenate([mean, std], axis=1), (8, 10)

        head = SyntheticHeadDetector(paths[:1], dummy_features, root / "head", seed=2,
                                     synth_per_reference=4, resolution=112,
                                     feature_signature="CPU_validation_dummy_rgb_statistics")
        first_score, first_map = head.predict(query)
        loaded = SyntheticHeadDetector(paths[:1], dummy_features, root / "head", seed=2,
                                       synth_per_reference=4, resolution=112,
                                       feature_signature="CPU_validation_dummy_rgb_statistics")
        score, raw = loaded.predict(query)
        assert score == first_score and np.array_equal(raw, first_map)
        assert raw.shape == (8, 10) and np.isfinite(raw).all()
        portable = SyntheticHeadDetector.from_checkpoint(root / "head", dummy_features,
                                                          "CPU_validation_dummy_rgb_statistics")
        score, raw = portable.predict(query)
        assert score == first_score and np.array_equal(raw, first_map)
        assert head.resources["extra_normal_images"] == 0
        result = {"status": "passed", "device": "CPU",
                  "checks": ["known translation reduces template error",
                             "SSIM identity and changed-image response",
                             "three template variants produce finite maps",
                             "ECC nonconvergence is explicitly counted",
                             "CutPaste preserves unmodified pixels and creates correct mask",
                             "synthetic mask tracks DINO resize/crop grid",
                             "CAE fits only allowed normal data",
                             "CAE checkpoint produces identical scores/maps",
                             "calibration leakage rejected",
                             "synthetic-head checkpoint produces identical scores/maps",
                             "portable inference-only CAE and head loading preserves predictions"],
                  "note": "Generated tiny inputs and dummy RGB feature function only; not formal experiment evidence"}
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
