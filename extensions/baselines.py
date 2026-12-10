"""Additional normal-only baselines and a CutPaste-trained frozen-feature head.

These are separate experiments: legacy TemplateDifference is never modified.
CAE uses up to 128 normal training images; the synthetic head uses only its k
normal references. Neither class reads test labels or chooses hyperparameters.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from metrics import top_one_percent
from template import prepare_rgb


def _paths_signature(paths):
    return [{"name": Path(*Path(p).resolve().parts[-4:]).as_posix(),
             "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
            for p in paths]


def _assert_normal_training(paths, forbidden_paths=()):
    paths = [Path(p).resolve() for p in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Training paths must be nonempty and distinct")
    forbidden = {Path(p).resolve() for p in forbidden_paths}
    if set(paths) & forbidden:
        raise ValueError("Calibration images cannot fit the detector")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if "test" in path.parts or "ground_truth" in path.parts:
            raise ValueError("Test images/masks cannot fit these normal-only models")
        # Directory layout check is deliberate: avoids accidental test-data fitting.
        if path.parent.name != "good" or path.parent.parent.name != "train":
            raise ValueError(f"Expected a normal training image under train/good: {path}")
    return paths


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def ssim_difference(image, reference):
    """RGB SSIM dissimilarity, 11x11 Gaussian window, sigma=1.5, L=1.

    This fixed local statistic follows the SSIM definition (Wang et al., 2004).
    Population moments are used, with reflective boundary treatment. Scores are
    not independently rescaled for each query.
    """
    x = np.asarray(image, dtype=np.float32)
    y = np.asarray(reference, dtype=np.float32)
    if x.shape != y.shape or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("SSIM expects same-shaped RGB arrays")
    blur = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT_101)
    mx, my = blur(x), blur(y)
    vx = np.maximum(blur(x * x) - mx * mx, 0)
    vy = np.maximum(blur(y * y) - my * my, 0)
    cov = blur(x * y) - mx * my
    # Enforce the covariance bound against float32 cancellation in flat areas.
    bound = np.sqrt(vx * vy)
    cov = np.clip(cov, -bound, bound)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    similarity = ((2 * mx * my + c1) * (2 * cov + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2))
    return np.clip((1 - similarity.mean(axis=2)) / 2, 0, 1).astype(np.float32)


class TemplateEnhanced:
    """Reference choice, optional ECC translation, then RGB or SSIM difference.

    The nearest reference is always chosen by unregistered mean RGB L1, as in
    the unchanged template baseline. Only that reference is registered. ECC
    translations are capped at 10% of either dimension. Non-convergence,
    nonfinite correlation, or excessive displacement causes an explicitly
    recorded unaligned fallback. Newly exposed borders also retain the original
    unaligned difference rather than being hidden with zero anomaly scores.
    """
    MODES = ("ssim", "ecc_rgb", "ecc_ssim")

    def __init__(self, references, mode="ecc_ssim", resolution=448):
        if mode not in self.MODES:
            raise ValueError(f"Unknown template enhancement: {mode}")
        self.mode, self.resolution = mode, int(resolution)
        self.references = [prepare_rgb(p, resolution) for p in references]
        if not self.references:
            raise ValueError("At least one reference is required")
        self.resources = {"method": mode, "reference_count": len(self.references),
                          "resolution_short_edge": resolution,
                          "reference_selection": "minimum unaligned mean RGB L1",
                          "alignment": "ECC translation" if "ecc" in mode else "none",
                          "ecc_attempts": 0, "ecc_successes": 0, "ecc_fallbacks": 0,
                          "fallback_reasons": {}, "peak_gpu_allocated_mb": 0.0,
                          "ssim_window": 11, "ssim_sigma": 1.5,
                          "max_translation_fraction": 0.10}
        self.last_alignment = None

    def _align(self, image, reference):
        self.resources["ecc_attempts"] += 1
        h, w = image.shape[:2]
        transform = np.eye(2, 3, dtype=np.float32)
        reason = None
        try:
            target = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            moving = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
            correlation, transform = cv2.findTransformECC(
                target, moving, transform, cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5),
                None, 5)
            if not np.isfinite(correlation) or not np.isfinite(transform).all():
                reason = "nonfinite_alignment"
            elif abs(transform[0, 2]) > 0.1 * w or abs(transform[1, 2]) > 0.1 * h:
                reason = "translation_exceeds_fixed_limit"
            else:
                flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                registered = cv2.warpAffine(reference, transform, (w, h), flags=flags,
                                            borderMode=cv2.BORDER_REFLECT_101)
                valid = cv2.warpAffine(np.ones((h, w), np.uint8), transform, (w, h),
                                      flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                # Keep SSIM windows from using reflected values at invalid borders.
                if "ssim" in self.mode:
                    valid = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                self.resources["ecc_successes"] += 1
                self.last_alignment = {"status": "aligned", "correlation": float(correlation),
                                       "translation_xy": transform[:, 2].tolist(),
                                       "valid_fraction": float(valid.mean())}
                return registered, valid
        except cv2.error:
            reason = "ecc_nonconvergence"
        self.resources["ecc_fallbacks"] += 1
        reasons = self.resources["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        self.last_alignment = {"status": "unaligned_fallback", "reason": reason}
        return reference, np.ones((h, w), dtype=bool)

    def predict(self, path):
        image = prepare_rgb(path, self.resolution)
        if any(ref.shape != image.shape for ref in self.references):
            raise ValueError("Template comparison requires matching aspect ratios")
        reference = min(self.references, key=lambda r: float(np.abs(image - r).mean()))
        difference = ssim_difference if "ssim" in self.mode else lambda x, y: np.abs(x - y).mean(axis=2)
        original = difference(image, reference)
        if "ecc" in self.mode:
            registered, valid = self._align(image, reference)
            raw = np.where(valid, difference(image, registered), original)
        else:
            raw = original
        raw = gaussian_filter(raw, sigma=1).astype(np.float32)
        return top_one_percent(raw), raw


def _make_autoencoder():
    import torch.nn as nn
    # No skip connections: reconstruction must pass through the bottleneck.
    return nn.Sequential(
        nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(inplace=True),
        nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(inplace=True),
        nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid())


class ConvAutoencoderDetector:
    """Compact fixed-epoch normal-only CAE; an explicitly extra-data baseline."""
    @classmethod
    def from_checkpoint(cls, checkpoint_dir, device="cuda"):
        """Inference-only loading for a portable demo; never retrains a model."""
        import torch
        checkpoint_dir = Path(checkpoint_dir)
        record = json.loads((checkpoint_dir / "cae.json").read_text(encoding="utf-8"))
        config = record["configuration"]
        if config.get("version") != 1 or config.get("method") != "normal_cae":
            raise ValueError("Unsupported CAE checkpoint metadata")
        instance = cls.__new__(cls)
        instance.seed, instance.device = config["seed"], device
        instance.resolution = config["resolution_short_edge"]
        instance.training_paths = config["training_paths"]
        instance.model = _make_autoencoder().to(device)
        instance.model.load_state_dict(torch.load(checkpoint_dir / "cae.pt", map_location=device,
                                                  weights_only=True))
        instance.model.eval()
        instance.resources = record["resources"]
        return instance

    def __init__(self, train_paths, checkpoint_dir, seed=0, epochs=15, max_train=128,
                 resolution=448, device="cuda", forbidden_paths=(), batch_size=8):
        import torch
        from torch.nn import functional as F
        paths = sorted(_assert_normal_training(train_paths, forbidden_paths))
        rng = np.random.default_rng(seed)
        selected = sorted(rng.choice(len(paths), size=min(max_train, len(paths)), replace=False).tolist())
        self.training_paths = [paths[i] for i in selected]
        self.seed, self.device, self.resolution = int(seed), device, int(resolution)
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        weights_path, metadata_path = checkpoint_dir / "cae.pt", checkpoint_dir / "cae.json"
        config = {"version": 1, "method": "normal_cae", "seed": seed,
                  "epochs": epochs, "batch_size": batch_size, "max_train": max_train,
                  "resolution_short_edge": resolution, "optimizer": "Adam lr=0.001",
                  "loss": "mean squared RGB reconstruction error",
                  "architecture": "4 stride2 conv / 4 transpose conv; widths16,32,64,64; no skips",
                  "training_paths": _paths_signature(self.training_paths),
                  "training_image_count": len(self.training_paths),
                  "regime": "extra-normal-data; not a k-shot model",
                  "selection": "seeded uniform sample from eligible normal training images",
                  "stopping": "fixed epochs, no early stopping or test selection",
                  "normal_validation_images": 0,
                  "score": "top1percent smoothed RGB absolute reconstruction error"}
        torch.manual_seed(seed)
        self.model = _make_autoencoder().to(device)
        if weights_path.exists() or metadata_path.exists():
            if not weights_path.exists() or not metadata_path.exists():
                raise RuntimeError("Incomplete CAE checkpoint; inspect before rerunning")
            record = json.loads(metadata_path.read_text(encoding="utf-8"))
            if record["configuration"] != config:
                raise RuntimeError("Refusing incompatible CAE checkpoint")
            self.model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
            self.resources = record["resources"]
            self.model.eval()
            return
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        tensors = [torch.from_numpy(prepare_rgb(p, resolution).transpose(2, 0, 1).copy())
                   for p in self.training_paths]
        groups = {}
        for i, tensor in enumerate(tensors):
            groups.setdefault(tuple(tensor.shape), []).append(i)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        training_rng = np.random.default_rng(seed + 1001)
        history, steps = [], 0
        start = time.perf_counter()
        self.model.train()
        for epoch in range(epochs):
            total_loss = total_images = 0
            batches = []
            for group in groups.values():
                order = training_rng.permutation(group).tolist()
                batches.extend(order[j:j + batch_size] for j in range(0, len(order), batch_size))
            training_rng.shuffle(batches)
            for ids in batches:
                inputs = torch.stack([tensors[i] for i in ids]).to(device)
                reconstruction = self.model(inputs)
                if reconstruction.shape[-2:] != inputs.shape[-2:]:
                    reconstruction = F.interpolate(reconstruction, size=inputs.shape[-2:],
                                                   mode="bilinear", align_corners=False)
                loss = F.mse_loss(reconstruction, inputs)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(ids)
                total_images += len(ids)
                steps += 1
            history.append(total_loss / total_images)
            print(f"CAE seed={seed} epoch={epoch + 1}/{epochs} normal_mse={history[-1]:.6f}", flush=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        self.resources = {"training_seconds": time.perf_counter() - start,
                          "training_image_count": len(self.training_paths), "epochs": epochs,
                          "training_steps": steps, "training_loss_by_epoch": history,
                          "parameter_count": sum(p.numel() for p in self.model.parameters()),
                          "training_peak_gpu_allocated_mb": torch.cuda.max_memory_allocated() / 2**20
                          if device.startswith("cuda") else 0.0,
                          "regime": config["regime"], "device": device}
        self.model.eval()
        temporary = weights_path.with_suffix(".pt.tmp")
        torch.save({k: v.detach().cpu() for k, v in self.model.state_dict().items()}, temporary)
        temporary.replace(weights_path)
        _json_write(metadata_path, {"configuration": config, "resources": self.resources})

    def predict(self, path):
        import torch
        from torch.nn import functional as F
        image = prepare_rgb(path, self.resolution)
        inputs = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            reconstructed = self.model(inputs)
            if reconstructed.shape[-2:] != inputs.shape[-2:]:
                reconstructed = F.interpolate(reconstructed, size=inputs.shape[-2:],
                                              mode="bilinear", align_corners=False)
            raw = torch.abs(reconstructed - inputs).mean(dim=1)[0].cpu().numpy()
        raw = gaussian_filter(raw, sigma=1).astype(np.float32)
        return top_one_percent(raw), raw


def make_cutpaste(image, rng):
    """Same-image patch relocation and fixed-range color change; return true mask.

    Area is sampled uniformly from [0.02,0.12] and aspect ratio log-uniformly
    from [0.5,2]. This is a disclosed CutPaste-inspired generator, not a claim of
    reproducing CutPaste's full representation-learning pipeline.
    """
    image = np.asarray(image, dtype=np.uint8)
    h, w = image.shape[:2]
    area = rng.uniform(0.02, 0.12) * h * w
    aspect = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
    ph = min(h - 1, max(2, int(round(math.sqrt(area / aspect)))))
    pw = min(w - 1, max(2, int(round(math.sqrt(area * aspect)))))
    sy, sx = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
    ty, tx = int(rng.integers(h - ph + 1)), int(rng.integers(w - pw + 1))
    patch = image[sy:sy + ph, sx:sx + pw].astype(np.float32)
    patch = patch * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25, size=(1, 1, 3))
    result = image.copy()
    result[ty:ty + ph, tx:tx + pw] = np.clip(patch, 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[ty:ty + ph, tx:tx + pw] = 1
    return result, mask


def _patch_mask(mask, grid, resolution):
    h, w = mask.shape
    if w <= h:
        resized_w, resized_h = resolution, int(resolution * h / w)
    else:
        resized_w, resized_h = int(resolution * w / h), resolution
    resized = cv2.resize(mask.astype(np.float32), (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
    gh, gw = grid
    cropped = resized[:gh * 14, :gw * 14]
    if cropped.shape != (gh * 14, gw * 14):
        raise ValueError("Synthetic mask and DINO feature geometry differ")
    fractions = cropped.reshape(gh, 14, gw, 14).mean(axis=(1, 3)).ravel()
    # Ambiguous boundary patches are excluded from fitting.
    return fractions >= 0.5, fractions == 0


class SyntheticHeadDetector:
    """Balanced logistic patch classifier over frozen DINOv2 last-layer features.

    Only the supplied normal references are used. A synthetic-class probability
    is a ranking score and is not calibrated real-world defect probability.
    No foreground mask is imposed: background synthesis failures remain visible.
    """
    @classmethod
    def from_checkpoint(cls, checkpoint_dir, feature_extractor,
                        feature_signature="dinov2_vits14_last_layer_448_float32"):
        """Inference-only loading; verifies the supplied frozen-feature recipe."""
        checkpoint_dir = Path(checkpoint_dir)
        record = json.loads((checkpoint_dir / "synthetic_head.json").read_text(encoding="utf-8"))
        config = record["configuration"]
        if config.get("version") != 1 or config.get("method") != "cutpaste_logistic_head":
            raise ValueError("Unsupported synthetic-head checkpoint metadata")
        if config["feature_signature"] != feature_signature:
            raise ValueError("Frozen feature recipe differs from the fitted head")
        instance = cls.__new__(cls)
        instance.extractor = feature_extractor
        instance.resolution = config["resolution_short_edge"]
        instance.reference_paths = config["reference_paths"]
        with np.load(checkpoint_dir / "synthetic_head.npz") as weights:
            instance.mean, instance.scale = weights["mean"], weights["scale"]
            instance.coef, instance.intercept = weights["coef"], float(weights["intercept"])
        instance.resources = record["resources"]
        return instance

    def __init__(self, reference_paths, feature_extractor, checkpoint_dir, seed=0,
                 synth_per_reference=16, resolution=448, forbidden_paths=(),
                 feature_signature="dinov2_vits14_last_layer_448_float32",
                 patches_per_class=128):
        self.reference_paths = _assert_normal_training(reference_paths, forbidden_paths)
        self.extractor, self.resolution = feature_extractor, resolution
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        weights_path, metadata_path = checkpoint_dir / "synthetic_head.npz", checkpoint_dir / "synthetic_head.json"
        config = {"version": 1, "method": "cutpaste_logistic_head", "seed": seed,
                  "reference_paths": _paths_signature(self.reference_paths),
                  "reference_count": len(self.reference_paths), "extra_normal_images": 0,
                  "synthetic_per_reference": synth_per_reference,
                  "patches_per_class_per_image": patches_per_class,
                  "feature_signature": feature_signature, "resolution_short_edge": resolution,
                  "generator": "CutPaste-inspired area[.02,.12], aspect[.5,2], gain[.75,1.25], RGBoffset[-25,25]",
                  "positive_patch_rule": "synthetic mask occupancy >=0.5",
                  "negative_patch_rule": "synthetic mask occupancy ==0",
                  "classifier": "L2-normalize; StandardScaler; balanced LogisticRegression C=1 max_iter=300",
                  "backbone_training": False, "test_label_use": False,
                  "score": "top1percent synthetic-class probabilities; not real-defect calibration"}
        if weights_path.exists() or metadata_path.exists():
            if not weights_path.exists() or not metadata_path.exists():
                raise RuntimeError("Incomplete synthetic-head checkpoint")
            record = json.loads(metadata_path.read_text(encoding="utf-8"))
            if record["configuration"] != config:
                raise RuntimeError("Refusing incompatible synthetic-head checkpoint")
            with np.load(weights_path) as weights:
                self.mean, self.scale = weights["mean"], weights["scale"]
                self.coef, self.intercept = weights["coef"], float(weights["intercept"])
            self.resources = record["resources"]
            return
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(seed)
        features, labels, positives_by_image = [], [], []
        start = time.perf_counter()
        for path in self.reference_paths:
            with Image.open(path) as im:
                image = np.array(im.convert("RGB"))
            clean_features, _ = self.extractor(image)
            clean_ids = rng.choice(len(clean_features), min(patches_per_class, len(clean_features)), replace=False)
            features.append(clean_features[clean_ids])
            labels.append(np.zeros(len(clean_ids), dtype=np.int64))
            for _ in range(synth_per_reference):
                synthetic, mask = make_cutpaste(image, rng)
                tokens, grid = self.extractor(synthetic)
                positive, negative = _patch_mask(mask, grid, resolution)
                positives_by_image.append(int(positive.sum()))
                for eligible, label in ((positive, 1), (negative, 0)):
                    ids = np.flatnonzero(eligible)
                    if not len(ids):
                        continue
                    ids = rng.choice(ids, min(patches_per_class, len(ids)), replace=False)
                    features.append(tokens[ids])
                    labels.append(np.full(len(ids), label, dtype=np.int64))
        x, y = np.concatenate(features).astype(np.float32), np.concatenate(labels)
        if set(np.unique(y)) != {0, 1}:
            raise RuntimeError("Synthetic training requires both pixel classes")
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        scaler = StandardScaler()
        standardized = scaler.fit_transform(x)
        classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300,
                                        solver="lbfgs", random_state=seed)
        classifier.fit(standardized, y)
        self.mean, self.scale = scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)
        self.coef = classifier.coef_[0].astype(np.float32)
        self.intercept = float(classifier.intercept_[0])
        self.resources = {"training_seconds_including_frozen_features": time.perf_counter() - start,
                          "reference_count": len(self.reference_paths), "extra_normal_images": 0,
                          "synthetic_images": len(positives_by_image),
                          "positive_training_patches": int((y == 1).sum()),
                          "negative_training_patches": int((y == 0).sum()),
                          "synthetic_images_without_positive_patches": int(sum(n == 0 for n in positives_by_image)),
                          "classifier_iterations": classifier.n_iter_.tolist(),
                          "classifier_converged": bool(np.max(classifier.n_iter_) < 300),
                          "head_parameter_count": int(len(self.coef) + 1),
                          "backbone_frozen": True, "score_is_real_defect_probability": False}
        with weights_path.with_suffix(".npz.tmp").open("wb") as handle:
            np.savez(handle, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept)
        weights_path.with_suffix(".npz.tmp").replace(weights_path)
        _json_write(metadata_path, {"configuration": config, "resources": self.resources})

    def predict(self, path):
        from scipy.special import expit
        features, grid = self.extractor(path)
        features = np.asarray(features, dtype=np.float32)
        normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        standardized = (normalized - self.mean) / self.scale
        raw = expit(standardized @ self.coef + self.intercept).reshape(grid).astype(np.float32)
        return top_one_percent(raw), raw
