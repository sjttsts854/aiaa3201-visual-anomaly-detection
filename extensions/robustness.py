"""Predeclared synthetic image corruptions and matching valid masks.

This is a controlled corruption study, not evidence of real production domain
transfer. Parameters are fixed independently of test results. Reflected pixels
introduced by rotations must be excluded from pixel metrics using valid_mask.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

PARAMETERS = {
    'brightness': {1: 0.7, 2: 1.3},
    'noise': {1: 0.03, 2: 0.06},
    'blur': {1: 1.0, 2: 2.0},
    'rotation': {1: -10.0, 2: 10.0},
}


def stable_seed(category: str, name: str, kind: str, severity: int, base_seed: int = 20261125) -> int:
    value = f'{base_seed}|{category}|{name}|{kind}|{severity}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(value).digest()[:4], 'little')


def corruption_grid() -> list[dict]:
    return [{'kind': kind, 'severity': level, 'parameter': value}
            for kind, levels in PARAMETERS.items() for level, value in levels.items()]


def _rotation_affine(shape, angle):
    h, w = shape
    theta = np.deg2rad(abs(angle))
    rotated_w = w * np.cos(theta) + h * np.sin(theta)
    rotated_h = h * np.cos(theta) + w * np.sin(theta)
    scale = min(w / rotated_w, h / rotated_h)
    return cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)


def transform_mask(mask, kind='clean', severity=1):
    """Reconstruct transformed labels/support without generating image noise."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2:
        raise ValueError('Expected a two-dimensional mask')
    h, w = binary.shape
    if kind != 'clean' and (kind not in PARAMETERS or severity not in PARAMETERS[kind]):
        raise ValueError('Use a predeclared corruption and severity 1 or 2')
    if kind != 'rotation':
        return binary, np.ones((h, w), dtype=bool)
    affine = _rotation_affine((h, w), PARAMETERS[kind][severity])
    binary = cv2.warpAffine(binary, affine, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    support = cv2.warpAffine(np.ones((h, w), dtype=np.float32), affine, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = support >= 1 - 1e-6
    binary[~valid] = 0
    return np.ascontiguousarray(binary), np.ascontiguousarray(valid)


def transform(image, mask=None, kind='clean', severity=1, seed=20261125):
    """Return ``(RGB uint8 image, uint8 binary mask, bool valid_mask)``.

    Input RGB may be uint8 [0,255] or floating [0,1]. Rotation fits the complete
    rotated original rectangle within the same canvas to avoid cropping defects;
    its associated scale is ``min(w/rotated_width,h/rotated_height)``. This is a
    rotation-plus-scale stress test. Mask geometry uses nearest-neighbor sampling.
    """
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected an H x W x 3 RGB image')
    if np.issubdtype(rgb.dtype, np.floating):
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError('Floating RGB values must lie in [0,1]')
        rgb = np.rint(rgb * 255).astype(np.uint8)
    elif rgb.dtype != np.uint8:
        raise ValueError('RGB must be uint8 or floating in [0,1]')
    h, w = rgb.shape[:2]
    binary = np.zeros((h, w), dtype=np.uint8) if mask is None else (np.asarray(mask) > 0).astype(np.uint8)
    if binary.shape != (h, w):
        raise ValueError('Mask must have the image spatial shape')
    valid = np.ones((h, w), dtype=bool)
    if kind == 'clean':
        return rgb.copy(), binary, valid
    if kind not in PARAMETERS or severity not in PARAMETERS[kind]:
        raise ValueError('Use a predeclared corruption and severity 1 or 2')
    value = PARAMETERS[kind][severity]
    if kind == 'brightness':
        output = np.rint(np.clip(rgb.astype(np.float32) * value, 0, 255)).astype(np.uint8)
    elif kind == 'noise':
        rng = np.random.default_rng(seed)
        noisy = rgb.astype(np.float32) / 255 + rng.normal(0, value, rgb.shape)
        output = np.rint(np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    elif kind == 'blur':
        output = cv2.GaussianBlur(rgb, (0, 0), sigmaX=value, sigmaY=value, borderType=cv2.BORDER_REFLECT_101)
    else:
        affine = _rotation_affine((h, w), value)
        output = cv2.warpAffine(rgb, affine, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        binary, valid = transform_mask(binary, kind, severity)
    return np.ascontiguousarray(output), np.ascontiguousarray(binary), np.ascontiguousarray(valid)


def protocol_description() -> dict:
    return {
        'version': 1, 'parameter_selection': 'predeclared without test-based optimization',
        'grid': corruption_grid(), 'noise_seed': 'SHA256 of fixed base seed, category, filename, corruption and severity',
        'level_meaning': 'Level numbers are fixed condition identifiers: brightness is dark/bright and rotation is negative/positive, not monotonically increasing severity. Noise and blur level 2 have stronger magnitude.',
        'reference_images': 'clean; corruption is applied only to query images',
        'thresholds': 'reuse clean normal-calibration threshold; do not recalibrate on test corruption labels',
        'rotation': 'fit-to-canvas rotation with scale, bilinear RGB, nearest-neighbor binary mask, reflected RGB fill',
        'pixel_evaluation': 'exclude pixels outside the valid source-image support after geometric transforms',
        'image_evaluation': 'retain original labels; full object is fit in canvas to avoid defect cropping',
        'interpretation': 'controlled synthetic stress test, not a real domain-shift benchmark',
    }


def validate_transforms() -> dict:
    yy, xx = np.mgrid[:80, :120]
    image = np.stack([xx % 256, yy % 256, (xx + yy) % 256], axis=-1).astype(np.uint8)
    mask = np.zeros((80, 120), np.uint8)
    mask[25:45, 55:75] = 1
    checked = []
    for item in corruption_grid():
        kwargs = {k: item[k] for k in ['kind', 'severity']}
        first = transform(image, mask, **kwargs)
        second = transform(image, mask, **kwargs)
        assert all(np.array_equal(a, b) for a, b in zip(first, second))
        out, changed_mask, valid = first
        assert out.shape == image.shape and out.dtype == np.uint8
        assert changed_mask.shape == mask.shape and valid.dtype == bool
        assert changed_mask.sum() > 0 and np.isin(changed_mask, [0, 1]).all()
        if item['kind'] == 'rotation':
            assert 0 < valid.mean() < 1 and not changed_mask[~valid].any()
        else:
            assert valid.all() and np.array_equal(changed_mask, mask)
        checked.append({**item, 'valid_fraction': float(valid.mean()), 'defect_pixels': int(changed_mask.sum())})
    return {'status': 'passed', 'deterministic_transform_checks': checked}


if __name__ == '__main__':
    print(json.dumps(validate_transforms(), indent=2))
