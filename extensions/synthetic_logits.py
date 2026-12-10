"""Predeclared logit scoring for the normal-only CutPaste logistic classifier.

The fitted classifier is unchanged. Unbounded decision values are aggregated
before any sigmoid to avoid float32 saturation creating artificial score ties.
This extension was fixed before the first formal synthetic-head test run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from metrics import top_one_percent
from extensions.baselines import SyntheticHeadDetector


def feature_identity_signature(identity):
    """Bind the head to actual model weights, sources and extraction settings."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _check_signature(signature):
    if not isinstance(signature, str) or len(signature) != 64 or any(c not in "0123456789abcdef" for c in signature):
        raise ValueError("feature_signature must be a SHA256 of the actual extraction identity")


class SyntheticLogitHead:
    """Frozen-feature logistic classifier with explicit inference-transform metadata.

    The underlying synthetic_head.json describes fitting the binary classifier;
    synthetic_logits.json binds its weights and the actual logit inference rule.
    Neither raw logits nor sigmoid outputs are calibrated defect probabilities.
    """
    def __init__(self, reference_paths, feature_extractor, checkpoint_dir, *, feature_signature, **kwargs):
        _check_signature(feature_signature)
        self.head = SyntheticHeadDetector(reference_paths, feature_extractor, checkpoint_dir,
                                          feature_signature=feature_signature, **kwargs)
        self._bind(checkpoint_dir, feature_signature, allow_create=True)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir, feature_extractor, *, feature_signature):
        """Inference-only load, refusing changed backbone weights or classifier."""
        _check_signature(feature_signature)
        instance = cls.__new__(cls)
        instance.head = SyntheticHeadDetector.from_checkpoint(checkpoint_dir, feature_extractor,
                                                              feature_signature=feature_signature)
        instance._bind(checkpoint_dir, feature_signature, allow_create=False)
        return instance

    def _bind(self, checkpoint_dir, signature, allow_create):
        checkpoint_dir = Path(checkpoint_dir)
        configuration = {
            "version": 1,
            "adapter": "SyntheticLogitHead",
            "score_transform": "logit_before_aggregation",
            "image_score": "mean of largest1percent patch logits",
            "pixel_score": "raw patch logit; shared native rendering performed by evaluator",
            "feature_signature": signature,
            "adapter_source_sha256": _file_digest(__file__),
            "training_metadata_sha256": _file_digest(checkpoint_dir / "synthetic_head.json"),
            "classifier_weights_sha256": _file_digest(checkpoint_dir / "synthetic_head.npz"),
            "reason": "avoid float32 sigmoid saturation and artificial ranking ties",
            "selection": "fixed before formal synthetic-head test evaluation",
            "score_is_probability": False,
        }
        metadata_path = checkpoint_dir / "synthetic_logits.json"
        if metadata_path.exists():
            saved = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved != configuration:
                raise RuntimeError("Logit adapter identity, backbone, or fitted classifier changed")
        elif allow_create:
            _write_json(metadata_path, configuration)
        else:
            raise FileNotFoundError("Missing verified logit adapter metadata")
        self.resources = dict(self.head.resources)
        self.resources.update({"score_transform": "logit_before_aggregation",
                               "feature_signature": signature, "score_is_probability": False,
                               "classifier_weights_sha256": configuration["classifier_weights_sha256"]})
        self.reference_paths = self.head.reference_paths
        self.resolution = self.head.resolution

    def predict(self, path):
        features, grid = self.head.extractor(path)
        features = np.asarray(features, dtype=np.float32)
        normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        standardized = (normalized - self.head.mean) / self.head.scale
        raw = (standardized @ self.head.coef + self.head.intercept).reshape(grid).astype(np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("Synthetic classifier generated nonfinite logits")
        return top_one_percent(raw), raw
