"""CPU-only checks for logit stability and fitted-head identity verification."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

import numpy as np
from PIL import Image
from scipy.special import expit

from extensions.synthetic_logits import SyntheticLogitHead, feature_identity_signature


def main():
    from threadpoolctl import threadpool_limits
    identity = {"model": "validation_dummy", "weights_sha256": "a", "layers": [11], "resolution": 112}
    signature = feature_identity_signature(identity)
    assert signature == feature_identity_signature(dict(reversed(list(identity.items()))))
    assert signature != feature_identity_signature({**identity, "weights_sha256": "b"})

    # Sigmoid confidence saturates; decision values preserve the ranking.
    adapter = SyntheticLogitHead.__new__(SyntheticLogitHead)
    query_a = np.tile(np.array([[1.0, 0.1]], dtype=np.float32), (200, 1))
    query_b = np.tile(np.array([[1.0, 0.2]], dtype=np.float32), (200, 1))
    adapter.head = SimpleNamespace(extractor=lambda x: (x, (10, 20)),
                                   mean=np.zeros(2, np.float32), scale=np.ones(2, np.float32),
                                   coef=np.array([100, 0], np.float32), intercept=0.0)
    score_a, raw_a = adapter.predict(query_a)
    score_b, raw_b = adapter.predict(query_b)
    assert score_a > score_b > 90
    assert np.array_equal(expit(raw_a), expit(raw_b))
    assert np.array_equal(adapter.predict(query_a)[1], raw_a)

    parent = Path(__file__).resolve().parents[1] / "tmp" / "synthetic_logits_validation"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory, threadpool_limits(limits=2):
        root = Path(directory)
        train = root / "train/good"
        train.mkdir(parents=True)
        yy, xx = np.mgrid[:112, :140]
        image = np.stack([30 + xx * 1.2, 40 + yy * 1.4, np.full_like(xx, 100)], axis=2)
        image = np.clip(image, 0, 255).astype(np.uint8)
        image[30:70, 50:90] = [220, 40, 70]
        reference = train / "normal.png"
        Image.fromarray(image).save(reference)
        query = root / "query.png"
        Image.fromarray(np.roll(image, 3, axis=1)).save(query)

        def dummy_features(x):
            if not isinstance(x, np.ndarray):
                with Image.open(x) as im:
                    x = np.array(im.convert("RGB"))
            patches = (x.astype(np.float32) / 255).reshape(8, 14, 10, 14, 3)
            return np.concatenate([patches.mean(axis=(1, 3)).reshape(-1, 3),
                                   patches.std(axis=(1, 3)).reshape(-1, 3)], axis=1), (8, 10)

        fitted = SyntheticLogitHead([reference], dummy_features, root / "head",
                                    feature_signature=signature, seed=2,
                                    synth_per_reference=4, resolution=112)
        score, raw = fitted.predict(query)
        loaded = SyntheticLogitHead.from_checkpoint(root / "head", dummy_features,
                                                    feature_signature=signature)
        assert loaded.predict(query)[0] == score
        assert np.array_equal(loaded.predict(query)[1], raw)
        assert np.isfinite(raw).all()
        record = json.loads((root / "head/synthetic_logits.json").read_text())
        assert record["score_transform"] == "logit_before_aggregation"
        assert record["feature_signature"] == signature
        try:
            SyntheticLogitHead.from_checkpoint(root / "head", dummy_features,
                                               feature_signature=feature_identity_signature({**identity, "weights_sha256": "b"}))
            raise AssertionError("Changed model weights were silently accepted")
        except ValueError as error:
            assert "recipe differs" in str(error)
        weights_path = root / "head/synthetic_head.npz"
        with np.load(weights_path) as weights:
            changed = {key: weights[key] for key in weights.files}
        changed["intercept"] = changed["intercept"] + 0.5
        np.savez(weights_path, **changed)
        try:
            SyntheticLogitHead.from_checkpoint(root / "head", dummy_features, feature_signature=signature)
            raise AssertionError("Changed classifier weights were silently accepted")
        except RuntimeError as error:
            assert "classifier changed" in str(error)
    print(json.dumps({"status": "passed", "device": "CPU",
                      "checks": ["feature-identity hash independent of dictionary order",
                                 "changed backbone identity changes signature",
                                 "logits retain ranking where float32 sigmoid saturates",
                                 "logit predictions repeat exactly",
                                 "fit and portable checkpoint predictions agree",
                                 "adapter metadata binds actual score transform",
                                 "changed backbone rejected",
                                 "modified fitted-classifier weights rejected"],
                      "note": "Generated images and dummy RGB features only; not formal experiment evidence"}, indent=2))


if __name__ == "__main__":
    main()
