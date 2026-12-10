"""Scheduled CUDA compatibility checks; never formal accuracy evidence.

Run only in the baseline GPU slot, before the fixed CAE and synthetic protocols.
Uses permitted normal training images and never opens test images or labels.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time

import numpy as np

from extensions.baselines import ConvAutoencoderDetector
from extensions.dino_engine import DinoFeatureEngine
from extensions.run_baselines import write_json
from extensions.synthetic_logits import SyntheticLogitHead, feature_identity_signature


ROOT = Path(__file__).resolve().parents[1]


def main():
    import cv2
    import torch
    from threadpoolctl import threadpool_limits

    output = ROOT / "outputs/extensions_20261125"
    directory = output / "smoke/baselines_cuda"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    category = manifest["required_categories"][0]
    record = manifest["categories"][category]
    train_root = Path(manifest["data_root"]) / category / "train/good"
    forbidden = [train_root / name for name in record["calibration"]]
    eligible = sorted(path for path in train_root.iterdir() if path.is_file()
                      and path.name not in record["calibration"])
    references = [train_root / name for name in record["references"]["1:0"]]
    query = next(p for p in reversed(eligible) if p not in references and p not in eligible[:4])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the allocated compatibility-check slot")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    plan = {"purpose": "CUDA compatibility only; no test images, metrics or hyperparameter selection",
            "category": category, "cae_training": [p.name for p in eligible[:4]],
            "cae_epochs": 1, "resolution": 448, "synthetic_references": [p.name for p in references],
            "synthetic_images_per_reference": 16, "normal_query": query.name,
            "seed": 0, "device": torch.cuda.get_device_name(0),
            "cudnn_deterministic": True, "cudnn_benchmark": False}
    write_json(directory / "plan.json", plan)
    started = time.perf_counter()
    result = {"plan": plan, "status": "running", "checks": []}
    write_json(directory / "result.json", result)
    try:
        with threadpool_limits(limits=2):
            cae = ConvAutoencoderDetector(eligible[:4], directory / "cae", seed=0,
                                           epochs=1, max_train=4, resolution=448, device="cuda",
                                           forbidden_paths=forbidden, batch_size=4)
            score, raw = cae.predict(query)
            loaded = ConvAutoencoderDetector.from_checkpoint(directory / "cae", device="cuda")
            score2, raw2 = loaded.predict(query)
            assert np.isfinite(raw).all() and np.isfinite(score)
            np.testing.assert_array_equal(raw, raw2)
            assert score == score2
            result["checks"].append({"method": "normal_cae", "map_shape": list(raw.shape),
                                     "finite": True, "reload_equal": True,
                                     "resources": cae.resources})
            del cae, loaded, raw, raw2
            gc.collect()
            torch.cuda.empty_cache()
            engine = DinoFeatureEngine(device="cuda", layers=(5, 11), cache_enabled=False,
                                       cache_dir=output / "cache/dino_float32", cpu_threads=2)
            signature = feature_identity_signature(engine.identity)
            def features(image):
                value = engine.extract(image, use_cache=False)
                return value.features[11], value.grid
            head = SyntheticLogitHead(references, features, directory / "cutpaste_head",
                                       feature_signature=signature, seed=0, synth_per_reference=16,
                                       resolution=448, forbidden_paths=forbidden)
            score, raw = head.predict(query)
            loaded = SyntheticLogitHead.from_checkpoint(directory / "cutpaste_head", features,
                                                        feature_signature=signature)
            score2, raw2 = loaded.predict(query)
            assert np.isfinite(raw).all() and np.isfinite(score)
            np.testing.assert_array_equal(raw, raw2)
            assert score == score2
            result["checks"].append({"method": "cutpaste_head", "map_shape": list(raw.shape),
                                     "finite": True, "reload_equal": True,
                                     "resources": head.resources})
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["seconds"] = time.perf_counter() - started
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
