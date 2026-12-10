"""Targeted extension validation. CPU tests run by default; --gpu is explicit.

Run from Project2: python -m extensions.dino_validation
Real-data validation is opt-in and acquires no GPU until --gpu is passed.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

from .dino_engine import FeatureRecord, DinoFeatureEngine, DinoDetector, fused_features, ROOT


def cpu_checks():
    import faiss
    from memory_selection import select_memory
    rng = np.random.default_rng(13)
    a = rng.normal(size=(16, 384)).astype(np.float32)
    b = rng.normal(size=(16, 384)).astype(np.float32)
    record = FeatureRecord({5: a, 11: b}, (4, 4), (56, 56), "test", False, 0, 0)
    single = fused_features(record, (11,))
    expected = b.copy(); faiss.normalize_L2(expected)
    np.testing.assert_array_equal(single, expected)
    fused = fused_features(record, (5, 11))
    na = a.copy(); faiss.normalize_L2(na)
    np.testing.assert_allclose(fused @ fused.T, ((na @ na.T) + (expected @ expected.T))/2, atol=3e-7)
    np.testing.assert_array_equal(a, record.features[5])
    np.testing.assert_array_equal(b, record.features[11])
    masks = np.array([True]*3+[False]*5+[True]*6+[False]*2)
    tested = 0
    for ratio in (.1, .25, .5, 1):
        for method in ("random_memory", "coverage_memory", "balanced_memory"):
            for grouped in (True, False):
                for fraction in (.25, .5, .75, 1):
                    ids = select_memory(single, [8,8] if grouped else [16], masks,
                                        method, 0, ratio=ratio, fg_fraction=fraction)
                    assert len(ids) == len(set(ids)) == int(np.ceil(16*ratio))
                    assert min(ids)>=0 and max(ids)<16
                    tested += 1
    return {"single_layer_matches_faiss": True,
            "concat_cosine_equals_mean_layer_cosine": True,
            "input_features_preserved": True, "budget_configurations": tested}


def gpu_checks():
    import torch
    from protocol import DATA, load_manifest
    from src.utils import dists2map
    manifest = load_manifest()
    record = manifest["categories"]["candle"]
    refs = [DATA/"candle/train/good"/n for n in record["references"]["1:0"]]
    engine = DinoFeatureEngine(device="cuda")
    detector = DinoDetector(engine, refs, method="full", seed=0)
    directory = ROOT/"outputs/anomalydino/candle/shot_1/seed_0"
    saved = json.loads((directory/"predictions.json").read_text())
    checks=[]
    # First bad image is the first official query. This establishes exact anchor parity.
    name = sorted(record["test"]["bad"])[0]
    path = DATA/"candle/test/bad"/name
    score, raw = detector.predict(path)
    expected_raw=np.load(directory/f"anomaly_maps/seed=0/candle/test/bad/{Path(name).stem}.npy")
    np.testing.assert_array_equal(raw, expected_raw)
    assert score == saved[f"bad/{name}"]["score"]
    checks.append({"image":str(path),"score":score,"raw_map_bitwise_equal":True})
    # Cache reads must return original float32 features, never quantized features.
    fresh=engine.extract(path,use_cache=False)
    cached=engine.extract(path)
    for layer in engine.layers:np.testing.assert_array_equal(fresh.features[layer],cached.features[layer])
    # No ratio-1 selection may change the full-bank anchor.
    other=DinoDetector(engine,refs,method="balanced",seed=0,ratio=1)
    ratio_score,ratio_raw=other.predict(path)
    np.testing.assert_array_equal(raw,ratio_raw);assert score==ratio_score
    # PCA stream isolation: diagnostics do not alter caller's random generator.
    original=np.random.get_state();engine.foreground_mask(cached,np.random.RandomState(2).get_state())
    restored=np.random.get_state()
    assert original[0]==restored[0] and np.array_equal(original[1],restored[1]) and original[2:]==restored[2:]
    return {"device":torch.cuda.get_device_name(0),"anchor_checks":checks,
            "cached_features_bitwise_equal":True,"ratio_one_identity":True,"global_rng_preserved":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--gpu",action="store_true");args=parser.parse_args()
    results={"cpu":cpu_checks()}
    if args.gpu:results["gpu"]=gpu_checks()
    print(json.dumps(results,indent=2))
