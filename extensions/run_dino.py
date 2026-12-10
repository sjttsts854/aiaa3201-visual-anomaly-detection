"""Resumable, single-GPU formal queue for predeclared DINO extensions.

The original 360 configurations are read-only anchors. New records live under
outputs/extensions_20261125/runs. Cached inference times are diagnostic; use
benchmark_expanded.py with cache reads disabled for latency claims.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES, SHOTS, SEEDS, write_json
from extensions.prepare_extended_data import MANIFEST_PATH
from extensions.dino_engine import DinoFeatureEngine, DinoDetector

OUTPUT = ROOT / "outputs/extensions_20261125"
STAGES = ("directions", "budgets", "foreground", "global", "twelve")
SOURCE_FILES = ("extensions/dino_engine.py", "memory_selection.py",
                "third_party/AnomalyDINO/src/backbones.py",
                "third_party/AnomalyDINO/src/utils.py")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def jobs(stage, manifest):
    selected = STAGES if stage == "all" else (stage,)
    result = []
    for part in selected:
        if part == "directions":
            variants = [
                ("dino_multilayer", {"method":"full", "layers":(5,11)}),
                ("dino_foreground", {"method":"foreground", "layers":(11,)}),
                ("dino_multilayer_balanced25", {"method":"balanced", "ratio":.25, "layers":(5,11)}),
            ]
            settings = itertools.product(CATEGORIES, (1,8), SEEDS)
        elif part == "budgets":
            variants = [(f"balanced_r{int(r*100)}", {"method":"balanced", "ratio":r}) for r in (.1,.5)]
            settings = itertools.product(CATEGORIES, (8,), SEEDS)
        elif part == "foreground":
            variants = [(f"balanced_fg{int(f*100)}", {"method":"balanced", "ratio":.25, "fg_fraction":f}) for f in (.25,.5,1)]
            settings = itertools.product(CATEGORIES, (8,), SEEDS)
        elif part == "global":
            variants = [("coverage_global25", {"method":"coverage", "ratio":.25, "grouped":False})]
            settings = itertools.product(CATEGORIES, (1,), SEEDS)
        elif part == "twelve":
            variants = [("anomalydino", {"method":"full"}), ("balanced_memory", {"method":"balanced", "ratio":.25})]
            categories = [c for c in manifest["categories"] if c not in CATEGORIES]
            settings = itertools.product(categories, SHOTS, SEEDS)
        else:
            raise ValueError(part)
        for category, shot, seed in settings:
            for tag, parameters in variants:
                result.append({"stage":part,"method":tag,"category":category,"shot":shot,"seed":seed,
                               "parameters":parameters})
    return result


def query_items(category_record, data_root, category):
    # Exact ordering of the official detector's sorted type_anomalies.
    for label in ("bad", "calibration", "good"):
        names = category_record["calibration"] if label == "calibration" else category_record["test"][label]
        folder = "train/good" if label == "calibration" else "test/" + label
        for name in sorted(names):
            yield f"{label}/{name}", Path(data_root)/category/folder/name, label, name


class MemoryMonitor:
    """Sample process RSS without mislabeling it as exact peak allocation."""
    def __init__(self, interval=.05):
        import psutil
        self.process=psutil.Process(os.getpid()); self.interval=interval
        self.peak=0; self.stop_event=threading.Event(); self.thread=None
    def sample(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
    def __enter__(self):
        self.sample()
        def worker():
            while not self.stop_event.wait(self.interval):self.sample()
        self.thread=threading.Thread(target=worker,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.sample();self.stop_event.set();self.thread.join(timeout=2)


def _normalized_config(job, manifest, implementation):
    record=manifest["categories"][job["category"]]
    config={**job,"family":"dino","data_root":manifest["data_root"],
            "references":record["references"][f'{job["shot"]}:{job["seed"]}'],
            "calibration":record["calibration"], "resolution":448, "preprocess":"agnostic",
            "backbone":"dinov2_vits14", "precision":"float32", "faiss_device":"cpu",
            "cpu_threads":4, "raw_map_format":"official float64 patch-grid nearest-neighbor distances",
            "raw_map_layout":"raw_maps/{label}/{stem}.npy", "query_order":["bad","calibration","good"],
            "category_manifest_sha256":digest(record), "implementation_sha256":implementation,
            "test_count":sum(map(len,record["test"].values())),
            "cache_timing_note":"Per-image wall times may use cached features and are diagnostic only",
            "test_settings_predeclared":"extensions/EXECUTION_PLAN.md"}
    return json.loads(json.dumps(config))


def _complete(directory, config, expected_keys, engine=None):
    marker=directory/"complete.json"
    if not marker.is_file() or not (directory/"predictions.json").is_file():return False
    completed=json.loads(marker.read_text())
    if completed.get("config_sha256")!=digest(config):
        raise RuntimeError(f"Completed run has incompatible config: {directory}")
    bank_path=directory/"bank.json"
    if not bank_path.is_file():return False
    bank=json.loads(bank_path.read_text())
    if engine is not None and digest(bank["engine_identity"])!=digest(engine.identity):
        raise RuntimeError(f"Model weights or feature implementation changed: {directory}")
    reference_hashes=list(dict.fromkeys(hashlib.sha256(
        (Path(config["data_root"])/config["category"]/"train/good"/name).read_bytes()).hexdigest()
        for name in config["references"]))
    if reference_hashes!=bank["reference_image_sha256"]:
        raise RuntimeError(f"Reference image contents changed: {directory}")
    predictions=json.loads((directory/"predictions.json").read_text())
    if set(predictions)!=expected_keys:return False
    for key in expected_keys:
        if not key.startswith("calibration/"):
            label,name=key.split("/",1)
            if not (directory/"raw_maps"/label/(Path(name).stem+".npy")).is_file():return False
    return True


def run_config(engine, job, manifest, implementation, skip_pixel=True):
    import torch
    config=_normalized_config(job,manifest,implementation)
    category,shot,seed=job["category"],job["shot"],job["seed"]
    directory=OUTPUT/"runs"/job["method"]/category/f"shot_{shot}"/f"seed_{seed}"
    record=manifest["categories"][category]
    queries=list(query_items(record,manifest["data_root"],category))
    expected={q[0] for q in queries}
    if (directory/"config.json").is_file():
        if json.loads((directory/"config.json").read_text())!=config:
            raise RuntimeError(f"Refusing to overwrite changed experiment: {directory}")
    else:write_json(directory/"config.json",config)
    if _complete(directory,config,expected,engine=engine):
        print("REUSE "+str(directory.relative_to(OUTPUT)),flush=True)
        if not skip_pixel:
            from extensions.ext_evaluate import evaluate_run
            evaluate_run(directory, record, manifest["data_root"], category, rendering="dino")
        return {"status":"reused","directory":str(directory)}
    if shutil.disk_usage(ROOT).free < 12*2**30:
        raise RuntimeError("Less than12GiB free: pause before adding feature caches; preserve all experiment records")
    start=time.perf_counter()
    predictions={}
    partial=directory/"predictions.partial.json"
    if partial.is_file():predictions=json.loads(partial.read_text())
    if not set(predictions).issubset(expected):raise ValueError("Unexpected partial prediction keys")
    refs=[Path(manifest["data_root"])/category/"train/good"/n for n in config["references"]]
    if set(config["references"]) & set(config["calibration"]):raise ValueError("Calibration leakage")
    torch.manual_seed(seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    with MemoryMonitor() as memory:
        detector=DinoDetector(engine,refs,seed=seed,**job["parameters"])
        write_json(directory/"bank.json",detector.metadata)
        for index,(key,path,label,name) in enumerate(queries):
            # Replaying a completed prefix also replays its PCA random stream;
            # this is deliberately safer than skipping inputs on resume.
            score,raw=detector.predict(path)
            if key in predictions:
                if score!=predictions[key]["score"]:
                    raise RuntimeError(f"Partial-run replay changed score: {directory}/{key}")
            else:
                predictions[key]={"score":float(score),"seconds":float(detector.last_prediction_metadata["total_seconds"]),
                                  **detector.last_prediction_metadata}
            if label!="calibration":
                target=directory/"raw_maps"/label/(Path(name).stem+".npy")
                if target.is_file():
                    existing=np.load(target)
                    if not np.array_equal(existing,raw):raise RuntimeError(f"Partial map differs: {target}")
                else:
                    target.parent.mkdir(parents=True,exist_ok=True)
                    temporary=target.with_suffix(".npy.tmp")
                    with temporary.open("wb") as handle:np.save(handle,raw)
                    os.replace(temporary,target)
            if (index+1)%25==0:
                write_json(partial,predictions)
                print(f'QUERY {job["method"]}/{category}/{shot}/{seed} {index+1}/{len(queries)}',flush=True)
        test=[v for key,v in predictions.items() if not key.startswith("calibration/")]
        resource={**{k:v for k,v in detector.metadata.items() if k!="selection_indices"},
                  "elapsed_seconds":time.perf_counter()-start,
                  "peak_gpu_allocated_mb":torch.cuda.max_memory_allocated()/2**20,
                  "gpu_device":torch.cuda.get_device_name(0),
                  "cpu_rss_sampled_peak_mib":memory.peak/2**20,"cpu_rss_sample_interval_seconds":memory.interval,
                  "cpu_memory_note":"sampled process RSS includes shared model/cache; not isolated malloc peak",
                  "mean_inference_seconds":float(np.mean([x["seconds"] for x in test])),
                  "test_cached_predictions":sum(x["feature_cache_hit"] for x in test),
                  "timing_scope":"diagnostic cached mixed workload; not end-to-end efficiency claim"}
    write_json(directory/"resources.json",resource)
    write_json(directory/"predictions.json",predictions)
    write_json(directory/"complete.json",{"status":"inference_complete","config_sha256":digest(config),
               "completed_at":utc_now(),"test_images":len(test),"calibration_images":20,
               "pixel_evaluation_pending":skip_pixel,"runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    if partial.exists():partial.unlink()  # generated checkpoint only; final predictions are atomically retained
    if not skip_pixel:
        from extensions.ext_evaluate import evaluate_run
        evaluate_run(directory, record, manifest["data_root"], category, rendering="dino")
    return {"status":"completed","directory":str(directory),"seconds":time.perf_counter()-start}


def validate_anchors(engine,manifest,force=False):
    """Check unchanged old scores/maps and compression indices before reuse."""
    path=OUTPUT/"dino_anchor_validation.json"
    implementation=source_hashes()
    if path.is_file() and not force:
        saved=json.loads(path.read_text())
        if saved.get("implementation_sha256")==implementation and saved.get("status")=="passed":return saved
    checked=[]
    cases=[(c,k,0) for c in CATEGORIES for k in (1,8)]
    cases += [("candle",k,s) for k in (1,8) for s in (1,2)]
    for category,shot,seed in cases:
        record=manifest["categories"][category]
        refs=[Path(manifest["data_root"])/category/"train/good"/n for n in record["references"][f"{shot}:{seed}"]]
        for method,params in (("anomalydino",{"method":"full"}),("balanced_memory",{"method":"balanced","ratio":.25})):
            detector=DinoDetector(engine,refs,seed=seed,**params)
            old=ROOT/"outputs"/method/category/f"shot_{shot}"/f"seed_{seed}"
            saved=json.loads((old/"predictions.json").read_text())
            if method=="balanced_memory":
                old_bank=json.loads((old/"compression.json").read_text())
                if detector.metadata["selection_sha256"]!=old_bank["selection_sha256"]:
                    raise AssertionError(f"Legacy bank-index parity failed: {category}/{shot}/{seed}")
            for name in sorted(record["test"]["bad"])[:3]:
                score,raw=detector.predict(Path(manifest["data_root"])/category/"test/bad"/name)
                saved_map=np.load(old/f"anomaly_maps/seed={seed}/{category}/test/bad/{Path(name).stem}.npy")
                if score!=saved[f"bad/{name}"]["score"] or not np.array_equal(raw,saved_map):
                    raise AssertionError(f"Legacy output parity failed: {method}/{category}/{shot}/{seed}/{name}; delta={score-saved[f'bad/{name}']['score']}")
                checked.append({"method":method,"category":category,"shot":shot,"seed":seed,"image":"bad/"+name,
                                "score":score,"map_bitwise_equal":True})
            print(f"ANCHOR_OK {method}/{category}/{shot}/{seed}",flush=True)
    result={"status":"passed","implementation_sha256":implementation,"checked_predictions":len(checked),
            "checked_configurations":len(cases)*2,"query_scope":"first three anomalous queries in official sequence",
            "all_compressed_index_hashes_match":True,"checked_at":utc_now(),"checks":checked}
    write_json(path,result);return result


def cpu_preflight(manifest):
    matrix=jobs("all",manifest)
    counts=Counter(x["stage"] for x in matrix)
    assert dict(counts)=={"directions":108,"budgets":36,"foreground":54,"global":18,"twelve":144}
    identifiers={(j["method"],j["category"],j["shot"],j["seed"]) for j in matrix}
    assert len(identifiers)==len(matrix)==360
    for job in matrix:
        record=manifest["categories"][job["category"]]
        names=record["references"][f'{job["shot"]}:{job["seed"]}']
        assert len(names)==job["shot"] and not set(names)&set(record["calibration"])
        assert all((Path(manifest["data_root"])/job["category"]/"train/good"/n).is_file() for n in names)
    from extensions.dino_validation import cpu_checks
    return {"status":"passed","configurations":len(matrix),"stage_counts":dict(counts),"engine_checks":cpu_checks()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("all","anchors")+STAGES,default="all")
    parser.add_argument("--skip-pixel",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--skip-anchors",action="store_true",help="Only for documented smoke tests, not first formal execution")
    parser.add_argument("--categories",nargs="+")
    parser.add_argument("--shots",nargs="+",type=int)
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--max-runs",type=int)
    args=parser.parse_args()
    manifest=json.loads(MANIFEST_PATH.read_text())
    preflight=cpu_preflight(manifest)
    write_json(OUTPUT/"dino_cpu_preflight.json",preflight)
    matrix=[] if args.stage=="anchors" else jobs(args.stage,manifest)
    for key,values in (("category",args.categories),("shot",args.shots),("seed",args.seeds)):
        if values is not None:matrix=[j for j in matrix if j[key] in values]
    if args.max_runs is not None:matrix=matrix[:args.max_runs]
    print(json.dumps({"preflight":preflight,"selected_configurations":len(matrix)}),flush=True)
    if args.dry_run:return
    engine=DinoFeatureEngine(device="cuda",layers=(5,11),cache_dir=OUTPUT/"cache/dino_float32")
    if not args.skip_anchors:validate_anchors(engine,manifest)
    if args.stage=="anchors":return
    implementation=source_hashes();completed=[];start=time.perf_counter()
    state_path=OUTPUT/f"dino_queue_{args.stage}.json"
    for position,job in enumerate(matrix):
        print("START "+json.dumps({"position":position+1,"total":len(matrix),**job}),flush=True)
        try:
            result=run_config(engine,job,manifest,implementation,skip_pixel=args.skip_pixel)
        except BaseException as error:
            failure={"status":"interrupted" if isinstance(error,KeyboardInterrupt) else "failed",
                     "job":job,"message":str(error),"traceback":traceback.format_exc(),"at":utc_now()}
            directory=OUTPUT/"runs"/job["method"]/job["category"]/f'shot_{job["shot"]}'/f'seed_{job["seed"]}'
            write_json(directory/"failure.json",failure)
            write_json(state_path,{"status":failure["status"],"completed":len(completed),"total":len(matrix),"failure":failure,"results":completed})
            raise
        completed.append({**job,**result})
        state={"status":"running" if position+1<len(matrix) else "complete","completed":len(completed),
               "total":len(matrix),"updated_at":utc_now(),"seconds":time.perf_counter()-start,
               "engine_cache":engine.statistics,"results":completed}
        write_json(state_path,state)
        print("DONE "+json.dumps({"position":position+1,"total":len(matrix),"method":job["method"],"category":job["category"],"shot":job["shot"],"seed":job["seed"],**result}),flush=True)


if __name__=="__main__":main()
