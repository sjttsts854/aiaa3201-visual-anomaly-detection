"""Exact native evaluation for new experiments and read-only legacy supplements."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime,timezone
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'third_party/AnomalyDINO'))
import cv2
import numpy as np
from PIL import Image
from protocol import CATEGORIES,SHOTS,SEEDS,DATA,load_manifest,write_json
from extensions.extra_metrics import evaluate_images,evaluate_pixels_native_streaming
from extensions.reliability import analyze_scores
PROTECTED_METHODS=('template','anomalydino','random_memory','coverage_memory','balanced_memory')


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _check_new_output(directory):
    directory=Path(directory).resolve()
    for method in PROTECTED_METHODS:
        if directory.is_relative_to((ROOT/'outputs'/method).resolve()):
            raise ValueError(f'Refusing to write into protected legacy outputs: {directory}')
    return directory


def evaluate_run(run_dir,record,data_root,category,pixel=True,rendering='dino',
                 *,source_run_dir=None,map_resolver=None,overwrite=False):
    """Evaluate then atomically save NEW run_dir/metrics.json.

    Input: predictions.json maps good/name,bad/name,calibration/name to
    {score,seconds}; raw_maps/{label}/{stem}.npy contains all test maps.
    record is manifest['categories'][category]; data_root is the prepared1cls
    base. 'dino' applies official dists2map resize+sigma4; 'dense_smoothed'
    applies cv2 bilinear resize only. source_run_dir and map_resolver adapt old
    inputs without writing to them. pixel=False is diagnostic-only.
    """
    directory=_check_new_output(run_dir)
    source=Path(source_run_dir or directory).resolve()
    category_root=Path(data_root).resolve()/category
    if rendering not in ('dino','dense_smoothed'):raise ValueError('Unknown rendering')
    predictions_path=source/'predictions.json'
    predictions=json.loads(predictions_path.read_text(encoding='utf-8'))
    expected={f'{label}/{name}' for label in ('good','bad') for name in record['test'][label]}
    expected|={f'calibration/{name}' for name in record['calibration']}
    if set(predictions)!=expected:raise ValueError('Prediction membership differs from test+calibration manifest')
    if len(record['calibration'])!=20:raise ValueError('Exactly twenty calibration images required')
    labels=[];scores=[];times=[];files=[];maps=[]
    for label in ('good','bad'):
        for name in record['test'][label]:
            if Path(name).name!=name:raise ValueError('Manifest names must be basenames')
            item=predictions[f'{label}/{name}'];score=float(item['score']);seconds=float(item['seconds'])
            if not np.isfinite(score) or not np.isfinite(seconds) or seconds<0:raise ValueError('Invalid score/time')
            image_path=category_root/'test'/label/name
            if not image_path.is_file():raise FileNotFoundError(image_path)
            mask_path=category_root/'ground_truth/bad'/(Path(name).stem+'.png') if label=='bad' else None
            if mask_path is not None and not mask_path.is_file():raise FileNotFoundError(mask_path)
            path=Path(map_resolver(label,name)) if map_resolver is not None else source/'raw_maps'/label/(Path(name).stem+'.npy')
            if pixel and not path.is_file():raise FileNotFoundError(path)
            labels.append(int(label=='bad'));scores.append(score);times.append(seconds)
            files.append((label,name,image_path,mask_path,path))
            if pixel:
                stat=path.stat();maps.append({'file':f'{label}/{name}','size':stat.st_size,'mtime_ns':stat.st_mtime_ns})
    cal=[float(predictions[f'calibration/{name}']['score']) for name in record['calibration']]
    image_metrics=evaluate_images(labels,scores)
    reliability=analyze_scores(labels,scores,cal)
    implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__),Path(__file__).with_name('extra_metrics.py'),Path(__file__).with_name('reliability.py'))}
    source_config=source/'config.json'
    config=json.loads(source_config.read_text()) if source_config.exists() else None
    signature={'protocol_version':1,'category':category,'rendering':rendering,'pixel':bool(pixel),
        'record_sha256':_digest(record),'predictions_sha256':hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        'config_sha256':_digest(config),'metric_implementation_sha256':implementation,
        'map_metadata_sha256':_digest(maps),'data_root':str(Path(data_root).resolve())}
    destination=directory/'metrics.json'
    if destination.exists() and not overwrite:
        existing=json.loads(destination.read_text())
        if existing.get('evaluation_signature')==signature:return existing
        raise RuntimeError(f'Existing metrics have a different evaluation signature; inspect before explicit overwrite: {destination}')
    if rendering=='dino':
        from src.utils import dists2map
    def pairs():
        for label,name,image_path,mask_path,path in files:
            with Image.open(image_path) as image:width,height=image.size
            raw=np.load(path,allow_pickle=False)
            if raw.ndim!=2 or not np.isfinite(raw).all():raise ValueError(f'Invalid raw map: {path}')
            prediction=dists2map(raw,(height,width)) if rendering=='dino' else cv2.resize(raw,(width,height),interpolation=cv2.INTER_LINEAR)
            if mask_path is None:mask=np.zeros((height,width),dtype=np.uint8)
            else:
                with Image.open(mask_path) as image:mask=(np.array(image)>0).astype(np.uint8)
                if mask.shape!=(height,width):raise ValueError(f'Mask shape mismatch: {mask_path}')
            yield prediction,mask
    started=time.perf_counter()
    pixel_metrics=evaluate_pixels_native_streaming(pairs) if pixel else {
        'pixel_auroc':None,'pixel_ap':None,'aupro_030':None,
        'evaluation_protocol':{'status':'not evaluated; diagnostic-only'}}
    result={**image_metrics,**pixel_metrics,'category':category,'test_count':len(labels),
        'test_normal_count':labels.count(0),'test_anomaly_count':labels.count(1),
        'mean_inference_seconds':float(np.mean(times)),
        'demo_threshold':reliability['threshold'],'threshold_rule':reliability['threshold_rule'],
        'demo_false_positives':reliability['operational']['false_positives'],
        'demo_false_negatives':reliability['operational']['false_negatives'],
        'demo_fpr':reliability['operational']['selective_fpr'],'demo_fnr':reliability['operational']['selective_fnr'],
        'pixel_evaluation':'exact; native mask resolution; all test images including normal; no score normalization' if pixel else 'not evaluated',
        'rendering':rendering,'pixel_evaluation_seconds':time.perf_counter()-started,
        'reliability':reliability,'evaluation_signature':signature,
        'evaluation_completed_utc':datetime.now(timezone.utc).isoformat()}
    # Return the same canonical JSON structure on first evaluation and resume.
    result=json.loads(json.dumps(result,allow_nan=False))
    directory.mkdir(parents=True,exist_ok=True);write_json(destination,result)
    return result


def legacy_batch(output=None,methods=('anomalydino','balanced_memory'),categories=CATEGORIES,shots=SHOTS,seeds=SEEDS):
    output=_check_new_output(output or ROOT/'outputs/extensions_20261125/optional_legacy')
    output.mkdir(parents=True,exist_ok=True);manifest=load_manifest()
    plan={'methods':list(methods),'categories':list(categories),'shots':list(shots),'seeds':list(seeds),
        'metrics':'exact native pixel AUROC/AP/AUPRO0.30; image AP/AUROC; normal-calibrated reliability',
        'source':'read-only original predictions/maps','destination':str(output),'cpu_threads':2}
    plan_path=output/'protocol.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise RuntimeError('Legacy supplementary plan changed')
    write_json(plan_path,plan);rows=[];failures=[];total=len(methods)*len(categories)*len(shots)*len(seeds);started=time.time()
    for method in methods:
        for category in categories:
            for shot in shots:
                for seed in seeds:
                    identity={'method':method,'category':category,'shot':shot,'seed':seed}
                    source=ROOT/f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
                    dest=output/method/category/f'shot_{shot}'/f'seed_{seed}'
                    try:
                        def map_path(label,name):return source/f'anomaly_maps/seed={seed}'/category/'test'/label/(Path(name).stem+'.npy')
                        metric=evaluate_run(dest,manifest['categories'][category],DATA,category,source_run_dir=source,map_resolver=map_path)
                        original=json.loads((source/'metrics.json').read_text())
                        np.testing.assert_allclose(metric['pixel_auroc'],original['pixel_auroc'],rtol=0,atol=2e-12)
                        row={**identity,**{key:metric[key] for key in ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','demo_fpr','demo_fnr')}}
                        rows.append(row);print(json.dumps({'completed':len(rows),'total':total,**row}),flush=True)
                    except Exception as error:
                        item={**identity,'error':f'{type(error).__name__}: {error}'};failures.append(item)
                        write_json(dest/'evaluation_error.json',item);print(json.dumps({'failed':item}),flush=True)
                    write_json(output/'state.json',{'status':'running','complete':len(rows),'failed':len(failures),
                        'total':total,'current':identity,'elapsed_seconds':time.time()-started,'updated_utc':datetime.now(timezone.utc).isoformat()})
    summary=[]
    for method in methods:
        for shot in shots:
            item={'method':method,'shot':shot}
            for key in ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','demo_fpr','demo_fnr'):
                values=[]
                for seed in seeds:
                    subset=[x[key] for x in rows if x['method']==method and x['shot']==shot and x['seed']==seed]
                    values.append(float(np.mean(subset)) if len(subset)==len(categories) else None)
                item[key]={'seed_macro_values':values,'mean':None if None in values else float(np.mean(values)),
                    'std':None if None in values else float(np.std(values,ddof=0))}
            summary.append(item)
    result={'protocol':plan,'complete':len(rows)==total,'run_count':len(rows),'expected_runs':total,
        'failed':failures,'summary':summary,'runs':rows,'elapsed_seconds':time.time()-started}
    write_json(output/'summary.json',result)
    write_json(output/'state.json',{'status':'complete' if result['complete'] else 'incomplete',
        'complete':len(rows),'failed':len(failures),'total':total,'elapsed_seconds':time.time()-started})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--legacy',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.legacy:parser.error('Use --legacy or import evaluate_run for new methods')
    cv2.setNumThreads(2)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        import torch
        torch.set_num_threads(2);results=legacy_batch(args.output)
    print(json.dumps({k:v for k,v in results.items() if k not in ('summary','runs')},indent=2))
    if not results['complete']:raise SystemExit(1)
