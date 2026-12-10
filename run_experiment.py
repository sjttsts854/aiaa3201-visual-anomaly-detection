"""Run course experiments using official AnomalyDINO inference or template difference."""
import argparse
import csv
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import (ROOT, DATA, CATEGORIES, SHOTS, SEEDS, RESOLUTION,
                      load_manifest, manifest_digest, write_json)
from metrics import exact_pixel_auroc, image_auroc
from template import TemplateDifference

os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
os.environ['MPLBACKEND'] = 'Agg'
sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))


def map_path(directory, category, seed, label, name):
    return directory / f'anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy'


def evaluate(directory, category, seed, manifest, pixel=True, metric_device='cpu'):
    from src.utils import dists2map
    predictions = json.loads((directory / 'predictions.json').read_text())
    record = manifest['categories'][category]
    labels, scores, times = [], [], []
    for label in ('good', 'bad'):
        for name in record['test'][label]:
            item = predictions[f'{label}/{name}']
            labels.append(int(label == 'bad'))
            scores.append(item['score'])
            times.append(item['seconds'])
    calibration_scores = [predictions[f'calibration/{name}']['score'] for name in record['calibration']]
    threshold = float(np.percentile(calibration_scores, 95))
    result = {'category': category, 'image_auroc': image_auroc(labels, scores),
              'test_count': len(labels), 'test_normal_count': labels.count(0),
              'test_anomaly_count': labels.count(1), 'mean_inference_seconds': float(np.mean(times)),
              'demo_threshold': threshold, 'threshold_rule': '95th percentile of 20 held-out normal training scores',
              'pixel_auroc': None, 'pixel_evaluation': 'not yet evaluated',
              'demo_false_positives': int(sum(y == 0 and s > threshold for y, s in zip(labels, scores))),
              'demo_false_negatives': int(sum(y == 1 and s <= threshold for y, s in zip(labels, scores)))}

    def maps_and_masks():
        for label in ('good', 'bad'):
            for name in record['test'][label]:
                with Image.open(DATA / category / 'test' / label / name) as im:
                    width, height = im.size
                raw_path = map_path(directory, category, seed, label, name)
                if not raw_path.is_file():
                    hint = (f'python restore_template_maps.py --categories {category} --shots {directory.parent.name.split("_")[-1]} --seeds {seed}'
                            if directory.parts[-4] == 'template' else 'Regenerate this DINO run in a separate output location.')
                    raise FileNotFoundError(f'Raw test map is absent: {raw_path}. {hint}')
                raw = np.load(raw_path)
                prediction = dists2map(raw, (height, width))
                if label == 'good':
                    mask = np.zeros((height, width), dtype=np.uint8)
                else:
                    with Image.open(DATA / category / 'ground_truth/bad' / (Path(name).stem + '.png')) as im:
                        mask = (np.array(im) > 0).astype(np.uint8)
                yield prediction, mask

    if pixel:
        print(f'Exact native-resolution pixel AUROC: {category}', flush=True)
        result['pixel_auroc'] = exact_pixel_auroc(maps_and_masks,device=metric_device)
        result['pixel_evaluation'] = 'exact; native mask resolution; all test images including normal; no score normalization'
        result['metric_device'] = metric_device
    write_json(directory / 'metrics.json', result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=('template', 'anomalydino','random_memory','coverage_memory','balanced_memory'), required=True)
    parser.add_argument('--memory-ratio', type=float, default=0.25)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument('--shots', nargs='+', type=int, choices=SHOTS, default=[1])
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[0])
    parser.add_argument('--skip-pixel', action='store_true', help='Initial smoke only; not complete evaluation')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--metric-device', choices=('auto','cpu','cuda'), default='auto')
    args = parser.parse_args()
    manifest = load_manifest()
    import torch
    metric_device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.metric_device == 'auto' else args.metric_device
    from src.utils import limit_cpu_threads
    limit_cpu_threads(4)
    model = None
    for shot in args.shots:
        for seed in args.seeds:
            for category in args.categories:
                directory = ROOT / f'outputs/{args.method}/{category}/shot_{shot}/seed_{seed}'
                directory.mkdir(parents=True, exist_ok=True)
                reference_names = manifest['categories'][category]['references'][f'{shot}:{seed}']
                configuration = {'method': args.method, 'category': category, 'shot': shot, 'seed': seed,
                                 'resolution': RESOLUTION, 'preprocess': 'agnostic' if args.method != 'template' else 'closest RGB template; same resize/crop',
                                 'category_manifest_sha256': manifest_digest(manifest['categories'][category]), 'references': reference_names,
                                 'feature_extraction_in_timing': True,
                                 'precision': 'float32', 'faiss_device': 'cpu',
                                 'backbone': 'dinov2_vits14' if args.method != 'template' else None}
                if args.method not in ('template','anomalydino'):
                    configuration.update({'memory_ratio':args.memory_ratio,'projection_dimension':32,
                                          'foreground_budget_fraction':0.75,'compression_version':1})
                config_path = directory / 'config.json'
                if config_path.exists() and json.loads(config_path.read_text()) != configuration:
                    raise RuntimeError(f'Refusing to overwrite incompatible experiment: {directory}')
                write_json(config_path, configuration)
                metrics_path = directory / 'metrics.json'
                if not args.evaluate_only and metrics_path.exists() and (directory / 'predictions.json').exists():
                    previous = json.loads(metrics_path.read_text())
                    if previous.get('pixel_auroc') is not None:
                        print(f'Already evaluated: {args.method}/{category}/{shot}/{seed}; reusing recorded metrics.',flush=True)
                        if args.method == 'template':
                            missing_maps = sum(not map_path(directory,category,seed,label,name).is_file()
                                               for label,names in manifest['categories'][category]['test'].items() for name in names)
                            if missing_maps:
                                print(f'{missing_maps} template test maps are absent. Restore when needed: python restore_template_maps.py --categories {category} --shots {shot} --seeds {seed}',flush=True)
                        continue
                if not args.evaluate_only and not (directory / 'predictions.json').exists():
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if args.method == 'template':
                        references = [DATA / category / 'train/good' / name for name in reference_names]
                        before = time.perf_counter()
                        predictor = TemplateDifference(references)
                        bank_time = time.perf_counter() - before
                        predictor.predict(references[0])  # warmup
                        predictions = {}
                        record = manifest['categories'][category]
                        for label, names in list(record['test'].items()) + [('calibration', record['calibration'])]:
                            for name in names:
                                path = DATA / category / ('train/good' if label == 'calibration' else f'test/{label}') / name
                                before = time.perf_counter()
                                score, anomaly_map = predictor.predict(path)
                                elapsed = time.perf_counter() - before
                                if label != 'calibration':
                                    target = map_path(directory, category, seed, label, name)
                                    target.parent.mkdir(parents=True, exist_ok=True)
                                    np.save(target, anomaly_map)
                                predictions[f'{label}/{name}'] = {'score': score, 'seconds': elapsed}
                        resource = {'memory_bank_seconds': bank_time, 'peak_gpu_allocated_mb': 0.0, 'device': 'CPU'}
                    else:
                        from src.backbones import get_model
                        from src.detection import run_anomaly_detection
                        from src.utils import list_images
                        view = ROOT / 'data/course_view'
                        actual = list_images(view / category / 'train/good')[seed*shot:(seed+1)*shot]
                        if actual != reference_names:
                            raise RuntimeError('Official reference selection does not match saved manifest')
                        if model is None:
                            model = get_model('dinov2_vits14', 'cuda', smaller_edge_size=RESOLUTION)
                        sample, _ = model.prepare_image(str(DATA / category / 'train/good' / reference_names[0]))
                        for _ in range(3):
                            model.extract_features(sample)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        from memory_selection import compressed_detection
                        context = (nullcontext((model,{})) if args.method == 'anomalydino' else
                                   compressed_detection(model,args.method,seed,args.memory_ratio))
                        with context as (active_model, compression):
                            scores, bank_time, times = run_anomaly_detection(
                                active_model, category, str(view), shot, {category: ['bad', 'calibration']}, str(directory),
                                save_examples=False, masking=True, mask_ref_images=False, rotation=True,
                                knn_metric='L2_normalized', knn_neighbors=1, faiss_on_cpu=True,
                                seed=seed, save_patch_dists=True, save_tiffs=False)
                        if compression:
                            write_json(directory / 'compression.json',compression)
                        predictions = {key: {'score': float(value), 'seconds': times[key]} for key, value in scores.items()}
                        resource = {'memory_bank_seconds': bank_time,
                                    'peak_gpu_allocated_mb': torch.cuda.max_memory_allocated()/2**20,
                                    'device': torch.cuda.get_device_name(0)}
                        if compression:
                            resource.update({key:compression[key] for key in ('full_bank_mb','retained_bank_mb','original_patch_count','retained_patch_count','selection_seconds')})
                        else:
                            patches=0
                            for name in reference_names:
                                _,grid=model.prepare_image(str(DATA/category/'train/good'/name))
                                patches+=8*grid[0]*grid[1]
                            resource.update({'original_patch_count':patches,'retained_patch_count':patches,
                                             'full_bank_mb':patches*384*4/2**20,'retained_bank_mb':patches*384*4/2**20})
                    write_json(directory / 'resources.json', resource)
                    write_json(directory / 'predictions.json', predictions)
                evaluate(directory, category, seed, manifest, pixel=not args.skip_pixel,metric_device=metric_device)


if __name__ == '__main__':
    main()
