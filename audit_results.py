"""Check experiment evidence against the course protocol, without inventing missing runs."""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import ROOT, DATA, CATEGORIES, SHOTS, SEEDS, load_manifest, build_manifest, manifest_digest, write_json
from metrics import image_auroc
from run_experiment import map_path
from run_suite import METHODS


@lru_cache(maxsize=None)
def image_grid(path):
    with Image.open(path) as image:width,height=image.size
    if width<=height:width,height=448,int(448*height/width)
    else:width,height=int(448*width/height),448
    return height//14,width//14


def validate_dataset_manifest(manifest):
    assert __debug__, 'Run the audit without Python optimization'
    assert manifest==build_manifest(), 'Saved manifest differs from current dataset folders'
    with (ROOT/'third_party/spot-diff/split_csv/1cls.csv').open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    counts={}
    for category in CATEGORIES:
        category_rows=[r for r in rows if r['object']==category]
        record=manifest['categories'][category]
        train=sorted(Path(r['image']).name for r in category_rows if r['split']=='train' and r['label']=='normal')
        assert len(train)==len(set(train))==record['train_count']
        assert record['calibration']==train[:20]
        assert sorted(p.name for p in (DATA/category/'train/good').iterdir())==train
        view=ROOT/'data/course_view'/category
        assert sorted(p.name for p in (view/'train/good').iterdir())==train[20:]
        for name in train[20:]:assert (view/'train/good'/name).samefile(DATA/category/'train/good'/name)
        for label,csv_label in (('good','normal'),('bad','anomaly')):
            expected=sorted(Path(r['image']).name for r in category_rows if r['split']=='test' and r['label']==csv_label)
            assert len(expected)==len(set(expected)) and record['test'][label]==expected
            assert sorted(p.name for p in (view/'test'/label).iterdir())==expected
            for name in expected:assert (view/'test'/label/name).samefile(DATA/category/'test'/label/name)
        assert sorted(p.name for p in (view/'test/calibration').iterdir())==record['calibration']
        for name in record['calibration']:assert (view/'test/calibration'/name).samefile(DATA/category/'train/good'/name)
        counts[category]={'train':len(train),'calibration':20,'normal_test':len(record['test']['good']),'defect_test':len(record['test']['bad'])}
    return {'official_split_csv':'matched','course_view':'same-file identity verified','counts':counts}


def audit(method,category,shot,seed,manifest,check_maps=True):
    directory=ROOT/f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
    for file in ('config.json','predictions.json','metrics.json','resources.json'):
        if not (directory/file).exists(): return 'missing',file
    config=json.loads((directory/'config.json').read_text())
    pred=json.loads((directory/'predictions.json').read_text())
    metrics=json.loads((directory/'metrics.json').read_text())
    resources=json.loads((directory/'resources.json').read_text())
    record=manifest['categories'][category]
    assert (config['method'],config['category'],config['shot'],config['seed'])==(method,category,shot,seed)
    assert config['category_manifest_sha256']==manifest_digest(record)
    assert config['references']==record['references'][f'{shot}:{seed}']
    assert len(config['references'])==shot
    assert not set(config['references']) & set(record['calibration'])
    assert config['resolution']==448
    if method!='template':
        assert config['backbone']=='dinov2_vits14' and config['preprocess']=='agnostic'
        assert config['precision']=='float32' and config['faiss_device']=='cpu'
        assert resources['peak_gpu_allocated_mb']>0
    assert resources['memory_bank_seconds']>=0
    expected={f'{label}/{name}' for label,names in record['test'].items() for name in names}
    expected|={f'calibration/{name}' for name in record['calibration']}
    assert set(pred)==expected, 'Predictions omit or add samples'
    labels=[];scores=[]
    for label in ('good','bad'):
        for name in record['test'][label]:
            item=pred[f'{label}/{name}']
            assert np.isfinite(item['score']) and item['seconds']>=0
            if check_maps:
                path=map_path(directory,category,seed,label,name)
                if not path.is_file():
                    hint=(f'python restore_template_maps.py --categories {category} --shots {shot} --seeds {seed}'
                          if method=='template' else 'Regenerate the missing DINO maps before a full audit.')
                    raise FileNotFoundError(f'{path}; {hint}; use --metadata-only to check saved records separately.')
                raw=np.load(path,mmap_mode='r')
                assert raw.ndim==2 and np.isfinite(raw).all()
                grid=image_grid(DATA/category/'test'/label/name)
                assert raw.shape==(tuple(n*14 for n in grid) if method=='template' else grid)
            labels.append(int(label=='bad')); scores.append(item['score'])
    assert len(record['calibration'])==20
    assert all(np.isfinite(pred[f'calibration/{name}']['score']) for name in record['calibration'])
    threshold=np.percentile([pred[f'calibration/{name}']['score'] for name in record['calibration']],95)
    np.testing.assert_allclose(metrics['demo_threshold'],threshold,rtol=0,atol=1e-12)
    np.testing.assert_allclose(metrics['image_auroc'],image_auroc(labels,scores),rtol=0,atol=1e-12)
    assert metrics['test_count']==len(labels)
    assert metrics['test_normal_count']==labels.count(0)
    assert metrics['test_anomaly_count']==labels.count(1)
    assert metrics['demo_false_positives']==sum(y==0 and s>threshold for y,s in zip(labels,scores))
    assert metrics['demo_false_negatives']==sum(y==1 and s<=threshold for y,s in zip(labels,scores))
    if metrics['pixel_auroc'] is None: return 'missing','pixel_auroc'
    assert 0<=metrics['pixel_auroc']<=1
    assert metrics['pixel_evaluation'].startswith('exact; native mask resolution; all test images')
    if method not in ('template','anomalydino'):
        compression=json.loads((directory/'compression.json').read_text())
        ids=compression['selection_indices']
        expected_count=int(np.ceil(compression['original_patch_count']*0.25))
        assert len(ids)==len(set(ids))==compression['retained_patch_count']==expected_count
        assert min(ids)>=0 and max(ids)<compression['original_patch_count']
        assert config['memory_ratio']==0.25
        original_count=sum(8*np.prod(image_grid(DATA/category/'train/good'/name)) for name in config['references'])
        assert compression['original_patch_count']==original_count
        assert compression['reference_rotation_strata']==shot*8
        assert compression['selection_sha256']==hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()
        assert compression['full_bank_mb']==original_count*384*4/2**20
        assert compression['retained_bank_mb']==len(ids)*384*4/2**20
    return 'verified',None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('pilot','full'),default='full')
    parser.add_argument('--metadata-only',action='store_true',help='Check records and dataset identity, without checking raw map arrays; writes a separate report')
    args=parser.parse_args()
    manifest=load_manifest()
    dataset_validation=validate_dataset_manifest(manifest)
    rows=[]
    for method in METHODS:
        for category in CATEGORIES:
            for shot in ((1,) if args.stage=='pilot' else SHOTS):
                for seed in ((0,) if args.stage=='pilot' else SEEDS):
                    try:
                        status,reason=audit(method,category,shot,seed,manifest,check_maps=not args.metadata_only)
                    except Exception as error:
                        status,reason='failed',f'{type(error).__name__}: {error}'
                    rows.append({'method':method,'category':category,'shot':shot,'seed':seed,'status':status,'reason':reason})
    counts={status:sum(r['status']==status for r in rows) for status in ('verified','missing','failed')}
    result={'scope':args.stage,'counts':counts,'expected_runs':len(rows),'complete':counts['verified']==len(rows),
            'validation_scope':'metadata' if args.metadata_only else 'metadata_and_raw_map_arrays',
            'raw_maps_checked':not args.metadata_only,'pixel_auroc_recomputed':False,
            'dataset_validation':dataset_validation,'runs':rows}
    suffix='_metadata' if args.metadata_only else ('' if result['complete'] else '_incomplete')
    write_json(ROOT/f'outputs/audit_{args.stage}{suffix}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))
    if not result['complete']:raise SystemExit(1)


if __name__=='__main__':
    main()
