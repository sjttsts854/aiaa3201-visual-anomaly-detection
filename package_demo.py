"""Package a runnable six-category 1-shot demo and a saved-result walkthrough."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from protocol import ROOT, DATA, CATEGORIES, load_manifest, write_json
from demo import render_result
sys.path.insert(0,str(ROOT/'third_party/AnomalyDINO'))
from src.utils import dists2map

README='''# Anomaly detection demo / 异常检测演示

This package contains a runnable local application and a 20-second walkthrough
rendered from saved, measured predictions. The video is not a live screen recording.
It includes successes and failures. No image is uploaded to a server.

## Run / 运行
Use Python 3.12 with a CUDA-compatible PyTorch/torchvision pair. The measured setup
uses torch 2.11.0+cu130 and torchvision 0.26.0+cu130 on an RTX 5080.
Install the remaining packages with: `python -m pip install -r requirements-repro-lock.txt`.
Then run `python demo.py`. Select a product category and method, and open an image
from `examples/` or another image of that category. The template method is CPU-only;
the DINO methods require a CUDA GPU. This package includes official DINOv2 weights.

The package offers six VisA categories, five methods, 1 reference, and seed 0.
Only configurations with bundled references and calibration results are offered.
To reproduce all shot/seed experiments use the full project and official dataset.
The 20 calibration images were held out when fitting each threshold; they were not
used as normal bank references. This demo reuses the measured thresholds and does
not need those calibration images at prediction time.

CLI example:
`python demo.py --image examples/068.JPG --category candle --method balanced_memory --output outputs/demo/example.png`

Outputs show the raw anomaly score, the 95th-percentile normal calibration threshold,
an OK/NG decision, and a heatmap. Scores are not probabilities. The examples with
039.JPG and 050.JPG are real missed defects; 0488.JPG and 0306.JPG are normal false
alarms for the feature-based detectors. The missing section in 068.JPG is detected.

## Provenance
Dataset images: VisA, Amazon Science, CC BY 4.0; https://github.com/amazon-science/spot-diff
AnomalyDINO: https://github.com/dammsi/AnomalyDINO (Apache-2.0), source version in NOTICE.txt.
DINOv2: https://github.com/facebookresearch/dinov2 (Apache-2.0), pretrained ViT-S/14.
Original licenses are included. Our course modification selects 25% of normal
memory vectors; it does not train the backbone or claim coresets/PCA are new.
'''


def main():
    folder=ROOT/'submission';folder.mkdir(exist_ok=True)
    assets=ROOT/'outputs/demo/package_examples';assets.mkdir(parents=True,exist_ok=True)
    records=json.loads((ROOT/'report/assets/diagnostics.json').read_text())
    sources=json.loads((ROOT/'outputs/source_versions.json').read_text())
    metric=json.loads((ROOT/'outputs/balanced_memory/candle/shot_1/seed_0/metrics.json').read_text())
    frames=[]
    for record in records:
        label,name=record['key'].split('/')
        source=DATA/'candle/test'/label/name
        rgb=np.array(Image.open(source).convert('RGB'))
        raw=np.load(ROOT/f'outputs/balanced_memory/candle/shot_1/seed_0/anomaly_maps/seed=0/candle/test/{label}/{Path(name).stem}.npy')
        r={'category':'candle','method':'balanced_memory','shot':1,'seed':0,
           **record['methods']['balanced_memory'],'threshold_source':metric['threshold_rule'],
           'ground_truth':label,'source':'saved benchmark prediction; not new inference'}
        target=assets/f'{Path(name).stem}_prediction.png'
        render_result(r,dists2map(raw,rgb.shape),rgb,target);write_json(target.with_suffix('.json'),r)
        frames.append((target,r,name))
    video=assets/'demo_walkthrough.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),15,(1280,800))
    if not writer.isOpened():raise RuntimeError('Video encoder could not open')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    for index,(path,result,name) in enumerate(frames,1):
        canvas=Image.new('RGB',(1280,800),'white');draw=ImageDraw.Draw(canvas)
        draw.text((34,20),'Saved-result walkthrough | measured 1-shot, seed 0',font=font,fill='#183547')
        picture=Image.open(path).convert('RGB');picture.thumbnail((1240,650));canvas.paste(picture,((1280-picture.width)//2,75))
        truth='Normal product' if result['ground_truth']=='good' else 'Defective product'
        draw.text((34,742),f'{index}/5   {name} | {truth} | Score is not a probability',font=small,fill='#183547')
        draw.text((34,772),'Run python demo.py to select and inspect a new product image locally.',font=small,fill='#566d78')
        frame=cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR)
        for _ in range(60):writer.write(frame)
    writer.release()
    cap=cv2.VideoCapture(str(video));ok,first=cap.read();count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
    if not ok or count!=300:raise RuntimeError('Walkthrough video failed decode/count check')
    target=folder/'anomaly_demo.zip'
    hashes={}
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        def add(path,relative=None):
            relative=relative or path.relative_to(ROOT).as_posix()
            z.write(path,'anomaly_demo/'+relative)
            hashes[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ('demo.py','protocol.py','template.py','metrics.py','memory_selection.py','requirements-lock.txt','requirements-repro-lock.txt'):
            add(ROOT/name)
        z.writestr('anomaly_demo/README_DEMO.md',README)
        notice={'upstream_sources':sources,'dataset':'VisA CC BY 4.0, https://github.com/amazon-science/spot-diff',
                'scope':'Six categories, five methods, 1-shot seed 0; pilot demonstration'}
        z.writestr('anomaly_demo/NOTICE.txt',json.dumps(notice,indent=2))
        for base in (ROOT/'third_party/AnomalyDINO',ROOT/'.cache/torch/hub/facebookresearch_dinov2_main'):
            for path in sorted(base.rglob('*')):
                if path.is_file() and not any(p in ('.git','__pycache__','.pytest_cache') for p in path.relative_to(base).parts):add(path)
        add(ROOT/'.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
        add(ROOT/'outputs/reference_manifest.json')
        manifest=load_manifest()
        for category in CATEGORIES:
            for name in manifest['categories'][category]['references']['1:0']:add(DATA/category/'train/good'/name)
            for method in ('template','anomalydino','random_memory','coverage_memory','balanced_memory'):
                for name in ('config.json','metrics.json'):add(ROOT/f'outputs/{method}/{category}/shot_1/seed_0/{name}')
        for record in records:
            label,name=record['key'].split('/');add(DATA/'candle/test'/label/name,f'examples/{name}')
        for path in assets.iterdir():add(path,f'representative_outputs/{path.name}')
        add(ROOT/'report/assets/diagnostics.png','representative_outputs/method_comparison.png')
        z.writestr('anomaly_demo/SHA256SUMS.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise RuntimeError('ZIP CRC check failed')
        member_count=len(z.namelist())
    info={'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
          'members':member_count,'crc_check':'passed','video_frames':count,'video_seconds':20,
          'video_type':'saved measured results walkthrough, not live screen recording',
          'scope':'1-shot seed 0 all six categories and five methods','fresh_environment_run':'pending'}
    write_json(ROOT/'outputs/demo_package.json',info);print(json.dumps(info,indent=2))


if __name__=='__main__':main()
