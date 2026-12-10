"""Create diagnostic figures from measured predictions; never normalize per image."""
import argparse
import json
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from protocol import ROOT, DATA, CATEGORIES, load_manifest
from run_experiment import map_path
from src.utils import dists2map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--category', choices=CATEGORIES, default='candle')
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--methods',nargs='+',default=['template','anomalydino'],
                        choices=['template','anomalydino','random_memory','coverage_memory','balanced_memory'])
    args = parser.parse_args()
    methods = tuple(args.methods)
    folders = {m: ROOT / f'outputs/{m}/{args.category}/shot_{args.shot}/seed_{args.seed}' for m in methods}
    metrics = {m: json.loads((folders[m] / 'metrics.json').read_text()) for m in methods}
    predictions = {m: json.loads((folders[m] / 'predictions.json').read_text()) for m in methods}
    dino = predictions.get('anomalydino',predictions[methods[0]])
    # Explicit post-evaluation diagnostics: strongest false-alarm candidates and
    # weakest defect scores. These labels do not fit or select a method.
    normal = sorted((k for k in dino if k.startswith('good/')), key=lambda k: -dino[k]['score'])
    abnormal = sorted((k for k in dino if k.startswith('bad/')), key=lambda k: dino[k]['score'])
    selected = normal[:2] + abnormal[:2] + abnormal[-1:]
    fig, axes = plt.subplots(len(selected), 2+len(methods), figsize=(3.25*(2+len(methods)), 3.2*len(selected)), squeeze=False)
    for row, key in enumerate(selected):
        label, name = key.split('/')
        with Image.open(DATA / args.category / 'test' / label / name) as im:
            rgb = np.array(im.convert('RGB'))
        height, width = rgb.shape[:2]
        if label == 'bad':
            with Image.open(DATA / args.category / 'ground_truth/bad' / (name.rsplit('.',1)[0]+'.png')) as im:
                mask = np.array(im) > 0
        else:
            mask = np.zeros((height,width),dtype=bool)
        axes[row,0].imshow(rgb)
        axes[row,0].set_title(f'{label}/{name}')
        axes[row,1].imshow(rgb)
        overlay = np.zeros((height,width,4))
        overlay[mask] = [1,0,0,0.75]
        axes[row,1].imshow(overlay)
        axes[row,1].set_title('Ground truth defect (red)')
        for column, method in enumerate(methods,2):
            raw = np.load(map_path(folders[method],args.category,args.seed,label,name))
            amap = dists2map(raw,(height,width))
            threshold = metrics[method]['demo_threshold']
            score = predictions[method][key]['score']
            decision = 'NG' if score > threshold else 'OK'
            axes[row,column].imshow(amap,cmap='magma',vmin=0,vmax=max(1.5*threshold,1e-6))
            axes[row,column].set_title(f'{method}: {decision}\nscore={score:.4f}; threshold={threshold:.4f}')
        for ax in axes[row]:
            ax.axis('off')
    fig.suptitle(f'VisA {args.category} | {args.shot}-shot, seed {args.seed}\n'
                 'Diagnostic examples; each method uses one fixed heatmap scale across all images',fontsize=13)
    fig.tight_layout(rect=(0,0,1,0.965))
    output = ROOT / 'outputs/figures'
    output.mkdir(parents=True,exist_ok=True)
    suffix = '' if methods==('template','anomalydino') else '_'+ '+'.join(methods)
    target = output / f'{args.category}_{args.shot}shot_seed{args.seed}{suffix}.png'
    fig.savefig(target,dpi=140)
    plt.close(fig)
    print(target)


if __name__ == '__main__':
    main()
