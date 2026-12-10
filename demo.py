"""Runnable local demo: arbitrary image -> anomaly score, OK/NG and heatmap.

Without --image opens a local desktop interface. CLI mode is suitable for recording
or reproducible demo exports. No network service or public upload is involved.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import ROOT, DATA, CATEGORIES, SHOTS, SEEDS, load_manifest, write_json
from template import TemplateDifference
from memory_selection import select_memory

os.environ['TORCH_HOME']=str(ROOT/'.cache/torch')
sys.path.insert(0,str(ROOT/'third_party/AnomalyDINO'))
METHODS=('template','anomalydino','random_memory','coverage_memory','balanced_memory')


def available_configurations():
    """Only offer settings whose calibration and reference files are present."""
    manifest=load_manifest()
    available=[]
    for method in METHODS:
        for path in (ROOT/'outputs'/method).glob('*/shot_*/seed_*/config.json'):
            metric_path=path.with_name('metrics.json')
            if not metric_path.exists():continue
            config=json.loads(path.read_text())
            category,shot,seed=config['category'],config['shot'],config['seed']
            names=manifest['categories'][category]['references'][f'{shot}:{seed}']
            if config['references']==names and all((DATA/category/'train/good'/n).is_file() for n in names):
                available.append((category,method,shot,seed))
    return sorted(available)


class Detector:
    def __init__(self,category,method='anomalydino',shot=1,seed=0,model=None):
        self.category,self.method,self.shot,self.seed=category,method,shot,seed
        folder=ROOT/f'outputs/{method}/{category}/shot_{shot}/seed_{seed}'
        if not (folder/'metrics.json').exists():
            raise ValueError('请先运行该类别、方法、样本数量和种子的实验，以获得独立校准阈值。')
        metrics=json.loads((folder/'metrics.json').read_text())
        configuration=json.loads((folder/'config.json').read_text())
        if configuration.get('memory_ratio',0.25)!=0.25:
            raise ValueError('Demo expects the preregistered 25% compression setting')
        self.threshold=metrics['demo_threshold']
        manifest=load_manifest()
        names=manifest['categories'][category]['references'][f'{shot}:{seed}']
        if configuration['references']!=names:
            raise ValueError('Calibration references do not match the current manifest')
        references=[DATA/category/'train/good'/name for name in names]
        self.reference_names=names
        if method=='template':
            self.detector=TemplateDifference(references)
            return
        import cv2
        import faiss
        import torch
        from src.backbones import get_model
        from src.utils import augment_image,limit_cpu_threads
        limit_cpu_threads(4)
        self.model=model or get_model('dinov2_vits14','cuda',smaller_edge_size=448)
        np.random.seed(seed)
        torch.manual_seed(seed)
        features=[]; sizes=[]; foreground=[]
        for path in references:
            image=cv2.cvtColor(cv2.imread(str(path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            for view in augment_image(image):
                tensor,grid=self.model.prepare_image(view)
                feature=self.model.extract_features(tensor)
                features.append(feature)
                sizes.append(len(feature))
                if method=='balanced_memory':
                    state=np.random.get_state()
                    try:
                        mask=self.model.compute_background_mask(feature,grid,threshold=10,masking_type=True)
                    finally:
                        np.random.set_state(state)
                else:
                    mask=np.zeros(len(feature),dtype=bool)
                foreground.append(mask)
        bank=np.concatenate(features).astype('float32')
        faiss.normalize_L2(bank)
        if method!='anomalydino':
            ids=select_memory(bank,sizes,np.concatenate(foreground),method,seed)
            bank=bank[ids]
        self.index=faiss.IndexFlatL2(bank.shape[1])
        self.index.add(bank)
        self.bank_count=len(bank)

    def predict(self,path):
        from src.utils import dists2map
        with Image.open(path) as im:
            image=np.array(im.convert('RGB'))
        if self.method=='template':
            score,raw=self.detector.predict(path)
        else:
            import faiss
            from src.post_eval import mean_top1p
            tensor,grid=self.model.prepare_image(image)
            feature=self.model.extract_features(tensor)
            # Stable interactive output regardless of previous uploads.
            np.random.seed(self.seed)
            mask=self.model.compute_background_mask(feature,grid,threshold=10,masking_type=True)
            query=feature[mask]
            faiss.normalize_L2(query)
            distances,_=self.index.search(query,k=1)
            raw=np.zeros(len(mask),dtype=float)
            raw[mask]=distances.ravel()/2
            score=float(mean_top1p(raw))
            raw=raw.reshape(grid)
        result={'category':self.category,'method':self.method,'shot':self.shot,'seed':self.seed,
                'score':float(score),'threshold':self.threshold,
                'decision':'NG' if score>self.threshold else 'OK',
                'references':self.reference_names,'score_is_probability':False,
                'threshold_source':'95th percentile of 20 held-out normal training images'}
        return result,dists2map(raw,image.shape),image


def render_result(result,anomaly_map,image,target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(10,5))
    axes[0].imshow(image); axes[0].set_title('Product image')
    axes[1].imshow(image)
    layer=axes[1].imshow(anomaly_map,cmap='magma',alpha=0.65,vmin=0,vmax=max(1.5*result['threshold'],1e-6))
    axes[1].set_title('Pixel anomaly heatmap')
    for ax in axes: ax.axis('off')
    figure.colorbar(layer,ax=axes[1],fraction=0.04,pad=0.02)
    figure.suptitle(f"{result['category']} | {result['method']} | {result['decision']}\n"
                   f"Anomaly score: {result['score']:.4f} | Threshold: {result['threshold']:.4f}")
    figure.tight_layout(rect=(0,0,1,0.90))
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(target,dpi=130)
    plt.close(figure)
    return target


def desktop():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    import threading
    from collections import OrderedDict
    root=tk.Tk(); root.title('Project 2 — 工业产品异常检测'); root.geometry('1100x720')
    controls=ttk.Frame(root,padding=12); controls.pack(fill='x')
    ttk.Label(controls,text='选择产品类别、检测方法与正常参考图数量，然后打开产品图片。').grid(row=0,column=0,columnspan=7,sticky='w',pady=8)
    category=tk.StringVar(value='candle'); method=tk.StringVar(value='anomalydino')
    shot=tk.StringVar(value='1'); seed=tk.StringVar(value='0')
    available=available_configurations()
    if not available:
        messagebox.showerror('尚未准备数据','请先完成一次实验，或使用包含参考图和校准结果的演示包。');root.destroy();return
    combo=[]
    for column,(label,variable,values) in enumerate((('类别',category,CATEGORIES),('方法',method,METHODS),('参考图数量',shot,SHOTS),('种子',seed,SEEDS))):
        ttk.Label(controls,text=label).grid(row=1,column=column)
        widget=ttk.Combobox(controls,textvariable=variable,values=values,state='readonly',width=20)
        widget.grid(row=2,column=column,padx=5);combo.append(widget)
    variables=(category,method,shot,seed)
    def update_choices(event=None):
        possible=available
        for index,(widget,variable) in enumerate(zip(combo,variables)):
            choices=sorted({str(x[index]) for x in possible})
            widget.configure(values=choices)
            if variable.get() not in choices:variable.set(choices[0])
            possible=[x for x in possible if str(x[index])==variable.get()]
    for widget in combo:widget.bind('<<ComboboxSelected>>',update_choices)
    update_choices()
    status=tk.StringVar(value='等待图片。异常分数不是概率；阈值由独立正常样本确定。')
    ttk.Label(root,textvariable=status,padding=10).pack(fill='x')
    preview=ttk.Label(root); preview.pack(fill='both',expand=True)
    cache=OrderedDict()
    shared_model=None

    def finish(error,path,result):
        button.configure(state='normal')
        if error:
            status.set('检测未完成。'); messagebox.showerror('检测失败',str(error)); return
        image=Image.open(path); image.thumbnail((1050,560))
        photo=ImageTk.PhotoImage(image); preview.configure(image=photo); preview.image=photo
        status.set(f"判定 {result['decision']}    异常分数 {result['score']:.4f}    阈值 {result['threshold']:.4f}    输出已保存至 outputs/demo")

    def select():
        source=filedialog.askopenfilename(title='打开产品图片',filetypes=[('图片','*.jpg *.jpeg *.png *.bmp'),('所有文件','*.*')])
        if not source:return
        key=(category.get(),method.get(),int(shot.get()),int(seed.get()))
        button.configure(state='disabled'); status.set('正在检测；首次使用某个设置需要建立正常特征库……')
        def worker():
            nonlocal shared_model
            try:
                if key not in cache:
                    cache[key]=Detector(*key,model=shared_model)
                    if key[1]!='template':shared_model=cache[key].model
                cache.move_to_end(key)
                while len(cache)>8:cache.popitem(last=False)
                result,amap,rgb=cache[key].predict(source)
                path=ROOT/'outputs/demo'/f'{key[0]}_{key[1]}_{Path(source).stem}.png'
                render_result(result,amap,rgb,path)
                write_json(path.with_suffix('.json'),result)
                root.after(0,lambda:finish(None,path,result))
            except Exception as error:
                root.after(0,lambda e=error:finish(e,None,None))
        threading.Thread(target=worker,daemon=True).start()
    button=ttk.Button(controls,text='打开图片并检测',command=select)
    button.grid(row=2,column=5,padx=15)
    root.mainloop()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path)
    parser.add_argument('--category',choices=CATEGORIES,default='candle')
    parser.add_argument('--method',choices=METHODS,default='anomalydino')
    parser.add_argument('--shot',type=int,choices=SHOTS,default=1)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=0)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/demo/prediction.png')
    args=parser.parse_args()
    if args.image is None:
        desktop(); return
    detector=Detector(args.category,args.method,args.shot,args.seed)
    result,amap,image=detector.predict(args.image)
    render_result(result,amap,image,args.output)
    write_json(args.output.with_suffix('.json'),result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
