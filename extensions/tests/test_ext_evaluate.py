import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from extensions.ext_evaluate import evaluate_run,ROOT


def test_dense_harness_all_outputs_and_resume(tmp_path):
    data=tmp_path/'data';category='example';out=tmp_path/'new_run'
    record={'test':{'good':['normal.png'],'bad':['defect.png']},'calibration':[f'cal{i:02d}.png' for i in range(20)]}
    predictions={'good/normal.png':{'score':0.,'seconds':.01},'bad/defect.png':{'score':1.,'seconds':.02}}
    for i,name in enumerate(record['calibration']):predictions['calibration/'+name]={'score':i/100,'seconds':.01}
    for label,name in [('good','normal.png'),('bad','defect.png')]:
        path=data/category/'test'/label/name;path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(np.zeros((7,9,3),dtype=np.uint8)).save(path)
        amap=np.zeros((7,9),dtype=np.float32)
        if label=='bad':amap[2:4,2:4]=1
        target=out/'raw_maps'/label/(Path(name).stem+'.npy');target.parent.mkdir(parents=True,exist_ok=True);np.save(target,amap)
        if label=='bad':
            target=data/category/'ground_truth/bad'/name;target.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray((amap*255).astype(np.uint8)).save(target)
    (out/'predictions.json').write_text(json.dumps(predictions))
    result=evaluate_run(out,record,data,category,rendering='dense_smoothed')
    for key in ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030'):assert result[key]==1
    assert result['test_count']==2 and result['demo_false_positives']==result['demo_false_negatives']==0
    before=(out/'metrics.json').stat().st_mtime_ns
    assert evaluate_run(out,record,data,category,rendering='dense_smoothed')==result
    assert (out/'metrics.json').stat().st_mtime_ns==before
    predictions['bad/defect.png']['score']=.5;(out/'predictions.json').write_text(json.dumps(predictions))
    with pytest.raises(RuntimeError,match='different evaluation signature'):evaluate_run(out,record,data,category,rendering='dense_smoothed')


def test_cannot_write_legacy_outputs():
    with pytest.raises(ValueError,match='protected legacy'):
        evaluate_run(ROOT/'outputs/anomalydino/candle/shot_1/seed_0',{},ROOT/'data','candle')
