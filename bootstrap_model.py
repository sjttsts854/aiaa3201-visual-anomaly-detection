"""Download the official DINOv2-Small backbone into this project's cache."""
import os
import sys
from pathlib import Path
from protocol import ROOT, write_json

os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))

if __name__ == '__main__':
    import torch
    import torchvision
    import cv2
    import faiss
    from src.backbones import get_model
    from src.utils import limit_cpu_threads
    limit_cpu_threads(4)
    model = get_model('dinov2_vits14', 'cuda', smaller_edge_size=448)
    features = model.extract_features(torch.zeros(3, 448, 448))
    info = {'python': sys.version, 'torch': torch.__version__,
            'torchvision': torchvision.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0), 'opencv': cv2.__version__,
            'faiss': faiss.__version__, 'feature_shape': list(features.shape),
            'status': 'real pretrained DINOv2 CUDA inference verified'}
    write_json(ROOT / 'outputs/environment.json', info)
    print(info)
