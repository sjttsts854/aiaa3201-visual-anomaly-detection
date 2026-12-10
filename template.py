"""Part 1: closest RGB template, same 448-pixel shortest-edge geometry as DINO."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from metrics import top_one_percent


def prepare_rgb(path, resolution=448):
    with Image.open(path) as source:
        image = source.convert('RGB')
        width, height = image.size
        if width <= height:
            shape = (resolution, int(resolution * height / width))
        else:
            shape = (int(resolution * width / height), resolution)
        image = image.resize(shape, Image.Resampling.BICUBIC)
        image = image.crop((0, 0, shape[0] - shape[0] % 14, shape[1] - shape[1] % 14))
        return np.asarray(image, dtype=np.float32) / 255.0


class TemplateDifference:
    def __init__(self, references, resolution=448):
        self.resolution = resolution
        self.references = [prepare_rgb(path, resolution) for path in references]

    def predict(self, path):
        image = prepare_rgb(path, self.resolution)
        differences = []
        for ref in self.references:
            if ref.shape != image.shape:
                raise ValueError('Different aspect ratios require explicit alignment')
            differences.append(np.abs(image - ref).mean(axis=2))
        best = min(differences, key=lambda d: float(d.mean()))
        anomaly_map = gaussian_filter(best, sigma=1).astype(np.float32)
        return top_one_percent(anomaly_map), anomaly_map
