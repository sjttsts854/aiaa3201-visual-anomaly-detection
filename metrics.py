"""Exact AUROC, including all normal-image pixels; no per-image normalization."""
import numpy as np
from sklearn.metrics import roc_auc_score


def top_one_percent(values):
    values = np.asarray(values).ravel()
    k = max(1, int(len(values) * 0.01))
    return float(np.partition(values, len(values) - k)[-k:].mean())


def exact_pixel_auroc(maps_and_masks, device='cpu'):
    # Hold only sorted positive scores plus negative images on disk in caller.
    # Mann-Whitney rank calculation is exact, including 0.5 credit for ties.
    positives = []
    for prediction, mask in maps_and_masks():
        if prediction.shape != mask.shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid prediction shape or nonfinite scores')
        positives.append(prediction[mask > 0].ravel())
    positive = np.sort(np.concatenate(positives))
    if len(positive) == 0:
        raise ValueError('Pixel AUROC requires positive pixels')
    if device == 'cuda':
        import torch
        positive_gpu = torch.from_numpy(positive).to('cuda')
    wins = 0.0
    negatives = 0
    for prediction, mask in maps_and_masks():
        negative = prediction[mask == 0].ravel()
        # For each normal pixel, count anomalous pixels with a larger score.
        if device == 'cuda':
            for start in range(0,len(negative),1_000_000):
                part = torch.from_numpy(np.ascontiguousarray(negative[start:start+1_000_000])).to('cuda')
                left = torch.searchsorted(positive_gpu,part,side='left')
                right = torch.searchsorted(positive_gpu,part,side='right')
                wins += ((len(positive)-right).sum(dtype=torch.float64) +
                         0.5*(right-left).sum(dtype=torch.float64)).item()
        else:
            left = np.searchsorted(positive, negative, side='left')
            right = np.searchsorted(positive, negative, side='right')
            wins += np.sum(len(positive) - right, dtype=np.float64)
            wins += 0.5 * np.sum(right - left, dtype=np.float64)
        negatives += len(negative)
    if negatives == 0:
        raise ValueError('Pixel AUROC requires negative pixels')
    return float(wins / (len(positive) * negatives))


def image_auroc(labels, scores):
    if len(set(labels)) != 2:
        raise ValueError('Image AUROC requires both normal and anomalous images')
    return float(roc_auc_score(labels, scores))
