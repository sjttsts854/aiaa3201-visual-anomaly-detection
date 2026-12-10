"""Exact threshold metrics on an explicitly declared evaluation raster.

The mandatory legacy pixel AUROC remains at native mask resolution. Optional
expanded experiments may use a fixed max-side-256 raster: this is an evaluation
resolution change, NOT a score normalization or pixel sample. Every image and
every pixel on that raster participates, including all normal-image pixels.

AUPRO is the equal-8-connected-region mean overlap integrated against global
normal-pixel FPR, linearly interpolated at 0.30 and divided by 0.30. The definition
and endpoint handling were checked against Anomalib's MVTec-derived reference:
https://github.com/open-edge-platform/anomalib/blob/main/tests/unit/metrics/aupro/aupro_reference.py
Our implementation enumerates all distinct score thresholds, rather than the
reference's optional finite threshold sampling. Code below is independently
implemented from the weighted-region definition.
"""
from __future__ import annotations

from typing import Callable, Iterable
import numpy as np
import cv2
from scipy.ndimage import label as connected_components
from sklearn.metrics import average_precision_score, roc_auc_score


def _unpack_pair(item):
    if len(item) not in (2,3):
        raise ValueError('Expected (prediction,mask) or (prediction,mask,valid_support)')
    prediction=np.asarray(item[0]);mask=np.asarray(item[1])>0
    valid=np.ones(mask.shape,dtype=bool) if len(item)==2 else np.asarray(item[2],dtype=bool)
    if prediction.ndim!=2 or prediction.shape!=mask.shape or valid.shape!=mask.shape:
        raise ValueError('Prediction, mask and valid support must share a two-dimensional shape')
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite pixel scores')
    return prediction,mask&valid,valid


def evaluate_images(labels, scores):
    labels = np.asarray(labels, dtype=np.uint8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid image labels/scores')
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('Image evaluation requires normal and anomalous images')
    return {'image_auroc': float(roc_auc_score(labels, scores)),
            'image_ap': float(average_precision_score(labels, scores)),
            'image_ap_positive_class': 'anomaly',
            'image_count': int(len(labels))}


def _integrate_until(x, y, limit):
    """Preserve vertical segments; interpolate only a segment crossing limit."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not 0 < limit <= 1 or len(x) != len(y) or np.any(np.diff(x) < 0):
        raise ValueError('Invalid integration curve or limit')
    index = int(np.searchsorted(x, limit, side='right'))
    xx, yy = x[:index], y[:index]
    if len(xx) == 0:
        raise ValueError('Curve must include FPR zero')
    if xx[-1] < limit:
        if index == len(x):
            raise ValueError('Curve does not reach integration limit')
        alpha = (limit - xx[-1]) / (x[index] - xx[-1])
        interpolated = yy[-1] + alpha * (y[index] - yy[-1])
        xx = np.append(xx, limit)
        yy = np.append(yy, interpolated)
    return float(np.trapezoid(yy, xx))


def evaluate_pixels(pairs: Callable[[], Iterable] | Iterable, max_side=256,
                    fpr_limit=0.30, evaluation_grid=None, return_curve=False):
    """Evaluate all pixels using one tied-score sort; no histogram approximation.

    pairs is a callable returning an iterable, or an iterable, of (map, mask).
    Maps and masks must already have equal two-dimensional shapes. Set max_side
    to None for a supplied raster/native resolution; evaluation_grid labels that
    supplied raster. Raw patch maps must be rendered by the caller beforehand.
    At 256 this uses roughly a few hundred MiB per 200-image category. Native
    evaluation may need several GiB; the existing streaming AUROC evaluator is
    preferable when only mandatory native AUROC is needed.
    """
    if max_side is not None and (int(max_side) != max_side or max_side < 2):
        raise ValueError('max_side must be None or an integer >= 2')
    values, targets, region_weights = [], [], []
    regions = native_regions = 0
    images = normal_images = defect_images_lost = 0
    native_pixels = pixels = excluded_pixels = 0
    source_shapes, evaluated_shapes = set(), set()
    iterable = pairs() if callable(pairs) else pairs
    structure = np.ones((3, 3), dtype=np.uint8)
    for item in iterable:
        prediction,mask,valid=_unpack_pair(item)
        original_positive = bool(mask.any())
        normal_images += not original_positive
        source_shapes.add(tuple(int(x) for x in mask.shape))
        native_pixels += int(valid.sum())
        excluded_pixels += int((~valid).sum())
        _, count_before = connected_components(mask, structure)
        native_regions += count_before
        if max_side is not None and max(mask.shape) > max_side:
            scale = max_side / max(mask.shape)
            shape = (max(1, round(mask.shape[1] * scale)),
                     max(1, round(mask.shape[0] * scale)))
            prediction = cv2.resize(prediction.astype(np.float32), shape,
                                    interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), shape,
                             interpolation=cv2.INTER_NEAREST) > 0
            valid=cv2.resize(valid.astype(np.uint8),shape,interpolation=cv2.INTER_NEAREST)>0
            mask&=valid
        evaluated_shapes.add(tuple(int(x) for x in mask.shape))
        defect_images_lost += int(original_positive and not mask.any())
        labeled, count = connected_components(mask, structure)
        regions += count
        counts = np.bincount(labeled.ravel())
        inverse = np.zeros(len(counts), dtype=np.float64)
        inverse[1:] = 1.0 / counts[1:]
        values.append(np.asarray(prediction, dtype=np.float32)[valid])
        targets.append(mask[valid])
        region_weights.append(inverse[labeled[valid]].astype(np.float32))
        pixels += int(valid.sum())
        images += 1
    if images == 0:
        raise ValueError('No pixel predictions')
    score = np.concatenate(values)
    truth = np.concatenate(targets)
    weight = np.concatenate(region_weights)
    del values, targets, region_weights
    n_positive = int(truth.sum())
    n_negative = int(len(truth) - n_positive)
    if n_positive == 0 or n_negative == 0 or regions == 0:
        raise ValueError('Pixel metrics require positive pixels/regions and negative pixels')
    order = np.argsort(score, kind='stable')[::-1]
    sorted_score = score[order]
    last = np.r_[np.flatnonzero(np.diff(sorted_score)), len(sorted_score) - 1]
    del sorted_score, score
    true_positive = np.cumsum(truth[order], dtype=np.int64)[last]
    false_positive = (last + 1) - true_positive
    cumulative_region = np.cumsum(weight[order], dtype=np.float64)[last]
    del order, truth, weight
    tpr = np.r_[0., true_positive / n_positive]
    fpr = np.r_[0., false_positive / n_negative]
    # float32 inverse-region weights can accumulate small rounding errors.
    pro = np.clip(np.r_[0., cumulative_region / regions], 0., 1.)
    pro[-1] = 1.
    precision = true_positive / (true_positive + false_positive)
    ap = float(np.sum(np.diff(tpr) * precision))
    result = {
        'pixel_auroc': float(np.trapezoid(tpr, fpr)),
        'pixel_ap': ap,
        'aupro_030' if fpr_limit == .30 else 'aupro':
            _integrate_until(fpr, pro, fpr_limit) / fpr_limit,
        'evaluation_protocol': {
            'raster': evaluation_grid or ('native supplied raster' if max_side is None
                                         else f'max-side-{max_side}, aspect preserved'),
            'max_side': max_side,
            'score_resize': 'bilinear, only if max_side requires downsampling',
            'mask_resize': 'nearest, only if max_side requires downsampling',
            'score_normalization': 'none; one shared scale across all images',
            'thresholds': 'all distinct float32 scores; ties grouped exactly',
            'ap': 'non-interpolated average precision; anomaly pixel is positive',
            'aupro': 'equal 8-connected GT region weights; global normal-pixel FPR',
            'aupro_fpr_limit': fpr_limit,
            'aupro_normalization': fpr_limit,
            'image_count': images,
            'normal_image_count': int(normal_images),
            'source_pixel_count': native_pixels,
            'excluded_source_pixel_count':excluded_pixels,
            'valid_support':'all pixels unless caller supplies an explicit valid support mask',
            'evaluated_pixel_count': pixels,
            'positive_pixel_count': n_positive,
            'negative_pixel_count': n_negative,
            'source_component_count': int(native_regions),
            'evaluated_component_count': int(regions),
            'defect_images_losing_all_positive_pixels': defect_images_lost,
            'source_shapes': sorted(source_shapes),
            'evaluated_shapes': sorted(evaluated_shapes),
            'scope_note': 'Optional raster metrics are not substitutes for mandatory native-resolution AUROC.'
        }
    }
    if return_curve:
        # Return a compact plotting subset, not millions of threshold points.
        indices = np.unique(np.r_[0, np.linspace(0, len(fpr)-1, 501, dtype=int),
                                 np.searchsorted(fpr, fpr_limit, side='left')])
        indices = indices[indices < len(fpr)]
        result['pro_curve'] = {'fpr': fpr[indices].tolist(), 'pro': pro[indices].tolist(),
                               'plot_only_subsample': True}
    return result


def evaluate_pixels_native_streaming(pairs, fpr_limit=.30, return_curve=False):
    """Exact native AUROC/AP/AUPRO with memory proportional to positive pixels.

    Two passes over a callable pairs() are required. First collect only anomaly
    pixel scores and their inverse-region-size weights. Then sort the negative
    pixels of one image at a time and count strict/non-strict exceedances at every
    distinct positive score. A ROC or PRO curve changes vertically only at a
    positive score; negative-only thresholds lie on horizontal segments. Keeping
    before/after points at each positive score therefore preserves its exact
    trapezoidal integral, including score ties. AP uses the endpoint precision of
    each tied positive-score group. No raster change, binning or subsampling.
    """
    if not callable(pairs):
        raise TypeError('Native streaming evaluation requires a repeatable pairs() callable')
    positive_scores, positive_weights = [], []
    images = normals = region_count = positive_count = negative_count = excluded_count = 0
    shapes = set()
    structure = np.ones((3,3),dtype=np.uint8)
    for item in pairs():
        prediction,mask,valid=_unpack_pair(item)
        components,count=connected_components(mask,structure)
        region_count+=count;images+=1;normals+=int(count==0)
        shapes.add(tuple(int(x) for x in mask.shape))
        n=int(mask.sum());positive_count+=n;negative_count+=int(valid.sum())-n
        excluded_count+=int((~valid).sum())
        if count:
            sizes=np.bincount(components.ravel())
            positive_scores.append(prediction[mask].astype(np.float64))
            positive_weights.append(1.0/sizes[components[mask]])
    if positive_count==0 or negative_count==0:
        raise ValueError('Pixel metrics require both positive and negative pixels')
    positives=np.concatenate(positive_scores)
    weights=np.concatenate(positive_weights)
    del positive_scores,positive_weights
    order=np.argsort(positives,kind='stable')
    sorted_positive=positives[order]
    first=np.r_[0,np.flatnonzero(np.diff(sorted_positive))+1]
    unique=sorted_positive[first]
    group_sizes=np.diff(np.r_[first,len(sorted_positive)])
    group_weights=np.add.reduceat(weights[order],first)
    del positives,weights,order,sorted_positive
    negative_strict=np.zeros(len(unique),dtype=np.int64)
    negative_inclusive=np.zeros(len(unique),dtype=np.int64)
    second_images=second_negatives=0
    for item in pairs():
        prediction,mask,valid=_unpack_pair(item)
        negative=np.sort(prediction[valid&~mask].astype(np.float64))
        second_images+=1;second_negatives+=len(negative)
        negative_strict+=len(negative)-np.searchsorted(negative,unique,side='right')
        negative_inclusive+=len(negative)-np.searchsorted(negative,unique,side='left')
    if second_images!=images or second_negatives!=negative_count:
        raise ValueError('pairs() changed between passes')
    sizes=group_sizes[::-1]
    cumulative_positive=np.cumsum(sizes,dtype=np.int64)
    cumulative_region=np.cumsum(group_weights[::-1],dtype=np.float64)
    before_positive=cumulative_positive-sizes
    before_region=cumulative_region-group_weights[::-1]
    # Endpoints straddle only genuinely tied positive/negative score groups.
    fpr=np.empty(2*len(unique)+2,dtype=np.float64)
    tpr=np.empty_like(fpr);pro=np.empty_like(fpr)
    fpr[0]=tpr[0]=pro[0]=0.
    fpr[-1]=tpr[-1]=pro[-1]=1.
    fpr[1:-1:2]=negative_strict[::-1]/negative_count
    fpr[2:-1:2]=negative_inclusive[::-1]/negative_count
    tpr[1:-1:2]=before_positive/positive_count
    tpr[2:-1:2]=cumulative_positive/positive_count
    pro[1:-1:2]=before_region/region_count
    pro[2:-1:2]=cumulative_region/region_count
    pro=np.clip(pro,0.,1.)
    precision=cumulative_positive/(cumulative_positive+negative_inclusive[::-1])
    ap=float(np.sum((sizes/positive_count)*precision))
    result={'pixel_auroc':float(np.trapezoid(tpr,fpr)),
            'pixel_ap':ap,
            'aupro_030' if fpr_limit==.30 else 'aupro':_integrate_until(fpr,pro,fpr_limit)/fpr_limit,
            'evaluation_protocol':{
                'raster':'native supplied raster; unchanged',
                'algorithm':'two-pass exact positive-threshold counting; one negative-image sort at a time',
                'score_normalization':'none',
                'score_precision':'input scores preserved through float64 conversion',
                'thresholds':'all distinct positive scores with strict/inclusive negative counts; exact ties',
                'ap':'non-interpolated average precision; anomaly pixel positive',
                'aupro':'equal 8-connected GT region weights; global normal-pixel FPR',
                'aupro_fpr_limit':fpr_limit,'aupro_normalization':fpr_limit,
                'image_count':images,'normal_image_count':normals,
                'evaluated_pixel_count':positive_count+negative_count,
                'positive_pixel_count':positive_count,'negative_pixel_count':negative_count,
                'excluded_pixel_count':excluded_count,
                'valid_support':'all pixels unless caller supplies explicit valid support; components on GT intersect valid',
                'evaluated_component_count':region_count,'distinct_positive_score_count':len(unique),
                'evaluated_shapes':sorted(shapes),'raster_resize':'none','histogram_approximation':False}}
    if return_curve:
        indices=np.unique(np.r_[0,np.linspace(0,len(fpr)-1,501,dtype=int),
                                np.searchsorted(fpr,fpr_limit,side='left')])
        indices=indices[indices<len(fpr)]
        result['pro_curve']={'fpr':fpr[indices].tolist(),'pro':pro[indices].tolist(),
                             'plot_only_subsample':True}
    return result
