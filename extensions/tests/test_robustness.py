import numpy as np
import pytest

from extensions.robustness import corruption_grid, stable_seed, transform, transform_mask
from extensions.run_robustness import CONDITIONS, CATEGORIES, METHODS, condition_record, experiment_protocol


@pytest.mark.parametrize('condition', corruption_grid())
def test_mask_reconstruction_matches_image_corruption_geometry(condition):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (67, 99, 3), dtype=np.uint8)
    mask = np.zeros((67, 99), np.uint8)
    mask[1:9, 1:9] = 1
    mask[30:39, 45:52] = 1
    _, actual_mask, actual_valid = transform(image, mask, condition['kind'], condition['severity'], 7)
    rebuilt_mask, rebuilt_valid = transform_mask(mask, condition['kind'], condition['severity'])
    np.testing.assert_array_equal(actual_mask, rebuilt_mask)
    np.testing.assert_array_equal(actual_valid, rebuilt_valid)
    assert actual_mask.any()
    assert not actual_mask[~actual_valid].any()


def test_noise_seed_is_reproducible_and_shared_across_detector_seeds():
    seed = stable_seed('candle', '001.JPG', 'noise', 1)
    assert seed == stable_seed('candle', '001.JPG', 'noise', 1)
    assert seed != stable_seed('candle', '002.JPG', 'noise', 1)
    image = np.full((32, 32, 3), 127, np.uint8)
    first = transform(image, None, 'noise', 1, seed)[0]
    second = transform(image, None, 'noise', 1, seed)[0]
    np.testing.assert_array_equal(first, second)


def test_formal_and_sensitivity_scopes_are_fixed_before_results():
    configs = [(category, method, condition, seed)
               for category in CATEGORIES for method in METHODS for condition in CONDITIONS
               for seed in condition_record(condition)['formal_seeds']]
    assert len(configs) == 228
    assert len(set(configs)) == 228
    assert condition_record('clean')['formal_seeds'] == [0, 1, 2]
    assert condition_record('noise_s1')['formal_seeds'] == [0, 1, 2]
    assert condition_record('noise_s2')['formal_seeds'] == [0]
    assert experiment_protocol()['expected_configurations'] == 228


def test_invalid_corruption_inputs_are_rejected():
    with pytest.raises(ValueError):
        transform(np.zeros((10, 10, 3), np.uint8), kind='noise', severity=3)
    with pytest.raises(ValueError):
        transform(np.ones((10, 10, 3), float) * 255)


def test_inference_resume_rejects_modified_predictions_maps_and_configuration(tmp_path):
    import json
    from extensions.run_robustness import _save_array, map_file, save_inference_marker, inference_is_current
    config = {'evaluation_images': {'good': ['001.JPG']}, 'seed': 0}
    (tmp_path / 'predictions.json').write_text(json.dumps({'good/001.JPG': {'score': .25}}))
    _save_array(map_file(tmp_path, 'good', '001.JPG'), np.full((2, 2), .25, np.float32))
    save_inference_marker(tmp_path, config)
    assert inference_is_current(tmp_path, config)
    assert not inference_is_current(tmp_path, {**config, 'seed': 1})
    _save_array(map_file(tmp_path, 'good', '001.JPG'), np.full((2, 2), .5, np.float32))
    assert not inference_is_current(tmp_path, config)
    save_inference_marker(tmp_path, config)
    assert inference_is_current(tmp_path, config)
    (tmp_path / 'predictions.json').write_text(json.dumps({'good/001.JPG': {'score': .5}}))
    assert not inference_is_current(tmp_path, config)


def test_raw_map_storage_does_not_silently_reduce_score_precision(tmp_path):
    from extensions.run_robustness import _save_array
    exact = np.array([[.25, .5]], dtype=np.float64)
    _save_array(tmp_path / 'exact.npy', exact)
    np.testing.assert_array_equal(np.load(tmp_path / 'exact.npy'), exact)
    with pytest.raises(ValueError):
        _save_array(tmp_path / 'inexact.npy', np.array([[1.00000000001]], dtype=np.float64))


def test_formal_plan_requires_native_all_even_if_diagnostic_grid_metrics_exist():
    assert experiment_protocol()['formal_completion_required_pixel_mode'] == 'native-all'


def test_saved_map_native_evaluation_excludes_rotation_padding(tmp_path):
    import json
    from PIL import Image
    from extensions.run_robustness import _save_array, map_file, evaluate_run
    data = tmp_path / 'data'
    run = tmp_path / 'run'
    run.mkdir()
    masks = {}
    scores = {}
    for label in ['good', 'bad']:
        path = data / 'unit' / 'test' / label / '001.JPG'
        path.parent.mkdir(parents=True)
        Image.fromarray(np.zeros((32, 40, 3), np.uint8)).save(path)
        mask = np.zeros((32, 40), np.uint8)
        if label == 'bad':
            mask[11:19, 15:23] = 255
            target = data / 'unit' / 'ground_truth/bad/001.png'
            target.parent.mkdir(parents=True)
            Image.fromarray(mask).save(target)
        changed_mask, valid = transform_mask(mask, 'rotation', 1)
        masks[label] = (changed_mask, valid)
        raw = changed_mask.astype(np.float32)
        _save_array(map_file(run, label, '001.JPG'), raw)
        scores[f'{label}/001.JPG'] = {'score': float(label == 'bad')}
    (run / 'predictions.json').write_text(json.dumps(scores))
    config = {'category': 'unit', 'method': 'anomalydino', 'seed': 0,
              'condition': condition_record('rotation_s1'), 'threshold': .5,
              'evaluation_images': {'good': ['001.JPG'], 'bad': ['001.JPG']},
              'diagnostic': True}
    result = evaluate_run(run, config, data, {}, 'native-all', 'cpu')
    assert result['native_optional_metrics_complete']
    assert not result['complete']
    assert result['image_auroc'] == 1
    assert result['native_pixel_metrics']['evaluation_protocol']['evaluated_pixel_count'] == sum(int(v.sum()) for _, v in masks.values())
    for metric in ['pixel_auroc', 'pixel_ap', 'aupro_030']:
        assert 0 <= result['native_pixel_metrics'][metric] <= 1
