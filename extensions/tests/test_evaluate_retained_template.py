"""Small CPU fixtures exercise the fresh route without touching real experiments."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score
from protocol import CATEGORIES, SEEDS, manifest_digest
from extensions import evaluate_retained_template as fresh
from src.utils import dists2map


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def retained_suite(tmp_path):
    data = tmp_path / 'data/VisA_pytorch/1cls'
    manifest = {'version': 1, 'categories': {}}
    raw = np.zeros((9, 9), dtype=np.float32)
    raw[4, 4] = 1
    mask = raw.astype(np.uint8)
    rendered = dists2map(raw, mask.shape)
    original_auc = float(roc_auc_score(np.r_[np.zeros(81), mask.ravel()],
                                      np.r_[np.zeros(81), rendered.ravel()]))
    for category in CATEGORIES:
        record = {'calibration': [f'cal{i:02d}.png' for i in range(20)],
            'references': {f'8:{seed}': [f'ref{seed*8+i:02d}.png' for i in range(8)] for seed in SEEDS},
            'test': {'good': ['normal.png'], 'bad': ['defect.png']}, 'train_count': 44}
        manifest['categories'][category] = record
        for label, name in (('good', 'normal.png'), ('bad', 'defect.png')):
            image = data / category / 'test' / label / name
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((9, 9, 3), dtype=np.uint8)).save(image)
        target = data / category / 'ground_truth/bad/defect.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask * 255).save(target)
        for seed in SEEDS:
            source = tmp_path / f'outputs/template/{category}/shot_8/seed_{seed}'
            config = {'method': 'template', 'category': category, 'shot': 8, 'seed': seed,
                'references': record['references'][f'8:{seed}'], 'resolution': 448,
                'category_manifest_sha256': manifest_digest(record)}
            predictions = {'good/normal.png': {'score': 0., 'seconds': .01},
                           'bad/defect.png': {'score': 1., 'seconds': .01}}
            predictions.update({f'calibration/{name}': {'score': i/100, 'seconds': .01}
                                for i, name in enumerate(record['calibration'])})
            write(source / 'config.json', config)
            write(source / 'predictions.json', predictions)
            write(source / 'metrics.json', {'pixel_auroc': original_auc, 'image_auroc': 1.})
            for label, name in (('good', 'normal'), ('bad', 'defect')):
                path = source / f'anomaly_maps/seed={seed}/{category}/test/{label}/{name}.npy'
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.zeros_like(raw) if label == 'good' else raw)
    write(tmp_path / 'outputs/reference_manifest.json', manifest)
    return tmp_path, original_auc


def source_hashes(root):
    return {str(p.relative_to(root)): fresh.sha(p) for p in (root / 'outputs/template').rglob('*') if p.is_file()}


def test_fresh_all18_real_shared_evaluator_and_resume_without_pruned_manifest(retained_suite, monkeypatch):
    root, expected_auc = retained_suite
    original = source_hashes(root)
    actual_evaluator = fresh.evaluate_run
    calls = []
    def spy(*args, **kwargs):
        assert kwargs['rendering'] == 'dino' and kwargs['pixel'] is True
        assert 'outputs/template' in Path(kwargs['source_run_dir']).as_posix()
        assert kwargs['map_resolver']('bad', 'defect.png').is_file()
        calls.append(args[0])
        return actual_evaluator(*args, **kwargs)
    monkeypatch.setattr(fresh, 'evaluate_run', spy)
    result = fresh.run(project_root=root)
    assert result['complete'] and result['run_count'] == 18 and result['failures'] == []
    assert len(calls) == 18
    np.testing.assert_allclose(result['summary']['pixel_auroc']['mean'], expected_auc, atol=2e-12)
    output = root / 'outputs/extensions_20261125/optional_legacy/template'
    metrics_before = {p: (fresh.sha(p), p.stat().st_mtime_ns) for p in output.glob('*/shot_8/seed_*/metrics.json')}
    for path in output.glob('*/shot_8/seed_*/retained_maps.json'):
        provenance = fresh.read(path)
        assert provenance['status'] == 'complete' and provenance['retained_map_count'] == 2
        assert not provenance['map_regeneration'] and not provenance['pruned_manifest_used_or_created']
        assert all(len(item['sha256']) == 64 for item in provenance['maps'])
    assert fresh.run(project_root=root)['complete']
    assert len(calls) == 18  # completed inputs/metrics are reused without recomputing
    assert metrics_before == {p: (fresh.sha(p), p.stat().st_mtime_ns) for p in metrics_before}
    assert source_hashes(root) == original
    assert not (root / 'outputs/pruned_template_maps.json').exists()
    assert not list(output.rglob('recovery.json'))


def test_missing_map_in_last_run_aborts_before_any_evaluation_or_write(retained_suite, monkeypatch):
    root, _ = retained_suite
    output, _, jobs = fresh.preflight(project_root=root)
    jobs[-1]['maps'][-1][2].unlink()
    monkeypatch.setattr(fresh, 'evaluate_run', lambda *a, **k: pytest.fail('Incomplete grid was evaluated'))
    with pytest.raises(FileNotFoundError, match='requires every original map'):
        fresh.run(project_root=root)
    assert not output.exists()


@pytest.mark.parametrize('marker,payload', [
    ('candle/shot_8/seed_0/recovery.json', {'status': 'complete', 'historical': True}),
    ('protocol.json', {'historical_recovery_protocol': True}),
    ('candle/shot_8/seed_0/metrics.json', {'pixel_auroc': .5}),
])
def test_historical_or_unowned_outputs_are_never_overwritten(retained_suite, marker, payload):
    root, _ = retained_suite
    output = root / 'outputs/extensions_20261125/optional_legacy/template'
    write(output / marker, payload)
    before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    with pytest.raises(RuntimeError, match='refusing'):
        fresh.run(project_root=root)
    assert before == {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}


def test_retained_map_content_change_is_detected_even_with_same_size_and_mtime(retained_suite):
    root, _ = retained_suite
    output, plan, jobs = fresh.preflight(project_root=root)
    write(output / 'protocol.json', plan)
    job = jobs[0]
    fresh.evaluate_one(job)
    path = job['maps'][-1][2]
    stat = path.stat()
    raw = np.load(path, allow_pickle=False)
    raw[4, 4] = .5
    np.save(path, raw)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    before = {p: p.read_bytes() for p in job['destination'].iterdir() if p.is_file()}
    with pytest.raises(RuntimeError, match='provenance differs'):
        fresh.evaluate_one(job)
    assert before == {p: p.read_bytes() for p in job['destination'].iterdir() if p.is_file()}


def test_original_pixel_auc_mismatch_cannot_be_marked_complete(retained_suite):
    root, _ = retained_suite
    _, _, jobs = fresh.preflight(project_root=root)
    job = jobs[0]
    write(job['source'] / 'metrics.json', {'pixel_auroc': 0., 'image_auroc': 1.})
    with pytest.raises(AssertionError):
        fresh.evaluate_one(job)
    assert fresh.read(job['destination'] / 'retained_maps.json')['status'] == 'inputs_verified'
    assert fresh.read(job['source'] / 'metrics.json')['pixel_auroc'] == 0.
