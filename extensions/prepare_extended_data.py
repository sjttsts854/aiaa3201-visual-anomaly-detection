"""Prepare all 12 official VisA 1cls categories without changing legacy data.

Image bytes are hard-linked when possible. Masks follow Amazon's official
prepare_data.py semantics: every non-zero value becomes 255. The independent
manifest keeps the original six-category reference selections exactly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from protocol import CATEGORIES as REQUIRED_CATEGORIES, SHOTS, SEEDS, select_references, write_json

ALL_CATEGORIES = (
    'candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1',
    'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum',
)
DATA_ROOT = ROOT / 'data/VisA_extended/1cls'
MANIFEST_PATH = ROOT / 'outputs/extensions_20261125/manifest.json'
SPLIT_PATH = ROOT / 'third_party/spot-diff/split_csv/1cls.csv'


def _safe_destination(path: Path, root: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Destination is outside the dedicated data root: {path}')
    return path


def _link_image(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.samefile(source):
            return 'existing_link'
        if destination.stat().st_size != source.stat().st_size:
            raise RuntimeError(f'Existing image size mismatch: {destination}')
        if hashlib.sha256(destination.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
            raise RuntimeError(f'Existing image bytes mismatch: {destination}')
        return 'existing_verified_copy'
    try:
        os.link(source, destination)
        return 'hard_link'
    except OSError:
        shutil.copyfile(source, destination)
        return 'copy'


def build_extended_manifest(data_root: Path = DATA_ROOT) -> dict:
    """Validate every row and return a legacy-compatible twelve-category manifest."""
    data_root = Path(data_root).resolve()
    rows = list(csv.DictReader(SPLIT_PATH.open(newline='', encoding='utf-8')))
    result = {
        'version': 1,
        'data_root': str(data_root),
        'resolution': 448,
        'preprocess': 'agnostic',
        'sampling': 'upstream sorted disjoint slices after first 20 calibration files',
        'anomalydino_commit': 'dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0',
        'scope': 'all 12 official VisA 1cls categories; six required categories retained separately',
        'required_categories': list(REQUIRED_CATEGORIES),
        'additional_categories': [c for c in ALL_CATEGORIES if c not in REQUIRED_CATEGORIES],
        'split_csv_sha256': hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        'mask_preparation': 'official binarization: every nonzero original mask value -> 255',
        'categories': {},
    }
    for category in ALL_CATEGORIES:
        selected = [r for r in rows if r['object'] == category]
        train = sorted(Path(r['image']).name for r in selected if r['split'] == 'train')
        if any(r['label'] != 'normal' for r in selected if r['split'] == 'train'):
            raise ValueError('Unexpected anomalous training row in official 1cls split')
        test = {
            label: sorted(Path(r['image']).name for r in selected
                          if r['split'] == 'test' and r['label'] == csv_label)
            for label, csv_label in [('good', 'normal'), ('bad', 'anomaly')]
        }
        expected = {('train', 'good'): train, ('test', 'good'): test['good'], ('test', 'bad'): test['bad']}
        for (split, label), names in expected.items():
            actual = sorted(p.name for p in (data_root / category / split / label).iterdir() if p.is_file())
            if actual != names:
                raise RuntimeError(f'Prepared split membership differs: {category}/{split}/{label}')
        for name in test['bad']:
            mask_path = data_root / category / 'ground_truth/bad' / (Path(name).stem + '.png')
            with Image.open(mask_path) as mask, Image.open(data_root / category / 'test/bad' / name) as image:
                values = np.asarray(mask)
                if mask.size != image.size or values.ndim != 2 or not np.isin(values, [0, 255]).all():
                    raise RuntimeError(f'Invalid prepared mask: {mask_path}')
        calibration, _ = select_references(train, 1, 0)
        result['categories'][category] = {
            'train_count': len(train),
            'calibration': calibration,
            'test': test,
            'references': {f'{shot}:{seed}': select_references(train, shot, seed)[1]
                           for shot in SHOTS for seed in SEEDS},
        }
    original = json.loads((ROOT / 'outputs/reference_manifest.json').read_text(encoding='utf-8'))
    for category in REQUIRED_CATEGORIES:
        if result['categories'][category] != original['categories'][category]:
            raise RuntimeError(f'Extended manifest would change legacy reference selections: {category}')
    return result


def prepare(data_root: Path = DATA_ROOT, manifest_path: Path = MANIFEST_PATH) -> dict:
    data_root = Path(data_root).resolve()
    if not data_root.is_relative_to((ROOT / 'data').resolve()) or data_root == (ROOT / 'data').resolve():
        raise ValueError('Use a dedicated subdirectory inside Project2/data')
    raw = ROOT / 'data/VisA'
    rows = list(csv.DictReader(SPLIT_PATH.open(newline='', encoding='utf-8')))
    missing = [r[k] for r in rows for k in ['image', 'mask'] if r[k] and not (raw / r[k]).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} raw files missing; first: {missing[0]}')
    link_counts = {}
    mask_count = 0
    for row in rows:
        category, split = row['object'], row['split']
        if category not in ALL_CATEGORIES:
            raise ValueError(f'Unexpected official category: {category}')
        label = 'good' if row['label'] == 'normal' else 'bad'
        name = Path(row['image']).name
        legacy_image = ROOT / 'data/VisA_pytorch/1cls' / category / split / label / name
        source = legacy_image if legacy_image.is_file() else raw / row['image']
        destination = _safe_destination(data_root / category / split / label / name, data_root)
        mode = _link_image(source, destination)
        link_counts[mode] = link_counts.get(mode, 0) + 1
        if split == 'test' and label == 'bad':
            destination = _safe_destination(data_root / category / 'ground_truth/bad' / (Path(name).stem + '.png'), data_root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(raw / row['mask']) as source_mask:
                mask = (np.asarray(source_mask) != 0).astype(np.uint8) * 255
            if mask.ndim != 2:
                raise ValueError(f'Unexpected non-grayscale VisA mask: {row["mask"]}')
            if destination.exists():
                with Image.open(destination) as existing:
                    if not np.array_equal(np.asarray(existing), mask):
                        raise RuntimeError(f'Existing prepared mask differs: {destination}')
            else:
                Image.fromarray(mask).save(destination)
            mask_count += 1
    manifest = build_extended_manifest(data_root)
    if Path(manifest_path).exists():
        existing = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        if existing != manifest:
            raise RuntimeError('Refusing to overwrite an incompatible extended manifest')
    write_json(manifest_path, manifest)
    validation = {
        'status': 'passed', 'official_csv_rows': len(rows), 'missing_raw_files': 0,
        'category_count': len(ALL_CATEGORIES), 'test_images': sum(len(v['test']['good']) + len(v['test']['bad']) for v in manifest['categories'].values()),
        'training_images': sum(v['train_count'] for v in manifest['categories'].values()),
        'calibration_images': 20 * len(ALL_CATEGORIES), 'binary_masks': mask_count,
        'six_category_legacy_manifest_match': True, 'image_storage_operations': link_counts,
        'manifest_sha256': hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        'no_test_based_sampling': True,
    }
    write_json(Path(manifest_path).with_name('data_validation.json'), validation)
    return validation


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        result = build_extended_manifest()
        saved = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
        if result != saved:
            raise RuntimeError('Current prepared data differs from saved manifest')
        print(json.dumps({'status': 'verified', 'categories': len(result['categories'])}))
    else:
        print(json.dumps(prepare(), indent=2))
