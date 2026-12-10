"""Restore missing template test maps without changing measured scores or metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import ROOT, DATA, CATEGORIES, SHOTS, SEEDS, RESOLUTION, load_manifest, manifest_digest, write_json
from template import TemplateDifference


def restoration_plan(category, shot, seed, manifest, files=None):
    directory = ROOT / f'outputs/template/{category}/shot_{shot}/seed_{seed}'
    config = json.loads((directory / 'config.json').read_text())
    predictions = json.loads((directory / 'predictions.json').read_text())
    record = manifest['categories'][category]
    identity = (config['method'], config['category'], config['shot'], config['seed'])
    if identity != ('template', category, shot, seed):
        raise ValueError('Saved configuration identity does not match requested restoration')
    if config['resolution'] != RESOLUTION or config['references'] != record['references'][f'{shot}:{seed}']:
        raise ValueError('Saved reference images or resolution differ from the current protocol')
    if config['category_manifest_sha256'] != manifest_digest(record):
        raise ValueError('Reference/test manifest changed; refusing to restore against old results')
    allowed = {f'{label}/{name}' for label in ('good', 'bad') for name in record['test'][label]}
    selected = set(files) if files else allowed
    if not selected <= allowed:
        raise ValueError(f'Unknown test image keys: {sorted(selected - allowed)}')
    missing = []
    for key in sorted(selected):
        label, name = key.split('/')
        source = DATA / category / 'test' / label / name
        target = directory / f'anomaly_maps/seed={seed}/{category}/test/{label}/{Path(name).stem}.npy'
        if not source.is_file():
            raise FileNotFoundError(f'Restore the prepared dataset first: {source}')
        if not target.exists():
            missing.append((key, source, target))
    return config, predictions, missing


def restore(category, shot, seed, manifest, hashes, files=None, dry_run=False):
    config, predictions, missing = restoration_plan(category, shot, seed, manifest, files)
    result = {'category': category, 'shot': shot, 'seed': seed, 'missing_maps': len(missing),
              'restored': 0, 'hash_verified': 0, 'score_only_verified': 0, 'estimated_bytes': 0}
    for _, source, target in missing:
        original = hashes.get(target.relative_to(ROOT).as_posix())
        if original:
            result['estimated_bytes'] += original['bytes']
        else:
            with Image.open(source) as image:
                width, height = image.size
            if width <= height:
                width, height = RESOLUTION, int(RESOLUTION * height / width)
            else:
                width, height = int(RESOLUTION * width / height), RESOLUTION
            result['estimated_bytes'] += (width - width % 14) * (height - height % 14) * 4 + 128
    if dry_run or not missing:
        return result
    predictor = TemplateDifference([DATA / category / 'train/good' / name for name in config['references']], RESOLUTION)
    for key, source, target in missing:
        score, raw = predictor.predict(source)
        expected_score = predictions[key]['score']
        if not np.isfinite(raw).all() or not np.isclose(score, expected_score, rtol=0, atol=1e-7):
            raise RuntimeError(f'Regenerated score differs from the measured result: {category}/{key}')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.restoring')
        # Exclusive creation avoids replacing a prior interrupted restoration.
        with temporary.open('xb') as handle:
            np.save(handle, raw)
        try:
            original = hashes.get(target.relative_to(ROOT).as_posix())
            if original:
                actual_hash = hashlib.sha256(temporary.read_bytes()).hexdigest()
                if actual_hash != original['sha256'] or temporary.stat().st_size != original['bytes']:
                    raise RuntimeError(f'Regenerated map differs from its original bytes: {target}')
                result['hash_verified'] += 1
            else:
                result['score_only_verified'] += 1
            if target.exists():
                raise FileExistsError(f'Target appeared during restoration; refusing to overwrite: {target}')
            temporary.replace(target)
            result['restored'] += 1
        finally:
            if temporary.exists():
                temporary.unlink()  # only this invocation's exclusively-created temporary file
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--categories', nargs='+', choices=CATEGORIES)
    selection.add_argument('--all', action='store_true', help='Restore all six categories, four shot counts and three selections (about 12 GiB)')
    parser.add_argument('--shots', nargs='+', type=int, choices=SHOTS, default=[1])
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[0])
    parser.add_argument('--files', nargs='+', help='Optional manifest keys such as bad/068.JPG, for one configuration only')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    categories = CATEGORIES if args.all else args.categories
    shots = SHOTS if args.all else args.shots
    seeds = SEEDS if args.all else args.seeds
    if args.files and len(categories) * len(shots) * len(seeds) != 1:
        parser.error('--files requires one category, one shot count and one seed')
    manifest = load_manifest()
    path = ROOT / 'outputs/pruned_template_maps.json'
    hashes = json.loads(path.read_text())['files'] if path.is_file() else {}
    runs = [restore(category, shot, seed, manifest, hashes, args.files, args.dry_run)
            for category in categories for shot in shots for seed in seeds]
    result = {'dry_run': args.dry_run, 'scope': 'template good/bad maps only',
              'measured_records_modified': False, 'runs': runs,
              'restored': sum(r['restored'] for r in runs),
              'hash_verified': sum(r['hash_verified'] for r in runs),
              'estimated_bytes': sum(r['estimated_bytes'] for r in runs)}
    if not args.dry_run:
        write_json(ROOT / 'outputs/restoration_summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
