"""Course protocol shared by every method. No test labels select references."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'VisA_pytorch' / '1cls'
CATEGORIES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
RESOLUTION = 448
CALIBRATION_COUNT = 20
UPSTREAM_COMMIT = 'dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0'


def image_files(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'))


def select_references(names, shots, seed):
    """Preserve upstream sorted seed*k:(seed+1)*k after excluding calibration."""
    names = sorted(names)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate training filenames')
    if shots not in SHOTS or seed not in SEEDS:
        raise ValueError('Course requires shots 1/2/4/8 and seeds 0/1/2')
    calibration = names[:CALIBRATION_COUNT]
    eligible = names[CALIBRATION_COUNT:]
    references = eligible[seed * shots:(seed + 1) * shots]
    if len(calibration) != CALIBRATION_COUNT or len(references) != shots:
        raise ValueError('Insufficient normal training images')
    return calibration, references


def build_manifest(data_root=DATA, categories=CATEGORIES):
    data_root = Path(data_root)
    result = {'version': 1, 'resolution': RESOLUTION, 'preprocess': 'agnostic',
              'sampling': 'upstream sorted disjoint slices after first 20 calibration files',
              'anomalydino_commit': UPSTREAM_COMMIT, 'categories': {}}
    for category in categories:
        train = [p.name for p in image_files(data_root / category / 'train/good')]
        calibration, _ = select_references(train, 1, 0)
        tests = {}
        for label in ('good', 'bad'):
            tests[label] = [p.name for p in image_files(data_root / category / 'test' / label)]
            if not tests[label]:
                raise ValueError(f'Missing {category}/{label} test images')
        for name in tests['bad']:
            mask = data_root / category / 'ground_truth/bad' / (Path(name).stem + '.png')
            if not mask.is_file():
                raise FileNotFoundError(mask)
        result['categories'][category] = {
            'train_count': len(train), 'calibration': calibration, 'test': tests,
            'references': {f'{shot}:{seed}': select_references(train, shot, seed)[1]
                           for shot in SHOTS for seed in SEEDS}}
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def load_manifest():
    return json.loads((ROOT / 'outputs/reference_manifest.json').read_text(encoding='utf-8'))
