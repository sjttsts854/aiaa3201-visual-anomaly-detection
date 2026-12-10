"""Extract official archive and use the official 1cls data preparation script."""
import argparse
import subprocess
import sys
import tarfile
import os
import shutil
import csv
from pathlib import Path
from protocol import ROOT, DATA, CATEGORIES, build_manifest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest-only', action='store_true')
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument('--completed-prefix', action='store_true', help='Bootstrap complete categories from finished download parts')
    args = parser.parse_args()
    if not args.manifest_only:
        archive = ROOT / 'data/VisA_20220922.tar'
        raw = ROOT / 'data/VisA'
        raw.mkdir(parents=True, exist_ok=True)
        if args.completed_prefix:
            archive = ROOT / 'data/VisA_completed_prefix.tar'
            with archive.open('wb') as output:
                index = 0
                while True:
                    part = ROOT / f'data/download_parts/{index:04d}.part'
                    if not part.exists() or part.stat().st_size != 8*1024**2:
                        break
                    with part.open('rb') as source:
                        shutil.copyfileobj(source, output)
                    index += 1
            with tarfile.open(archive, mode='r|') as handle:
                try:
                    for member in handle:
                        if member.offset_data + member.size > archive.stat().st_size:
                            break
                        if Path(member.name).parts[0] in args.categories:
                            handle.extract(member, raw, filter='data')
                except tarfile.ReadError:
                    pass  # Completeness is checked against every official CSV row below.
        elif not (raw / '.extraction_complete').exists():
            print('Extracting official VisA archive...', flush=True)
            with tarfile.open(archive) as handle:
                handle.extractall(raw, filter='data')
            (raw / '.extraction_complete').write_text(str(archive.stat().st_size))
        vendor = ROOT / 'third_party/spot-diff'
        with (vendor / 'split_csv/1cls.csv').open(newline='') as source:
            reader = csv.DictReader(source)
            rows = [row for row in reader if row['object'] in args.categories]
            fields = reader.fieldnames
        for row in rows:
            for key in ('image', 'mask'):
                if row[key] and not (raw / row[key]).is_file():
                    raise FileNotFoundError(f'Category download not yet complete: {row[key]}')
        split_file = ROOT / 'outputs/selected_1cls.csv'
        split_file.parent.mkdir(parents=True, exist_ok=True)
        with split_file.open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        subprocess.run([sys.executable, str(vendor / 'utils/prepare_data.py'),
                        '--split-type', '1cls', '--data-folder', str(raw),
                        '--save-folder', str(DATA.parent),
                        '--split-file', str(split_file)], check=True)
    manifest = build_manifest(categories=args.categories)
    write_json(ROOT / 'outputs/reference_manifest.json', manifest)
    for category, record in manifest['categories'].items():
        # A separate input view keeps the original official split untouched.
        # Hard links share image bytes; calibration is only scored, never fitted.
        view = ROOT / 'data/course_view' / category
        for source in (DATA / category).rglob('*'):
            if not source.is_file():
                continue
            relative = source.relative_to(DATA / category)
            if relative.parts[:2] == ('train', 'good') and source.name in record['calibration']:
                relative = Path('test/calibration') / source.name
            destination = view / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copyfile(source, destination)
        print(category, record['train_count'], 'train;',
              {k: len(v) for k, v in record['test'].items()}, 'test; 20 calibration')


if __name__ == '__main__':
    main()
