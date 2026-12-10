"""Resumable ranged download from the official Amazon VisA bucket."""
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from protocol import ROOT, write_json

URL = 'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'
SIZE = 1929840640
ETAG = '"05c830591a1172938cb714895c9e0cfb-113"'
CHUNK = 8 * 1024**2


def main():
    destination = ROOT / 'data/VisA_20220922.tar'
    if destination.is_file():
        if destination.stat().st_size != SIZE:
            raise ValueError('Unexpected archive size')
        print('Complete archive already exists', flush=True)
        return
    parts = ROOT / 'data/download_parts'
    parts.mkdir(parents=True, exist_ok=True)
    count = (SIZE + CHUNK - 1) // CHUNK
    # Reuse fully downloaded chunks of the earlier sequential transfer.
    prefix = ROOT / 'data/VisA_20220922.tar.part'
    if prefix.exists():
        with prefix.open('rb') as source:
            for index in range(prefix.stat().st_size // CHUNK):
                output = parts / f'{index:04d}.part'
                block = source.read(CHUNK)
                if not output.exists():
                    output.write_bytes(block)

    def fetch(index):
        begin = index * CHUNK
        end = min(SIZE, begin + CHUNK) - 1
        expected = end - begin + 1
        output = parts / f'{index:04d}.part'
        have = output.stat().st_size if output.exists() else 0
        if have == expected:
            return
        if have > expected:
            raise ValueError(f'Oversized part {index}')
        for attempt in range(6):
            have = output.stat().st_size if output.exists() else 0
            if have == expected:
                return
            request = urllib.request.Request(URL, headers={
                'Range': f'bytes={begin + have}-{end}', 'If-Match': ETAG})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    required_range = f'bytes {begin + have}-{end}/{SIZE}'
                    if response.status != 206 or response.headers.get('Content-Range') != required_range:
                        raise ValueError('Server did not honor the exact requested byte range')
                    if response.headers.get('ETag') != ETAG:
                        raise ValueError('Official source changed during download')
                    with output.open('ab') as handle:
                        while block := response.read(256 * 1024):
                            handle.write(block)
                if output.stat().st_size == expected:
                    return
            except (OSError, ValueError) as error:
                if attempt == 5:
                    raise
                print(f'Retrying part {index}: {type(error).__name__}', flush=True)
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f'Incomplete part {index}')

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        jobs = {pool.submit(fetch, i) for i in range(count)}
        while jobs:
            done, jobs = concurrent.futures.wait(jobs, timeout=15,
                                                  return_when=concurrent.futures.FIRST_EXCEPTION)
            for job in done:
                job.result()
            downloaded = sum(p.stat().st_size for p in parts.glob('*.part'))
            print(f'{downloaded / SIZE:.1%} ({downloaded / 2**20:.1f} MiB); elapsed {time.monotonic()-started:.0f}s', flush=True)
    assembled = destination.with_suffix('.tar.assembling')
    digest = hashlib.sha256()
    with assembled.open('wb') as output:
        for index in range(count):
            block = (parts / f'{index:04d}.part').read_bytes()
            digest.update(block)
            output.write(block)
    if assembled.stat().st_size != SIZE:
        raise ValueError('Incomplete assembled archive')
    assembled.replace(destination)
    write_json(ROOT / 'outputs/data_source.json', {
        'url': URL, 'bytes': SIZE, 'etag': ETAG, 'sha256': digest.hexdigest(),
        'sha256_note': 'Locally computed provenance hash; transport validated against official ETag and byte ranges'})
    print('Official VisA download complete', flush=True)


if __name__ == '__main__':
    main()
