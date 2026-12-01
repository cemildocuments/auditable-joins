#!/usr/bin/env python3
"""Download the eight benchmark originals and verify the locked SHA-256 values."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
import urllib.request

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data/source_manifest.json'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_source(path, expected):
    path = Path(path)
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != expected['bytes'] or digest != expected['sha256']:
        raise ValueError(f'Original-file checksum mismatch for {expected["file"]}: '
                         f'expected {expected["sha256"]}, received {digest}')
    return {'name': expected['name'], 'file': expected['file'],
            'bytes': size, 'sha256': digest, 'verified': True}


def obtain(expected, raw_dir, verify_only=False):
    destination = raw_dir / expected['file']
    if destination.exists():
        return verify_source(destination, expected)
    if verify_only:
        raise FileNotFoundError(destination)
    temporary = destination.with_name(destination.name + '.part')
    request = urllib.request.Request(expected['url'],
                                     headers={'User-Agent': 'Auditable-Joins-Reproduction/1.0'})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as output:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                output.write(block)
        result = verify_source(temporary, expected)
        os.replace(temporary, destination)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    entries = json.loads(MANIFEST.read_text())['datasets']
    names = [entry['name'] for entry in entries]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--datasets', nargs='+', choices=names, default=names)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check existing originals without downloading or writing files.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not args.verify_only:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    selected = [entry for entry in entries if entry['name'] in args.datasets]
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(selected))) as pool:
        jobs = [pool.submit(obtain, entry, args.raw_dir, args.verify_only) for entry in selected]
        for future in as_completed(jobs):
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    if not args.verify_only:
        results.sort(key=lambda row: names.index(row['name']))
        (args.raw_dir / 'download_manifest.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
