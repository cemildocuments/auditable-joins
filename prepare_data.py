#!/usr/bin/env python3
"""Reproduce the eight integer-set datasets and verify their locked hashes."""
from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import zipfile
import numpy as np
from download_data import ROOT, MANIFEST, sha256_file, verify_source

EXPECTED_MANIFEST = ROOT / 'data/prepared_manifest.json'


def verify_prepared(path, expected):
    digest = sha256_file(path)
    if digest != expected['sha256']:
        raise ValueError(f'Prepared-file checksum mismatch for {expected["name"]}: '
                         f'expected {expected["sha256"]}, received {digest}')
    return {'name': expected['name'], 'file': expected['file'],
            'rows': expected['rows'], 'sha256': digest, 'verified': True}


def write_sets(expected, rows, output_dir):
    destination = output_dir / expected['file']
    temporary = destination.with_name(destination.name + '.part')
    lengths, vocabulary, distinct = [], set(), set()
    empty = 0
    try:
        with temporary.open('wb') as output:
            for values in rows:
                tokens = sorted(set(values))
                if not tokens:
                    empty += 1
                    continue
                line = (' '.join(map(str, tokens)) + '\n').encode('ascii')
                output.write(line)
                lengths.append(len(tokens))
                vocabulary.update(tokens)
                distinct.add(hashlib.blake2b(line, digest_size=16).digest())
        stats = {'name': expected['name'], 'file': expected['file'],
                 'source_file': expected['source_file'],
                 'transformation': expected['transformation'],
                 'rows': len(lengths), 'empty_rows_omitted': empty,
                 'distinct_sets': len(distinct), 'vocabulary': len(vocabulary),
                 'min_size': min(lengths), 'mean_size': float(np.mean(lengths)),
                 'median_size': float(np.median(lengths)),
                 'p95_size': float(np.quantile(lengths, .95)), 'max_size': max(lengths),
                 'sha256': sha256_file(temporary)}
        for key, actual in stats.items():
            wanted = expected[key]
            equal = math.isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-12) if isinstance(actual, float) else actual == wanted
            if not equal:
                raise ValueError(f'Preparation mismatch for {expected["name"]}.{key}: '
                                 f'expected {wanted}, received {actual}')
        os.replace(temporary, destination)
        return stats
    finally:
        if temporary.exists():
            temporary.unlink()


def convert_transactions(source, expected, output_dir):
    with gzip.open(source, 'rt', encoding='ascii') as stream:
        return write_sets(expected, (map(int, line.split()) for line in stream), output_dir)


def convert_documents(source, expected, output_dir):
    with gzip.open(source, 'rt', encoding='ascii') as stream:
        documents_count, words_count, nonzeros = (int(next(stream)) for _ in range(3))
        documents = [[] for _ in range(documents_count)]
        observed = 0
        for line in stream:
            document, word, count = map(int, line.split())
            if not (1 <= document <= documents_count and 1 <= word <= words_count):
                raise ValueError('Sparse document index lies outside the declared dimensions')
            if count > 0:
                documents[document - 1].append(word)
            observed += 1
        if observed != nonzeros:
            raise ValueError('Sparse document row count differs from the declared header')
    return write_sets(expected, documents, output_dir)


def convert_online_retail(source, expected, output_dir):
    import openpyxl
    with zipfile.ZipFile(source) as archive:
        contents = archive.read('Online Retail.xlsx')
    workbook = openpyxl.load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
    baskets, counts = defaultdict(set), defaultdict(int)
    try:
        rows = workbook.active.iter_rows(values_only=True)
        header = next(rows)
        if tuple(header) != ('InvoiceNo', 'StockCode', 'Description', 'Quantity',
                             'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country'):
            raise ValueError('Unexpected Online Retail column order')
        for row in rows:
            counts['input_line_items'] += 1
            invoice, stock, description, quantity, date, price, customer, country = row
            invoice, stock = str(invoice), str(stock)
            if invoice.startswith('C'):
                counts['cancelled_line_items'] += 1
                continue
            if not isinstance(quantity, (int, float)) or quantity <= 0 or not isinstance(price, (int, float)) or price <= 0:
                counts['nonpositive_line_items'] += 1
                continue
            if re.fullmatch(r'[0-9]{5}[A-Za-z]*', stock) is None:
                counts['non_sku_line_items'] += 1
                continue
            baskets[invoice].add(stock)
            counts['retained_line_items'] += 1
    finally:
        workbook.close()
    if dict(counts) != expected['filter_counts']:
        raise ValueError(f'Online Retail filter counts changed: {dict(counts)}')
    codes = {stock: i for i, stock in enumerate(sorted(set().union(*baskets.values())))}
    stats = write_sets(expected, ([codes[stock] for stock in baskets[invoice]]
                                 for invoice in sorted(baskets)), output_dir)
    stats['filter_counts'] = dict(counts)
    (output_dir / 'online_retail_vocabulary.json').write_text(json.dumps(codes, indent=2))
    return stats


def main():
    expected = json.loads(EXPECTED_MANIFEST.read_text())
    sources = {entry['name']: entry for entry in json.loads(MANIFEST.read_text())['datasets']}
    names = [entry['name'] for entry in expected]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'data/prepared')
    parser.add_argument('--datasets', nargs='+', choices=names, default=names)
    parser.add_argument('--verify-only', action='store_true',
                        help='Check existing prepared files against the locked hashes.')
    args = parser.parse_args()
    selected = [entry for entry in expected if entry['name'] in args.datasets]
    if args.verify_only:
        for entry in selected:
            print(json.dumps(verify_prepared(args.out_dir / entry['file'], entry)), flush=True)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    observed = []
    for entry in selected:
        name = entry['name']
        original = args.raw_dir / entry['source_file']
        verify_source(original, sources[name])
        if name in ('retail', 'accidents', 'kosarak', 'pumsb'):
            stats = convert_transactions(original, entry, args.out_dir)
        elif name in ('kos', 'enron', 'nips'):
            stats = convert_documents(original, entry, args.out_dir)
        else:
            stats = convert_online_retail(original, entry, args.out_dir)
        observed.append(stats)
        print(json.dumps(stats), flush=True)
    (args.out_dir / 'prepared_manifest.json').write_text(json.dumps(observed, indent=2) + '\n')


if __name__ == '__main__':
    main()
