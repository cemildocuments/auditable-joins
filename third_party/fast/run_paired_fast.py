#!/usr/bin/env python3
"""One fresh retained-FAST run for an interleaved confirmation schedule."""
import argparse
from collections import Counter
import gzip
import json
import sys
from pathlib import Path

from run_baselines import SOURCE_COMMIT, digest, measured, save

EXCLUSIONS = {'portfolio':['partition'], 'prefix':['partition','palloc'],
              'palloc':['partition','prefix-signature'], 'full':[],
              'partition':['prefix-signature','palloc']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload-dir', type=Path, required=True)
    p.add_argument('--workload', required=True)
    p.add_argument('--rep', type=int, required=True)
    p.add_argument('--plan', choices=list(EXCLUSIONS), required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--reference-dir', type=Path,
                   help='Stage-one results root containing retained-sorted/<plan>. Defaults to workload-dir/results.')
    a=p.parse_args()
    if a.rep < 0 or a.timeout <= 0:
        p.error('Repetition must be nonnegative and timeout must be positive')
    protocol=json.loads((a.workload_dir/'protocol.json').read_text())
    matches=[w for w in protocol['workloads'] if w['workload']==a.workload]
    if len(matches)!=1:
        raise ValueError('Expected exactly one frozen workload: '+a.workload)
    w=matches[0]
    path=a.workload_dir/w['input']
    if digest(path)!=w['input_sha256']:
        raise ValueError('Input checksum mismatch: '+a.workload)
    refs=(a.reference_dir or a.workload_dir/'results')/'retained-sorted'/a.plan
    paths=sorted(set(refs.glob(a.workload+'_r*.json')) | set(refs.glob(a.workload+'_r*.json.gz')))
    records=[]
    for f in paths:
        opener=gzip.open if f.suffix=='.gz' else open
        with opener(f,'rt') as stream:
            records.append(json.load(stream))
    if len(records)!=3 or Counter(r.get('rep') for r in records)!=Counter([0,1,2]):
        raise ValueError('Require three distinct stage-one repetitions for the selected plan')
    for r in records:
        if any(r.get(key)!=w[key] for key in ('workload','input_sha256','n','p','q')):
            raise ValueError('Stage-one reference identity mismatch')
        if r.get('plan')!=a.plan or r.get('contract')!='retained-sorted' or r.get('status')!='complete':
            raise ValueError('Selected plan must have three completed retained-output runs')
        retained=r.get('retained_output',{})
        if retained.get('count')!=r.get('result_count') or not retained.get('sorted'):
            raise ValueError('Stage-one retained output is inconsistent')
    expected={(r['result_count'],r['retained_output']['fnv1a64_le']) for r in records}
    if len(expected)!=1:
        raise ValueError('Missing or inconsistent stage-one reference for '+a.workload+'/'+a.plan)
    expected_count, expected_checksum=next(iter(expected))
    binary=a.binary.resolve()
    binary_hash=digest(binary)
    patch_hash=digest(Path(__file__).resolve().parent/'FAST-retained-output.patch')
    command=[str(binary),'-f',str(path),'-d','set','-s','jaccard','-t',str(w['tau']),
             '-m','time-static','-i','0.2']
    if EXCLUSIONS[a.plan]:
        command+=['-x',*EXCLUSIONS[a.plan]]
    command+=['-l','ASJ-v2-paired']
    result,stderr,elapsed,usage,exitcode,timed_out=measured(command,a.timeout)
    record=dict(w,plan=a.plan,rep=a.rep,contract='retained-sorted',phase='paired-confirmation',
                source_commit=SOURCE_COMMIT,binary_sha256=binary_hash,
                output_patch_sha256=patch_hash,
                subprocess_wall_seconds=elapsed,
                peak_rss_bytes=int(usage.ru_maxrss*(1 if sys.platform=='darwin' else 1024)),
                user_cpu_seconds=usage.ru_utime,system_cpu_seconds=usage.ru_stime,stderr=stderr,
                expected_count=expected_count,expected_fnv1a64_le=expected_checksum)
    output=a.out_dir/(a.workload+f'_r{a.rep}.json')
    if result is None:
        record.update(status='timeout' if timed_out else 'failed',timeout_seconds=a.timeout,exit_code=exitcode)
        save(output,record)
        print(json.dumps({k:record[k] for k in ('workload','plan','rep','status')}),flush=True)
        return
    if not result['meta']['build']['commit_sha1'].startswith(SOURCE_COMMIT):
        raise ValueError('Unexpected FAST source revision')
    retained=result.get('retained_output')
    count=int(result['global_statistics']['result_size'])
    consistent=(retained is not None and retained['count']==count==expected_count
                and retained['fnv1a64_le']==expected_checksum)
    record.update(status='complete' if consistent else 'incorrect',
                  timing=result['timing'],
                  total_seconds=sum(result['timing'].get(k,0.) for k in ('build_time','join_time')),
                  result_count=count,retained_output=retained,author_output=result,
                  count_and_checksum_match=consistent)
    save(output,record)
    print(json.dumps({k:record[k] for k in ('workload','plan','rep','status','total_seconds','result_count','count_and_checksum_match')}),flush=True)
    if not consistent:
        raise AssertionError('Native exact output disagrees with the locked stage-one reference')

if __name__=='__main__':
    main()
