"""Seeded component and parameter studies for the residual join operator."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'src'))
from auditable_joins.residual import native_encode,native_partition,native_frame,native_join
from auditable_joins.progressive import progressive_audit
from run_strengthened import warmup,fnv1a64


def task(w,workload_dir,out_dir,seeds,suite):
    warmup()
    source=Path(workload_dir)/w['input']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=w['input_sha256']:
        raise ValueError('Workload input checksum mismatch')
    with source.open() as stream:
        rows=[list(map(int,line.split())) for line in stream]
    rec=native_encode(rows);p,q=w['p'],w['q']
    full=native_frame(rec,p,q);truth,full_calls=native_join(full)
    first,residual=native_partition(rec,p,q)
    initial,initial_calls=native_join(first)
    plain_first,plain_residual=native_partition(rec,p,q,positional=False)
    plain_initial,_=native_join(plain_first)
    if not np.array_equal(initial,plain_initial):raise AssertionError('Position filter removed a true initial pair')
    metadata=dict(w,truth=len(truth),truth_fnv1a64=int(fnv1a64(truth)),
                  truth_sha256=hashlib.sha256(truth.tobytes()).hexdigest(),
                  initial=len(initial),initial_recall=len(initial)/len(truth) if len(truth) else 1.,
                  full_slots=full.size,initial_slots=first.size,residual_slots=residual.size,
                  unfiltered_residual_slots=plain_residual.size,
                  unfiltered_full_slots=plain_first.size+plain_residual.size,full_verified=full_calls,
                  initial_verified=initial_calls,token_count=len(rec.tokens),mean_length=float(rec.lengths.mean()))
    configs=[];initial_work={}
    if suite=='components':
        configs=[('ASJ',residual,initial,dict(policy='hybrid')),
                 ('Residual-random',residual,initial,dict(policy='random',max_samples=2000000)),
                 ('No-positional-cropping',plain_residual,initial,dict(policy='hybrid')),
                 ('No-subtraction',full,initial,dict(policy='random',disjoint=False,max_samples=2000000)),
                 ('No-routing',residual,initial,dict(policy='interleave'))]
    elif suite=='sensitivity':
        for fraction in (.25,.5,.75):
            a,b=native_partition(rec,p,q,fraction=fraction);c,calls=native_join(a)
            for target in (.9,.95,.99):
                label=f'fraction={fraction};target={target}'
                configs.append((label,b,c,
                                dict(policy='hybrid',target=target)))
                initial_work[label]=(a.size,calls)
    elif suite=='scheduling':
        for chunk in (1024,8192,65536):
            configs.append((f'exact_chunk={chunk}',residual,initial,dict(policy='hybrid',exact_chunk=chunk)))
        for fraction in (.015625,.0625,.25):
            configs.append((f'routing_fraction={fraction}',residual,initial,
                            dict(policy='hybrid',exact_fraction_threshold=fraction)))
        for pilot_cap in (4096,16384,65536):
            configs.append((f'pilot_cap={pilot_cap}',residual,initial,
                            dict(policy='hybrid',pilot_cap=pilot_cap)))
    results=[]
    for label,frame,known,configuration in configs:
        initial_slots,initial_verified=initial_work.get(label,(first.size,initial_calls))
        for seed in range(seeds):
            args=dict(target=.95,delta=.05,seed=5000+seed,truth_size=len(truth),return_pairs=True,
                      max_samples=2000000 if suite=='components' else None)
            args.update(configuration)
            result=progressive_audit(frame,known,**args)
            output=result.pop('output_pairs')
            # Separately computed complete output enables direct recall/precision checks.
            pos=np.searchsorted(truth,output)
            if len(output) and (np.any(pos>=len(truth)) or not np.array_equal(truth[pos],output)):
                raise AssertionError('Returned pair outside complete reference join')
            if len(output)>1 and np.any(output[1:]<=output[:-1]):raise AssertionError('Duplicate output')
            requested=Fraction(str(args['target']))
            result.update(method=label,seed=5000+seed,initial=len(known),target=args['target'],
                          initial_slots=initial_slots,initial_verified=initial_verified,
                          false_certificate=bool(result['certified'] and requested.denominator*len(output)<requested.numerator*len(truth)),
                          output_count=len(output),output_sha256=hashlib.sha256(output.tobytes()).hexdigest(),
                          configuration=configuration,
                          fraction=float(label.split(';')[0].split('=')[1]) if suite=='sensitivity' else .5)
            results.append(result)
    output={'metadata':metadata,'runs':results}
    destination=Path(out_dir)/(w['workload']+'.json');destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(output,indent=2)+'\n')
    return {'workload':w['workload'],'runs':len(results),'certified':sum(r['certified'] for r in results),
            'false_certificates':sum(r['false_certificate'] for r in results)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload-dir',type=Path,default=Path('data/workloads'))
    parser.add_argument('--out-dir',type=Path,default=Path('results/components'))
    parser.add_argument('--suite',choices=['components','sensitivity','scheduling'],default='components')
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    protocol=json.loads((args.workload_dir/'protocol.json').read_text())
    jobs=[w for w in protocol['workloads'] if w['suite']=='main' and (args.suite=='components' or w['p']==7)]
    args.out_dir.mkdir(parents=True,exist_ok=True)
    frozen={'suite':args.suite,'seeds':list(range(5000,5000+args.seeds)),
          'workload_protocol_sha256':hashlib.sha256((args.workload_dir/'protocol.json').read_bytes()).hexdigest(),
          'workers':args.workers,'prefix_fractions':[.25,.5,.75],'targets':[.9,.95,.99],
          'chunks':[1024,8192,65536],'routing_fractions':[.015625,.0625,.25],
          'pilot_caps':[4096,16384,65536],
          'max_revealed_slots':2000000 if args.suite=='components' else None,
          'source_sha256':{str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__).parent/'src').rglob('*.py')},
          'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'workloads':[w['workload'] for w in jobs]}
    previous=args.out_dir/'protocol.json'
    if args.resume and previous.exists() and json.loads(previous.read_text())!=frozen:
        raise ValueError('Resume configuration or source differs from the recorded protocol')
    previous.write_text(json.dumps(frozen,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(task,w,str(args.workload_dir),str(args.out_dir),args.seeds,args.suite)
                 for w in jobs if not(args.resume and (args.out_dir/(w['workload']+'.json')).exists())]
        for future in as_completed(futures):print(json.dumps(future.result()),flush=True)


if __name__=='__main__':main()
