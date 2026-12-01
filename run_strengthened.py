"""Frozen residual-join experiments with complete in-memory processing times."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from numba import njit
sys.path.insert(0,str(Path(__file__).parent/'src'))
from auditable_joins.residual import native_encode,native_partition,native_frame,native_join,evaluate_residual,evaluate_sorted,evaluate_missing
from auditable_joins.progressive import progressive_audit


@njit(cache=True)
def fnv1a64(ids):
    value=np.uint64(14695981039346656037)
    for pair in ids:
        pair=np.uint64(pair)
        for byte in range(8):
            value^=(pair>>np.uint64(8*byte))&np.uint64(255)
            value*=np.uint64(1099511628211)
    return value


def warmup():
    rec=native_encode([[1,2,3],[1,2,3],[1,2,4],[8,9]])
    initial,residual=native_partition(rec,5,10)
    pairs,_=native_join(initial)
    for policy in ('hybrid','interleave','random','exact'):
        progressive_audit(residual,pairs,policy=policy,target=1.,batch=2,exact_chunk=2)
    native_join(native_frame(rec,5,10));fnv1a64(pairs)
    full=native_frame(rec,5,10)
    if full.size:evaluate_missing(full,np.array([0],np.int64),pairs)


def run_one(w,args):
    warmup()
    input_path=args.workload_dir/w['input']
    if hashlib.sha256(input_path.read_bytes()).hexdigest()!=w['input_sha256']:
        raise ValueError('Workload input checksum mismatch')
    with input_path.open() as stream:
        rows=[list(map(int,line.split())) for line in stream]
    gc.collect()
    started=time.perf_counter()
    rec=native_encode(rows)
    encode_seconds=time.perf_counter()-started
    phase=time.perf_counter()
    positional=args.method!='no-position'
    if args.method=='full-exact':
        target=1.
        frame=native_frame(rec,w['p'],w['q'],positional=True)
        frame_seconds=time.perf_counter()-phase
        phase=time.perf_counter();output,verified=native_join(frame)
        initial_seconds=0.;completion_seconds=time.perf_counter()-phase
        initial_count=0;initial_slots=0;residual_size=frame.size
        result={'certified':True,'lower':1.,'upper':len(output),'repaired':len(output),
                'samples':0,'exact_slots':frame.size,'revealed':frame.size,'verified':verified,
                'policy':'full-exact','route':'exact','history':[],'segments':0}
    else:
        first,frame=native_partition(rec,w['p'],w['q'],fraction=args.fraction,positional=positional)
        frame_seconds=time.perf_counter()-phase
        phase=time.perf_counter();initial,initial_verified=native_join(first,sort=False)
        initial_seconds=time.perf_counter()-phase
        initial_count=len(initial);initial_slots=first.size;residual_size=frame.size
        policy={'asj':'hybrid','residual-random':'random','partition-exact':'exact',
                'no-position':'hybrid','interleave':'interleave'}[args.method]
        target=1. if args.method=='partition-exact' else args.target
        cap=(20000000 if w['suite']=='scale' else 2000000) if policy=='random' else None
        phase=time.perf_counter()
        result=progressive_audit(frame,initial,target=target,delta=.05,seed=4000+args.rep,
                  policy=policy,batch=512,exact_chunk=args.exact_chunk,
                  exact_fraction_threshold=args.routing_fraction,max_samples=cap,
                  return_pairs=True)
        output=result.pop('output_pairs')
        completion_seconds=time.perf_counter()-phase
        result['initial_verified']=initial_verified
    total_seconds=time.perf_counter()-started
    peak_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
    # Validation and checksums are outside the measured processing interval.
    if len(output)>1 and np.any(output[1:]<=output[:-1]):
        raise AssertionError('Output is not sorted and distinct')
    # Independent Python-set decisions at evenly spaced output positions.
    checked_positions=np.unique(np.linspace(0,len(output)-1,min(1024,len(output)),dtype=np.int64)) if len(output) else []
    for position in checked_positions:
        left,right=divmod(int(output[position]),len(rows))
        if not 0<=left<right<len(rows):raise AssertionError('Invalid original record identifiers')
        a,b=set(rows[left]),set(rows[right])
        if (w['p']+w['q'])*len(a & b)<w['p']*(len(a)+len(b)):
            raise AssertionError('Output pair fails independent integer predicate')
    checksum=int(fnv1a64(output))
    record=dict(w,method=args.method,rep=args.rep,fraction=args.fraction,target=args.target,
                execution_target=target,
                routing_fraction=args.routing_fraction,exact_chunk=args.exact_chunk,
                encode_seconds=encode_seconds,frame_seconds=frame_seconds,
                initial_seconds=initial_seconds,completion_seconds=completion_seconds,
                total_seconds=total_seconds,output_count=len(output),fnv1a64_le=checksum,
                output_sha256=hashlib.sha256(output.tobytes()).hexdigest(),
                initial=initial_count,initial_slots=initial_slots,residual_slots=residual_size,
                peak_rss_bytes=peak_bytes,independent_output_checks=len(checked_positions),result=result)
    filename=w['workload']+f'_r{args.rep}.json'
    directory=args.out_dir/args.method;directory.mkdir(parents=True,exist_ok=True)
    (directory/filename).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('workload','method','rep','total_seconds','output_count')}
                      |{'certified':result['certified'],'route':result['route']}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload-dir',type=Path,default=Path('data/workloads'))
    parser.add_argument('--out-dir',type=Path,default=Path('results/strengthened'))
    parser.add_argument('--method',choices=['asj','residual-random','partition-exact','full-exact','no-position','interleave'],default='asj')
    parser.add_argument('--methods',nargs='+',default=['asj','partition-exact','full-exact'])
    parser.add_argument('--suite',nargs='+',choices=['main','scale','distinct'])
    parser.add_argument('--one');parser.add_argument('--rep',type=int,default=0)
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--fraction',type=float,default=.5)
    parser.add_argument('--target',type=float,default=.95)
    parser.add_argument('--exact-chunk',type=int,default=8192)
    parser.add_argument('--routing-fraction',type=float,default=.0625)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--timeout',type=float,default=1800)
    args=parser.parse_args()
    protocol=json.loads((args.workload_dir/'protocol.json').read_text())
    jobs=[w for w in protocol['workloads'] if not args.suite or w['suite'] in args.suite]
    if args.one:
        run_one(next(w for w in jobs if w['workload']==args.one),args);return
    schedule=[(w,method,rep) for w in jobs for method in args.methods for rep in range(args.repetitions)]
    np.random.default_rng(4082026).shuffle(schedule)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    frozen={'workload_protocol_sha256':hashlib.sha256((args.workload_dir/'protocol.json').read_bytes()).hexdigest(),
            'methods':args.methods,'repetitions':args.repetitions,'target':args.target,'delta':.05,
            'prefix_fraction':args.fraction,'routing_fraction':args.routing_fraction,
            'random_batch':512,'initial_exact_chunk':args.exact_chunk,'max_exact_chunk':1048576,
            'pilot_multiplier':8,'pilot_cap':65536,
            'source_sha256':{str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__).parent/'src').rglob('*.py')},
            'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'python':sys.version,'numpy':np.__version__}
    previous=args.out_dir/'protocol.json'
    if args.resume and previous.exists() and json.loads(previous.read_text())!=frozen:
        raise ValueError('Resume configuration or source differs from the recorded protocol')
    (args.out_dir/'protocol.json').write_text(json.dumps(frozen,indent=2)+'\n')
    for w,method,rep in schedule:
        destination=args.out_dir/method/(w['workload']+f'_r{rep}.json')
        if args.resume and destination.exists():continue
        command=[sys.executable,__file__,'--one',w['workload'],'--method',method,'--rep',str(rep),
                 '--workload-dir',str(args.workload_dir),'--out-dir',str(args.out_dir),
                 '--fraction',str(args.fraction),'--target',str(args.target),
                 '--exact-chunk',str(args.exact_chunk),'--routing-fraction',str(args.routing_fraction)]
        try:
            subprocess.run(command,check=True,timeout=args.timeout)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_text(json.dumps(dict(w,method=method,rep=rep,status='failed',error=str(error)),indent=2)+'\n')
            print(json.dumps({'workload':w['workload'],'method':method,'rep':rep,'error':str(error)}),flush=True)


if __name__=='__main__':main()
