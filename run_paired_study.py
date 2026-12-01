"""Interleave ASJ, matched exact controls, and a separately selected FAST plan.

FAST plans are chosen from the independent five-configuration timing phase.
Selection cost is not charged to the external comparator.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
PLANS=['portfolio','prefix','palloc','full','partition']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_record(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:return json.load(stream)


def check_identity(record,workload,rep=None,plan=None,method=None):
    for key in ('workload','input_sha256','n','p','q'):
        if record.get(key)!=workload[key]:raise ValueError(f'Record identity mismatch: {workload["workload"]}/{key}')
    if rep is not None and record.get('rep')!=rep:raise ValueError('Repetition identity mismatch')
    if plan is not None and (record.get('plan')!=plan or record.get('contract')!='retained-sorted'):
        raise ValueError('Native plan or output contract mismatch')
    if method is not None and record.get('method')!=method:raise ValueError('Method identity mismatch')


def select_plans(workloads,reference):
    selected={}
    for w in workloads:
        medians={};source_hashes={};statuses={};exact_outputs=set()
        for plan in PLANS:
            directory=reference/'retained-sorted'/plan
            paths=sorted(set(directory.glob(w['workload']+'_r*.json'))|set(directory.glob(w['workload']+'_r*.json.gz')))
            records=[read_record(p) for p in paths]
            if len(records)!=3 or Counter(r.get('rep') for r in records)!=Counter([0,1,2]):
                raise ValueError('Require three recorded independent selection runs: '+w['workload']+'/'+plan)
            for record in records:
                check_identity(record,w,plan=plan)
                if record.get('status') not in ('complete','failed','timeout'):
                    raise ValueError('Unrecognized or incorrect native selection outcome')
                if record['status']=='complete':
                    retained=record.get('retained_output',{})
                    if retained.get('count')!=record.get('result_count') or not retained.get('sorted'):
                        raise ValueError('Invalid retained-sorted selection output')
                    if not math.isfinite(record['total_seconds']) or record['total_seconds']<=0:
                        raise ValueError('Invalid selection processing time')
                    exact_outputs.add((record['result_count'],int(retained['fnv1a64_le'])))
            statuses[plan]=[r.get('status') for r in records]
            medians[plan]=(float(np.median([r['total_seconds'] for r in records]))
                           if all(r.get('status')=='complete' for r in records) else None)
            source_hashes[plan]={p.name:digest(p) for p in paths}
        if len(exact_outputs)!=1:raise ValueError('Native selection outputs disagree: '+w['workload'])
        completed=[name for name in PLANS if medians[name] is not None]
        if not completed:raise ValueError('No consistently completed exact plan: '+w['workload'])
        plan=min(completed,key=lambda name:(medians[name],name))
        selected[w['workload']]={'plan':plan,'selection_medians':medians,
                                'selection_statuses':statuses,'reference_sha256':source_hashes}
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workload-dir',type=Path,default=Path('data/workloads'))
    parser.add_argument('--fast-reference',type=Path,default=Path('results/fast'))
    parser.add_argument('--fast-binary',type=Path,required=True)
    parser.add_argument('--fast-helper',type=Path,default=ROOT/'third_party/fast/run_paired_fast.py')
    parser.add_argument('--out-dir',type=Path,default=Path('results/paired_study'))
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--suite',nargs='+',choices=['main','scale','distinct'])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--timeout',type=float,default=1800)
    args=parser.parse_args()
    if args.repetitions<1 or args.timeout<=0:parser.error('Repetitions and timeout must be positive')
    if not args.fast_helper.is_file():parser.error('Native helper is missing; supply --fast-helper or install third_party/fast')
    if not args.fast_binary.is_file():parser.error('Native binary is missing')
    protocol=json.loads((args.workload_dir/'protocol.json').read_text())
    workloads=[w for w in protocol['workloads'] if not args.suite or w['suite'] in args.suite]
    if not workloads or len({w['workload'] for w in workloads})!=len(workloads):
        raise ValueError('Expected nonempty, uniquely named workload matrix')
    selected=select_plans(workloads,args.fast_reference)
    frozen={'workload_protocol_sha256':digest(args.workload_dir/'protocol.json'),
            'selection':selected,'selection_plans':PLANS,'selection_repetitions':3,
            'repetitions':args.repetitions,'schedule_seed':63017,'timeout_seconds':args.timeout,
            'methods':['asj','partition-exact','full-exact','fast-selected'],
            'target':.95,'delta':.05,'prefix_fraction':.5,
            'random_batch':512,'pilot_multiplier':8,'pilot_cap':65536,
            'routing_fraction':.0625,'initial_exact_chunk':8192,'max_exact_chunk':1048576,
            'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'src').rglob('*.py')},
            'driver_sha256':digest(__file__),'operator_driver_sha256':digest(ROOT/'run_strengthened.py'),
            'native_helper_sha256':digest(args.fast_helper),'native_binary_sha256':digest(args.fast_binary),
            'native_support_sha256':{name:digest(args.fast_helper.parent/name)
                for name in ('run_baselines.py','FAST-retained-output.patch')},
            'python':sys.version,'numpy':np.__version__}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    old=args.out_dir/'protocol.json'
    if args.resume and not old.exists() and any(args.out_dir.rglob('*_r*.json*')):
        raise ValueError('Cannot resume existing measurements without their frozen protocol')
    if args.resume and old.exists() and json.loads(old.read_text())!=frozen:
        raise ValueError('Resume configuration or source differs from the recorded paired protocol')
    old.write_text(json.dumps(frozen,indent=2)+'\n')
    jobs=[(w,method,rep) for w in workloads for method in frozen['methods'] for rep in range(args.repetitions)]
    np.random.default_rng(frozen['schedule_seed']).shuffle(jobs)
    for w,method,rep in jobs:
        if method=='fast-selected':
            destination=args.out_dir/'fast'/(w['workload']+f'_r{rep}.json')
            command=[sys.executable,str(args.fast_helper),'--workload-dir',str(args.workload_dir),
                     '--workload',w['workload'],'--rep',str(rep),'--plan',selected[w['workload']]['plan'],
                     '--binary',str(args.fast_binary),'--out-dir',str(args.out_dir/'fast'),
                     '--reference-dir',str(args.fast_reference),'--timeout',str(args.timeout)]
        else:
            destination=args.out_dir/'methods'/method/(w['workload']+f'_r{rep}.json')
            command=[sys.executable,str(ROOT/'run_strengthened.py'),'--one',w['workload'],
                     '--method',method,'--rep',str(rep),'--workload-dir',str(args.workload_dir),
                     '--out-dir',str(args.out_dir/'methods'),'--fraction','0.5','--target','0.95',
                     '--exact-chunk','8192','--routing-fraction','0.0625']
        if args.resume and destination.exists():
            record=read_record(destination)
            check_identity(record,w,rep=rep,plan=selected[w['workload']]['plan'] if method=='fast-selected' else None,
                           method=method if method!='fast-selected' else None)
            continue
        # A failed fresh attempt must never leave an earlier successful file
        # masquerading as the result of this new invocation.
        destination.unlink(missing_ok=True)
        try:
            # Native helper enforces and reaps its own child deadline.
            subprocess.run(command,check=True,timeout=None if method=='fast-selected' else args.timeout)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            if not destination.exists():
                destination.parent.mkdir(parents=True,exist_ok=True)
                failure=dict(w,method=method,rep=rep,status='failed',error=str(error))
                if method=='fast-selected':failure.update(plan=selected[w['workload']]['plan'],contract='retained-sorted')
                destination.write_text(json.dumps(failure,indent=2)+'\n')
            print(json.dumps({'workload':w['workload'],'method':method,'rep':rep,'error':str(error)}),flush=True)


if __name__=='__main__':main()
