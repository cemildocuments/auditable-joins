"""Replay a valid restart-and-alpha-spending bound on observed ASJ histories.

This compares evidence reuse on an identical, already observed trajectory.
It does not simulate a restarted scheduler, estimate extra observations after
the recorded stopping point, or measure restarted-system runtime.
"""
import argparse
from fractions import Fraction
import gzip
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).parent/'src'))
from auditable_joins.hybrid_inference import HybridEvidence


def read_json(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def epoch_alpha(delta,index):
    """Index zero is the first used uniform epoch; unused epochs spend zero."""
    if index<0:raise ValueError('Negative epoch index')
    return Fraction(str(delta))/((index+1)*(index+2))


def meets_target(found,total,target):
    ratio=Fraction(str(target))
    return ratio.denominator*found>=ratio.numerator*total


def lower_bound(F,S,U):
    return (F+S)/(F+U) if F+U else 1.


def replay_run(source,delta=.05,atom_weight=.5,include_trajectory=False):
    """Source is a normalized ASJ run with fixed initial and residual sizes."""
    if not 0<delta<1:raise ValueError('Invalid error probability')
    F=int(source['initial']);N=int(source['frame_size']);truth=int(source['truth'])
    target=source.get('target',.95)
    if F<0 or N<0 or truth<F or not 0<target<=1:raise ValueError('Invalid source counts or target')
    U=N;S=T=R=D=0;epochs=0;evidence=None;epoch_base_s=0
    restart_first=0 if meets_target(F,F+U,target) else None
    asj_first=restart_first
    restart_false=bool(restart_first is not None and not meets_target(F,truth,target))
    asj_false=restart_false
    trajectory=[]
    for row in source['history']:
        t,r,d,s=(int(row[k]) for k in ('revealed','random','exact','found'))
        dt,dr,dd,ds=t-T,r-R,d-D,s-S
        if t!=r+d or not 0<dt<=N-T or min(dr,dd,ds)<0 or dr+dd!=dt or ds>dt:
            raise ValueError('Inconsistent recorded observation counts')
        if dr and dd:raise ValueError('Mixed action row does not identify random successes')
        if F+s>truth:raise ValueError('Observed verified outputs exceed exact truth')
        if dr:
            if evidence is None:
                alpha=epoch_alpha(delta,epochs)
                evidence=HybridEvidence(N-T,float(alpha),atom_weight)
                epoch_base_s=S;epochs+=1
            evidence.reveal_random(dr,ds)
            U=min(U,epoch_base_s+evidence.upper())
        else:
            # Preserve the preceding global bound, but never feed arbitrary
            # exact reveals into a uniform-only epoch's likelihood.
            evidence=None
        T,R,D,S=t,r,d,s
        U=max(S,min(U,S+N-T))
        restart_certified=meets_target(F+S,F+U,target)
        asj_certified=meets_target(F+S,F+int(row['upper']),target)
        actual_meets=meets_target(F+S,truth,target)
        if restart_certified and restart_first is None:restart_first=T
        if asj_certified and asj_first is None:asj_first=T
        restart_false|=restart_certified and not actual_meets
        asj_false|=asj_certified and not actual_meets
        if include_trajectory:
            trajectory.append({'revealed':T,'random':R,'exact':D,'found':S,
                'restart_upper':U,'restart_lower':lower_bound(F,S,U),
                'asj_upper':int(row['upper']),'asj_lower':lower_bound(F,S,int(row['upper'])),
                'epochs_used':epochs,'restart_certified':bool(restart_certified)})
    if T!=int(source.get('revealed',T)) or R!=int(source.get('samples',R)) or D!=int(source.get('exact_slots',D)):
        raise ValueError('Final counts disagree with recorded history')
    asj_upper=int(source['upper'])
    if source['history'] and asj_upper!=int(source['history'][-1]['upper']):
        raise ValueError('Final ASJ upper bound differs from history')
    result={k:source[k] for k in ('workload','kind','target','initial','frame_size','truth')}
    for key in ('seed','rep'):
        if key in source:result[key]=source[key]
    result.update(revealed=T,random_draws=R,exact_slots=D,mixed_trajectory=bool(R and D),
        epochs_used=epochs,allocated_error=float(Fraction(str(delta))*epochs/(epochs+1)),
        asj_certified_by_stop=asj_first is not None,restart_certified_by_asj_stop=restart_first is not None,
        first_asj_certificate_revealed=asj_first,first_restart_certificate_revealed=restart_first,
        final_asj_upper=asj_upper,final_restart_upper=U,
        final_asj_lower=lower_bound(F,S,asj_upper),final_restart_lower=lower_bound(F,S,U),
        asj_false_certificate_path=bool(asj_false),restart_false_certificate_path=bool(restart_false),
        final_true_recall=(F+S)/truth if truth else 1.)
    if include_trajectory:result['trajectory']=trajectory
    return result


def load_sources(reference,kind,truth_path=None):
    if not reference.is_dir():raise ValueError(f'Reference directory does not exist: {reference}')
    truth_counts={}
    if kind=='timing':
        if truth_path is None:raise ValueError('--truth is required for timing histories')
        truth_counts=read_json(truth_path)['external_truth_counts']
    sources=[];skipped=[];seen=set()
    for path in sorted(set(reference.rglob('*.json'))|set(reference.rglob('*.json.gz'))):
        doc=read_json(path)
        if kind=='components' and isinstance(doc,dict) and isinstance(doc.get('metadata'),dict) and isinstance(doc.get('runs'),list):
            metadata=doc['metadata'];workload=metadata['workload']
            for run in doc['runs']:
                if run.get('method')!='ASJ':continue
                key=(workload,run['seed'])
                if key in seen:raise ValueError(f'Duplicate ASJ source: {key}')
                seen.add(key)
                sources.append(dict(run,workload=workload,kind=kind,truth=int(metadata['truth'])))
        elif kind=='timing' and isinstance(doc,dict) and doc.get('method')=='asj' and isinstance(doc.get('result'),dict):
            workload=doc['workload'];key=(workload,doc['rep'])
            if key in seen:raise ValueError(f'Duplicate ASJ source: {key}')
            seen.add(key)
            truth=truth_counts[workload]
            if isinstance(truth,dict):truth=truth.get('truth',truth.get('count',truth.get('result_count')))
            sources.append(dict(doc['result'],workload=workload,kind=kind,rep=doc['rep'],
                initial=int(doc['initial']),target=doc['target'],truth=int(truth)))
        else:skipped.append(str(path.relative_to(reference)))
    if not sources:raise ValueError('No ASJ histories found')
    return sources,skipped


def summarize(runs):
    if not runs:return {'runs':0}
    used=[r['first_restart_certificate_revealed'] for r in runs if r['restart_certified_by_asj_stop']]
    return {'runs':len(runs),
        'asj_certified_by_stop':sum(r['asj_certified_by_stop'] for r in runs),
        'restart_certified_by_asj_stop':sum(r['restart_certified_by_asj_stop'] for r in runs),
        'asj_only_certified':sum(r['asj_certified_by_stop'] and not r['restart_certified_by_asj_stop'] for r in runs),
        'restart_only_certified':sum(r['restart_certified_by_asj_stop'] and not r['asj_certified_by_stop'] for r in runs),
        'asj_false_certificate_paths':sum(r['asj_false_certificate_path'] for r in runs),
        'restart_false_certificate_paths':sum(r['restart_false_certificate_path'] for r in runs),
        'median_final_asj_lower':statistics.median(r['final_asj_lower'] for r in runs),
        'median_final_restart_lower':statistics.median(r['final_restart_lower'] for r in runs),
        'median_first_restart_certificate_revealed_when_certified':statistics.median(used) if used else None,
        'max_epochs_used':max(r['epochs_used'] for r in runs),
        'max_allocated_error':max(r['allocated_error'] for r in runs)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('results/components'))
    parser.add_argument('--kind',choices=['components','timing'],default='components')
    parser.add_argument('--truth',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--include-trajectories',action='store_true')
    args=parser.parse_args()
    sources,skipped=load_sources(args.reference,args.kind,args.truth)
    results=[replay_run(source,include_trajectory=args.include_trajectories) for source in sources]
    report={'protocol':{'kind':args.kind,'delta':.05,'atom_weight':.5,
            'epoch_error':'delta/((j+1)*(j+2)), j=0 for the first used random epoch',
            'epoch_reset':'First random batch after one or more exact observations starts the next epoch.',
            'comparison':'Bounds on the identical recorded ASJ trajectory, through its recorded stopping point.',
            'interpretation':'Certification counts on observed trajectories; no restarted-system runtime or additional-draw estimate is inferred.'},
        'all':summarize(results),'mixed_only':summarize([r for r in results if r['mixed_trajectory']]),
        'multiple_random_epochs':summarize([r for r in results if r['epochs_used']>=2]),
        'skipped_json_files':skipped,'runs':results}
    output=args.output or Path(f'results/restart_replay_{args.kind}.json')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('all','mixed_only','multiple_random_epochs')},indent=2))


if __name__=='__main__':main()
