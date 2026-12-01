"""Validate and summarize seeded component, sensitivity, and calibration records."""
import argparse,gzip,json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.stats import beta


def read(path):
    with (gzip.open(path,'rt') if path.name.endswith('.gz') else open(path)) as stream:
        return json.load(stream)


def collection(path):
    output=[]
    for file in sorted(set(path.glob('*.json'))|set(path.glob('*.json.gz'))):
        value=read(file)
        if isinstance(value,dict) and isinstance(value.get('metadata'),dict) and isinstance(value.get('runs'),list):output.append(value)
    return output


def stats(runs):
    if not runs:return dict(runs=0,certified=0,false_certificates=0,median_revealed=None,
        median_random_draws=None,median_exact_slots=None,min_actual_recall=None,
        median_actual_recall=None,certified_min_actual_recall=None,
        median_initial_verified=None,median_total_verified=None,median_total_slot_visits=None)
    return dict(runs=len(runs),certified=sum(r['certified'] for r in runs),
                false_certificates=sum(r['false_certificate'] for r in runs),
                median_revealed=float(np.median([r['revealed'] for r in runs])),
                median_random_draws=float(np.median([r['samples'] for r in runs])),
                median_exact_slots=float(np.median([r['exact_slots'] for r in runs])),
                median_initial_verified=float(np.median([r['initial_verified'] for r in runs])),
                median_total_verified=float(np.median([r['initial_verified']+r['verified'] for r in runs])),
                median_total_slot_visits=float(np.median([r['initial_slots']+r['revealed'] for r in runs])),
                min_actual_recall=min(r['true_recall'] for r in runs),
                median_actual_recall=float(np.median([r['true_recall'] for r in runs])),
                certified_min_actual_recall=min((r['true_recall'] for r in runs if r['certified']),default=None))


def configurations(suite):
    if suite=='components':
        return {'ASJ':({'policy':'hybrid'},.5,.95),
            'Residual-random':({'policy':'random','max_samples':2000000},.5,.95),
            'No-positional-cropping':({'policy':'hybrid'},.5,.95),
            'No-subtraction':({'policy':'random','disjoint':False,'max_samples':2000000},.5,.95),
            'No-routing':({'policy':'interleave'},.5,.95)}
    if suite=='sensitivity':
        return {f'fraction={f};target={t}':({'policy':'hybrid','target':t},f,t)
            for f in (.25,.5,.75) for t in (.9,.95,.99)}
    return ({f'exact_chunk={n}':({'policy':'hybrid','exact_chunk':n},.5,.95) for n in (1024,8192,65536)}
        |{f'routing_fraction={f}':({'policy':'hybrid','exact_fraction_threshold':f},.5,.95) for f in (.015625,.0625,.25)}
        |{f'pilot_cap={n}':({'policy':'hybrid','pilot_cap':n},.5,.95) for n in (4096,16384,65536)})


def check_count_state(run,metadata,label,errors):
    F,S,U,N,T=map(int,(run['initial'],run['repaired'],run['upper'],run['frame_size'],run['revealed']))
    if not (0<=S<=T<=N and S<=U<=S+N-T):errors.append(label+': infeasible count bounds')
    lower=(F+S)/(F+U) if F+U else 1.
    if abs(lower-run['lower'])>1e-12:errors.append(label+': recall lower bound mismatch')
    target=Fraction(str(run['target']))
    certified=target.denominator*(F+S)>=target.numerator*(F+U)
    if bool(run['certified'])!=certified:errors.append(label+': certificate stopping mismatch')
    if F+S>metadata['truth']:errors.append(label+': output exceeds exact truth')
    previous={'revealed':0,'random':0,'exact':0,'found':0}
    for row in run.get('history',[]):
        if row['revealed']<=previous['revealed'] or row['revealed']!=row['random']+row['exact']:
            errors.append(label+': invalid observation trajectory')
        if any(row[k]<previous[k] for k in ('random','exact','found')) or row['found']-previous['found']>row['revealed']-previous['revealed']:
            errors.append(label+': nonmonotone observation trajectory')
        if not row['found']<=row['upper']<=row['found']+N-row['revealed']:
            errors.append(label+': infeasible trajectory bound')
        value=(F+row['found'])/(F+row['upper']) if F+row['upper'] else 1.
        if abs(value-row['lower'])>1e-12:errors.append(label+': trajectory lower bound mismatch')
        previous=row
    if (previous['revealed'],previous['random'],previous['exact'],previous['found'])!=(T,run['samples'],run['exact_slots'],S):
        errors.append(label+': final trajectory counts disagree')
    if run.get('history') and previous['upper']!=U:errors.append(label+': final trajectory upper bound disagrees')


def summarize(root,protocol_path,timing_path):
    protocol=read(protocol_path);timing=read(timing_path);truth=timing['external_truth_counts']
    truth_hash=timing.get('external_truth_fnv1a64',{})
    main={w['workload']:w for w in protocol['workloads'] if w['suite']=='main'}
    results={};errors=[]
    for suite,expected_seeds,expected_configs in [('components',10,5),('sensitivity',5,9),('scheduling',5,9)]:
        expected_methods=configurations(suite)
        values=collection(root/suite)
        expected={w for w,m in main.items() if suite=='components' or m['p']==7}
        observed=[v['metadata']['workload'] for v in values]
        if set(observed)!=expected or len(observed)!=len(expected):errors.append(f'{suite}: missing, duplicate, or extra workloads')
        grouped=defaultdict(list);allruns=[]
        for value in values:
            m=value['metadata'];w=m['workload'];runs=value['runs']
            if w not in main:errors.append(f'{suite}/{w}: undeclared workload');continue
            if any(m.get(k)!=main[w].get(k) for k in ('input_sha256','n','p','q')):errors.append(f'{suite}/{w}: input identity mismatch')
            if m['truth']!=truth.get(w):errors.append(f'{suite}/{w}: external exact count mismatch')
            if w in truth_hash and m['truth_fnv1a64']!=truth_hash[w]:errors.append(f'{suite}/{w}: external exact pair checksum mismatch')
            keys=[(r['method'],r['seed']) for r in runs]
            if len(keys)!=expected_seeds*expected_configs or len(set(keys))!=len(keys):errors.append(f'{suite}/{w}: missing or duplicate runs')
            methods={r['method'] for r in runs}
            if methods!=set(expected_methods):errors.append(f'{suite}/{w}: configuration names mismatch')
            for method in methods:
                if {r['seed'] for r in runs if r['method']==method}!=set(range(5000,5000+expected_seeds)):errors.append(f'{suite}/{w}/{method}: seed mismatch')
            for r in runs:
                label=f'{suite}/{w}/{r["method"]}/s{r["seed"]}'
                if r['method'] not in expected_methods:errors.append(label+': undeclared configuration');continue
                configuration,fraction,expected_target=expected_methods[r['method']]
                if r.get('configuration')!=configuration or r.get('fraction')!=fraction or r['target']!=expected_target or r.get('policy')!=configuration['policy']:
                    errors.append(label+': configuration/fraction/target fields disagree with declared name')
                if suite!='sensitivity' or fraction==.5:
                    expected_frame=m['unfiltered_residual_slots'] if r['method']=='No-positional-cropping' else (m['full_slots'] if r['method']=='No-subtraction' else m['residual_slots'])
                    if r['initial']!=m['initial'] or r['frame_size']!=expected_frame:errors.append(label+': initial/frame identity mismatch')
                    if r['initial_slots']!=m['initial_slots'] or r['initial_verified']!=m['initial_verified']:errors.append(label+': initial-pass work mismatch')
                if not 0<=r['initial_verified']<=r['initial_slots']:errors.append(label+': invalid initial-pass work counters')
                target=Fraction(str(r['target']))
                false=bool(r['certified'] and target.denominator*r['output_count']<target.numerator*m['truth'])
                if false!=r['false_certificate']:errors.append(f'{suite}/{w}: incorrect false-certificate indicator')
                if r['repaired']+r['initial']!=r['output_count'] or r['revealed']!=r['samples']+r['exact_slots']:errors.append(f'{suite}/{w}: count identity violation')
                if suite=='components' and r['revealed']>2000000:errors.append(f'{suite}/{w}: reveal cap exceeded')
                actual=r['output_count']/m['truth'] if m['truth'] else 1.
                if abs(actual-r['true_recall'])>1e-12:errors.append(f'{suite}/{w}: actual recall mismatch')
                check_count_state(r,m,label,errors)
                grouped[r['method']].append(r);allruns.append(r)
            if suite=='sensitivity':
                states=[]
                for fraction in (.25,.5,.75):
                    state={(r['initial'],r['frame_size'],r['initial_slots'],r['initial_verified']) for r in runs if r.get('fraction')==fraction}
                    if len(state)!=1:errors.append(f'{suite}/{w}: fraction-dependent frame is not deterministic across targets/seeds')
                    else:states.append(next(iter(state)))
                if len(states)==3 and any(a[0]>b[0] or a[1]<b[1] or a[2]>b[2] or a[3]>b[3] for a,b in zip(states,states[1:])):
                    errors.append(f'{suite}/{w}: prefix fraction violates initial/residual monotonicity')
        results[suite]={'overall':stats(allruns),'configurations':{k:stats(v) for k,v in sorted(grouped.items())}}
        if suite=='components':
            ratios=[];frame=[];paired=[]
            for v in values:
                m=v['metadata'];n=m['residual_slots']
                if m['full_slots']!=m['initial_slots']+n:errors.append(m['workload']+': frame partition identity')
                if n:ratios.append(m['full_slots']/n)
                frame.append({k:m[k] for k in ['workload','dataset','tau','full_slots','initial_slots','residual_slots','unfiltered_residual_slots','initial_recall','truth']})
                by={(r['method'],r['seed']):r for r in v['runs']}
                for seed in range(5000,5010):
                    a=by.get(('Residual-random',seed));b=by.get(('No-subtraction',seed))
                    if a is None or b is None:continue
                    paired.append(dict(workload=m['workload'],seed=seed,residual_certified=a['certified'],full_certified=b['certified'],residual_draws=a['samples'],full_draws=b['samples'],both_certified=a['certified'] and b['certified'],draw_ratio=b['samples']/a['samples'] if a['samples'] else None))
            both=[p for p in paired if p['both_certified'] and p['draw_ratio'] is not None]
            results[suite].update(frame_rows=frame,empty_residual_workloads=sum(r['residual_slots']==0 for r in frame),
                                 nonempty_frame_reduction_median=float(np.median(ratios)) if ratios else None,
                                 subtraction_pairs=paired,paired_both_certified=len(both),
                                 paired_median_draw_reduction=float(np.median([p['draw_ratio'] for p in both])) if both else None,
                                 residual_only_certified=sum(p['residual_certified'] and not p['full_certified'] for p in paired),
                                 full_only_certified=sum(p['full_certified'] and not p['residual_certified'] for p in paired))
    calibration_root=root/'hybrid_statistical'
    cells=[read(p) for p in sorted(set(calibration_root.glob('N*.json'))|set(calibration_root.glob('N*.json.gz')))]
    expected={(m,o) for m in [0,1,5,20,100] for o in ['shuffled','positives_first','positives_last']}
    if {(c['positive_count'],c['population_order']) for c in cells}!=expected or len(cells)!=15:errors.append('Calibration cells incomplete or duplicated')
    for c in cells:
        if c['population']!=1000:errors.append('Calibration population mismatch')
        expected_cell=[0,1,5,20,100].index(c['positive_count'])*3+['shuffled','positives_first','positives_last'].index(c['population_order']) if (c['positive_count'],c['population_order']) in expected else None
        if c.get('cell')!=expected_cell:errors.append('Calibration cell ordering mismatch')
        if c['hybrid_two_sided']['paths']!=5000 or c['naive_uniform_two_sided']['paths']!=5000:errors.append('Calibration path count mismatch')
        if any(c['production_upper_subset'][key]['paths']!=200 for key in ('hybrid','naive_uniform')):errors.append('Production replay subset count mismatch')
        for event in [c['hybrid_two_sided'],c['naive_uniform_two_sided'],*c['production_upper_subset'].values()]:
            k,n=event['events'],event['paths']
            if not 0<=k<=n or n<1:errors.append('Calibration event count invalid');continue
            upper=1. if k==n else float(beta.ppf(.95,k+1,n-k))
            if abs(event['rate']-k/n)>1e-12 or abs(event['one_sided_95pct_ucl']-upper)>1e-12:errors.append('Calibration rate or binomial limit mismatch')
        if any(v>=5e-8 for v in c['max_production_log_evalue_absolute_error'].values()):errors.append('Calibration production evidence agreement failed')
        archive=calibration_root/c['path_file']
        if not archive.is_file():errors.append('Missing calibration per-path archive: '+c['path_file'])
        else:
            with np.load(archive,allow_pickle=False) as paths:
                events=paths['events'];upper_events=paths['validation_upper_events']
                if events.shape!=(5000,2) or upper_events.shape!=(200,2):errors.append('Calibration per-path dimensions mismatch')
                else:
                    if any(int(events[:,i].sum())!=c[key]['events'] for i,key in enumerate(('hybrid_two_sided','naive_uniform_two_sided'))):errors.append('Calibration JSON events differ from per-path records')
                    if any(int(upper_events[:,i].sum())!=c['production_upper_subset'][key]['events'] for i,key in enumerate(('hybrid','naive_uniform'))):errors.append('Calibration replay events differ from per-path records')
                if expected_cell is not None:
                    seeds=np.random.SeedSequence([20261201,expected_cell]).generate_state(5000,dtype=np.uint32)
                    if not np.array_equal(paths['seeds'],seeds):errors.append('Calibration seed assignment mismatch')
    results['calibration']={'cells':cells,'paths':sum(c['hybrid_two_sided']['paths'] for c in cells),
          'hybrid_events':sum(c['hybrid_two_sided']['events'] for c in cells),
          'invalid_uniform_events':sum(c['naive_uniform_two_sided']['events'] for c in cells),
          'max_hybrid_rate':max((c['hybrid_two_sided']['rate'] for c in cells),default=None),
          'max_hybrid_cell_ucl':max((c['hybrid_two_sided']['one_sided_95pct_ucl'] for c in cells),default=None),
          'max_production_log_evalue_error':max((c['max_production_log_evalue_absolute_error']['hybrid'] for c in cells),default=None)}
    results['validation_errors']=sorted(set(errors))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--workload-protocol',type=Path,default=Path('data/workloads/protocol.json'))
    parser.add_argument('--timing-summary',type=Path,default=Path('results/numerical_summary.json'))
    parser.add_argument('--output',type=Path,default=Path('results/control_summary.json'))
    args=parser.parse_args();value=summarize(args.results,args.workload_protocol,args.timing_summary)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:value[k]['overall'] for k in ['components','sensitivity','scheduling']}|{'validation_errors':value['validation_errors']},indent=2))
    if value['validation_errors']:raise SystemExit(1)


if __name__=='__main__':main()
