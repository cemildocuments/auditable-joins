"""Numerical summaries and cross-implementation validation of recorded runs."""
import argparse
from collections import Counter,defaultdict
import gzip
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

PLANS=('portfolio','prefix','palloc','full','partition')
METHODS=('asj','partition-exact','full-exact')


def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:return json.load(stream)


def records(root):
    for path in sorted(Path(root).rglob('*')):
        if path.is_file() and (path.name.endswith('.json') or path.name.endswith('.json.gz')):
            value=read(path)
            if isinstance(value,dict) and 'workload' in value and 'rep' in value:
                yield dict(value,_record_file=str(path.relative_to(root)))


def expected_matrix(method_root,fast_root,workload_protocol=None):
    method_root=Path(method_root);fast_root=Path(fast_root)
    paired_protocol={};manifest={}
    candidates=[method_root/'protocol.json',method_root.parent/'protocol.json',
                fast_root/'protocol.json',fast_root.parent/'protocol.json',
                Path(__file__).parent/'data/workloads/protocol.json']
    if workload_protocol:
        if not Path(workload_protocol).is_file():raise ValueError('Explicit workload manifest does not exist')
        candidates.insert(0,Path(workload_protocol))
    for path in candidates:
        if not path.is_file():continue
        document=read(path)
        if not isinstance(document,dict):continue
        if 'selection' in document and not paired_protocol:paired_protocol=document
        for workload in document.get('workloads',[]):
            if isinstance(workload,dict) and 'workload' in workload:
                name=workload['workload']
                if name in manifest and any(manifest[name].get(k)!=workload.get(k) for k in ('input_sha256','n','p','q')):
                    raise ValueError('Conflicting workload manifests: '+name)
                manifest[name]=workload
    names=set(paired_protocol.get('selection',{})) or set(manifest)
    return names,manifest,paired_protocol


def check_repetitions(values,expected,label,issues):
    counts=Counter(r.get('rep') for r in values)
    missing=sorted(set(expected)-set(counts))
    extra=sorted((x for x in set(counts)-set(expected)),key=str)
    duplicate=sorted((x for x,n in counts.items() if n>1),key=str)
    if missing:issues.append(f'Missing records: {label}, reps={missing}')
    if extra:issues.append(f'Unexpected records: {label}, reps={extra}')
    if duplicate:issues.append(f'Duplicate records: {label}, reps={duplicate}')
    return not(missing or extra or duplicate)


def positive_times(values,label,issues):
    valid=True
    for record in values:
        try:okay=bool(np.isfinite(record['total_seconds']) and record['total_seconds']>0)
        except (KeyError,TypeError):okay=False
        if not okay:issues.append('Invalid elapsed measurement: '+label);valid=False
    return valid


def summarize(method_root,fast_root,paired_fast_root=None,workload_protocol=None):
    methods=defaultdict(list);fast=defaultdict(list);paired=defaultdict(list)
    all_methods=defaultdict(list);all_fast=defaultdict(list);all_paired=defaultdict(list)
    truth={};truth_hash={};issues=[];failed=[]
    expected,manifest,paired_protocol=expected_matrix(method_root,fast_root,workload_protocol)
    repetitions=int(paired_protocol.get('repetitions',3))
    def identity(record):
        w=record['workload']
        if w in manifest:
            for key in ('input_sha256','n','p','q'):
                if record.get(key)!=manifest[w].get(key):issues.append(f'Input identity disagreement: {w}/{key}')
    for record in records(fast_root):
        w=record['workload']
        identity(record)
        all_fast[(w,record.get('contract'),record.get('plan'))].append(record)
        if record.get('status')!='complete':
            failed.append(record)
            if record.get('status') not in ('failed','timeout'):issues.append('Invalid external result status: '+w)
            continue
        count=record['result_count']
        if w in truth and truth[w]!=count:issues.append(f'External exact count disagreement: {w}')
        truth[w]=count
        retained=record.get('retained_output')
        if record.get('contract')=='retained-sorted' and (not retained or retained.get('count')!=count or not retained.get('sorted')):
            issues.append('Invalid retained output contract: '+w)
        if retained:
            h=int(retained['fnv1a64_le'])
            if w in truth_hash and truth_hash[w]!=h:issues.append(f'External sorted-pair disagreement: {w}')
            truth_hash[w]=h
        fast[(w,record['contract'],record['plan'])].append(record)
    if paired_fast_root:
        for record in records(paired_fast_root):
            w=record['workload']
            identity(record);all_paired[w].append(record)
            selected=paired_protocol.get('selection',{}).get(w,{}).get('plan')
            if selected and record.get('plan')!=selected:issues.append('Paired native plan differs from frozen selection: '+w)
            if record.get('contract')!='retained-sorted':issues.append('Paired native contract mismatch: '+w)
            if record.get('status')!='complete':
                failed.append(record)
                if record.get('status') not in ('failed','timeout'):issues.append('Invalid paired result status: '+w)
                continue
            retained=record.get('retained_output',{})
            if retained.get('count')!=record.get('result_count') or not retained.get('sorted') or 'fnv1a64_le' not in retained:
                issues.append('Invalid paired retained output contract: '+w);continue
            if record['result_count']!=truth.get(w) or int(retained['fnv1a64_le'])!=truth_hash.get(w):
                issues.append(f'Paired external result disagreement: {w}/r{record["rep"]}')
            paired[w].append(record)
    metadata={}
    for record in records(method_root):
        w=record['workload'];m=record['method'];identity(record)
        all_methods[(w,m)].append(record)
        if record.get('status','complete')!='complete' or not isinstance(record.get('result'),dict):
            failed.append(record)
            if record.get('status') not in ('failed','timeout'):issues.append('Invalid operator result status: '+w+'/'+m)
            continue
        if m=='asj':metadata.setdefault(w,record)
        methods[(w,m)].append(record)
        if record.get('independent_output_checks')!=min(1024,record['output_count']):
            issues.append(f'Independent output-check count missing or inconsistent: {w}/{m}/r{record["rep"]}')
        if w not in truth:issues.append(f'No external truth for {w}');continue
        if record['output_count']>truth[w]:issues.append(f'Output larger than exact truth: {w}/{m}')
        if m in ('full-exact','partition-exact'):
            if record['output_count']!=truth[w] or int(record['fnv1a64_le'])!=truth_hash.get(w):
                issues.append(f'Matched exact result disagreement: {w}/{m}/r{record["rep"]}')
        elif record['output_count']==truth[w] and int(record['fnv1a64_le'])!=truth_hash.get(w):
            issues.append(f'Complete-size approximate output disagrees with exact pairs: {w}/{m}/r{record["rep"]}')
    if not expected:
        issues.append('No frozen workload manifest/selection: complete matrix cannot be established')
        expected=set(truth)|{w for w,m in all_methods}
    observed={w for w,contract,plan in all_fast}|{w for w,m in all_methods}|set(all_paired)
    for w in sorted(observed-expected):issues.append('Unexpected workload record: '+w)
    for w,method in all_methods:
        if method not in METHODS:issues.append('Unexpected primary timing method: '+w+'/'+method)
    for w,contract,plan in all_fast:
        if contract not in ('retained-sorted','streaming') or plan not in PLANS:
            issues.append(f'Unexpected native configuration: {w}/{contract}/{plan}')
    eligible_fast=set();eligible_methods=set();eligible_paired=set()
    ineligible_plans=[];unavailable_methods=[];unavailable_paired=[]
    for w in sorted(expected):
        for plan in PLANS:
            key=(w,'retained-sorted',plan);values=all_fast[key]
            complete=check_repetitions(values,range(3),f'{w}/retained-sorted/{plan}',issues)
            complete=complete and all(r.get('status')=='complete' for r in values)
            if complete and positive_times(values,f'{w}/{plan}',issues):eligible_fast.add(key)
            else:ineligible_plans.append({'workload':w,'plan':plan,'statuses':[r.get('status') for r in values]})
        for method in METHODS:
            key=(w,method);values=all_methods[key]
            complete=check_repetitions(values,range(repetitions),f'{w}/{method}',issues)
            complete=complete and len(methods[key])==repetitions
            if complete and positive_times(methods[key],f'{w}/{method}',issues):eligible_methods.add(key)
            else:unavailable_methods.append({'workload':w,'method':method,'statuses':[r.get('status','complete') for r in values]})
        if paired_fast_root:
            values=all_paired[w]
            complete=check_repetitions(values,range(repetitions),f'{w}/paired-native',issues)
            complete=complete and len(paired[w])==repetitions
            if complete and positive_times(paired[w],f'{w}/paired-native',issues):eligible_paired.add(w)
            else:unavailable_paired.append({'workload':w,'statuses':[r.get('status') for r in values]})
    # Optional streaming measurements are eligible only when all three
    # repetitions completed. They do not define the required primary matrix.
    for key,values in all_fast.items():
        if key[1]=='streaming' and Counter(r.get('rep') for r in values)==Counter([0,1,2]) and all(r.get('status')=='complete' for r in values):
            if positive_times(values,str(key),issues):eligible_fast.add(key)
    rows=[]
    for w,meta in metadata.items():
        if (w,'asj') not in eligible_methods or w not in truth:continue
        asj=methods[(w,'asj')]
        meta=asj[0]
        for record in asj[1:]:
            for key in ('initial','initial_slots','residual_slots','input_sha256','target','fraction'):
                if record.get(key)!=meta.get(key):issues.append('ASJ deterministic setup differs across repetitions: '+w+'/'+key)
        med=float(np.median([r['total_seconds'] for r in asj]))
        plans={plan:float(np.median([r['total_seconds'] for r in values]))
               for (name,contract,plan),values in fast.items()
               if name==w and contract=='retained-sorted' and (name,contract,plan) in eligible_fast}
        streaming={plan:float(np.median([r['total_seconds'] for r in values]))
               for (name,contract,plan),values in fast.items()
               if name==w and contract=='streaming' and (name,contract,plan) in eligible_fast}
        if not plans:
            issues.append('No three-success native selection plan for '+w);continue
        best=min(plans,key=lambda name:(plans[name],name))
        recs=[r['output_count']/truth[w] if truth[w] else 1. for r in asj]
        failures=[r for r in asj if r['result']['certified'] and
                  Fraction(str(r['target'])).denominator*r['output_count']<Fraction(str(r['target'])).numerator*truth[w]]
        exact={m:float(np.median([r['total_seconds'] for r in values]))
               for (name,m),values in methods.items() if name==w and m!='asj' and (name,m) in eligible_methods}
        row={k:meta[k] for k in ('workload','dataset','n','p','q','tau','suite','input_sha256')}
        row.update(truth=truth[w],initial=meta['initial'],initial_slots=meta['initial_slots'],
                   residual_slots=meta['residual_slots'],asj_seconds=med,
                   asj_range=[min(r['total_seconds'] for r in asj),max(r['total_seconds'] for r in asj)],
                   exact_plan_seconds=plans,streaming_plan_seconds=streaming,
                   best_exact_plan=best,best_exact_seconds=plans[best],speedup_best=plans[best]/med,
                   best_exact_peak_rss_bytes=max(r['peak_rss_bytes'] for r in fast[(w,'retained-sorted',best)]),
                   matched_exact_seconds=exact,
                   median_actual_recall=float(np.median(recs)),min_actual_recall=min(recs),
                   certified=sum(r['result']['certified'] for r in asj),repetitions=len(asj),
                   false_certificates=len(failures),
                   initial_bound_stops=sum(r['result']['revealed']==0 for r in asj),
                   census_stops=sum(r['result']['revealed']==r['residual_slots'] and r['residual_slots']>0 for r in asj),
                   peak_rss_bytes=max(r['peak_rss_bytes'] for r in asj),
                   independent_output_checks_range=[min(r.get('independent_output_checks',0) for r in asj),
                                                    max(r.get('independent_output_checks',0) for r in asj)],
                   median_random_draws=float(np.median([r['result']['samples'] for r in asj])),
                   median_exact_slots=float(np.median([r['result']['exact_slots'] for r in asj])),
                   component_seconds={key:float(np.median([r[key] for r in asj])) for key in
                         ('encode_seconds','frame_seconds','initial_seconds','completion_seconds')})
        all_fast_times=[r['total_seconds'] for (name,contract,plan),values in fast.items()
                  if name==w and contract=='retained-sorted' and (name,contract,plan) in eligible_fast for r in values]
        row['nonoverlapping_win']=max(r['total_seconds'] for r in asj)<min(all_fast_times)
        if paired_fast_root:row['paired_status']='complete' if w in eligible_paired else 'unavailable'
        if w in eligible_paired:
            selected_plans={r['plan'] for r in paired[w]}
            if len(selected_plans)!=1:issues.append('Paired selection changed: '+w)
            selected_times=[r['total_seconds'] for r in paired[w]]
            row.update(selected_exact_plan=paired[w][0]['plan'],
                       selected_exact_seconds=float(np.median(selected_times)),
                       selected_exact_range=[min(selected_times),max(selected_times)],
                       speedup_selected=float(np.median(selected_times))/med,
                       selected_nonoverlapping_win=max(r['total_seconds'] for r in asj)<min(selected_times),
                       selected_exact_peak_rss_bytes=max(r['peak_rss_bytes'] for r in paired[w]),
                       selected_repetitions=len(paired[w]))
        rows.append(row)
    priority={'main':0,'scale':1,'distinct':2}
    rows.sort(key=lambda r:(priority[r['suite']],r['dataset'],r['n'],r['p']))
    unique=[];seen={};duplicates=[]
    for r in rows:
        key=(r['input_sha256'],Fraction(r['p'],r['q']))
        if key in seen:
            duplicates.append(r['workload']);previous=seen[key]
            if r['truth']!=previous['truth'] or truth_hash.get(r['workload'])!=truth_hash.get(previous['workload']):
                issues.append('Identical-input controls disagree in exact output: '+r['workload'])
            previous_runs={a['rep']:a for a in methods[(previous['workload'],'asj')]}
            for current in methods[(r['workload'],'asj')]:
                old=previous_runs.get(current['rep'])
                if old and (current['output_count'],current['fnv1a64_le'])!=(old['output_count'],old['fnv1a64_le']):
                    issues.append('Identical-input controls disagree in seeded ASJ output: '+r['workload'])
        else:unique.append(r);seen[key]=r
    def aggregate(items):
        if not items:return {}
        result={'conditions':len(items),'wins_best_exact':sum(r['speedup_best']>1 for r in items),
                'nonoverlapping_wins':sum(r['nonoverlapping_win'] for r in items),
                'geometric_mean_speedup_best':float(np.exp(np.mean(np.log([r['speedup_best'] for r in items])))),
                'median_speedup_best':float(np.median([r['speedup_best'] for r in items])),
                'min_speedup_best':min(r['speedup_best'] for r in items),'max_speedup_best':max(r['speedup_best'] for r in items),
                'wins_matched_partition':sum(r['asj_seconds']<r['matched_exact_seconds'].get('partition-exact',-1) for r in items),
                'wins_matched_full':sum(r['asj_seconds']<r['matched_exact_seconds'].get('full-exact',-1) for r in items),
                'matched_partition_conditions':sum('partition-exact' in r['matched_exact_seconds'] for r in items),
                'matched_full_conditions':sum('full-exact' in r['matched_exact_seconds'] for r in items),
                'certified_runs':sum(r['certified'] for r in items),'runs':sum(r['repetitions'] for r in items),
                'false_certificates':sum(r['false_certificates'] for r in items),
                'max_peak_rss_bytes':max(r['peak_rss_bytes'] for r in items)}
        pairs=[r for r in items if 'speedup_selected' in r]
        if pairs:
            result.update(paired_conditions=len(pairs),wins_selected_exact=sum(r['speedup_selected']>1 for r in pairs),
                          nonoverlapping_paired_wins=sum(r['selected_nonoverlapping_win'] for r in pairs),
                          geometric_mean_speedup_selected=float(np.exp(np.mean(np.log([r['speedup_selected'] for r in pairs])))),
                          median_speedup_selected=float(np.median([r['speedup_selected'] for r in pairs])),
                          min_speedup_selected=min(r['speedup_selected'] for r in pairs),
                          max_speedup_selected=max(r['speedup_selected'] for r in pairs))
        return result
    matrix={'expected_workloads':len(expected),'method_repetitions':repetitions,'native_selection_repetitions':3,
            'native_selection_plans':list(PLANS),
            'expected_method_records':len(expected)*len(METHODS)*repetitions,
            'observed_method_records':sum(len(v) for (w,m),v in all_methods.items() if w in expected and m in METHODS),
            'expected_native_selection_records':len(expected)*len(PLANS)*3,
            'observed_native_selection_records':sum(len(v) for (w,c,p),v in all_fast.items() if w in expected and c=='retained-sorted' and p in PLANS),
            'expected_paired_native_records':len(expected)*repetitions if paired_fast_root else 0,
            'observed_paired_native_records':sum(len(v) for w,v in all_paired.items() if w in expected),
            'expected_unique_inputs_and_thresholds':len({(manifest[w]['input_sha256'],Fraction(manifest[w]['p'],manifest[w]['q'])) for w in expected if w in manifest}) if all(w in manifest for w in expected) else None,
            'complete_asj_workloads':sum((w,'asj') in eligible_methods for w in expected),
            'complete_paired_native_workloads':len(eligible_paired),
            'ineligible_native_plans':ineligible_plans,'unavailable_method_groups':unavailable_methods,
            'unavailable_paired_native_groups':unavailable_paired}
    return {'rows':rows,'configured':aggregate(rows),'unique':aggregate(unique),'record_matrix':matrix,
            'analysis_status':'invalid_records' if issues else ('recorded_failures_present' if failed else 'complete'),
            'main':aggregate([r for r in rows if r['suite']=='main']),
            'scale':aggregate([r for r in rows if r['suite']=='scale']),
            'distinct':aggregate([r for r in rows if r['suite']=='distinct']),
            'duplicate_controls':duplicates,'validation_errors':sorted(set(issues)),
            'failed_runs':failed,'external_truth_counts':truth,'external_truth_fnv1a64':truth_hash}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method-results',default='results/paired_study/methods')
    parser.add_argument('--fast-results',default='results/fast')
    parser.add_argument('--paired-fast-results',default='results/paired_study/fast')
    parser.add_argument('--workload-protocol',help='Optional explicit frozen workload manifest')
    parser.add_argument('--output',default='results/numerical_summary.json')
    args=parser.parse_args()
    result=summarize(args.method_results,args.fast_results,args.paired_fast_results,args.workload_protocol)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('configured','unique','main','scale','validation_errors')},indent=2))
    if result['validation_errors']:raise SystemExit(1)


if __name__=='__main__':main()
