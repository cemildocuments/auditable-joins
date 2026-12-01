"""Compare deterministic v2 measurements, excluding runtime and memory.

Plain and gzip-compressed JSON references are supported. By default the full
reference matrix is required. --allow-subset also supports deliberate partial
reproduction while explicitly reporting every omitted reference record.
"""
import argparse
import gzip
import json
import math
from pathlib import Path

TOP_FIELDS=('workload','method','rep','dataset','n','p','q','input_sha256',
            'sample_seed','distinct','suite','fraction','target','routing_fraction',
            'exact_chunk','output_count','fnv1a64_le','output_sha256','initial',
            'initial_slots','residual_slots','independent_output_checks')
RESULT_FIELDS=('certified','upper','repaired','samples','exact_slots','revealed',
               'verified','policy','route','segments')
OPTIONAL_RESULT_FIELDS=('frame_size','random_positives','necessary_zero_draws',
                        'initial_verified','disjoint','inference_updates')
METADATA_FIELDS=('workload','dataset','n','p','q','input_sha256','sample_seed',
                 'truth','truth_fnv1a64','truth_sha256','initial','full_slots',
                 'initial_slots','residual_slots','unfiltered_residual_slots','unfiltered_full_slots',
                 'full_verified','initial_verified','token_count')
COMPONENT_FIELDS=('method','seed','initial','initial_slots','target','fraction','configuration','false_certificate',
                  'output_count','output_sha256')
HISTORY_FIELDS=('revealed','random','exact','found','upper')


def read_json(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def canonical_file(path,root):
    value=str(path.relative_to(root))
    return value[:-3] if value.endswith('.json.gz') else value


def index_folder(root,kind):
    records={};files=set();skipped=[];errors=[];failed=[]
    if not root.is_dir():return records,files,skipped,[f'Directory does not exist: {root}'],failed
    paths=sorted(set(root.rglob('*.json'))|set(root.rglob('*.json.gz')))
    for path in paths:
        relative=canonical_file(path,root)
        try:document=read_json(path)
        except (OSError,ValueError) as error:
            errors.append(f'{relative}: cannot read JSON: {error}');continue
        matches=[]
        if kind=='strengthened' and isinstance(document,dict) and all(k in document for k in ('workload','method','rep')):
            key=(str(document['workload']),str(document['method']),int(document['rep']))
            matches=[(key,document)]
            if document.get('status')=='failed' or not isinstance(document.get('result'),dict):
                failed.append({'key':list(key),'file':relative,'status':document.get('status','missing result')})
        elif kind=='components' and isinstance(document,dict) and isinstance(document.get('metadata'),dict) and isinstance(document.get('runs'),list):
            metadata=document['metadata']
            if 'workload' not in metadata:
                errors.append(f'{relative}: component metadata has no workload');continue
            for run in document['runs']:
                if not isinstance(run,dict) or not all(k in run for k in ('method','seed')):
                    errors.append(f'{relative}: component run has no method/seed');continue
                key=(str(metadata['workload']),str(run['method']),int(run['seed']))
                matches.append((key,{'metadata':metadata,'run':run}))
        if not matches:
            skipped.append(relative);continue
        files.add(relative)
        for key,record in matches:
            if key in records:errors.append(f'{relative}: duplicate logical record {key}')
            else:records[key]=record
    return records,files,skipped,errors,failed


def compare_field(reference,reproduced,field,label,errors,optional=False,floating=False):
    if field not in reference or field not in reproduced:
        if optional and field not in reference and field not in reproduced:return
        missing='reference' if field not in reference else 'reproduced'
        errors.append(f'{label}: {field} absent from {missing} record');return
    before,after=reference[field],reproduced[field]
    if floating and before is not None and after is not None:
        try:equal=math.isclose(float(before),float(after),rel_tol=1e-12,abs_tol=1e-12)
        except (TypeError,ValueError):equal=False
    else:equal=before==after
    if not equal:errors.append(f'{label}: {field}: reference={before!r}, reproduced={after!r}')


def compare_result(reference,reproduced,label,errors):
    for field in RESULT_FIELDS:compare_field(reference,reproduced,field,label,errors)
    for field in OPTIONAL_RESULT_FIELDS:compare_field(reference,reproduced,field,label,errors,optional=True)
    compare_field(reference,reproduced,'lower',label,errors,floating=True)
    if 'history' in reference or 'history' in reproduced:
        a=reference.get('history',[]);b=reproduced.get('history',[])
        if len(a)!=len(b):errors.append(f'{label}: history length {len(a)} != {len(b)}')
        for step,(old,new) in enumerate(zip(a,b)):
            for field in HISTORY_FIELDS:compare_field(old,new,field,f'{label} history[{step}]',errors)
            compare_field(old,new,'lower',f'{label} history[{step}]',errors,floating=True)


def compare_strengthened(reference,reproduced,label,errors):
    for field in TOP_FIELDS:compare_field(reference,reproduced,field,label,errors)
    compare_result(reference.get('result',{}),reproduced.get('result',{}),label+' result',errors)
    # Ground-truth recall may be added after timing; raw timed records need
    # not carry that extra field. Output count and hashes are always checked.
    old=reference.get('result',{}).get('true_recall')
    new=reproduced.get('result',{}).get('true_recall')
    if old is not None and new is not None:
        compare_field({'x':old},{'x':new},'x',label+' true_recall',errors,floating=True)


def compare_components(reference,reproduced,label,errors):
    for field in METADATA_FIELDS:
        compare_field(reference['metadata'],reproduced['metadata'],field,label+' metadata',errors)
    for field in COMPONENT_FIELDS:compare_field(reference['run'],reproduced['run'],field,label,errors)
    compare_result(reference['run'],reproduced['run'],label,errors)
    compare_field(reference['run'],reproduced['run'],'true_recall',label,errors,floating=True)


def verify(reference_root,reproduced_root,kind='strengthened',allow_subset=False):
    reference,reference_files,reference_skipped,reference_errors,reference_failed=index_folder(reference_root,kind)
    reproduced,reproduced_files,reproduced_skipped,reproduced_errors,reproduced_failed=index_folder(reproduced_root,kind)
    errors=['Reference: '+e for e in reference_errors]+['Reproduced: '+e for e in reproduced_errors]
    missing=sorted(reference.keys()-reproduced.keys());extra=sorted(reproduced.keys()-reference.keys())
    matched=sorted(reference.keys()&reproduced.keys())
    compare=compare_strengthened if kind=='strengthened' else compare_components
    for key in matched:compare(reference[key],reproduced[key],' | '.join(map(str,key)),errors)
    report={'kind':kind,'allow_subset':allow_subset,'reference_records':len(reference),
            'reproduced_records':len(reproduced),'records_compared':len(matched),
            'missing_records':[list(k) for k in missing],'extra_records':[list(k) for k in extra],
            'missing_files':sorted(reference_files-reproduced_files),
            'extra_files':sorted(reproduced_files-reference_files),
            'reference_failed_records':reference_failed,'reproduced_failed_records':reproduced_failed,
            'skipped_reference_json_files':reference_skipped,'skipped_reproduced_json_files':reproduced_skipped,
            'differences':errors,'float_tolerance':{'relative':1e-12,'absolute':1e-12},
            'excluded_measurements':['elapsed times','CPU times','memory','environment metadata']}
    report['passed']=bool(matched) and not(errors or extra or reference_failed or reproduced_failed or (missing and not allow_subset))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('results/strengthened'))
    parser.add_argument('--reproduced',type=Path,default=Path('results/reproduced_strengthened'))
    parser.add_argument('--kind',choices=['strengthened','components'],default='strengthened')
    parser.add_argument('--allow-subset',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=verify(args.reference,args.reproduced,args.kind,args.allow_subset)
    text=json.dumps(report,indent=2)+'\n';print(text,end='')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text)
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':main()
