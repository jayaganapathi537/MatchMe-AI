"""ML-5 FairFace-only pseudo-label acquisition/preparation. No training API.

Original continuous scores are retained. Only the image column is read from
source Parquets; protected demographic columns are never inputs or targets.
All individual records and images belong in ignored data/ and reports/ paths.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
from time import perf_counter

import numpy as np
import pandas as pd

SOURCE_REPO='HuggingFaceM4/FairFace'
SOURCE_CONFIG='1.25'
SOURCE_SPLIT='train'
SOURCE_REVISION='54d573cdb8b5af490ba8da9da2799628f6e5c496'
POLICY='crop_stable_v2'
REQUIRED=['source_repo','source_config','source_split','parquet_file','row','image_sha256','mst_r5','r5_member_sd']


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def quantiles(values):
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
    return {'valid':len(values),'min':float(np.min(values)) if len(values) else None,
        'max':float(np.max(values)) if len(values) else None,
        **{f'p{percent}':float(np.percentile(values,percent)) if len(values) else None for percent in (1,5,25,50,75,95,99)},
        'mean':float(np.mean(values)) if len(values) else None}


def inspect_metadata(path):
    import pyarrow.parquet as pq
    table=pq.read_table(path)
    if not set(REQUIRED).issubset(table.column_names):raise ValueError('Required pseudo-label schema missing.')
    frame=table.select(REQUIRED).to_pandas()
    scores=pd.to_numeric(frame['mst_r5'],errors='coerce').to_numpy(dtype=float)
    sd=pd.to_numeric(frame['r5_member_sd'],errors='coerce').to_numpy(dtype=float)
    finite=np.isfinite(scores)
    rounded=np.floor(scores[finite]+.5).astype(int)
    clipped=np.clip(rounded,1,10)
    histogram,edges=np.histogram(scores[finite],bins=np.arange(0,12.5,.5))
    report={'actual_rows':len(table),'expected_rows':90134,'schema':{field.name:str(field.type) for field in table.schema},
        'missing_values':{name:table[name].null_count for name in table.column_names},
        'metadata_sha256':sha256_file(path),'continuous_score':quantiles(scores),
        'nonfinite_scores':int((~finite).sum()),'below_mst_1':int(np.sum(scores<1)), 'above_mst_10':int(np.sum(scores>10)),
        'rounded_half_up_without_clipping':dict(sorted(Counter(map(int,rounded)).items())),
        'rounded_clipped_for_summary_only':{str(label):int(np.sum(clipped==label)) for label in range(1,11)},
        'continuous_half_step_histogram':[{'left':float(edges[i]),'right':float(edges[i+1]),'records':int(count)} for i,count in enumerate(histogram)],
        'teacher_disagreement':quantiles(sd),'negative_or_nonfinite_sd':int(np.sum((~np.isfinite(sd))|(sd<0))),
        'duplicate_image_hash_records':int(frame['image_sha256'].duplicated().sum()),
        'duplicate_source_references':int(frame.duplicated(['parquet_file','row']).sum()),
        'parquet_reference_counts':{str(key):int(value) for key,value in frame['parquet_file'].value_counts().items()},
        'declared_train_referencing_validation_shards':int((frame['source_split'].eq('train')&frame['parquet_file'].str.startswith('1.25/validation-')).sum()),
        'scope_policy':'Trust pinned Parquet file split, not the inconsistent source_split string; validation-shard references are excluded from this training-only acquisition.',
        'rounding_policy':'Derived class=floor(mst_r5+0.5), not bankers rounding. Raw scores are never changed. Clipping applies only to derived sampling/summary bins; finite out-of-range raw scores are retained and flagged, never silently corrected.',
        'teacher_disagreement_by_rounded_class':{str(label):quantiles(sd[finite][clipped==label]) for label in range(1,11)},
        'source_references':frame[['source_repo','source_config','source_split']].drop_duplicates().to_dict('records'),
        'identity_note':'No verified person IDs. Image/source-row identity is not human identity.',
        'label_note':'Teacher pseudo-labels, not human ground truth; disagreement is not calibrated confidence.'}
    return frame,report


def select_representative(frame,limit=10000,seed=42):
    if type(limit) is not int or not 1<=limit<=10000:raise ValueError('Acquisition cap is 1..10000 images.')
    if not set(REQUIRED).issubset(frame.columns):raise ValueError('Missing metadata columns.')
    data=frame[REQUIRED].copy()
    scores=pd.to_numeric(data['mst_r5'],errors='coerce')
    sd=pd.to_numeric(data['r5_member_sd'],errors='coerce')
    row_index=pd.to_numeric(data['row'],errors='coerce')
    expected=(data['source_repo'].eq(SOURCE_REPO)&data['source_config'].astype(str).eq(SOURCE_CONFIG)&data['source_split'].eq(SOURCE_SPLIT))
    safe=data['parquet_file'].map(lambda value:isinstance(value,str) and PurePosixPath(value).parts[:1]==(SOURCE_CONFIG,) and PurePosixPath(value).name.startswith('train-') and '..' not in PurePosixPath(value).parts and value.endswith('.parquet'))
    valid=np.isfinite(scores)&np.isfinite(sd)&sd.ge(0)&np.isfinite(row_index)&row_index.ge(0)&row_index.eq(np.floor(row_index))&data['image_sha256'].astype(str).str.fullmatch(r'[0-9a-fA-F]{64}')&expected&safe
    eligible=data[valid].copy();eligible['image_sha256']=eligible['image_sha256'].str.lower()
    conflicts=eligible.groupby('image_sha256')['mst_r5'].nunique()
    conflict_hashes=set(conflicts[conflicts>1].index)
    eligible=eligible[~eligible['image_sha256'].isin(conflict_hashes)]
    eligible=eligible.sort_values(['parquet_file','row']).drop_duplicates('image_sha256')
    eligible['mst_bin']=np.clip(np.floor(eligible['mst_r5'].astype(float)+.5),1,10).astype(int)
    eligible['score_outside_nominal_range']=~eligible['mst_r5'].astype(float).between(1,10)
    # Relative terciles within each MST bin; no single global disagreement cutoff.
    bins={};quality_counts={}
    for label,group in eligible.groupby('mst_bin'):
        lower,upper=np.quantile(group['r5_member_sd'].astype(float),[1/3,2/3])
        strata=[group[group['r5_member_sd']<=lower],group[(group['r5_member_sd']>lower)&(group['r5_member_sd']<=upper)],group[group['r5_member_sd']>upper]]
        queues=[]
        for index,stratum in enumerate(strata):
            values=stratum.to_dict('records')
            values.sort(key=lambda row:hashlib.sha256(f"{seed}/{row['image_sha256']}".encode()).hexdigest())
            for row in values:row['sd_stratum']=index
            queues.append(deque(values))
        balanced=[]
        while any(queues):
            for queue in queues:
                if queue:balanced.append(queue.popleft())
        bins[int(label)]=deque(balanced)
        quality_counts[str(label)]={'available':len(group),'sd_tercile_boundaries':[float(lower),float(upper)]}
    selected=[]
    while any(bins.values()) and len(selected)<limit:
        for label in sorted(bins):
            if bins[label] and len(selected)<limit:selected.append(bins[label].popleft())
    counts=Counter(int(r['mst_bin']) for r in selected)
    report={'input_records':len(frame),'invalid_records_excluded':int((~valid).sum()),'conflicting_hashes_excluded':len(conflict_hashes),
        'unique_eligible_records':len(eligible),'selected':len(selected),'seed':seed,'out_of_range_raw_scores_selected':sum(r['score_outside_nominal_range'] for r in selected),
        'by_bin':{str(label):{'available':quality_counts.get(str(label),{}).get('available',0),'selected':counts[label],
            'not_selected':quality_counts.get(str(label),{}).get('available',0)-counts[label]} for label in range(1,11)},
        'within_bin_disagreement':quality_counts,'note':'No resampling or duplicate oversampling. High-disagreement strata are retained; teacher spread is provisional, not confidence.'}
    return selected,report


def verify_image_bytes(content,expected):
    if not isinstance(content,bytes) or not content:raise ValueError('Missing source image bytes.')
    if hashlib.sha256(content).hexdigest()!=expected.lower():raise ValueError('Image SHA256 mismatch.')
    return True


def read_checkpoint(path):
    path=Path(path)
    if not path.exists():return {}
    raw=path.read_bytes();lines=raw.splitlines(keepends=True);rows={};offset=0
    for index,line in enumerate(lines):
        if not line.strip():offset+=len(line);continue
        try:row=json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):
            if index!=len(lines)-1 or line.endswith(b'\n'):
                raise ValueError('Corrupt completed checkpoint record; local review required.')
            # Preserve the incomplete tail before recovering an interrupted append.
            backup=path.with_name(path.name+'.incomplete_tail')
            if backup.exists():raise ValueError('Prior incomplete-tail recovery requires review.')
            backup.write_bytes(line)
            with path.open('r+b') as handle:handle.truncate(offset);handle.flush();os.fsync(handle.fileno())
            break
        rows[row['image_sha256']]=row;offset+=len(line)
    else:
        if raw and not raw.endswith(b'\n'):
            with path.open('ab') as handle:handle.write(b'\n');handle.flush();os.fsync(handle.fileno())
    return rows


def acquire_selected(rows,root,report_dir,phase):
    """One sequential image-column pass per shard per phase, not per image."""
    import pyarrow.parquet as pq
    root,report_dir=Path(root),Path(report_dir)
    checkpoint=root/'manifests/image_verification.jsonl';completed=read_checkpoint(checkpoint)
    pending=defaultdict(dict);duplicates=[]
    for row in rows:
        digest=row['image_sha256']
        old=completed.get(digest)
        if old:
            for key in REQUIRED:
                if old.get(key)!=row[key]:raise ValueError('Resume annotation changed.')
            if old['status']=='verified' and sha256_file(root/old['local_path'])!=digest:raise ValueError('Verified local image was changed.')
            continue
        index=int(row['row'])
        if index in pending[row['parquet_file']]:raise ValueError('Ambiguous selected source row.')
        pending[row['parquet_file']][index]=row
    processed=0;started=perf_counter();source_details=[]
    with checkpoint.open('a') as handle:
        def record(row,status,**extra):
            nonlocal processed
            entry={**row,'row':int(row['row']),'source_revision':SOURCE_REVISION,'status':status,**extra}
            handle.write(json.dumps(entry)+'\n');handle.flush();processed+=1
            if processed%50==0:os.fsync(handle.fileno())
            completed[row['image_sha256']]=entry
        for filename,wanted in sorted(pending.items()):
            cache=root/'cache'/filename
            if not cache.is_file():raise FileNotFoundError('Pinned source shard not cached.')
            parquet=pq.ParquetFile(cache);offset=0;seen=set()
            source_details.append({'parquet_file':filename,'rows':parquet.metadata.num_rows,'row_groups':parquet.metadata.num_row_groups})
            for batch in parquet.iter_batches(batch_size=128,columns=['image']):
                end=offset+batch.num_rows
                indices=[index for index in wanted if offset<=index<end]
                for index in indices:
                    row=wanted[index];seen.add(index)
                    item=batch.column(0)[index-offset].as_py()
                    content=item.get('bytes') if isinstance(item,dict) else None
                    try:verify_image_bytes(content,row['image_sha256'])
                    except ValueError as error:
                        record(row,'hash_mismatch' if content else 'missing_image_bytes',error=str(error));continue
                    digest=row['image_sha256'];extension='.png' if content.startswith(b'\x89PNG') else '.jpg' if content.startswith(b'\xff\xd8') else '.image';local=Path('images')/f'{digest}{extension}';target=root/local
                    if target.exists():
                        if sha256_file(target)!=digest:raise ValueError('Refusing to overwrite conflicting image.')
                    else:
                        temporary=target.with_suffix('.part');temporary.write_bytes(content);temporary.rename(target)
                    record(row,'verified',local_path=str(local),source_image_path=item.get('path'),image_bytes=len(content))
                offset=end
                if seen==set(wanted):break
            for index in wanted.keys()-seen:record(wanted[index],'source_row_out_of_range')
            print(f'{phase}: shard complete; verified/attempted records {len(completed)}; elapsed {perf_counter()-started:.1f}s',flush=True)
        handle.flush();os.fsync(handle.fileno())
    scan={'seconds':perf_counter()-started,'source_details':source_details,'new_records':processed}
    scan_path=report_dir/f'{phase}_source_scan.json'
    if scan_path.exists():
        first=json.loads(scan_path.read_text());first.setdefault('resume_sessions',[]).append(scan);scan=first
    scan_path.write_text(json.dumps(scan,indent=2)+'\n')
    return [completed[row['image_sha256']] for row in rows]


def extract_verified(rows,root,report_dir,phase):
    from src.academic_v2 import development_features
    from src.ml_schema import FEATURES
    root,report_dir=Path(root),Path(report_dir)
    checkpoint=root/'manifests/feature_extraction.jsonl';completed=read_checkpoint(checkpoint)
    eligible=[row for row in rows if row['status']=='verified']
    started=perf_counter();attempts=0
    with checkpoint.open('a') as handle:
        for index,row in enumerate(eligible):
            digest=row['image_sha256'];path=root/row['local_path']
            if digest in completed:
                if completed[digest]['mst_r5']!=row['mst_r5']:raise ValueError('Resume target score changed.')
                continue
            if sha256_file(path)!=digest:raise ValueError('Image integrity changed before extraction.')
            entry={**{key:row[key] for key in REQUIRED},'mst_bin':int(row['mst_bin']),'sd_stratum':int(row['sd_stratum']),'score_outside_nominal_range':bool(row['score_outside_nominal_range']),
                'image_path':str(path),'source_revision':SOURCE_REVISION,'quality_policy':POLICY,'normalization':'none',
                'feature_definition_version':'skin-patches-v1','target_kind':'continuous_teacher_pseudolabel_not_human_rating'}
            attempt_started=perf_counter()
            try:
                result=development_features(path,requested_policy=POLICY)
                features=result['policies'].get(POLICY)
                entry.update(success=features is not None,seconds=result['seconds'])
                if features is not None:
                    if list(features)!=FEATURES or not np.isfinite(list(features.values())).all():raise ValueError('Invalid feature schema.')
                    entry.update(features)
                else:entry['error']=result.get('failure') or result.get('policy_failures',{}).get(POLICY,'Preprocessing rejected image.')
            except Exception as error:entry.update(success=False,error=f'{type(error).__name__}: {error}',seconds=perf_counter()-attempt_started)
            handle.write(json.dumps(entry)+'\n');handle.flush();completed[digest]=entry;attempts+=1
            if attempts%50==0:
                os.fsync(handle.fileno());elapsed=perf_counter()-started
                print(f'{phase}: features {index+1}/{len(eligible)}, elapsed {elapsed:.1f}s, ETA {(len(eligible)-index-1)*elapsed/attempts:.1f}s',flush=True)
        handle.flush();os.fsync(handle.fileno())
    return [completed[row['image_sha256']] for row in eligible]


def phase_summary(acquisition,features):
    counts=Counter(row['status'] for row in acquisition)
    return {'selected':len(acquisition),'verification_status':dict(counts),'verified':counts['verified'],
        'features_attempted':len(features),'features_successful':sum(row['success'] for row in features),
        'feature_acceptance':sum(row['success'] for row in features)/len(features) if features else None,
        'processing_seconds_sum':sum(row.get('seconds',0) for row in features),
        'by_bin':{str(label):{'selected':sum(int(r['mst_bin'])==label for r in acquisition),
            'verified':sum(int(r['mst_bin'])==label and r['status']=='verified' for r in acquisition),
            'feature_successful':sum(int(r['mst_bin'])==label and r['success'] for r in features),
            'feature_rejected':sum(int(r['mst_bin'])==label and not r['success'] for r in features)} for label in range(1,11)},
        'feature_failures':dict(Counter(row.get('error') for row in features if not row['success']))}


def export_features(features,target):
    from src.ml_schema import FEATURES
    fields=REQUIRED+['mst_bin','sd_stratum','score_outside_nominal_range','image_path','source_revision','quality_policy','normalization','feature_definition_version','target_kind',*FEATURES]
    import csv
    with Path(target).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        writer.writerows(row for row in features if row['success'])


def prepare(root,report_dir,maximum=10000):
    root,report_dir=Path(root),Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    table=root/'metadata/fairface_r5.parquet'
    expected=next(item['lfs']['oid'] for item in json.load(open(root/'metadata/pseudolabels_tree.json')) if item.get('path')=='data/fairface_r5.parquet')
    if sha256_file(table)!=expected:raise ValueError('Pinned annotation integrity mismatch.')
    # Recheck each referenced pinned cache once, never once per image.
    source_tree={item['path']:item for item in json.load(open(root/'metadata/fairface_source_tree.json')) if item.get('type')=='file'}
    for filename,item in source_tree.items():
        if filename.startswith('1.25/train-'):
            cache=root/'cache'/filename
            if not cache.is_file() or cache.stat().st_size!=item['size'] or sha256_file(cache)!=item['lfs']['oid']:
                raise ValueError('Pinned source cache integrity mismatch.')
    frame,inventory=inspect_metadata(table)
    (report_dir/'metadata_summary.json').write_text(json.dumps(inventory,indent=2)+'\n')
    selected,selection=select_representative(frame,limit=maximum)
    (report_dir/'selection_summary.json').write_text(json.dumps(selection,indent=2)+'\n')
    plan=root/'manifests/selected_plan.json'
    if plan.exists() and json.loads(plan.read_text())!=selected:raise ValueError('Selection changed; use a new acquisition directory.')
    if not plan.exists():plan.write_text(json.dumps(selected,indent=2)+'\n')
    remaining_space=shutil.disk_usage(root).free
    if remaining_space<4*1024**3:raise RuntimeError('Disk reserve below 4 GiB; stop.')
    pilot=selected[:1000]
    acquired=acquire_selected(pilot,root,report_dir,'pilot')
    features=extract_verified(acquired,root,report_dir,'pilot')
    pilot_summary=phase_summary(acquired,features)
    (report_dir/'pilot_summary.json').write_text(json.dumps(pilot_summary,indent=2)+'\n')
    if pilot_summary['verified']!=len(pilot) or pilot_summary['features_successful']<min(500,len(pilot)):
        raise RuntimeError('Pilot integrity/feasibility gate failed; expansion not performed.')
    acquired=acquire_selected(selected,root,report_dir,'expansion')
    features=extract_verified(acquired,root,report_dir,'expansion')
    summary=phase_summary(acquired,features)
    summary.update(source_repo=SOURCE_REPO,source_config=SOURCE_CONFIG,source_split=SOURCE_SPLIT,
        source_revision=SOURCE_REVISION,metadata_revision=json.load(open(root/'metadata/pseudolabels_repository.json'))['sha'],
        disk_free_bytes=shutil.disk_usage(root).free,no_research_models_trained=True)
    (report_dir/'acquisition_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    export_features(features,root/'manifests/features.csv')
    prior=Path('reports/stw_pilot/full_face_manifest.csv')
    if prior.exists():
        overlap=prior_fairface_overlap(acquired,prior,root/'manifests/prior_experiment_overlap.jsonl')
        (report_dir/'leakage_risks.json').write_text(json.dumps(overlap,indent=2)+'\n')
    return summary




def prior_fairface_overlap(acquisition,prior_manifest,output_path):
    """Image provenance linkage only; never facial recognition/person matching.

    Basename links are explicitly candidate links because crops/re-encoding may
    differ and the cached image path omits the original directory.
    """
    import csv
    import re
    by_hash=defaultdict(list);by_filename=defaultdict(list)
    with open(prior_manifest,newline='') as handle:
        for row in csv.DictReader(handle):
            if row.get('source_dataset')!='FairFace':continue
            if row.get('sha256'):by_hash[row['sha256']].append(row)
            parts=PurePosixPath(row['original_image_id'].replace('\\','/')).parts
            split=next((part for part in reversed(parts[:-1]) if part in ('train','val','validation')),None)
            if split and PurePosixPath(parts[-1]).stem.isdigit():
                by_filename[(split,str(int(PurePosixPath(parts[-1]).stem)))].append(row)
    records=[]
    for item in acquisition:
        if item['status']!='verified':continue
        matches=by_hash.get(item['image_sha256'],[]);kind='exact_bytes' if matches else None
        value=item.get('source_image_path');stem=PurePosixPath(value).stem if isinstance(value,str) else ''
        if not matches and stem.isdigit():
            # The pinned source is its training split, but an image basename is
            # still weaker evidence than exact bytes; never assert a person ID.
            matches=by_filename.get(('train',str(int(stem))),[])
            if matches:kind='potential_original_filename'
        roles=sorted({row['split'] for row in matches})
        records.append({'image_sha256':item['image_sha256'],'link_kind':kind or 'no_exact_or_filename_link',
            'prior_roles':roles,'potential_previous_holdout_overlap':'test' in roles,
            'identity_independence':'unknown'})
    with Path(output_path).open('w') as handle:
        handle.write(''.join(json.dumps(row)+'\n' for row in records))
    return {'verified_images_checked':len(records),'exact_byte_overlap':sum(row['link_kind']=='exact_bytes' for row in records),
        'potential_original_filename_overlap':sum(row['link_kind']=='potential_original_filename' for row in records),
        'potential_previous_holdout_overlap':sum(row['potential_previous_holdout_overlap'] for row in records),
        'not_person_identity_matching':True,
        'limitation':'FairFace is a shared upstream collection. Different crops/encodings can evade byte hashes; basename links are candidates, not verified identities. Existing FairFace/STW benchmarks must not be treated as independent after training on overlapping source images.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='FairFace-only pseudo-label data preparation; never trains a model.')
    parser.add_argument('--root',type=Path,default=Path('data/fairface_pseudolabels'))
    parser.add_argument('--reports',type=Path,default=Path('reports/pseudolabel_acquisition'))
    parser.add_argument('--maximum',type=int,default=10000)
    args=parser.parse_args()
    result=prepare(args.root,args.reports,args.maximum)
    print({key:result[key] for key in ('selected','verified','features_successful','no_research_models_trained')})
