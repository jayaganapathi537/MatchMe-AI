"""ML-2B local metadata audit and permission-gated feasibility pilot.

No training, model saving or full-dataset feature extraction. Unapproved exports
are inventoried by metadata/byte hashes only, never decoded by the pilot.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from src.stw_adapter import map_crops, assign_partitions, audit_manifest, read_rows
from src.ml_schema import FEATURES, PREPROCESSING_VERSION

STAGES = ('readability', 'resolution', 'quality', 'face', 'skin', 'features')


def permission_allowed(source, permissions):
    """Require documented local-export applicability, not just a public URL."""
    entry = permissions.get(source, {})
    return (entry.get('academic_training_evaluation_permitted') is True
            and entry.get('local_export_provenance_verified') is True
            and all(isinstance(entry.get(key), str) and entry[key].strip()
                    for key in ('licence', 'evidence', 'local_export_evidence', 'reviewed_on')))


def select_pilot(rows, permissions, per_class=30, seed=42):
    if type(per_class) is not int or not 1 <= per_class <= 30:
        raise ValueError('Pilot cap must be between 1 and 30 per class.')
    selected=[]
    def order(row):
        return hashlib.sha256(f"{seed}/{row['source_dataset']}/{row['original_image_id']}".encode()).hexdigest()
    for label in range(1,11):
        groups=defaultdict(lambda:defaultdict(list))
        for row in rows:
            if (row['mst']==label and row['crop_variant']=='full_face' and row['split'] in ('train','val')
                    and permission_allowed(row['source_dataset'],permissions)):
                groups[row['source_dataset']][row['person_id']].append(row)
        queues={}
        for source,people in groups.items():
            # One representative per supplied individual per round, deterministic.
            people_queues=[deque(sorted(items,key=order)) for _,items in sorted(people.items(), key=lambda item:min(order(row) for row in item[1]))]
            queue=[]
            while any(people_queues):
                for items in people_queues:
                    if items:queue.append(items.popleft())
            queues[source]=deque(queue)
        added=0
        while any(queues.values()) and added<per_class:
            for source in sorted(queues):
                if queues[source] and added<per_class:
                    selected.append(queues[source].popleft());added+=1
    return selected


def evaluate_sample(row, permissions):
    """Same gate order and functions as batch_features.process_image(method='none').

    Persist only status/count/timing, never landmarks or feature values. Lazy
    imports keep a blocked pilot from initializing MediaPipe.
    """
    record={key:row[key] for key in ('image_path','mst','source_dataset','person_id')}
    record.update({stage:None for stage in STAGES})
    record.update(status='permission_blocked', failure='', valid_skin_pixels=None, seconds=0.)
    if row['crop_variant']!='full_face' or not permission_allowed(row['source_dataset'],permissions):return record
    start=perf_counter()
    try:
        image=cv2.imread(row['image_path'],cv2.IMREAD_COLOR)
        record['readability']=image is not None
        if image is None:record['status']='unreadable';return record
        height,width=image.shape[:2]
        record.update(width=width,height=height,resolution=width>=200 and height>=200)
        from src.quality import check_quality
        quality=check_quality(image)
        record['quality']=bool(quality['passed'])
        if not quality['passed']:
            record.update(status='quality_rejected',failure='; '.join(quality['issues']));return record
        from src.face import get_landmarks
        from src.normalize import normalize_image
        from src.skin import extract_skin_pixels
        from src.features import compute_features
        points,error=get_landmarks(image)
        if error:record.update(face=False,status='face_rejected',failure=error);return record
        record['face']=True
        processed=normalize_image(image,method='none')
        pixels,error=extract_skin_pixels(processed,points)
        if error:record.update(skin=False,status='skin_rejected',failure=error);return record
        record.update(skin=True,valid_skin_pixels=len(pixels))
        features=compute_features(pixels)
        record['features']=list(features)==FEATURES and bool(np.isfinite(list(features.values())).all())
        record['status']='accepted' if record['features'] else 'feature_schema_rejected'
        return record
    except Exception as error:
        record.update(status='processing_error',failure=f'{type(error).__name__}: {error}')
        return record
    finally:record['seconds']=perf_counter()-start


def summarize_acceptance(records, sources):
    rows=[]
    for source in ['ALL',*sorted(sources)]:
        for label in range(1,11):
            group=[r for r in records if r['mst']==label and (source=='ALL' or r['source_dataset']==source)]
            result={'source':source,'mst':label,'selected':len(group),
                    'accepted':sum(r['status']=='accepted' for r in group),
                    'processing_errors':sum(r['status']=='processing_error' for r in group),
                    'mean_seconds':sum(r['seconds'] for r in group)/len(group) if group else None}
            for stage in STAGES:
                evaluated=[r for r in group if r[stage] is not None]
                result[f'{stage}_evaluated']=len(evaluated)
                result[f'{stage}_successes']=sum(r[stage] is True for r in evaluated)
                result[f'{stage}_rate']=result[f'{stage}_successes']/len(evaluated) if evaluated else None
            result['end_to_end_rate']=result['accepted']/len(group) if group else None
            rows.append(result)
    return rows


def review_candidate_pairs(pair_path, manifest):
    """Group prior segmented-crop candidates WITHOUT visual or colour inference.

    Lift candidate edges to source photographs to expose risks to full-face splits.
    Full-face dHash is not computed for unapproved sources. Similarity cannot be
    elevated to 'probable duplicate' without independent corroboration.
    """
    lookup={row['image_path']:row for row in manifest}
    parent={}
    def find(value):
        parent.setdefault(value,value)
        while parent[value]!=value:
            parent[value]=parent[parent[value]];value=parent[value]
        return value
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    count=0;exact=0;unknown=0;cross=0;edges=[]
    with open(pair_path,newline='') as handle:
        for pair in csv.DictReader(handle):
            count+=1
            a,b=lookup.get(pair['left']),lookup.get(pair['right'])
            if not a or not b:unknown+=1;continue
            left=(a['source_dataset'],a['original_image_id']);right=(b['source_dataset'],b['original_image_id'])
            is_exact=bool(a.get('sha256') and a.get('sha256')==b.get('sha256'))
            category='exact_byte_duplicate' if is_exact else 'unconfirmed_similarity'
            exact+=is_exact
            across=a['split']!=b['split'] and a['split'] in ('train','val','test') and b['split'] in ('train','val','test')
            cross+=across;union(left,right)
            edges.append({'left_source':left[0],'left_original':left[1],'right_source':right[0],'right_original':right[1],
                          'left_split':a['split'],'right_split':b['split'],'classification':category,'cross_split':across})
    components=defaultdict(set)
    for node in parent:components[find(node)].add(node)
    ordered=sorted(components.values(),key=lambda group:(-len(group),sorted(group)))
    membership={node:index+1 for index,group in enumerate(ordered) for node in group}
    for edge in edges:edge['component']=membership[(edge['left_source'],edge['left_original'])]
    edges.sort(key=lambda edge: (not edge['cross_split'], edge['component'], edge['left_original'], edge['right_original']))
    return {'input_pairs':count,'unresolved_pair_references':unknown,'cross_split_pairs':cross,
            'exact_byte_pairs':exact,'probable_duplicates':0,'unconfirmed_similarities':count-exact-unknown,
            'components':len(ordered),'largest_component_photographs':max(map(len,ordered),default=0),
            'review_status':'No visual review or corroboration performed; probable-duplicate status not assigned.'},edges


def write_csv(path,rows,fields):
    with open(path,'x',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def validate(dataset_dir, previous_dir, output_dir, permissions=None, seed=42):
    root,previous,output=map(Path,(dataset_dir,previous_dir,output_dir))
    if output.exists():raise FileExistsError('Refusing to overwrite pilot reports.')
    permissions=permissions or {}
    annotations=read_rows(root/'splits/all_annotated_data.csv')
    mapped,unresolved=map_crops((root/'images').rglob('*.jpg'),annotations)
    definitions={split:read_rows(root/'splits/individuals_train_test_splits'/file) for split,file in [('train','holdout_train.csv'),('val','holdout_val.csv'),('test','test.csv')]}
    full=assign_partitions([r for r in mapped if r['crop_variant']=='full_face'],definitions)
    sizes=Counter();unreadable_headers=0
    for row in full:
        # Inventory only: no pixel decode, model features, or MediaPipe here.
        try:
            with Image.open(row['image_path']) as image:
                sizes[f'{image.width}x{image.height}']+=1
        except (OSError,ValueError):unreadable_headers+=1
        digest=hashlib.sha256()
        with open(row['image_path'],'rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
        row['sha256']=digest.hexdigest()
    for row in full: row['status']='full_face_candidate_permission_pending'
    audit=audit_manifest(full)
    split_references={split:{(r['dataset'],r['paths']) for r in rows} for split,rows in definitions.items()}
    available={(r['source_dataset'],r['original_image_id']) for r in full}
    missing={split:len(refs-available) for split,refs in split_references.items()}
    prior=read_rows(previous/'proposed_manifest.csv')
    duplicate_review,edges=review_candidate_pairs(previous/'near_duplicate_candidates.csv',prior)
    selected=select_pilot(full,permissions,seed=seed)
    records=[evaluate_sample(row,permissions) for row in selected]
    sources=sorted({r['source_dataset'] for r in full})
    summary={'decision':'NO-GO','full_face_filename_matches':len(full),'segmented_excluded':sum(r['crop_variant']!='full_face' for r in mapped),
        'mapping_unresolved':len(unresolved),'provenance':'Verified filename expression only; archive revision and crop-to-labelled-person provenance unverified.',
        'dimensions':dict(sizes),'unreadable_headers':unreadable_headers,
        'class_distribution':dict(sorted(Counter(r['mst'] for r in full).items())),
        'source_distribution':dict(Counter(r['source_dataset'] for r in full)),
        'supplied_individuals':len({(r['source_dataset'],r['person_id']) for r in full}),
        'split_audit':audit,'absent_classes':{split:[int(label) for label,counts in classes.items() if counts['crops']==0] for split,classes in audit['partitions'].items()},'missing_full_face_references':missing,'duplicate_review':duplicate_review,
        'source_gate':{source:{'applicable_permission_confirmed':permission_allowed(source,permissions)} for source in sources},
        'pilot_selected':len(selected),'real_images_tested':len(records),'pilot_seed':seed,'cap_per_class':30,
        'normalization':'none','preprocessing_version':PREPROCESSING_VERSION,
        'pilot_status':'executed permitted samples' if records else 'BLOCKED: no confirmed applicable local-export permissions; no real-image feasibility results.',
        'acceptance':summarize_acceptance(records,sources),
        'blockers':['Archive/crop-to-subject provenance not verified.','Source permissions/local derivative applicability unresolved for unapproved sources.',
                    'Near-duplicate candidates require corroboration; prior screen covered segmented crops only.',
                    'Incomplete class coverage and insufficient independent test subjects.',
                    'Feasibility/domain compatibility has not been established across the target dataset.']}
    output.mkdir(parents=True)
    fields=list(full[0]) if full else ['image_path']
    write_csv(output/'full_face_manifest.csv',full,fields)
    write_csv(output/'unresolved_mapping.csv',unresolved,['image_path','reason','candidate_count'])
    write_csv(output/'duplicate_review_queue.csv',edges,list(edges[0]) if edges else ['component','classification'])
    write_csv(output/'class_acceptance.csv',summary['acceptance'],list(summary['acceptance'][0]))
    write_csv(output/'pilot_records.csv',records,list(records[0]) if records else ['image_path','status'])
    partition_rows=[{'split':split,'mst':label,**counts} for split,classes in audit['partitions'].items() for label,counts in classes.items()]
    write_csv(output/'partition_distribution.csv',partition_rows,['split','mst','crops','originals','individuals'])
    (output/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# ML-2B full-face feasibility readiness', '', '**Decision: NO-GO for full-dataset feature extraction.**', '',
        f"Full-face filename matches: {len(full)}; segmented excluded: {summary['segmented_excluded']}; unresolved mappings: {len(unresolved)}.",
        f"Recorded dimensions: {dict(sizes)}. Supplied individual keys: {summary['supplied_individuals']}. Sources: {summary['source_distribution']}.",
        '',summary['provenance'], '',summary['pilot_status'],
        '', 'No zero success rates are inferred from zero tests: per-class/source rates are null where untested. Stage rates use evaluated-stage denominators; later stages are not evaluated after an earlier gate fails. Whole-pilot acceptance uses all selected records. The existing thresholds and method=none remain unchanged.',
        '', '## Partition coverage', '', 'Split | MST | Images | Supplied individuals', '--- | ---: | ---: | ---:']
    for row in partition_rows:lines.append(f"{row['split']} | {row['mst']} | {row['crops']} | {row['individuals']}")
    lines += ['',f'Missing local full-face references: {missing}.',f"Leakage groups: {audit['leakage_groups']}.",f"Test classes below five supplied individuals: {audit['insufficient_test_classes']}.",
        '', '## Duplicate review', '',json.dumps(duplicate_review),
        '', 'The local queue groups connected source photographs and prioritizes large components. All supplied candidates are cross-partition and remain unconfirmed unless exact source-crop bytes agree. Colour similarity and dHash alone do not justify probable-duplicate classification. No files were deleted. Segmented-view similarities are only risk flags for corresponding full-face photographs; full-face near-duplicate screening remains permission-gated and pending.',
        '', '## Permissions and strategy', '', 'See config/STW_TRAINING_STRATEGY.md for official source references, applicability limitations, pilot reproduction and proposed split correction. Confirm local-export permission before pilot decode. Existing files are preserved and no partitions replaced.',
        '', *['- '+blocker for blocker in summary['blockers']], '', 'No training or full-dataset nine-feature extraction. Stop for explicit approval.']
    (output/'readiness_report.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset-dir',type=Path,default=Path('data/stw'))
    parser.add_argument('--previous-dir',type=Path,default=Path('reports/stw_readiness'))
    parser.add_argument('--output-dir',type=Path,default=Path('reports/stw_pilot'))
    parser.add_argument('--permissions',type=Path,help='Reviewed local source permission evidence JSON; no defaults approve a source.')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    permissions=json.loads(args.permissions.read_text()) if args.permissions else {}
    summary=validate(args.dataset_dir,args.previous_dir,args.output_dir,permissions,args.seed)
    print({key:summary[key] for key in ('decision','full_face_filename_matches','pilot_selected','real_images_tested')})
