"""STW-specific, opt-in preprocessing and local manifest audit. Never uses MediaPipe.

Lossy JPEG pixels alone cannot establish the original segmentation mask. Callers
must supply a reviewed lossless mask and crop provenance. No real-data batch
feature extraction entrypoint is provided in this phase.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path, PurePosixPath
import csv
import hashlib

import cv2
import numpy as np
from src.features import compute_features
from src.ml_schema import FEATURES

ADAPTER_VERSION = 'stw-verified-mask-v1'
SEGMENTED_VARIANTS = ('skin_only', 'cheeks_nose')
VARIANTS = (*SEGMENTED_VARIANTS, 'full_face', 'unresolved')


@dataclass(frozen=True)
class MaskConfig:
    variant: str = 'skin_only'
    erosion_pixels: int = 2
    min_pixels: int = 100

    def __post_init__(self):
        if self.variant not in SEGMENTED_VARIANTS:
            raise ValueError('Only provenance-verified segmented crop variants are supported.')
        if type(self.erosion_pixels) is not int or not 0 <= self.erosion_pixels <= 32:
            raise ValueError('Invalid mask erosion radius.')
        if type(self.min_pixels) is not int or self.min_pixels < 10:
            raise ValueError('At least ten pixels are required.')


def segmented_pixels(image, mask=None, *, provenance_verified=False, config=None):
    """Return Nx3 BGR pixels inside an aligned, reviewed binary mask.

    Mask must describe *all* artificial regions including internal eye/mouth holes.
    Spatial erosion guards mask boundaries; colours are never used to select skin.
    A True flag records a caller assertion, not independent provenance verification.
    """
    config = config or MaskConfig()
    if provenance_verified is not True:
        raise ValueError('Verified crop and mask provenance required.')
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError('Expected nonempty uint8 BGR image.')
    if not isinstance(mask, np.ndarray) or mask.shape != image.shape[:2] or mask.dtype not in (np.dtype('bool'), np.dtype('uint8')):
        raise ValueError('Aligned lossless binary segmentation mask required; JPEG inference is unsafe.')
    if not set(np.unique(mask)).issubset({0, 1, 255}):
        raise ValueError('Mask must be binary, not a lossy or soft mask.')
    spatial = (mask > 0).astype(np.uint8)
    if config.erosion_pixels:
        radius = config.erosion_pixels
        spatial = cv2.erode(spatial, np.ones((2*radius+1, 2*radius+1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    pixels = image[spatial.astype(bool)].copy()
    if len(pixels) < config.min_pixels:
        raise ValueError('Empty mask or insufficient valid skin pixels.')
    return pixels


def load_segmented_pixels(path, mask_path=None, *, provenance_verified=False, config=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Unreadable segmented crop.')
    if mask_path is None or Path(mask_path).suffix.lower() not in ('.png', '.bmp', '.tif', '.tiff'):
        raise ValueError('A lossless mask file is required.')
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    return segmented_pixels(image, mask, provenance_verified=provenance_verified, config=config)


def segmented_features(image, mask, *, provenance_verified=False, config=None):
    """Single-image API for approved use; no normalization change (method=none)."""
    values = compute_features(segmented_pixels(image, mask, provenance_verified=provenance_verified, config=config))
    if list(values) != FEATURES or not np.isfinite(list(values.values())).all():
        raise ValueError('Feature schema mismatch.')
    return values


def export_names(row):
    """Mirror upstream refactor + skin-only/full-face filename expressions.

    Keep original paths/identifiers untouched. Names are candidates, not a claim
    that the downloaded archive was produced by the current upstream revision.
    """
    path = row['paths'].replace('\\', '/')
    token = row['new_tokens']
    if row['dataset'] == 'Casia Face Africa':
        if 'C1' in PurePosixPath(path).parts:
            token = f"{row['tokens']}_C1_{row['dataset']}"
        elif 'C2' in PurePosixPath(path).parts:
            token = f"{row['tokens']}_C2_{row['dataset']}"
    stem = PurePosixPath(path).stem
    return {'skin_only': f'{token}_{stem}.jpg', 'full_face': f'{token}{stem}_face_1.jpg'}


def map_crops(paths, annotations):
    index = defaultdict(list)
    for row in annotations:
        for variant, name in export_names(row).items():
            index[name].append((row, variant))
    mapped, unresolved = [], []
    for path in sorted(map(Path, paths)):
        candidates = index.get(path.name, [])
        if len(candidates) != 1:
            unresolved.append({'image_path': str(path), 'reason': 'ambiguous annotation match' if candidates else 'no annotation match', 'candidate_count': len(candidates)})
            continue
        row, variant = candidates[0]
        if str(row.get('class')) not in {str(i) for i in range(1, 11)} or path.parent.name != str(row['class']):
            unresolved.append({'image_path': str(path), 'reason': 'invalid or conflicting MST label', 'candidate_count': 1})
            continue
        # Skin-only and cheeks/nose share a filename pattern. Require directory evidence.
        if variant == 'skin_only':
            if 'all_cropped_cheeks_nose_images' in path.parts:
                variant = 'cheeks_nose'
            elif 'all_cropped_skin_only_images' not in path.parts:
                unresolved.append({'image_path':str(path), 'reason':'segmentation variant provenance unresolved', 'candidate_count':1})
                continue
        mapped.append({'image_path':str(path), 'original_image_id':row['paths'], 'crop_variant':variant,
                       'source_dataset':row['dataset'], 'person_id':row.get('tokens') or row['new_tokens'],
                       'supplied_new_tokens':row['new_tokens'], 'mst':int(row['class']),
                       'status':'provisional_mask_required' if variant in SEGMENTED_VARIANTS else 'excluded_nonsegmented'})
    return mapped, unresolved


def assign_partitions(manifest, definitions):
    """Definitions: partition -> supplied annotation rows; no replacement split."""
    lookup = defaultdict(set)
    for partition, rows in definitions.items():
        if partition not in ('train', 'val', 'test'):
            raise ValueError('Invalid partition.')
        for row in rows:
            lookup[(row['dataset'], row['paths'])].add(partition)
    assigned = []
    for item in manifest:
        choices = lookup[(item['source_dataset'], item['original_image_id'])]
        assigned.append({**item, 'split': next(iter(choices)) if len(choices) == 1 else 'unassigned',
                         'assignment_issue': 'multiple partitions' if len(choices)>1 else 'not in supplied holdout' if not choices else ''})
    return assigned


def audit_manifest(rows, min_test_individuals=5):
    """Aggregate only. Identity is source-namespaced; trust is not inferred."""
    leaks = {}
    for name, fields in [('original', ('source_dataset','original_image_id')), ('identity', ('source_dataset','person_id')), ('exact_content', ('sha256',))]:
        seen = defaultdict(set)
        for row in rows:
            if row.get('split') not in ('train','val','test') or any(not row.get(field) for field in fields): continue
            seen[tuple(row[field] for field in fields)].add(row['split'])
        leaks[name] = sum(len(splits)>1 for splits in seen.values())
    stats = {}
    for split in ('train','val','test'):
        group = [r for r in rows if r.get('split')==split]
        stats[split] = {str(label): {'crops':sum(r['mst']==label for r in group),
            'originals':len({(r['source_dataset'],r['original_image_id']) for r in group if r['mst']==label}),
            'individuals':len({(r['source_dataset'],r['person_id']) for r in group if r['mst']==label})} for label in range(1,11)}
    return {'leakage_groups':leaks,'partitions':stats,
            'insufficient_test_classes':[int(k) for k,v in stats['test'].items() if v['individuals']<min_test_individuals],
            'minimum_test_individuals_design_threshold':min_test_individuals,
            'identity_independence':'Only supplied source-scoped identifiers checked; real-person and cross-source independence not verified.'}


def image_fingerprint(path):
    """Duplicate screening only, never an ML feature or identity descriptor."""
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024), b''): digest.update(chunk)
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if image is None: raise ValueError('Unreadable image in duplicate audit.')
    small=cv2.resize(image,(9,8),interpolation=cv2.INTER_AREA)
    bits=(small[:,1:]>small[:,:-1]).ravel()
    number=0
    for bit in bits: number=(number<<1)|int(bit)
    return digest.hexdigest(),number


def near_duplicate_pairs(rows, max_distance=4):
    """BK-tree radius search; emits cross-partition candidates, NOT proven duplicates.

    Group equal hashes first. Uniform masks/poses can collide; reviewed confirmation
    is mandatory. No image contents or identifiers leave local output files.
    """
    if type(max_distance) is not int or not 0<=max_distance<=8: raise ValueError('Invalid dHash radius.')
    tree=None
    for row in rows:
        value=int(row['dhash'])
        candidates=[]
        if tree is not None:
            stack=[tree]
            while stack:
                node=stack.pop();distance=(value^node[0]).bit_count()
                if distance<=max_distance: candidates.extend(node[1])
                stack.extend(child for edge,child in node[2].items() if distance-max_distance<=edge<=distance+max_distance)
        for other in candidates:
            if row['split'] in ('train','val','test') and other['split'] in ('train','val','test') and row['split']!=other['split']:
                yield {'left':other['image_path'],'right':row['image_path'],'hamming_distance':(value^int(other['dhash'])).bit_count()}
        if tree is None: tree=[value,[row],{}]
        else:
            node=tree
            while True:
                distance=(value^node[0]).bit_count()
                if distance==0: node[1].append(row);break
                if distance not in node[2]: node[2][distance]=[value,[row],{}];break
                node=node[2][distance]


def read_rows(path):
    with open(path, newline='',encoding='utf-8-sig') as handle: return list(csv.DictReader(handle))


def prepare_readiness(dataset_dir, output_dir):
    """Create provisional manifests and duplicate audit; never calls segmented_features."""
    import json
    root, output = Path(dataset_dir), Path(output_dir)
    if output.exists(): raise FileExistsError('Refusing to overwrite readiness output.')
    annotations=read_rows(root/'splits/all_annotated_data.csv')
    paths=list((root/'images').rglob('*.jpg'))
    mapped,unresolved=map_crops(paths,annotations)
    protocol=root/'splits/individuals_train_test_splits'
    definitions={split:read_rows(protocol/filename) for split,filename in [('train','holdout_train.csv'),('val','holdout_val.csv'),('test','test.csv')]}
    manifest=assign_partitions(mapped,definitions)
    # Only source-identified segmented candidates enter the proposed extraction set.
    eligible=[row for row in manifest if row['crop_variant'] in SEGMENTED_VARIANTS]
    for row in eligible:
        row['sha256'],row['dhash']=image_fingerprint(row['image_path'])
    summary=audit_manifest(eligible)
    summary.update({'local_images':len(paths),'mapped':len(mapped),'unresolved':len(unresolved),
        'variants':dict(Counter(r['crop_variant'] for r in mapped)),
        'segmented_candidates':len(eligible),'assigned_segmented_candidates':sum(r['split']!='unassigned' for r in eligible),
        'unassigned_segmented_candidates':sum(r['split']=='unassigned' for r in eligible),
        'sources':dict(Counter(r['source_dataset'] for r in eligible)),
        'ready_for_real_features':False,'mask_files_verified':0,
        'blockers':['Source-specific permissions unresolved.', 'Lossless segmentation masks unavailable/unverified.', 'Downloaded mixed directory does not prove exact generating revision.', 'Domain shift versus live selfie patches not validated.'],
        'adapter_version':ADAPTER_VERSION,'normalization':'none',
        'near_duplicate_method':'64-bit grayscale dHash, Hamming <=4; screening candidates only, no guarantee against all transformed duplicates.'})
    output.mkdir(parents=True)
    def write_csv(name,rows,fields):
        with (output/name).open('x',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    fields=['image_path','original_image_id','crop_variant','source_dataset','person_id','supplied_new_tokens','mst','split','status','assignment_issue','sha256','dhash']
    write_csv('proposed_manifest.csv',manifest,fields)
    write_csv('unresolved_mapping.csv',unresolved,['image_path','reason','candidate_count'])
    partition_rows=[{'split':split,'mst':label,**stats} for split,classes in summary['partitions'].items() for label,stats in classes.items()]
    write_csv('partition_distribution.csv',partition_rows,['split','mst','crops','originals','individuals'])
    count=0
    with (output/'near_duplicate_candidates.csv').open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['left','right','hamming_distance']);writer.writeheader()
        for pair in near_duplicate_pairs(eligible): writer.writerow(pair);count+=1
    summary['near_duplicate_cross_partition_candidates']=count
    (output/'readiness_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# ML-2A STW readiness', '', '**Not ready for real-data feature extraction.** No training or nine-feature extraction was performed.', '',
        f"Local files: {len(paths)}; mappings: {len(mapped)}; unresolved: {len(unresolved)}. Variants: {summary['variants']}.",
        f"Segmented candidates: {len(eligible)}; unassigned: {summary['unassigned_segmented_candidates']}. Supplied identity independence is not independently verified.",
        '', 'The observed skin-only filename rule matches upstream skin_only_dataset.py. The no-underscore `_face_1` pattern matches full_image_dataset.py, not a second skin-only view. Cheeks/nose exports share the underscore rule but require their own directory/provenance. No basename fallback or ambiguous match is accepted.',
        '', 'The archive contains mixed exports; current upstream scripts are not an authenticated manifest of the downloaded release. Mask files and source licences must be resolved before real-data processing.',
        '', f"Cross-partition exact/original/identity leakage groups: {summary['leakage_groups']}. dHash candidate pairs: {count}. Perceptual hash candidates require local review; they are not confirmed duplicates.",
        '', '## Proposed individual-level holdout', '', 'Partition | MST | Crops | Originals | Supplied individuals', '--- | ---: | ---: | ---: | ---:']
    for row in partition_rows: lines.append(f"{row['split']} | {row['mst']} | {row['crops']} | {row['originals']} | {row['individuals']}")
    lines += ['',f"Classes with fewer than 5 independent supplied test identifiers: {summary['insufficient_test_classes']}. Five is a screening threshold, not statistical adequacy.",
        '', '## Imbalance proposal', '', 'After permission and mask approval: class-weighted LR/RF/SVM as supported; no resampling or class merging. Use supplied person groups for validation and never tune on test. Select on validation macro F1; report balanced accuracy, per-class precision/recall/F1, MST MAE, off-by-one/off-by-two and confidence intervals clustered by individual. Calibrate using only grouped development/calibration data, then report held-out reliability and calibration error without claiming uncalibrated probabilities are confidence.',
        '', '## Remaining blockers and next phase', '', *['- '+b for b in summary['blockers']], '', 'Review dHash candidates before approving partition independence. Keep original/source and conservative identity groups together, including alternate crops and sessions. Exclude full_face exports from this adapter. A new STW preprocessing identity is required; current live-model contracts remain unchanged and will reject unapproved STW artifacts. See config/STW_PREPROCESSING.md for sources, masking limits and licensing review.', '', 'Stop at ML-2A. ML-2B requires explicit approval; this provisional manifest is not approved training data.']
    (output/'readiness_report.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Local manifest and duplicate audit only; no ML feature extraction.')
    parser.add_argument('--dataset-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    result=prepare_readiness(args.dataset_dir,args.output_dir)
    print({key:result[key] for key in ['local_images','variants','unresolved','segmented_candidates','ready_for_real_features']})
