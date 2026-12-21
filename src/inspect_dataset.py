"""Read-only local STW inventory. Does not extract colour features or train models."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath
from PIL import Image

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return reader.fieldnames or [], rows


def valid_class(value):
    return value in {str(i) for i in range(1, 11)}


def inspect(dataset_dir):
    root = Path(dataset_dir)
    if not (root/'images').is_dir() or not (root/'splits/all_annotated_data.csv').is_file():
        raise ValueError('Expected images/ and splits/all_annotated_data.csv; no empty dataset report is fabricated.')
    paths = sorted(p for p in (root/'images').rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    by_name = defaultdict(list)
    hashes, formats, sizes = {}, Counter(), Counter()
    corrupt, total_bytes = 0, 0
    for index, path in enumerate(paths):
        key = path.relative_to(root/'images').as_posix()
        by_name[path.name].append(key)
        total_bytes += path.stat().st_size
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b''):
                digest.update(chunk)
        hashes[key] = digest.hexdigest()
        try:
            with Image.open(path) as image:
                image.load()
                formats[image.format] += 1
                sizes[f'{image.width}x{image.height}'] += 1
        except (OSError, ValueError, Image.DecompressionBombError):
            corrupt += 1
        if (index+1) % 5000 == 0:
            print(f'Checked {index+1} local images', flush=True)

    def resolve(row):
        value = row.get("paths", "")
        # Exact trailing relative path, with a unique-basename fallback only.
        value = str(value or '').replace('\\', '/')
        candidates = by_name.get(PurePosixPath(value).name, [])
        suffix = [key for key in candidates if value == key or value.endswith('/'+key)]
        if len(suffix) == 1: return suffix[0]
        if len(candidates) == 1: return candidates[0]
        # Observed crop export naming convention; never infer a label from it.
        exported = f"{row.get('new_tokens', '')}_{PurePosixPath(value).stem}.jpg"
        derived = by_name.get(exported, [])
        return derived[0] if len(derived) == 1 else None

    def variants(row):
        primary = resolve(row)
        result = [primary] if primary else []
        value = str(row.get('paths', '')).replace('\\', '/')
        derived = by_name.get(f"{row.get('new_tokens', '')}{PurePosixPath(value).stem}_face_1.jpg", [])
        if len(derived) == 1 and derived[0] not in result:
            result.append(derived[0])
        return result

    columns, annotations = read_csv(root/'splits/all_annotated_data.csv')
    required = {'paths', 'class', 'dataset', 'new_tokens'}
    if not required.issubset(columns):
        raise ValueError(f'Unsupported annotation schema; missing {sorted(required-set(columns))}')
    def identity(row):
        return (row.get('dataset'), row.get('new_tokens')) if row.get('dataset') and row.get('new_tokens') else None
    counts = Counter(row['class'] for row in annotations if valid_class(row['class']))
    mapped = [(row, key) for row in annotations for key in (variants(row) or [None])]
    annotated_keys = {key for _, key in mapped if key}
    annotation_paths = Counter(row['paths'] for row in annotations)
    labels = defaultdict(set)
    for row, key in mapped:
        if key: labels[key].add(row['class'])
    tables, split_rows = {}, []
    for path in sorted((root/'splits').rglob('*.csv')):
        if path.name == 'all_annotated_data.csv': continue
        fields, rows = read_csv(path)
        name = path.relative_to(root/'splits').as_posix()
        if not required.issubset(fields):
            split_rows.append({'file': name, 'status': 'unsupported schema', 'columns': fields}); continue
        keys = [key for row in rows for key in (variants(row) or [None])]
        classes = Counter(row['class'] for row in rows if valid_class(row['class']))
        tables[name] = (rows, keys)
        split_rows.append({'file': name, 'status': 'inspected', 'columns': fields, 'records': len(rows), 'missing_images': sum(key is None for key in keys), 'duplicate_references': len(rows)-len({r['paths'] for r in rows}), 'invalid_labels': sum(not valid_class(r['class']) for r in rows), 'missing_identity': sum(identity(r) is None for r in rows), 'missing_classes': [i for i in range(1,11) if not classes[str(i)]], 'class_counts': dict(classes)})
    overlaps = []
    # Compare only legitimate partitions: base train/test, holdout train/val/test,
    # and each CV train/val/test. Different folds intentionally reuse examples.
    for family in ('images_train_test_splits', 'individuals_train_test_splits'):
        pairs = [('train.csv','test.csv'), ('holdout_train.csv','holdout_val.csv'), ('holdout_train.csv','test.csv'), ('holdout_val.csv','test.csv')]
        for fold in range(1,6):
            train, val = f'SKF_TRAIN_Fold_{fold}.csv', f'SKF_VAL_Fold_{fold}.csv'
            pairs += [(train,val),(train,'test.csv'),(val,'test.csv')]
        for left, right in pairs:
            names = [f'{family}/{left}',f'{family}/{right}']
            if not all(name in tables for name in names): continue
            a, b = [tables[name] for name in names]
            ids_a, ids_b = {identity(r) for r in a[0]}-{None}, {identity(r) for r in b[0]}-{None}
            ka,kb = set(a[1])-{None},set(b[1])-{None}
            overlaps.append({'family':family,'left':left,'right':right,'reference_overlap':len({r['paths'] for r in a[0]} & {r['paths'] for r in b[0]}),'local_image_overlap':len(ka & kb),'exact_content_overlap':len({hashes[k] for k in ka} & {hashes[k] for k in kb}),'individual_overlap':len(ids_a & ids_b)})
    return {'scope':'Locally available files only; NOT the full research dataset', 'images':len(paths),'readable_images':len(paths)-corrupt,'corrupted_images':corrupt,'image_bytes':total_bytes,'formats':dict(formats),'resolutions':dict(sizes),'duplicate_image_files':sum(n-1 for n in Counter(hashes.values()).values()),'ambiguous_basenames':sum(len(v)>1 for v in by_name.values()),'image_representation':'Archive contains all_cropped_skin_only_images, not verified full-face originals; MediaPipe compatibility is unverified.', 'directory_label_disagreements':sum(key is not None and PurePosixPath(key).parent.name != row['class'] for row,key in mapped), 'local_directory_counts':dict(Counter(PurePosixPath(key).parent.name for key in hashes)), 'annotation_columns':columns,'annotation_records':len(annotations),'valid_label_records':sum(counts.values()),'invalid_labels':len(annotations)-sum(counts.values()),'missing_values':{col:sum(not row.get(col) for row in annotations) for col in columns},'locally_associated_annotation_records':sum(bool(variants(row)) for row in annotations), 'local_unique_individuals':len({identity(row) for row in annotations if variants(row)}-{None}), 'unique_individuals':len({identity(r) for r in annotations}-{None}),'identity_basis':'(dataset, new_tokens); supplied identifiers, not independently verified identity','sources':dict(Counter(r['dataset'] for r in annotations)),'class_distribution':{str(i):{'annotation_records':counts[str(i)],'local_annotated_images':len({key for row,key in mapped if key and row['class']==str(i)})} for i in range(1,11)},'duplicate_annotation_rows':len(annotations)-len({tuple(sorted(r.items())) for r in annotations}),'duplicate_annotation_paths':sum(n-1 for n in annotation_paths.values()),'conflicting_local_labels':sum(len(values)>1 for values in labels.values()),'images_without_annotations':len(set(hashes)-annotated_keys),'annotations_without_images':sum(not variants(row) for row in annotations),'splits':split_rows,'split_overlaps':overlaps,'licensing':'Unresolved: STW repository requires compliance with each source dataset licence; download does not establish permission. https://github.com/vitorpmh/STW','compatibility':'Map paths to exact local photo_id, class to mst and (dataset,new_tokens) to person_id after metadata review. Nine numerical features are NOT provided by labels. Future approved extraction must preserve normalization and preprocessing_version and compute hashes. No undertone labels inferred. Do not generate replacement splits or train during inspection.'}


def write_reports(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'dataset_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for filename, rows in [('class_distribution.csv',[{'mst':i,**summary['class_distribution'][str(i)]} for i in range(1,11)]), ('split_summary.csv',summary['splits'])]:
        with (output/filename).open('w',newline='') as handle:
            fields = list(dict.fromkeys(key for row in rows for key in row)) or ['file','status']
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    ax.bar(range(1,11),[summary['class_distribution'][str(i)]['local_annotated_images'] for i in range(1,11)])
    ax.set(xticks=range(1,11),xlabel='MST',ylabel='Locally available annotated images',title='Local STW subset — not full research dataset')
    fig.tight_layout();fig.savefig(output/'class_distribution.png');plt.close(fig)
    (output/'inspection_report.md').write_text('# STW local inspection\n\n'+summary['scope']+'\n\n'+f"Images: {summary['images']}; readable: {summary['readable_images']}; corrupt: {summary['corrupted_images']}. Annotation rows: {summary['annotation_records']}; locally missing references: {summary['annotations_without_images']}. Supplied individuals: {summary['unique_individuals']}.\n\n"+summary['identity_basis']+'\n\n'+summary['licensing']+'\n\n'+summary['compatibility']+'\n\nSee dataset_summary.json for all class counts, resolution distribution and partition overlap counts. A split is not approved merely because identities do not overlap: missing files, exact content overlap and metadata provenance must also be reviewed.\n')
    with (output/'inspection_report.md').open('a') as handle:
        handle.write('\n## Local class distribution\n\nMST | Annotation rows | Associated local crops\n--- | ---: | ---:\n')
        for label, counts in summary['class_distribution'].items():
            handle.write(f"{label} | {counts['annotation_records']} | {counts['local_annotated_images']}\n")
        handle.write('\n## Integrity and mapping caveats\n\n')
        for key in ('duplicate_image_files','duplicate_annotation_rows','duplicate_annotation_paths','images_without_annotations','annotations_without_images','directory_label_disagreements','conflicting_local_labels'):
            handle.write(f"- {key}: {summary[key]}\n")
        handle.write('\nThe archive contains skin-only crops, not verified full-face originals. Two observed filename-export conventions associate crops with annotation paths. Multiple crop variants per source are not independent examples. Associations require export-provenance review; directory labels were compared with CSV classes, not substituted for them. No source permissions are assumed.\n')
        handle.write('\n## Supplied partitions\n\nProtocol | File | Rows | Missing crop references | Missing classes\n--- | --- | ---: | ---: | ---\n')
        for row in summary['splits']:
            handle.write(f"{row['file'].split('/')[0]} | {row['file'].split('/')[-1]} | {row.get('records', 'unknown')} | {row.get('missing_images','unknown')} | {row.get('missing_classes','unknown')}\n")
        handle.write('\n## Partition leakage\n\nProtocol | Left | Right | Reference overlap | Exact-content overlap | Supplied-identity overlap\n--- | --- | --- | ---: | ---: | ---:\n')
        for row in summary['split_overlaps']:
            handle.write(f"{row['family']} | {row['left']} | {row['right']} | {row['reference_overlap']} | {row['exact_content_overlap']} | {row['individual_overlap']}\n")
        handle.write('\nOnly partitions within the same protocol/fold are compared. Cross-fold reuse is intentional and must not be described as leakage. Prefer individual-independent definitions only after missing references, export provenance, coverage and licensing are resolved. No random replacement splits have been generated.\n')



def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();write_reports(inspect(args.dataset_dir),args.output_dir)

if __name__=='__main__':main()
