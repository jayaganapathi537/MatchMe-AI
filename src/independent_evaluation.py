"""ML-7: approval-gated, local human-reference evaluation; no fitting or API route."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal

from src.pseudolabel_experiment import (FEATURES, IMAGE_SPEC, digest, face_input,
    fingerprints, rounded, save)

PROJECT=Path(__file__).resolve().parents[1]
FROZEN=PROJECT/'models/independent_evaluation/ml7/frozen'
REPORTS=PROJECT/'reports/independent_evaluation/ml7'
LIGHTS=('neutral_standard','bright_neutral','dim_neutral','warm','cool')
MIN_CI_PARTICIPANTS=20  # pragmatic reporting rule, not a power calculation


class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class Approval(Strict):
    schema_version: Literal[1]
    study_id: str=Field(pattern=r'^[A-Za-z0-9_-]{4,64}$')
    review_status: Literal['pending','approved','formally_exempt']
    approval_reference: str | None=Field(default=None,max_length=100)
    institutional_review_documented: bool
    local_noncommercial_adult_photo_evaluation_permitted: bool
    consent_protocol_version: str=Field(min_length=1,max_length=40)


class Annotation(Strict):
    rater_id: str=Field(pattern=r'^R-[A-Za-z0-9_-]{8,64}$')
    mst: int=Field(ge=1,le=10)
    independently_assigned: bool


class Photo(Strict):
    image_id: str=Field(pattern=r'^I-[A-Za-z0-9_-]{8,64}$')
    path: str=Field(min_length=1,max_length=240)
    lighting: Literal['neutral_standard','bright_neutral','dim_neutral','warm','cool']
    camera_group: str=Field(pattern=r'^C-[A-Za-z0-9_-]{8,64}$')


class Participant(Strict):
    participant_id: str=Field(pattern=r'^P-[A-Za-z0-9_-]{8,64}$')
    adult_confirmed: bool
    consent_confirmed: bool
    new_capture_and_prior_experiment_exclusion_confirmed: bool
    reference_lighting: Literal['neutral_standard']
    annotations: list[Annotation]=Field(min_length=2,max_length=10)
    adjudicated_mst: int | None=Field(default=None,ge=1,le=10)
    adjudicator_id: str | None=Field(default=None,pattern=r'^R-[A-Za-z0-9_-]{8,64}$')
    images: list[Photo]=Field(min_length=1,max_length=100)

    @model_validator(mode='after')
    def consent_and_reference(self):
        if not (self.adult_confirmed and self.consent_confirmed and self.new_capture_and_prior_experiment_exclusion_confirmed):
            raise ValueError('Every participant requires documented adult consent and independence review.')
        ids=[a.rater_id for a in self.annotations]
        if len(set(ids))!=len(ids) or not all(a.independently_assigned for a in self.annotations):
            raise ValueError('Distinct independent human raters required.')
        if (self.adjudicated_mst is None)!=(self.adjudicator_id is None):
            raise ValueError('Adjudication requires both an explicit human label and rater ID.')
        if self.adjudicator_id in ids: raise ValueError('Adjudicator must be a distinct rater.')
        labels=[a.mst for a in self.annotations]; median=float(np.median(labels))
        ambiguous=(len(labels)==2 and labels[0]!=labels[1]) or not median.is_integer() or max(labels)-min(labels)>2
        if ambiguous and self.adjudicated_mst is None: raise ValueError('Ambiguous ratings require human adjudication.')
        return self

    def reference(self):
        return self.adjudicated_mst if self.adjudicated_mst is not None else int(np.median([a.mst for a in self.annotations]))


class Cohort(Strict):
    schema_version: Literal[1]
    study_id: str=Field(pattern=r'^[A-Za-z0-9_-]{4,64}$')
    cohort_kind: Literal['new_consented_adults']
    participants: list[Participant]=Field(min_length=1,max_length=10000)

    @model_validator(mode='after')
    def unique_ids(self):
        participants=[p.participant_id for p in self.participants]
        images=[i.image_id for p in self.participants for i in p.images]
        if len(set(participants))!=len(participants) or len(set(images))!=len(images):
            raise ValueError('Duplicate participant or image identifiers.')
        return self


def approved_inputs(manifest,approval,image_root):
    """Validate all consent/approval first, before opening any photograph."""
    permit=Approval.model_validate_json(Path(approval).read_text())
    if permit.review_status=='pending' or not permit.institutional_review_documented or not permit.local_noncommercial_adult_photo_evaluation_permitted or not permit.approval_reference or not permit.approval_reference.strip():
        raise ValueError('Applicable institutional approval/exemption and permitted scope are not documented.')
    cohort=Cohort.model_validate_json(Path(manifest).read_text())
    if cohort.study_id!=permit.study_id: raise ValueError('Approval does not cover this study.')
    root=Path(image_root).resolve(strict=True)
    # Reject known historical collections even if an incorrect attestation says new.
    for old in ('data/stw','data/fairface_pseudolabels','data/mst_e','data/facet'):
        previous=(PROJECT/old).resolve()
        if root==previous or previous in root.parents: raise ValueError('Historical datasets are not a new participant cohort.')
    paths={}
    for participant in cohort.participants:
        for image in participant.images:
            relative=Path(image.path)
            if relative.is_absolute() or '..' in relative.parts: raise ValueError('Image paths must stay within the approved image root.')
            resolved=(root/relative).resolve(strict=True)
            if root not in resolved.parents or resolved.suffix.lower() not in ('.jpg','.jpeg','.png') or not resolved.is_file():
                raise ValueError('Invalid image path, extension or escaping symlink.')
            if resolved in paths.values(): raise ValueError('The same file is referenced more than once.')
            paths[image.image_id]=resolved
    return cohort,paths


def freeze(destination=FROZEN):
    destination=Path(destination)
    if (destination/'freeze.json').exists(): return verify_freeze(destination)
    selection=json.loads((PROJECT/'reports/pseudolabel_training/v3/selection_frozen.json').read_text())
    names={'mobilenet':'mobilenet_best.pt','xgboost':'xgboost_1_unweighted.joblib'}
    source=PROJECT/'models/pseudolabel_experiment/v3'
    for model,filename in names.items():
        key='mobilenet_small' if model=='mobilenet' else 'xgboost_1_unweighted'
        if digest(source/filename)!=selection['model_sha256'][key]: raise ValueError('Selected ML-6 artifact changed.')
    destination.mkdir(parents=True,exist_ok=True)
    for filename in names.values(): shutil.copy2(source/filename,destination/filename)
    # Pixel extraction/model definitions, including their transitive preprocessing.
    files=['src/pseudolabel_mobilenet.py','src/pseudolabel_experiment.py','src/academic_v2.py',
           'src/face.py','src/skin.py','src/features.py','src/quality.py','src/ml_schema.py']
    files+=['config/ML7_EVALUATION_PROTOCOL.md','config/ml7_cohort.schema.json']
    from src.ml_schema import dependencies
    from importlib.metadata import version
    versions={**dependencies(),**{n:version(n) for n in ('torch','torchvision','xgboost')}}
    old=set()
    verification=PROJECT/'data/fairface_pseudolabels/manifests/image_verification.jsonl'
    for line in verification.read_text().splitlines():
        row=json.loads(line)
        if row.get('status')=='verified': old.add(row['image_sha256'])
    import csv
    with (PROJECT/'reports/stw_pilot/full_face_manifest.csv').open() as handle:
        old.update(r['sha256'] for r in csv.DictReader(handle) if r.get('sha256'))
    save(destination/'prior_content_hashes.json',sorted(old))
    record={'schema_version':1,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'model_files':names,'artifact_sha256':{filename:digest(destination/filename) for filename in names.values()},
        'source_sha256':{path:digest(PROJECT/path) for path in files},
        'image_spec':IMAGE_SPEC,'features':FEATURES,'quality_policy':'crop_stable_v2',
        'normalization':'none','feature_definition_version':'skin-patches-v1',
        'training_partition_sha256':selection['partition_sha256'],'prediction_bounds':[1,10],
        'rounding':'floor(clip(prediction,1,10)+0.5)','baseline':'ML-6 XGBoost regressor, depth 5, unweighted',
        'prior_hash_index_sha256':digest(destination/'prior_content_hashes.json'),
        'dependencies':versions,'no_tuning_on_human_evaluation':True}
    save(destination/'freeze.json',record)
    return record


def verify_freeze(directory=FROZEN):
    directory=Path(directory); record=json.loads((directory/'freeze.json').read_text())
    for filename,expected in record['artifact_sha256'].items():
        if digest(directory/filename)!=expected: raise ValueError('Frozen model integrity mismatch.')
    for filename,expected in record['source_sha256'].items():
        if digest(PROJECT/filename)!=expected: raise ValueError('Frozen preprocessing/model source changed; revise the protocol explicitly.')
    if record['image_spec']!=IMAGE_SPEC or record['features']!=FEATURES or digest(directory/'prior_content_hashes.json')!=record['prior_hash_index_sha256']:
        raise ValueError('Frozen schema or history index changed.')
    from src.ml_schema import dependencies
    from importlib.metadata import version
    current={**dependencies(),**{n:version(n) for n in ('torch','torchvision','xgboost')}}
    if current!=record['dependencies']: raise ValueError('Dependency versions changed since freezing.')
    return record


def metrics(rows,model):
    attempted=len(rows); accepted=[r for r in rows if r['predictions'].get(model) is not None]
    base={'attempted':attempted,'accepted':len(accepted),'rejected':attempted-len(accepted),
          'rejection_rate':(attempted-len(accepted))/attempted if attempted else None}
    for key in ('exact_accuracy','macro_f1_all_10','balanced_accuracy_supported','mae','continuous_mae','off_by_one'):
        base[key]=None
    base['correct_per_attempted']=0. if attempted else None
    base['per_class']={str(c):{'accepted_images':0,'attempted_images':sum(r['reference_mst']==c for r in rows),
        'unique_participants':len({r['participant_id'] for r in rows if r['reference_mst']==c}),
        'precision':0.,'recall':None,'f1':0.,'rejected_images':sum(r['reference_mst']==c for r in rows),
        'rejection_rate':1. if any(r['reference_mst']==c for r in rows) else None} for c in range(1,11)}
    if not accepted: return base
    y=np.array([r['reference_mst'] for r in accepted]); continuous=np.clip([r['predictions'][model] for r in accepted],1,10); pred=rounded(continuous)
    confusion=np.bincount((y-1)*10+(pred-1),minlength=100).reshape(10,10)
    support=confusion.sum(1); predicted=confusion.sum(0); correct=np.diag(confusion)
    recall=np.divide(correct,support,out=np.zeros(10),where=support>0)
    precision=np.divide(correct,predicted,out=np.zeros(10),where=predicted>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(10),where=(precision+recall)>0)
    base.update(exact_accuracy=float(np.mean(y==pred)),macro_f1_all_10=float(np.mean(f1)),
        balanced_accuracy_supported=float(recall[support>0].mean()),mae=float(np.abs(y-pred).mean()),
        continuous_mae=float(np.abs(y-continuous).mean()),off_by_one=float(np.mean(np.abs(y-pred)<=1)),
        correct_per_attempted=float(np.sum(y==pred)/attempted),confusion_matrix=confusion.tolist())
    for c in range(1,11):
        attempted_rows=[r for r in rows if r['reference_mst']==c]
        base['per_class'][str(c)]={'accepted_images':int(support[c-1]),'attempted_images':len(attempted_rows),
            'unique_participants':len({r['participant_id'] for r in attempted_rows}),
            'precision':float(precision[c-1]),'recall':float(recall[c-1]) if support[c-1] else None,
            'f1':float(f1[c-1]),'rejected_images':len(attempted_rows)-int(support[c-1]),
            'rejection_rate':(len(attempted_rows)-int(support[c-1]))/len(attempted_rows) if attempted_rows else None}
    return base


def participant_means(rows,model):
    grouped=defaultdict(list)
    for row in rows: grouped[row['participant_id']].append(row)
    values=[metrics(group,model) for group in grouped.values()]
    keys=('exact_accuracy','mae','continuous_mae','off_by_one','rejection_rate','correct_per_attempted')
    return {key:{'mean':float(np.mean([v[key] for v in values if v[key] is not None])) if any(v[key] is not None for v in values) else None,
                 'participants_with_defined_metric':sum(v[key] is not None for v in values)} for key in keys}


def cluster_intervals(rows,resamples=2000,seed=71042):
    """Exploratory 95% percentile intervals; resample people, not photographs."""
    grouped=defaultdict(list)
    for row in rows: grouped[row['participant_id']].append(row)
    people=sorted(grouped)
    if len(people)<MIN_CI_PARTICIPANTS:
        return {'available':False,'reason':'Fewer than 20 independent participants; intervals suppressed.','participants':len(people)}
    if not 100<=resamples<=10000: raise ValueError('Use 100..10000 participant bootstrap resamples.')
    rng=np.random.default_rng(seed); distributions=defaultdict(list)
    accepted_people={m:len({r['participant_id'] for r in rows if r['predictions'].get(m) is not None}) for m in ('mobilenet','xgboost')}
    common_people=len({r['participant_id'] for r in rows if all(r['predictions'].get(m) is not None for m in ('mobilenet','xgboost'))})
    keys=('exact_accuracy','macro_f1_all_10','balanced_accuracy_supported','mae','continuous_mae','off_by_one','rejection_rate','correct_per_attempted')
    for _ in range(resamples):
        blocks=[]
        for replica,i in enumerate(rng.integers(0,len(people),len(people))):
            blocks.extend([{**row,'participant_id':str(replica)} for row in grouped[people[int(i)]]])
        aggregate={}
        for model in ('mobilenet','xgboost'):
            aggregate[model]=metrics(blocks,model)
            for key in keys:
                value=aggregate[model][key]
                enough=accepted_people[model]>=MIN_CI_PARTICIPANTS or key in ('rejection_rate','correct_per_attempted')
                if value is not None and enough: distributions[f'{model}.image_weighted.{key}'].append(value)
            for key,value in participant_means(blocks,model).items():
                enough=accepted_people[model]>=MIN_CI_PARTICIPANTS or key in ('rejection_rate','correct_per_attempted')
                if value['mean'] is not None and enough: distributions[f'{model}.participant_weighted.{key}'].append(value['mean'])
        # Paired differences use the same bootstrap participant draws and common accepted photos.
        common=[r for r in blocks if all(r['predictions'].get(m) is not None for m in ('mobilenet','xgboost'))]
        for key in ('exact_accuracy','mae','off_by_one'):
            a,b=metrics(common,'mobilenet')[key],metrics(common,'xgboost')[key]
            if a is not None and b is not None and common_people>=MIN_CI_PARTICIPANTS: distributions['paired_common.mobile_minus_xgb.'+key].append(a-b)
    return {'available':True,'method':'participant-cluster percentile bootstrap; exploratory, not guaranteed coverage',
        'participants':len(people),'seed':seed,'resamples':resamples,'confidence_level':.95,
        'accepted_participants':accepted_people,'common_accepted_participants':common_people,
        'conditional_interval_rule':'Suppress accepted-only/paired intervals when fewer than 20 relevant participants contributed accepted predictions.',
        'intervals':{key:{'low':float(np.percentile(v,2.5)),'high':float(np.percentile(v,97.5)),
                          'valid_resamples':len(v),'degenerate':bool(np.ptp(v)==0)} for key,v in distributions.items()}}


def lighting_consistency(rows,model):
    groups=defaultdict(list)
    for row in rows:
        if row['predictions'].get(model) is not None:
            groups[(row['participant_id'],row['camera_group'],row['lighting'])].append(row['predictions'][model])
    paired=defaultdict(list)
    for (person,camera,light),values in groups.items():
        neutral=groups.get((person,camera,'neutral_standard'))
        if light=='neutral_standard' or not neutral: continue
        a,b=float(np.mean(values)),float(np.mean(neutral))
        paired[light].append((person,abs(a-b),int(rounded([a])[0]==rounded([b])[0])))
    result={}
    for light in LIGHTS:
        if light=='neutral_standard': continue
        by_person=defaultdict(list)
        for person,shift,same in paired.get(light,[]): by_person[person].append((shift,same))
        result[light]={'paired_participants':len(by_person),
            'mean_absolute_shift':float(np.mean([np.mean([x[0] for x in values]) for values in by_person.values()])) if by_person else None,
            'rounded_consistency':float(np.mean([np.mean([x[1] for x in values]) for values in by_person.values()])) if by_person else None}
    return result


def summarize(rows,resamples=2000):
    participants=sorted({r['participant_id'] for r in rows}); report={'attempted_images':len(rows),'participants':len(participants),'models':{}}
    for model in ('mobilenet','xgboost'):
        report['models'][model]={'image_weighted':metrics(rows,model),'participant_weighted':participant_means(rows,model),
            'by_lighting':{light:metrics([r for r in rows if r['lighting']==light],model) for light in LIGHTS},
            'lighting_consistency':lighting_consistency(rows,model),
            'rejection_reasons':dict(Counter(r['rejections'].get(model,'unspecified') for r in rows if r['predictions'].get(model) is None))}
    common=[r for r in rows if all(r['predictions'].get(m) is not None for m in ('mobilenet','xgboost'))]
    report['common_accepted_comparison']={m:metrics(common,m) for m in ('mobilenet','xgboost')}
    report['participant_cluster_intervals']=cluster_intervals(rows,resamples)
    report['reference_kind']='independent human ratings, subjective reference; not scientifically verified ground truth'
    report['limitations']=['No tuning or calibration on this cohort.','Repeated photographs are not independent participants.',
        'Sparse per-class participant counts and degenerate intervals require caution.','Accuracy is conditional on accepted images; correct_per_attempted also counts rejections.']
    report['class_participant_coverage']={str(c):len({r['participant_id'] for r in rows if r['reference_mst']==c}) for c in range(1,11)}
    report['classes_with_fewer_than_20_participants']=[c for c,n in report['class_participant_coverage'].items() if n<20]
    return report


def evaluate(manifest,approval,image_root,output,frozen=FROZEN,resamples=2000):
    if not 100<=resamples<=10000: raise ValueError('Use 100..10000 participant bootstrap resamples.')
    cohort,paths=approved_inputs(manifest,approval,image_root)
    specification=verify_freeze(frozen); frozen=Path(frozen); output=Path(output)
    if output.exists(): raise ValueError('Use a new output directory; never overwrite a completed or interrupted evaluation.')
    # Audit content before any inference. No face-recognition/identity embeddings.
    known=set(json.loads((frozen/'prior_content_hashes.json').read_text())); seen=set(); prints=[]; near=[]
    for participant in cohort.participants:
        for photo in participant.images:
            sha=digest(paths[photo.image_id])
            if sha in known: raise ValueError('Historical content detected; not a new independent evaluation image.')
            if sha in seen: raise ValueError('Duplicate image bytes in cohort.')
            seen.add(sha); image=cv2.imread(str(paths[photo.image_id]))
            if image is not None:
                dh,ph,decoded=fingerprints(image)
                for oldperson,oldimage,a,b,c in prints:
                    if decoded==c: raise ValueError('Duplicate decoded image content in cohort.')
                    if (dh^a).bit_count()<=4 and (ph^b).bit_count()<=6:
                        if participant.participant_id!=oldperson: raise ValueError('Unresolved cross-participant probable photograph duplicate; review locally before evaluation.')
                        near.append([oldimage,photo.image_id])
                prints.append((participant.participant_id,photo.image_id,dh,ph,decoded))
    from src.pseudolabel_mobilenet import network,normalized,seed_all
    import torch
    import joblib
    seed_all()
    checkpoint=torch.load(frozen/specification['model_files']['mobilenet'],map_location='cpu',weights_only=False)
    if checkpoint['image_spec']!=specification['image_spec'] or checkpoint['partition_sha256']!=specification['training_partition_sha256']:
        raise ValueError('Frozen CNN schema mismatch.')
    cnn=network(pretrained=False).eval(); cnn.load_state_dict(checkpoint['model'])
    artifact=joblib.load(frozen/specification['model_files']['xgboost'])
    if artifact['features']!=FEATURES or artifact['normalization']!='none' or artifact['quality_policy']!='crop_stable_v2' or artifact['partition_sha256']!=specification['training_partition_sha256']:
        raise ValueError('Frozen XGBoost schema mismatch.')
    xgb=artifact['model']; output.mkdir(parents=True)
    save(output/'run.json',{'status':'started','manifest_sha256':digest(manifest),'approval_sha256':digest(approval),
        'freeze_sha256':digest(frozen/'freeze.json'),'evaluator_sha256':digest(__file__),
        'resamples':resamples,'cohort_kind':cohort.cohort_kind,'no_fitting':True})
    from src.academic_v2 import development_features
    from src.face import get_landmarks
    records=[]
    for participant in cohort.participants:
        for photo in participant.images:
            record={'participant_id':participant.participant_id,'image_id':photo.image_id,'lighting':photo.lighting,
                'camera_group':photo.camera_group,'reference_mst':participant.reference(),'predictions':{},'rejections':{}}
            points=[]
            def detector(image):
                pts,error=get_landmarks(image)
                if not points and pts is not None: points.append(pts)
                return pts,error
            result=development_features(paths[photo.image_id],detector=detector,requested_policy='crop_stable_v2')
            features=result['policies'].get('crop_stable_v2')
            if features is None:
                reason=result.get('failure') or result.get('policy_failures',{}).get('crop_stable_v2','preprocessing_rejection')
                record['rejections']={model:reason for model in ('mobilenet','xgboost')}
            else:
                for model in ('mobilenet','xgboost'):
                    try:
                        if model=='xgboost': value=float(xgb.predict([[features[f] for f in FEATURES]])[0])
                        else:
                            crop=face_input(cv2.imread(str(paths[photo.image_id])),points[0])
                            with torch.inference_mode(): value=float(cnn(normalized(crop).unsqueeze(0)).item())
                        if not np.isfinite(value): raise ValueError('Nonfinite prediction.')
                        record['predictions'][model]=float(np.clip(value,1,10))
                    except (ValueError,RuntimeError) as error:
                        record['rejections'][model]='model_or_input_failure:'+type(error).__name__
            records.append(record)
    report=summarize(records,resamples)
    report['human_annotation_spread']=dict(Counter(str(max(a.mst for a in p.annotations)-min(a.mst for a in p.annotations)) for p in cohort.participants))
    report['within_participant_similarity_candidates']=len(near)
    save(output/'aggregate.json',report)
    save(output/'participant_results.json',{p.participant_id:{m:metrics([r for r in records if r['participant_id']==p.participant_id],m) for m in ('mobilenet','xgboost')} for p in cohort.participants})
    save(output/'image_results.json',records)
    save(output/'within_participant_similarity.json',near)
    save(output/'run.json',{**json.loads((output/'run.json').read_text()),'status':'complete'})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','evaluate'])
    parser.add_argument('--manifest',type=Path); parser.add_argument('--approval',type=Path)
    parser.add_argument('--image-root',type=Path); parser.add_argument('--output',type=Path)
    parser.add_argument('--resamples',type=int,default=2000)
    args=parser.parse_args()
    if args.stage=='freeze': freeze(); print('Frozen model/preprocessing verified; no human evaluation performed.')
    else:
        if any(v is None for v in (args.manifest,args.approval,args.image_root,args.output)): parser.error('Evaluation requires manifest, approval, image-root and new output.')
        evaluate(args.manifest,args.approval,args.image_root,args.output,resamples=args.resamples)


if __name__=='__main__': main()
