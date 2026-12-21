"""ML-6 local research only: teacher agreement, never human-label accuracy.

No imports or integration from the live application. Original labels and inputs
are immutable. All learned artifacts, partitions and image caches are ignored.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import threading
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.ml_schema import FEATURES, PREPROCESSING_VERSION

ROOT = Path('models/pseudolabel_experiment/v3')
REPORT = Path('reports/pseudolabel_training/v3')
SEED = 61042
IMAGE_SPEC = {'version': 'mediapipe-face-hull-v1', 'size': 224,
              'padding': 0.05, 'background_rgb': [124, 116, 104],
              'normalization_mean': [.485, .456, .406],
              'normalization_std': [.229, .224, .225],
              'skin_regions': 'existing forehead/cheek anchors inside face hull',
              'colour_augmentation': False}


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


@contextmanager
def memory_sample():
    """Absolute process RSS, sampled each 20ms; not allocator/device memory."""
    process = psutil.Process(); stop = threading.Event()
    record = {'baseline_rss_bytes': process.memory_info().rss, 'peak_rss_bytes': 0}
    def sample():
        while not stop.is_set():
            record['peak_rss_bytes'] = max(record['peak_rss_bytes'], process.memory_info().rss)
            stop.wait(.02)
    worker = threading.Thread(target=sample, daemon=True); worker.start()
    try: yield record
    finally:
        record['peak_rss_bytes'] = max(record['peak_rss_bytes'], process.memory_info().rss)
        stop.set(); worker.join()


def rounded(values):
    return np.clip(np.floor(np.clip(np.asarray(values, float), 1, 10) + .5), 1, 10).astype(int)


def agreement(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if not len(y) or y.shape != prediction.shape or not np.isfinite(prediction).all() or not np.isfinite(y).all():
        raise ValueError('Empty, incompatible or nonfinite predictions.')
    pred = np.clip(prediction, 1, 10); target, classes = rounded(y), rounded(pred)
    supported = sorted(set(target))
    recalls = recall_score(target, classes, labels=supported, average=None, zero_division=0)
    return {'samples': len(y), 'continuous_mae': float(np.abs(y-pred).mean()),
            'rmse': float(np.sqrt(np.mean((y-pred)**2))),
            'rounded_accuracy': float(np.mean(target == classes)),
            'macro_f1_all_10': float(f1_score(target, classes, labels=range(1,11), average='macro', zero_division=0)),
            'balanced_accuracy_supported': float(np.mean(recalls)),
            'off_by_one': float(np.mean(np.abs(target-classes) <= 1)),
            'per_class': classification_report(target, classes, labels=list(range(1,11)), output_dict=True, zero_division=0),
            'target_kind': 'teacher_pseudolabel_not_human_ground_truth',
            'raw_target_outside_1_10': int(np.sum((y < 1) | (y > 10)))}


def weights(y, sd, mode):
    """Positive bounded weights, estimated from training only; no row removal."""
    y, sd = np.asarray(y, float), np.asarray(sd, float)
    if mode not in ('unweighted', 'disagreement', 'combined'): raise ValueError('Unknown weight mode.')
    if len(y) != len(sd) or not len(y) or not np.isfinite(y).all() or not np.isfinite(sd).all() or (sd < 0).any():
        raise ValueError('Invalid teacher disagreement.')
    result = np.ones(len(y))
    if mode != 'unweighted': result *= np.clip(1 / (1 + sd/max(float(np.median(sd)), .01)), .25, 1)
    if mode == 'combined':
        counts = Counter(rounded(y)); inverse = np.array([1/np.sqrt(counts[c]) for c in rounded(y)])
        result *= np.clip(inverse / np.mean(inverse), .5, 4)
    return result / np.mean(result)


class OrdinalRegressor(RegressorMixin, BaseEstimator):
    """Nine weighted logistic exceedance heads; monotone cumulative expectation.

    Discrete head targets use half-up bounded bins. Continuous regression
    baselines instead fit untouched continuous labels. Scores are uncalibrated.
    """
    def __init__(self, C=1.): self.C = C
    def fit(self, X, y, sample_weight=None):
        self.n_features_in_ = X.shape[1]; self.heads_ = []
        target = rounded(y)
        for cut in range(1,10):
            binary = (target > cut).astype(int)
            if len(np.unique(binary)) == 1: self.heads_.append(float(binary[0]))
            else:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000, random_state=SEED))
                model.fit(X, binary, logisticregression__sample_weight=sample_weight)
                self.heads_.append(model)
        return self
    def predict(self, X):
        p = np.column_stack([np.full(len(X), head) if isinstance(head,float) else head.predict_proba(X)[:,1] for head in self.heads_])
        return 1 + np.minimum.accumulate(p, axis=1).sum(axis=1)


def fingerprints(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9,8), interpolation=cv2.INTER_AREA)
    dh = sum(int(v)<<i for i,v in enumerate((small[:,1:] > small[:,:-1]).ravel()))
    dct = cv2.dct(cv2.resize(gray, (32,32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()[1:]
    ph = sum(int(v)<<i for i,v in enumerate(dct > np.median(dct)))
    return dh, ph, hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()


def duplicate_groups(fingerprints_):
    """Connected conservative photograph-similarity groups, not person IDs."""
    parent = list(range(len(fingerprints_))); edges = []
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i,(dh,ph,decoded) in enumerate(fingerprints_):
        for j in range(i):
            a,b,c = fingerprints_[j]
            exact = decoded == c
            if exact or ((dh^a).bit_count() <= 4 and (ph^b).bit_count() <= 6):
                parent[find(i)] = find(j); edges.append({'i':i,'j':j,'kind':'decoded_exact' if exact else 'probable_similarity'})
    return np.array([find(i) for i in range(len(parent))]), edges


def split_groups(y, groups, prior, seed=SEED):
    """70/15/15 approximately, strata/group-aware; all prior-linked groups train.

    Rare strata with >=3 independent image groups reserve one per partition.
    Group membership is indivisible even if it spans score bins.
    """
    y,groups,prior = rounded(y),np.asarray(groups),np.asarray(prior,bool)
    rng = np.random.default_rng(seed); result = np.full(len(y),'', dtype='<U5')
    forced = set(groups[prior]); candidates = []
    for group in sorted(set(groups)):
        ids = np.flatnonzero(groups == group)
        if group in forced: result[ids] = 'train'
        else: candidates.append((group, int(np.median(y[ids])), len(ids)))
    for label in range(1,11):
        members = [r for r in candidates if r[1] == label]; rng.shuffle(members)
        counts = {'train':0,'val':0,'test':0}; total = sum(r[2] for r in members)
        for pos,(group,_,size) in enumerate(members):
            if pos < 3 and len(members) >= 3: part = ('train','val','test')[pos]
            else: part = max(counts, key=lambda s: total*{'train':.7,'val':.15,'test':.15}[s]-counts[s])
            result[groups==group] = part; counts[part] += size
    if (result=='').any() or set(result) != {'train','val','test'}: raise ValueError('Cannot form three partitions.')
    for group in set(groups):
        if len(set(result[groups==group])) != 1: raise ValueError('Duplicate leakage.')
    if np.any(result[prior] != 'train'): raise ValueError('Prior records leaked into evaluation.')
    return result


def face_input(image, points):
    """Spatial face hull, no intensity/skin-colour cutoff or colour correction."""
    if image is None or points is None or len(points)<468 or not np.isfinite(points).all():
        raise ValueError('Valid image and MediaPipe landmarks required.')
    h,w = image.shape[:2]; pts = np.asarray(points[:468],np.int32)
    x,y,bw,bh = cv2.boundingRect(pts); pad = int(max(bw,bh)*IMAGE_SPEC['padding'])
    left,top,right,bottom = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
    if min(right-left,bottom-top)<16: raise ValueError('Insufficient face resolution.')
    mask = np.zeros((h,w),np.uint8); cv2.fillConvexPoly(mask,cv2.convexHull(pts),255)
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB); rgb[mask==0] = IMAGE_SPEC['background_rgb']
    crop = rgb[top:bottom,left:right]; side=max(crop.shape[:2])
    canvas=np.full((side,side,3),IMAGE_SPEC['background_rgb'],np.uint8)
    oy,ox=(side-crop.shape[0])//2,(side-crop.shape[1])//2
    canvas[oy:oy+crop.shape[0],ox:ox+crop.shape[1]]=crop
    return cv2.resize(canvas,(224,224),interpolation=cv2.INTER_AREA)


def review_prior_candidates():
    """Keep every filename ambiguity explicit, including failed extraction rows."""
    links=[json.loads(line) for line in Path('data/fairface_pseudolabels/manifests/prior_experiment_overlap.jsonl').read_text().splitlines()]
    acquired={r['image_sha256']:r for r in map(json.loads,Path('data/fairface_pseudolabels/manifests/image_verification.jsonl').read_text().splitlines())}
    partitions=pd.read_csv(REPORT/'partitions.csv'); accepted=set(partitions.image_sha256)
    old=pd.read_csv('reports/stw_pilot/full_face_manifest.csv'); old=old[old.source_dataset=='FairFace']
    items=[]
    for link in links:
        if link['link_kind']=='no_exact_or_filename_link': continue
        record=acquired[link['image_sha256']]; stem=Path(record.get('source_image_path','')).stem
        candidates=old[old.original_image_id.map(lambda name: Path(name).stem.lstrip('0')==stem.lstrip('0') and '/train/' in name.replace('\\','/'))]
        current=cv2.imread(str(Path('data/fairface_pseudolabels/images')/(link['image_sha256']+'.jpg')))
        dh,ph,decoded=fingerprints(current); matches=[]
        for _,row in candidates.iterrows():
            im=cv2.imread(row.image_path)
            if im is None: matches.append({'prior_image':row.image_path,'status':'unreadable'}); continue
            a,b,c=fingerprints(im); same=decoded==c; probable=(dh^a).bit_count()<=6 and (ph^b).bit_count()<=8
            matches.append({'prior_image':row.image_path,'prior_split':row.split,'dhash_distance':(dh^a).bit_count(),
                'phash_distance':(ph^b).bit_count(),'status':'decoded_exact' if same else 'probable_photograph_match' if probable else 'unresolved_crop_or_basename_difference'})
        items.append({**link,'accepted_common_cohort':link['image_sha256'] in accepted,'candidates':matches,
            'action':'training_only_including_connected_group' if link['image_sha256'] in accepted else 'not_in_feature_cohort',
            'identity_claim':False})
    save(REPORT/'all_84_candidate_review.json',items)


def prepare():
    """Revalidate bytes, prepare common cohort, audit old FairFace photograph links."""
    ROOT.mkdir(parents=True,exist_ok=True); REPORT.mkdir(parents=True,exist_ok=True)
    feature_file=Path('data/fairface_pseudolabels/manifests/features.csv')
    if (REPORT/'partitions.csv').exists():
        frozen=json.loads((REPORT/'preparation.json').read_text())
        if frozen['features_sha256']!=digest(feature_file): raise ValueError('Frozen feature file changed.')
        review_prior_candidates()
        return
    frame=pd.read_csv(feature_file)
    if list(frame.columns[-9:]) != FEATURES or not np.isfinite(frame[FEATURES].to_numpy()).all(): raise ValueError('Incompatible features.')
    if not frame['feature_definition_version'].eq(PREPROCESSING_VERSION).all() or not frame['normalization'].eq('none').all() or not frame['quality_policy'].eq('crop_stable_v2').all():
        raise ValueError('Incompatible preprocessing.')
    prior_links={r['image_sha256']:r for r in map(json.loads,Path('data/fairface_pseudolabels/manifests/prior_experiment_overlap.jsonl').read_text().splitlines())}
    from src.face import get_landmarks
    images=np.lib.format.open_memmap(ROOT/'cache/face_inputs.partial.npy',mode='w+',dtype=np.uint8,shape=(len(frame),224,224,3))
    accepted=[]; prints=[]; failures=[]; prior=[]; started=perf_counter()
    for _,row in frame.iterrows():
        path=Path(row.image_path)
        if digest(path)!=row.image_sha256: raise ValueError('Image hash mismatch.')
        image=cv2.imread(str(path)); points,error=get_landmarks(image)
        if error: failures.append({'image_sha256':row.image_sha256,'failure':error}); continue
        try: crop=face_input(image,points)
        except ValueError as exc: failures.append({'image_sha256':row.image_sha256,'failure':str(exc)}); continue
        images[len(accepted)]=crop; accepted.append(row.to_dict()); prints.append(fingerprints(image))
        prior.append(prior_links[row.image_sha256]['link_kind']!='no_exact_or_filename_link')
        if len(accepted)%500==0: print('prepared faces',len(accepted),flush=True)
    images.flush(); del images
    # Compact the cache if deterministic re-detection rejects anything.
    partial=np.load(ROOT/'cache/face_inputs.partial.npy',mmap_mode='r')
    final=np.lib.format.open_memmap(ROOT/'cache/face_inputs.npy',mode='w+',dtype=np.uint8,shape=(len(accepted),224,224,3))
    for start in range(0,len(accepted),128): final[start:start+128]=partial[start:start+128]
    final.flush(); del final,partial
    (ROOT/'cache/face_inputs.partial.npy').unlink()
    old=pd.read_csv('reports/stw_pilot/full_face_manifest.csv'); old=old[old.source_dataset=='FairFace']
    old_prints=[]
    for _,row in old.iterrows():
        image=cv2.imread(row.image_path)
        if image is not None: old_prints.append((row.image_path,row.split,*fingerprints(image)))
    prior_details=[]
    for i,(dh,ph,dec) in enumerate(prints):
        matches=[{'path':path,'old_split':split,'kind':'decoded_exact' if dec==c else 'probable_similarity'} for path,split,a,b,c in old_prints if dec==c or ((dh^a).bit_count()<=6 and (ph^b).bit_count()<=8)]
        if matches: prior[i]=True
        if prior[i]: prior_details.append({'image_sha256':accepted[i]['image_sha256'],'existing_filename_candidate':prior_links[accepted[i]['image_sha256']]['link_kind'],'image_matches':matches})
    groups,edges=duplicate_groups(prints); frame=pd.DataFrame(accepted)
    frame['image_index']=range(len(frame)); frame['duplicate_group']=groups; frame['prior_link']=prior
    frame['split']=split_groups(frame.mst_r5,groups,prior)
    frame.to_csv(REPORT/'partitions.csv',index=False)
    save(REPORT/'duplicate_edges.json',edges); save(REPORT/'prior_overlap_review.json',prior_details)
    save(REPORT/'image_preparation_failures.json',failures)
    stats={part:{'images':len(sub),'groups':sub.duplicate_group.nunique(),'teacher_bins':dict(Counter(map(str,rounded(sub.mst_r5))))} for part,sub in frame.groupby('split')}
    save(REPORT/'preparation.json',{'features_sha256':digest(feature_file),'partition_sha256':digest(REPORT/'partitions.csv'),
         'common_cohort':len(frame),'prior_linked_accepted':sum(prior),'prior_fairface_crops_screened':len(old_prints),
         'near_duplicate_edges':len(edges),'duplicate_groups':len(set(groups)),'partitions':stats,
         'preparation_seconds':perf_counter()-started,'identity_independence':'unverified; photograph screening only',
         'image_spec':IMAGE_SPEC,'seed':SEED,'targets':'original unclipped mst_r5; outputs clipped 1..10',
         'fresh_human_evaluation':False})
    print('Preparation complete',stats,flush=True)
    review_prior_candidates()


def candidate(family,level):
    if family=='xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=250 if level==0 else 500,max_depth=3 if level==0 else 5,learning_rate=.04,
                            min_child_weight=5,reg_lambda=5,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=SEED,tree_method='hist')
    if family=='catboost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=300 if level==0 else 600,depth=4 if level==0 else 6,learning_rate=.04,
                                 loss_function='RMSE',random_seed=SEED,thread_count=4,verbose=False,allow_writing_files=False)
    if family=='random_forest':
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=200,max_depth=10 if level==0 else None,min_samples_leaf=5 if level==0 else 2,n_jobs=4,random_state=SEED)
    if family=='ordinal': return OrdinalRegressor(C=.1 if level==0 else 1.)
    raise ValueError('Unknown family.')


def bundle(model,name,extra=None):
    return {'model':model,'experimental_academic':True,'target':'continuous_teacher_pseudolabel',
            'features':FEATURES,'normalization':'none','preprocessing_version':PREPROCESSING_VERSION,
            'quality_policy':'crop_stable_v2','output_clipping':[1,10],
            'partition_sha256':digest(REPORT/'partitions.csv'),'name':name,**(extra or {})}


def load_frame():
    expected=json.loads((REPORT/'preparation.json').read_text())
    if digest(REPORT/'partitions.csv')!=expected['partition_sha256']:
        raise ValueError('Frozen partitions changed.')
    frame=pd.read_csv(REPORT/'partitions.csv')
    if not np.isfinite(frame[FEATURES+['mst_r5','r5_member_sd']].to_numpy()).all() or (frame.r5_member_sd<0).any():
        raise ValueError('Invalid numerical schema.')
    if not frame.feature_definition_version.eq(PREPROCESSING_VERSION).all() or not frame.normalization.eq('none').all() or not frame.quality_policy.eq('crop_stable_v2').all():
        raise ValueError('Incompatible preprocessing.')
    if frame.image_sha256.duplicated().any() or frame.groupby('duplicate_group').split.nunique().max()!=1:
        raise ValueError('Duplicate leakage.')
    if set(frame.split)!={'train','val','test'} or frame.loc[frame.prior_link,'split'].ne('train').any():
        raise ValueError('Invalid partitions or historical overlap leakage.')
    return frame


def feature_train():
    frame=load_frame(); train=frame[frame.split=='train']; val=frame[frame.split=='val']
    X=train[FEATURES].to_numpy(); y=train.mst_r5.to_numpy(); results=[]
    for family in ('xgboost','catboost','random_forest','ordinal'):
        family_results=[]
        for level in (0,1):
            for mode in ('unweighted','disagreement','combined'):
                name=f'{family}_{level}_{mode}'; checkpoint=ROOT/(name+'.joblib'); result_file=REPORT/(name+'.json')
                if result_file.exists(): record=json.loads(result_file.read_text())
                else:
                    model=candidate(family,level); w=weights(y,train.r5_member_sd,mode); started=perf_counter()
                    with memory_sample() as memory: model.fit(X,y,sample_weight=w)
                    record={'name':name,'family':family,'level':level,'weight_mode':mode,'train_seconds':perf_counter()-started,
                            'memory':memory,'validation':agreement(val.mst_r5,model.predict(val[FEATURES].to_numpy())),
                            'weight_summary_by_bin':{str(c):{'count':int(np.sum(rounded(y)==c)),'mean':float(w[rounded(y)==c].mean()),'minimum':float(w[rounded(y)==c].min())} for c in sorted(set(rounded(y)))}}
                    joblib.dump(bundle(model,name),checkpoint); record['model_bytes']=checkpoint.stat().st_size
                    save(result_file,record)
                results.append(record); family_results.append(record)
                print(name,record['validation']['continuous_mae'],record['validation']['macro_f1_all_10'],flush=True)
        winner=min(family_results,key=lambda r:(r['validation']['continuous_mae'],-r['validation']['macro_f1_all_10'],r['model_bytes']))
        save(REPORT/(family+'_selected.json'),winner)
    save(REPORT/'feature_comparison.json',results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','features','deep','evaluate','benchmark'])
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--head-epochs',type=int,default=8)
    parser.add_argument('--fine-epochs',type=int,default=8)
    parser.add_argument('--model')
    args=parser.parse_args()
    if args.stage=='prepare': prepare()
    elif args.stage=='features': feature_train()
    elif args.stage=='deep':
        from src.pseudolabel_mobilenet import train
        train(args.batch_size,args.head_epochs,args.fine_epochs)
    elif args.stage=='evaluate':
        from src.pseudolabel_evaluation import evaluate
        evaluate()
    elif args.stage=='benchmark':
        from src.pseudolabel_evaluation import benchmark
        benchmark(args.model)


if __name__=='__main__':
    # Persist estimator classes under their importable module, not __main__.
    from src.pseudolabel_experiment import main as run
    run()
