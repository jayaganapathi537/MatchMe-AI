"""ML-4 research experiment. Development-only; live pipeline is unchanged."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import hashlib
import json

import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import compute_features
from src.ml_schema import FEATURES
from src.quality import check_quality
from src.skin import get_skin_mask, extract_skin_pixels

POLICIES = ('strict_v1', 'crop_stable_v2', 'adaptive_stable_v2')
# Predeclared repeatability screens; these are not skin-colour thresholds.
MAX_LANDMARK_MOVEMENT = .05  # median displacement / detected face width
MAX_LAB_DRIFT = 3.0  # displacement of the patch LAB median after spatial resampling


def failure_group(message):
    text=message.lower()
    if 'face found' in text or 'face is too small' in text or 'landmark' in text:return 'face_detection'
    if 'skin pixels' in text:return 'insufficient_skin_pixels'
    if 'resolution' in text:return 'resolution'
    if 'colour cast' in text:return 'colour_cast'
    if any(word in text for word in ('blurry','exposed','quality')):return 'quality'
    return 'other'


def adaptive_pixels(image, points):
    """Spatial face-hull constrained patches, excluding eyes/mouth; no colour cutoffs."""
    pixels,error=extract_skin_pixels(image,points)
    if error:raise ValueError(error)
    height,width=image.shape[:2]
    face_width=float(np.linalg.norm(points[234]-points[454]))
    mask=np.zeros((height,width),np.uint8)
    # Size scales with face dimensions, not pixel intensity or assigned MST.
    radius=max(2,int(face_width*.06))
    for index in (151,9,117,50,346,280):
        x,y=points[index]
        cv2.circle(mask,(int(x),int(y)),radius,255,-1)
    hull=np.zeros_like(mask)
    cv2.fillConvexPoly(hull,cv2.convexHull(points[:468].astype(np.int32)),255)
    mask=cv2.bitwise_and(mask,hull)
    holes=np.zeros_like(mask)
    for indices in ([33,160,158,133,153,144],[362,385,387,263,373,380],[61,40,0,267,291,321,17,84]):
        cv2.fillConvexPoly(holes,cv2.convexHull(points[indices].astype(np.int32)),255)
    holes=cv2.dilate(holes,np.ones((3,3),np.uint8))
    mask[holes>0]=0
    selected=image[mask>0]
    if len(selected)<100:raise ValueError('Not enough skin pixels after spatial constraints.')
    return selected


def development_features(path, detector=None, requested_policy=None):
    """Return policy-specific nine features and diagnostics for one dev image.

    For crop-aware policies a blur warning can be overridden only after a second
    face detection and feature repeatability check. Other quality issues remain
    hard failures. Original decoded pixels are never normalized or relabelled.
    """
    if requested_policy is not None and requested_policy not in POLICIES:
        raise ValueError("Unknown research preprocessing policy.")
    if detector is None:
        from src.face import get_landmarks
        detector=get_landmarks
    started=perf_counter();image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:return {'failure':'Unreadable image','policies':{},'seconds':perf_counter()-started}
    quality=check_quality(image)
    result={'blur':quality.get('blur'),'quality_issues':quality['issues'],'policies':{},'policy_failures':{},'seconds':0.}
    hard=[issue for issue in quality['issues'] if issue!='Photo appears blurry.']
    if hard:result['failure']='; '.join(hard);result['seconds']=perf_counter()-started;return result
    points,error=detector(image)
    if error:result['failure']=error;result['seconds']=perf_counter()-started;return result
    pixels,error=extract_skin_pixels(image,points)
    if error:result['failure']=error;result['seconds']=perf_counter()-started;return result
    baseline=compute_features(pixels)
    if quality['passed']:
        result['policies']['strict_v1']=baseline
        if requested_policy=='crop_stable_v2':
            result['policies']['crop_stable_v2']=baseline
            result['seconds']=perf_counter()-started
            return result
    # 224px scale gives a fixed, milder resolution perturbation of 300px exports.
    height,width=image.shape[:2]
    resized=cv2.resize(image,(max(1,round(width*.75)),max(1,round(height*.75))),interpolation=cv2.INTER_AREA)
    second,error=detector(resized)
    stable=False
    if not error:
        scaled=second*np.array([width/resized.shape[1],height/resized.shape[0]])
        face_width=max(1.,float(np.linalg.norm(points[234]-points[454])))
        movement=float(np.median(np.linalg.norm(points[:468]-scaled[:468],axis=1))/face_width)
        repeated,error=extract_skin_pixels(resized,second)
        if not error:
            repeated_features=compute_features(repeated)
            drift=float(np.linalg.norm(np.array([baseline[k] for k in ('L','a','b')])-np.array([repeated_features[k] for k in ('L','a','b')])))
            result.update(landmark_movement=movement,lab_drift=drift)
            stable=movement<=MAX_LANDMARK_MOVEMENT and drift<=MAX_LAB_DRIFT
    if not quality['passed'] and not stable:
        result['policy_failures']['crop_stable_v2']='Blur warning with failed landmark/feature repeatability.'
        result['policy_failures']['adaptive_stable_v2']=result['policy_failures']['crop_stable_v2']
    else:
        result['policies']['crop_stable_v2']=baseline
        if requested_policy=='crop_stable_v2':
            result['seconds']=perf_counter()-started
            return result
        # Adaptive sampling must separately pass the same colour-repeatability screen.
        try:
            adaptive=compute_features(adaptive_pixels(image,points))
            if error or not stable:
                raise ValueError('Adaptive sampling lacks stable rescaled landmarks.')
            smaller=compute_features(adaptive_pixels(resized,second))
            drift=float(np.linalg.norm(np.array([adaptive[k] for k in ('L','a','b')])-np.array([smaller[k] for k in ('L','a','b')])))
            if drift>MAX_LAB_DRIFT:raise ValueError('Adaptive skin features unstable across resolution.')
            result['policies']['adaptive_stable_v2']=adaptive
        except ValueError as exception:result['policy_failures']['adaptive_stable_v2']=str(exception)
    result['seconds']=perf_counter()-started
    return result


class OrdinalThresholdClassifier(ClassifierMixin,BaseEstimator):
    """Nine P(MST>k) logistic heads; constants for unsupported thresholds.

    Minimum accumulation enforces monotonic threshold scores. The resulting
    ordinal score is rounded to MST-1..10. Heads are class-weighted and
    uncalibrated; this does not create missing training labels.
    """
    def __init__(self,C=1.):self.C=C

    def fit(self,X,y):
        self.classes_=np.array(sorted(set(y)));self.n_features_in_=X.shape[1];self.heads_=[]
        for threshold in range(1,10):
            target=(np.asarray(y)>threshold).astype(int)
            if len(np.unique(target))<2:self.heads_.append(float(target[0]))
            else:self.heads_.append(make_pipeline(StandardScaler(),LogisticRegression(C=self.C,class_weight='balanced',max_iter=2000,random_state=42)).fit(X,target))
        return self

    def predict_continuous(self,X):
        exceed=np.column_stack([np.full(len(X),head) if isinstance(head,float) else head.predict_proba(X)[:,1] for head in self.heads_])
        return 1+np.minimum.accumulate(exceed,axis=1).sum(axis=1)

    def predict(self,X):return np.clip(np.rint(self.predict_continuous(X)),1,10).astype(int)


class BoundedMSTRegressor(ClassifierMixin,BaseEstimator):
    def __init__(self,max_depth=3):self.max_depth=max_depth

    def fit(self,X,y):
        from xgboost import XGBRegressor
        from sklearn.utils.class_weight import compute_sample_weight
        self.model_=XGBRegressor(n_estimators=150,max_depth=self.max_depth,learning_rate=.05,random_state=42,n_jobs=4,tree_method='hist')
        self.model_.fit(X,y,sample_weight=compute_sample_weight('balanced',y))
        self.classes_=np.array(sorted(set(y)));self.n_features_in_=X.shape[1]
        return self

    def predict(self,X):return np.clip(np.rint(self.model_.predict(X)),1,10).astype(int)


def three_group_labels(y):
    """Predeclared experimental groups: 1–3, 4–6, 7–10; not ten-class metrics."""
    y=np.asarray(y)
    if not np.isin(y,np.arange(1,11)).all():raise ValueError('Invalid MST labels.')
    return np.where(y<=3,0,np.where(y<=6,1,2))


def make_candidate(name):
    from src.train import EncodedBoostingClassifier
    from xgboost import XGBClassifier
    if name.startswith('ordinal_'):return OrdinalThresholdClassifier(C=float(name.split('_')[1]))
    if name.startswith('regression_'):return BoundedMSTRegressor(max_depth=int(name.split('_')[1]))
    depth=3 if name=='baseline_xgb' else int(name.split('_')[1])
    return EncodedBoostingClassifier(XGBClassifier(n_estimators=200 if name=='baseline_xgb' else 250,
        max_depth=depth,learning_rate=.05,min_child_weight=1 if name=='baseline_xgb' else 3,
        reg_lambda=1 if name=='baseline_xgb' else 5,subsample=.9,colsample_bytree=.9,
        n_jobs=4,random_state=42,tree_method='hist'))


def fit_candidate(model,X,y):
    from src.train import EncodedBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    if isinstance(model,EncodedBoostingClassifier):model.fit(X,y,sample_weight=compute_sample_weight('balanced',y))
    else:model.fit(X,y)
    return model


def metrics(y,pred,labels=tuple(range(1,11))):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score
    y,pred=np.asarray(y),np.asarray(pred)
    return {'samples':len(y),'accuracy':float(accuracy_score(y,pred)),
        'macro_f1':float(f1_score(y,pred,labels=list(labels),average='macro',zero_division=0)),
        'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'per_class_recall':{str(label):float(value) for label,value in zip(labels,recall_score(y,pred,labels=list(labels),average=None,zero_division=0))},
        'off_by_one':float(np.mean(np.abs(y-pred)<=1)), 'mae':float(np.mean(np.abs(y-pred)))}


def compare_development(checkpoint,output_dir,model_dir):
    """Selection/ablation on grouped development folds; no held-out test access."""
    import csv
    import joblib
    from sklearn.model_selection import StratifiedGroupKFold
    from src.stw_adapter import image_fingerprint
    records=[json.loads(line) for line in Path(checkpoint).read_text().splitlines()]
    if any(row['split']=='test' for row in records):raise ValueError('Historical test records must not enter ML-4 development.')
    root,models=Path(output_dir),Path(model_dir);models.mkdir(parents=True,exist_ok=False)
    # Conservative near-duplicate connected groups among development images only.
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    hashes=[]
    for row in records:
        _,dh=image_fingerprint(row['image_path'])
        image=cv2.imread(row['image_path'],cv2.IMREAD_GRAYSCALE)
        dct=cv2.dct(cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()[1:]
        ph=sum(int(bit)<<i for i,bit in enumerate(dct>np.median(dct)))
        hashes.append((dh,ph))
    candidate_edges=0
    for i in range(len(records)):
        for j in range(i):
            same_person=records[i]['person_id']==records[j]['person_id'] and records[i]['source_dataset']==records[j]['source_dataset']
            near=(hashes[i][0]^hashes[j][0]).bit_count()<=4 and (hashes[i][1]^hashes[j][1]).bit_count()<=6
            if same_person or records[i]['sha256']==records[j]['sha256'] or near:
                parent[find(i)]=find(j);candidate_edges+=1
    groups=np.array([find(i) for i in range(len(records))]);y=np.array([r['mst'] for r in records])
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    folds=list(splitter.split(np.zeros((len(y),1)),y,groups));fold_id={int(index):fold for fold,(_,held) in enumerate(folds) for index in held}
    with (root/'development_groups.csv').open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['image_path','group','fold','mst']);writer.writeheader()
        writer.writerows({'image_path':r['image_path'],'group':int(groups[i]),'fold':fold_id[i],'mst':r['mst']} for i,r in enumerate(records))
    candidates=['baseline_xgb','optimized_2','optimized_3','optimized_4','ordinal_0.1','ordinal_1.0','ordinal_10.0','regression_2','regression_3','regression_4']
    all_results=[];oof_store={}
    def cv(policy,name,feature_names=FEATURES,cohort=None):
        eligible=np.array([i for i,r in enumerate(records) if policy in r['policies'] and (cohort is None or i in cohort)])
        features=np.array([[records[i]['policies'][policy][f] for f in feature_names] for i in eligible]);targets=y[eligible]
        positions={int(original):pos for pos,original in enumerate(eligible)};predicted=np.zeros(len(eligible),int);fold_results=[]
        started=perf_counter()
        for train,held in folds:
            training=[positions[int(i)] for i in train if i in positions];validation=[positions[int(i)] for i in held if i in positions]
            if not training or not validation:continue
            model=fit_candidate(make_candidate(name),features[training],targets[training])
            predicted[validation]=model.predict(features[validation])
            fold_results.append(metrics(targets[validation],predicted[validation]))
        if np.any(predicted==0):raise ValueError('Incomplete out-of-fold predictions.')
        score=metrics(targets,predicted)
        score.update(policy=policy,model=name,feature_names=list(feature_names),acceptance=len(eligible)/len(records),
            cv_seconds=perf_counter()-started,fold_results=fold_results,
            correct_per_all_development=float(np.sum(predicted==targets)/len(records)))
        return score,(eligible,targets,predicted)
    for policy in POLICIES:
        for name in candidates:
            score,predictions=cv(policy,name);all_results.append(score);oof_store[(policy,name)]=predictions
            print(f"{policy} {name}: accepted={score['samples']}, CV macro F1={score['macro_f1']:.4f}",flush=True)
    # Freeze choice using only grouped development OOF results.
    selected=max(all_results,key=lambda row:(row['macro_f1'],row['balanced_accuracy'],-row['mae']))
    policy,name=selected['policy'],selected['model']
    matched={i for i,r in enumerate(records) if 'strict_v1' in r['policies'] and policy in r['policies']}
    matched_scores=[cv('strict_v1','baseline_xgb',cohort=matched)[0],cv(policy,name,cohort=matched)[0]]
    ablations=[]
    for subset in [FEATURES,['L','a','b'],['L','a','b','a_std','b_std'],[f for f in FEATURES if f!='ita']]:
        ablations.append(cv(policy,name,feature_names=subset)[0])
    eligible,targets,predictions=oof_store[(policy,name)]
    X=np.array([[records[i]['policies'][policy][f] for f in FEATURES] for i in eligible])
    final=fit_candidate(make_candidate(name),X,targets)
    bundle={'model':final,'features':FEATURES,'quality_policy':policy,'target':'MST_1_to_10',
        'preprocessing_version':'skin-patches-v1' if policy!='adaptive_stable_v2' else 'skin-patches-adaptive-v2',
        'normalization':'none','experimental_academic':True,'no_production':True,
        'selection':'Grouped development OOF macro F1 only; no new final test available.',
        'fitted_classes':list(map(int,sorted(set(targets)))),'limitations':['Record/duplicate groups are not verified real identities.','No fresh independent final holdout.','No reliable ten-class coverage.'],
        'development_image_hashes':[records[i]['sha256'] for i in eligible]}
    path=models/'selected_model.joblib';joblib.dump(bundle,path)
    # OOF permutation importance avoids reporting training-set importance as validation evidence.
    rng=np.random.default_rng(42);importance={f:[] for f in FEATURES}
    for train,held in folds:
        train=[j for j,i in enumerate(eligible) if i in set(train)];held=[j for j,i in enumerate(eligible) if i in set(held)]
        fitted=fit_candidate(make_candidate(name),X[train],targets[train]);baseline=metrics(targets[held],fitted.predict(X[held]))['macro_f1']
        for col,feature in enumerate(FEATURES):
            for _ in range(3):
                shuffled=X[held].copy();shuffled[:,col]=rng.permutation(shuffled[:,col])
                importance[feature].append(baseline-metrics(targets[held],fitted.predict(shuffled))['macro_f1'])
    permutation={feature:{'mean_macro_f1_drop':float(np.mean(values)),'std':float(np.std(values))} for feature,values in importance.items()}
    group_predictions=np.zeros(len(targets),int);group_target=three_group_labels(targets)
    for train,held in folds:
        tr=[j for j,i in enumerate(eligible) if i in set(train)];va=[j for j,i in enumerate(eligible) if i in set(held)]
        fitted=fit_candidate(make_candidate('baseline_xgb'),X[tr],group_target[tr]);group_predictions[va]=fitted.predict(X[va])
    grouped=metrics(group_target,group_predictions,labels=(0,1,2))
    grouped['grouping']={'0':'MST-1..3','1':'MST-4..6','2':'MST-7..10'}
    grouped['group_mae']=grouped.pop('mae');grouped['group_off_by_one']=grouped.pop('off_by_one')
    grouped['note']='Separate target; not comparable to ten-label accuracy. Light group has no observed MST-1.'
    final_group=fit_candidate(make_candidate('baseline_xgb'),X,group_target)
    joblib.dump({**bundle,'model':final_group,'target':'three_predefined_groups','grouping':grouped['grouping']},models/'three_group_model.joblib')
    for _ in range(10):final.predict(X[:1])
    times=[]
    for i in range(100):
        start=perf_counter();final.predict(X[i%len(X):i%len(X)+1]);times.append(perf_counter()-start)
    result={'development_images':len(records),'development_groups':len(set(groups)),
        'near_duplicate_or_identity_edges':candidate_edges,'identity_independence':'Unverified; supplied FairFace record identifiers and conservative visual-similarity groups only.',
        'historical_test_excluded':True,'fresh_independent_test_available':False,'final_test_metrics':None,
        'candidate_results':all_results,'selected':selected,'matched_cohort_comparison':matched_scores,
        'ablations':ablations,'permutation_importance':permutation,'three_group_results':grouped,
        'model_bytes':path.stat().st_size,'median_model_ms':float(np.median(times)*1000),'p95_model_ms':float(np.percentile(times,95)*1000)}
    (root/'development_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
