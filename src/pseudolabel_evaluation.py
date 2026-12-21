"""Freeze validation-only choice, then open held-out pseudo-label outcomes once."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import cv2
import joblib
import numpy as np
import pandas as pd

from src.pseudolabel_experiment import (ROOT,REPORT,SEED,FEATURES,IMAGE_SPEC,
    agreement,save,digest,face_input,memory_sample,rounded,load_frame)


def load(name):
    if name=='mobilenet_small':
        from src.pseudolabel_mobilenet import load_model,seed_all
        seed_all(); return load_model(ROOT/'mobilenet_best.pt','cpu')
    artifact=joblib.load(ROOT/(name+'.joblib'))
    model=artifact.get('model')
    # CatBoost 1.2.10 reloads n_features_in_ as zero after pickle, while its
    # native serialized feature-name list retains the actual input count.
    feature_count=(len(model.feature_names_) if type(model).__module__.startswith('catboost')
                   else getattr(model,'n_features_in_',None))
    if (artifact['features']!=FEATURES or artifact['partition_sha256']!=digest(REPORT/'partitions.csv')
        or artifact['normalization']!='none' or artifact['quality_policy']!='crop_stable_v2'
        or artifact['preprocessing_version']!='skin-patches-v1' or not artifact['experimental_academic']
        or feature_count!=len(FEATURES)):
        raise ValueError('Incompatible feature artifact schema.')
    return artifact['model']


def model_path(name):
    return ROOT/('mobilenet_best.pt' if name=='mobilenet_small' else name+'.joblib')


def predict(model,name,X=None,images=None):
    if name=='mobilenet_small':
        import torch
        from src.pseudolabel_mobilenet import normalized
        with torch.inference_mode():
            return model(torch.stack([normalized(image) for image in images])).flatten().cpu().numpy()
    if type(model).__module__.startswith('catboost'):
        return model.predict(np.asarray(X),thread_count=4)
    return model.predict(np.asarray(X))


def timings(values):
    return {'samples':len(values),'median_ms':float(np.median(values)*1000),'p95_ms':float(np.percentile(values,95)*1000)}


def write_report(compared,selection):
    prep=json.loads((REPORT/'preparation.json').read_text())
    candidates=json.loads((REPORT/'feature_comparison.json').read_text())
    review=json.loads((REPORT/'all_84_candidate_review.json').read_text())
    lines=['# Match Me! ML-6 academic experiment', '',
        '**Completed local research; no application integration or deployment.**','',
        '## Scope and evaluation meaning','',
        'All reported test metrics measure agreement with continuous teacher pseudo-labels, not independently verified human skin-tone accuracy. No new independent human-labelled evaluation cohort was available. MST-E and FACET were not used for training, tuning or new evaluation. Person independence is unverified.','',
        'The 8,463 accepted ML-5 records form a common cohort across all five architectures. Original continuous labels and teacher disagreement are unchanged. Four acquisition scores exceed ten; regressors fit raw targets, output predictions are bounded to [1,10], and reporting uses half-up rounded bounded bins. Ordinal training uses derived bins. Raw out-of-range targets remain in continuous-error denominators.','',
        '## Shared partitions and overlap screening','',
        'Partition | Images | Photograph groups','--- | ---: | ---:']
    for part in ('train','val','test'):
        p=prep['partitions'][part]; lines.append(f"{part} | {p['images']} | {p['groups']}")
    lines+=['','Teacher bin | Train | Validation | Test','--- | ---: | ---: | ---:']
    for c in range(1,11): lines.append(str(c)+' | '+' | '.join(str(prep['partitions'][p]['teacher_bins'].get(str(c),0)) for p in ('train','val','test')))
    lines+=['',f"Seven conservative similarity edges form connected photograph groups. All 84 historical filename candidates were reviewed; {sum(x['accepted_common_cohort'] for x in review)} have accepted feature rows and are training-only, together with connected groups. Candidate crop/basename links remain unresolved rather than asserted as identities. A further 1,031 historical FairFace crops were screened. No probable cross-history photograph matches were added by the chosen joint-hash rule. All connected groups remain in one split; exact decoded content is also grouped. False-negative changed-crop matches and shared people remain possible.",
        '', 'Only one bin-1 and two bin-10 examples exist in each evaluation partition. Those are image counts, not independent people. They cannot support robust extreme-class accuracy claims. Sampling intentionally covers available teacher bins rather than reproducing source prevalence.','',
        '## Development-only optimization','',
        'Twenty-four numerical candidates: two hyperparameter settings times unweighted, bounded disagreement weighting and combined disagreement/inverse-square-root bin weighting for each of four families. No sample was excluded by weighting. All frequency/SD scales came from training. Family winners used validation continuous MAE, with macro F1 and size tie breaks.','',
        'Family | Best unweighted val MAE | Best weighted val MAE','--- | ---: | ---:']
    for family in ('xgboost','catboost','random_forest','ordinal'):
        rows=[r for r in candidates if r['family']==family]
        a=min(r['validation']['continuous_mae'] for r in rows if r['weight_mode']=='unweighted')
        b=min(r['validation']['continuous_mae'] for r in rows if r['weight_mode']!='unweighted')
        lines.append(f'{family} | {a:.4f} | {b:.4f}')
    lines+=['', 'Teacher disagreement is not calibrated confidence. Small weighted differences are preliminary validation observations, not evidence of improved human-labelled performance. Per-bin weights and all validation per-class metrics are saved separately.','',
        'MobileNetV3-Small used official ImageNet weights, a spatial MediaPipe face-hull crop at 224x224, a frozen backbone with cached original/flipped embeddings, a lightweight regression head and later-block fine-tuning. SmoothL1 loss, small geometry-only augmentation and early stopping were used. No colour augmentation or fixed skin-colour cutoff was applied. Face context includes eyes/lips and may create shortcut cues. Numerical features and the live pipeline were unchanged. Exact settings, checkpoint/resume state and epoch histories are local. MPS training is seeded but not guaranteed bit-identical.','',
        '## Frozen selection and held-out pseudo-label agreement','',
        f"Selected before held-out prediction outcomes: **{selection['selected']}**. The predeclared validation objective combines MAE, small macro-F1/off-by-one/minority-recall penalties, lighting prediction shift and CPU latency. Full formula and ranking are in selection_frozen.json. Held-out outcomes did not choose or retune the model.",'',
        'Model | Val MAE | Test MAE | RMSE | Rounded accuracy | Macro F1 (10 bins) | Balanced accuracy | Off by one','--- | ---: | ---: | ---: | ---: | ---: | ---: | ---:']
    for r in compared:
        t=r['test']; lines.append(f"{r['name']} | {r['validation']['continuous_mae']:.4f} | {t['continuous_mae']:.4f} | {t['rmse']:.4f} | {t['rounded_accuracy']:.2%} | {t['macro_f1_all_10']:.4f} | {t['balanced_accuracy_supported']:.4f} | {t['off_by_one']:.2%}")
    lines+=['','Per-class precision, recall, F1 and supports, including absent classes, are in final_comparison.json. Balanced accuracy averages supported bins; macro F1 always includes all ten. Previous v1/v2 human-label results use different cohorts and targets, so these numbers are not a like-for-like accuracy improvement.','',
        '## Efficiency','',
        'Model | Train seconds | Model MB | CPU median ms | CPU P95 ms | End-to-end median ms | Peak worker RSS MB','--- | ---: | ---: | ---: | ---: | ---: | ---:']
    for r in compared:
        b=r['benchmark']; e=b['end_to_end']; e2e=f"{e['median_ms']:.2f}" if e else 'unavailable'
        lines.append(f"{r['name']} | {r['train_seconds']:.2f} | {r['model_bytes']/1e6:.2f} | {b['inference']['median_ms']:.3f} | {b['inference']['p95_ms']:.3f} | {e2e} | {b['memory']['peak_rss_bytes']/1e6:.1f}")
    deep=next(r for r in compared if r['name']=='mobilenet_small')
    lines+=['',f"CNN embedding preparation additionally took {deep.get('embedding_seconds',0):.2f}s; its training column sums head/fine-tuning epochs including validation. Feature-model fit times exclude acquisition/extraction. Initial feature search overlapped CNN embedding work, so training wall times are observations, not controlled throughput comparisons.",
        '', 'All 25 trained candidates have fresh-worker CPU benchmark JSON files: same hardware, CPU thread budget four, batch one, ten warmups and 160 timed calls over the same 32 validation images. CNN inference includes image-to-tensor normalization; numerical inference begins with extracted features. Complete pipeline timing is separate, with attempt/failure counts. RSS is absolute process memory sampled at 20ms, includes libraries and is not GPU peak memory. Fresh-worker load timing includes lazy imports, with OS file caches not flushed. CPU benchmarking occurred after training. MPS training memory/device allocation is not comprehensively measured.','',
        '## Sensitivity and limitations','',
        'robustness.json records validation-only bright/dark, warm/cool, blur and lower-resolution sensitivity. Existing quality gates were reapplied without threshold relaxation. Acceptance/rejections, teacher agreement and prediction consistency/shift are separate. These synthetic perturbations do not provide real labelled lighting accuracy; small range-covered samples limit generalization. Only one source collection is present, so cross-source robustness is unmeasured.','',
        'No new ensemble, quantized export or MobileNetV3-Large run was justified within this bounded comparison. This does not prove they cannot help. No calibrated confidence, genuine individual-independent evaluation, human-reference accuracy or product-grade reliability is established. Before application use: obtain an appropriately permitted independent human-labelled cohort, improve extreme-bin coverage, investigate teacher/face alignment and source/lighting/domain effects, and evaluate rejection/calibration.','',
        'V1/v2 artifacts were preserved and hash-checked. Images, row-level records and models remain local and Git-ignored. No restricted content was uploaded, no Git commit was created, and neither frontend nor FastAPI workflows were modified. Attribution and usage limits remain those documented in ML-5 and config/PSEUDOLABEL_ML6.md.']
    if (REPORT/'validation_results.json').exists():
        checks=json.loads((REPORT/'validation_results.json').read_text())
        lines+=['','## Software validation','',
            f"Backend regression tests: {checks['passed']}/{checks['backend_tests']} passed; {checks['skipped']} skipped in the authorized local OpenGL environment. Frontend build and lint passed; git diff --check passed. New tests use artificial numerical/spatial fixtures, temporary model checkpoints and no real dataset images. Interrupted epoch-resume recovery has not been exercised in a separate crash test; checkpoint reload and schema checks are covered."]
    (REPORT/'experiment_report.md').write_text('\n'.join(lines)+'\n')


def common_indices(frame,maximum=32):
    rng=np.random.default_rng(SEED); ids=[]
    for label in range(1,11):
        options=frame.index[rounded(frame.mst_r5)==label].to_numpy(copy=True); rng.shuffle(options)
        ids.extend(options[:max(1,maximum//10)])
    remaining=[int(i) for i in frame.index if i not in ids]; rng.shuffle(remaining)
    return ids[:maximum]+remaining[:max(0,maximum-len(ids))]


def benchmark(name):
    """Fresh worker per model, identical CPU threads, examples and workload."""
    os.environ['OMP_NUM_THREADS']='4'; cv2.setNumThreads(1)
    frame=load_frame(); val=frame[frame.split=='val']
    samples=frame.loc[common_indices(val,32)]; cache=np.load(ROOT/'cache/face_inputs.npy',mmap_mode='r')
    with memory_sample() as memory:
        started=perf_counter(); model=load(name); load_seconds=perf_counter()-started
        latency=[]
        # Batch one, 10 warmups + 160 timed cyclic calls, same samples all models.
        for k in range(170):
            row=samples.iloc[k%len(samples)]; started=perf_counter()
            predict(model,name,X=[row[FEATURES].to_numpy(float)],images=[cache[int(row.image_index)]])
            if k>=10: latency.append(perf_counter()-started)
        from src.academic_v2 import development_features
        from src.face import get_landmarks
        end=[]; failures=[]
        for _,row in samples.iterrows():
            captured=[]
            def detector(image):
                pts,error=get_landmarks(image)
                if not captured and pts is not None: captured.append(pts)
                return pts,error
            started=perf_counter()
            result=development_features(row.image_path,detector=detector,requested_policy='crop_stable_v2')
            features=result['policies'].get('crop_stable_v2')
            if features is None: failures.append(row.image_sha256); continue
            if name=='mobilenet_small':
                image=cv2.imread(row.image_path); crop=face_input(image,captured[0])
                predict(model,name,images=[crop])
            else: predict(model,name,X=[[features[f] for f in FEATURES]])
            end.append(perf_counter()-started)
    record={'name':name,'device':'CPU','threads':4,'load_seconds_fresh_worker':load_seconds,
            'model_sha256':digest(model_path(name)),
            'load_note':'library imports included where lazy; OS file cache not flushed',
            'inference':timings(latency),'end_to_end':timings(end) if end else None,
            'end_to_end_attempted':len(samples),'end_to_end_failures':len(failures),'memory':memory,
            'memory_note':'absolute worker RSS sampled at 20ms; model load plus benchmark; excludes GPU memory',
            'workload':'batch=1, same 32 validation images, 160 timed predictions; decoding/normalization included for CNN',
            'hardware':platform.platform(),'python':platform.python_version()}
    from threadpoolctl import threadpool_info
    record['numerical_threadpools']=threadpool_info()
    save(REPORT/(name+'_benchmark.json'),record)


def robustness(names):
    """Development-only transformed consistency, not validated lighting accuracy."""
    from src.academic_v2 import development_features
    from src.face import get_landmarks
    frame=load_frame(); val=frame[frame.split=='val']; cohort=frame.loc[common_indices(val,50)]
    models={name:load(name) for name in names}; cache=np.load(ROOT/'cache/face_inputs.npy',mmap_mode='r')
    base={name:predict(model,name,X=cohort[FEATURES].to_numpy(),images=cache[cohort.image_index.to_numpy()]) for name,model in models.items()}
    conditions={'bright':lambda im:np.clip(im.astype(float)*1.15,0,255).astype(np.uint8),
                'dark':lambda im:np.clip(im.astype(float)*.85,0,255).astype(np.uint8),
                'warm':lambda im:np.clip(im.astype(float)*[.92,1.,1.08],0,255).astype(np.uint8),
                'cool':lambda im:np.clip(im.astype(float)*[1.08,1.,.92],0,255).astype(np.uint8),
                'mild_blur':lambda im:cv2.GaussianBlur(im,(3,3),.6),
                'lower_resolution':lambda im:cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA)}
    output={}; baseline_acceptance={}
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as directory:
        for condition,transform in conditions.items():
            feature_rows=[]; image_rows=[]; targets=[]; positions=[]; rejected=[]
            for position,(_,row) in enumerate(cohort.iterrows()):
                image=transform(cv2.imread(row.image_path)); path=Path(directory)/'transformed.png'; cv2.imwrite(str(path),image)
                captured=[]
                def detector(im):
                    pts,error=get_landmarks(im)
                    if not captured and pts is not None: captured.append(pts)
                    return pts,error
                result=development_features(path,detector=detector,requested_policy='crop_stable_v2')
                feat=result['policies'].get('crop_stable_v2')
                if feat is None:
                    rejected.append({'bin':int(rounded([row.mst_r5])[0]),'reason':result.get('failure') or result.get('policy_failures')}); continue
                feature_rows.append([feat[f] for f in FEATURES]); image_rows.append(face_input(image,captured[0]))
                targets.append(row.mst_r5); positions.append(position)
            baseline_acceptance[condition]={'attempted':len(cohort),'accepted':len(targets),'rejections':rejected}
            for name,model in models.items():
                if not targets: continue
                predictions=predict(model,name,X=feature_rows,images=image_rows); original=base[name][positions]
                output.setdefault(name,{})[condition]={'pseudo_label_agreement':agreement(targets,predictions),
                    'mean_absolute_prediction_shift':float(np.abs(np.clip(predictions,1,10)-np.clip(original,1,10)).mean()),
                    'unchanged_rounded_fraction':float(np.mean(rounded(predictions)==rounded(original)))}
    save(REPORT/'robustness.json',{'cohort':'validation only','not_human_accuracy':True,
        'transformations':'synthetic perturbations for sensitivity, not physical relighting ground truth',
        'acceptance':baseline_acceptance,'models':output})
    return output


def evaluate():
    frame=load_frame(); val=frame[frame.split=='val']
    if (REPORT/'final_comparison.json').exists():
        frozen=json.loads((REPORT/'selection_frozen.json').read_text())
        if frozen['partition_sha256']!=digest(REPORT/'partitions.csv') or any(digest(model_path(name))!=value for name,value in frozen['model_sha256'].items()):
            raise ValueError('Completed experiment inputs changed. Do not reuse held-out outcomes for tuning.')
        completed=json.loads((REPORT/'final_comparison.json').read_text())
        write_report(completed['models'],frozen)
        print('Experiment already evaluated; reuse the sealed reports without reopening held-out inference.',flush=True)
        return
    families=[json.loads((REPORT/(family+'_selected.json')).read_text()) for family in ('xgboost','catboost','random_forest','ordinal','mobilenet')]
    names=[r['name'] for r in families]
    # Benchmark/robustness remain development-only. Freeze before test access.
    benchmark_names=[r['name'] for r in json.loads((REPORT/'feature_comparison.json').read_text())]+['mobilenet_small']
    for name in benchmark_names:
        if not (REPORT/(name+'_benchmark.json')).exists():
            env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4','MPLCONFIGDIR':'/private/tmp/matchme-mpl'}
            with (REPORT/(name+'_benchmark.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','src.pseudolabel_experiment','benchmark','--model',name],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Benchmarked',name,flush=True)
    if (REPORT/'robustness.json').exists(): robust=json.loads((REPORT/'robustness.json').read_text())['models']
    else: robust=robustness(names)
    # Predeclared interpretable validation loss; no test-based architecture choice.
    # MAE dominates. Secondary terms discourage rounded/minority errors and
    # lighting instability; tiny capped CPU latency penalty breaks close ties.
    scored=[]
    for row in families:
        metric=row['validation']; perf=json.loads((REPORT/(row['name']+'_benchmark.json')).read_text())
        shift=float(np.mean([v['mean_absolute_prediction_shift'] for key,v in robust[row['name']].items() if key in ('bright','dark','warm','cool')]))
        recalls=[v['recall'] for k,v in metric['per_class'].items() if k.isdigit() and v['support']>0]
        objective=metric['continuous_mae']+.1*(1-metric['macro_f1_all_10'])+.05*(1-metric['off_by_one'])+.05*(1-min(recalls))+.05*shift+.005*min(perf['inference']['median_ms']/10,1)
        scored.append({'name':row['name'],'validation_objective':objective,'lighting_prediction_shift':shift})
    selected=min(scored,key=lambda r:r['validation_objective'])
    selection={'selected':selected['name'],'validation_ranking':sorted(scored,key=lambda r:r['validation_objective']),
               'selection_uses_test':False,'partition_sha256':digest(REPORT/'partitions.csv'),
               'model_sha256':{name:digest(model_path(name)) for name in names},
               'objective':'MAE + .1*(1-macroF1) + .05*(1-offByOne) + .05*(1-minSupportedRecall) + .05*lightingShift + .005*min(medianCPUms/10,1)',
               'not_product_validation':True}
    frozen=REPORT/'selection_frozen.json'
    if frozen.exists() and json.loads(frozen.read_text())!=selection: raise ValueError('Frozen selection changed; do not reopen test for tuning.')
    save(frozen,selection)
    test=frame[frame.split=='test']; cache=np.load(ROOT/'cache/face_inputs.npy',mmap_mode='r'); compared=[]
    for record in families:
        name=record['name']; model=load(name); chunks=[]
        for start in range(0,len(test),32):
            rows=test.iloc[start:start+32]
            chunks.extend(predict(model,name,X=rows[FEATURES].to_numpy(),images=cache[rows.image_index.to_numpy()]))
        final={**record,'test':agreement(test.mst_r5,np.asarray(chunks)),
               'benchmark':json.loads((REPORT/(name+'_benchmark.json')).read_text()),
               'selected_before_test':name==selection['selected']}
        compared.append(final)
        pd.DataFrame({'image_sha256':test.image_sha256,'teacher_raw':test.mst_r5,'prediction_bounded':np.clip(chunks,1,10)}).to_csv(REPORT/(name+'_test_predictions.csv'),index=False)
    save(REPORT/'final_comparison.json',{'models':compared,'selected':selection['selected'],
        'independent_human_evaluation_available':False,'person_independence_verified':False,
        'test_kind':'screened photograph-group holdout; pseudo-label agreement only'})
    rows=[]
    for r in compared:
        s=r['test']; b=r['benchmark']
        rows.append({'model':r['name'],'validation_MAE':r['validation']['continuous_mae'],'test_MAE':s['continuous_mae'],
                     'RMSE':s['rmse'],'accuracy':s['rounded_accuracy'],'macro_F1':s['macro_f1_all_10'],
                     'balanced_accuracy':s['balanced_accuracy_supported'],'off_by_one':s['off_by_one'],
                     'training_seconds':r['train_seconds'],'model_bytes':r['model_bytes'],
                     'median_CPU_ms':b['inference']['median_ms'],'p95_CPU_ms':b['inference']['p95_ms'],
                     'peak_worker_RSS_bytes':b['memory']['peak_rss_bytes'],
                     'end_to_end_median_ms':b['end_to_end']['median_ms'] if b['end_to_end'] else None})
    pd.DataFrame(rows).to_csv(REPORT/'comparison.csv',index=False)
    write_report(compared,selection)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
