import argparse
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error
)


from src.ml_schema import FEATURES, CLASSES, PREPROCESSING_VERSION, ARTIFACT_VERSION, SEED, audit_dataset, dependencies

def train_models(data_path, output_dir):

    df = pd.read_csv(data_path)

    audit = audit_dataset(df)
    print("Identity independence:", audit["identity_independence"])

    required = set(FEATURES + ["mst", "split"])

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    if train.empty or val.empty:
        raise ValueError(
            "Training and validation splits are required."
        )

    X_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train["mst"].to_numpy()

    X_val = val[FEATURES].to_numpy(dtype=float)
    y_val = val["mst"].to_numpy()

    if not (
        np.isfinite(X_train).all()
        and np.isfinite(X_val).all()
    ):
        raise ValueError("Invalid numerical features.")

    if (
        set(y_train) != set(CLASSES)
        or set(y_val) != set(CLASSES)
    ):
        raise ValueError(
            "All 10 MST classes must be represented."
        )

    models = {

        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=SEED
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                random_state=SEED,
                class_weight="balanced"
            )
        )
    }

    results = []

    best_model = None
    best_name = None
    best_f1 = -1

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        result = {
            "model": name,
            "artificial": bool("artificial" in df and df["artificial"].eq(True).all()),
            "accuracy": float(
                accuracy_score(y_val, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_val, predictions
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_val,
                    predictions,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),
            "mae": float(
                mean_absolute_error(
                    y_val, predictions
                )
            ),
            "off_by_one": float(
                np.mean(
                    np.abs(y_val - predictions) <= 1
                )
            )
        }

        results.append(result)

        print(result)

        if result["macro_f1"] > best_f1:

            best_f1 = result["macro_f1"]
            best_model = model
            best_name = name

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    joblib.dump(
        {
            "model": best_model,
            "name": best_name,
            "features": FEATURES,
            "classes": CLASSES,
            "artifact_version": ARTIFACT_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "normalization": audit['normalization'],
            "random_seed": SEED,
            "dependencies": dependencies(),
            "split_audit": audit,
            "development_hashes": df[df['split'].isin(['train', 'val'])]['sha256'].str.lower().tolist(),
            "development_person_ids": sorted(df[df['split'].isin(['train', 'val'])]['person_id'].dropna().astype(str).str.strip().unique().tolist()) if 'person_id' in df else [],
            "artificial": bool('artificial' in df and df['artificial'].eq(True).all())
        },
        output / "skin_tone_model.joblib"
    )

    with open(
        output / "training_results.json", "w"
    ) as file:

        json.dump(results, file, indent=4)

    with open(output / "run_metadata.json", "w") as file:
        json.dump({"seed": SEED, "dependencies": dependencies(), "split_audit": audit,
                   "selection": "validation macro F1 only; test excluded from fitting and selection",
                   "hyperparameters": {name: model.get_params(deep=True) for name, model in models.items()}}, file, indent=2, default=str)

    print("\nModel comparison:")
    print(pd.DataFrame(results).to_string(index=False))

    print("\nBest model:", best_name)
    print("Validation Macro F1:", best_f1)




class EncodedBoostingClassifier:
    """Keep original MST labels while boosting libraries use contiguous targets."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, sample_weight=None):
        from sklearn.preprocessing import LabelEncoder
        self.encoder = LabelEncoder().fit(y)
        self.classes_ = self.encoder.classes_
        self.n_features_in_ = X.shape[1]
        self.estimator.fit(X, self.encoder.transform(y), sample_weight=sample_weight)
        return self

    def predict(self, X):
        encoded = np.asarray(self.estimator.predict(X)).astype(int).ravel()
        return self.encoder.inverse_transform(encoded)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


def train_academic_models(data_path, output_dir):
    """Limited-class academic experiment; selection never scores held-out test.

    Default strict train_models remains unchanged. The artifact requires explicit
    prediction opt-in, records absent classes, and cannot enable the live app.
    """
    import time
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    df = pd.read_csv(data_path)
    audit = audit_dataset(df)
    train, val = (df[df['split'] == split] for split in ('train', 'val'))
    if len(train) < 20 or val.empty or train['mst'].nunique() < 2:
        raise ValueError('Insufficient usable train/validation examples.')
    X,y = train[FEATURES].to_numpy(float),train['mst'].to_numpy(int)
    XV,yv = val[FEATURES].to_numpy(float),val['mst'].to_numpy(int)
    classes = sorted(map(int,np.unique(y)))
    candidates = {}
    for c in (0.1,1.,10.):
        candidates[f'Logistic Regression C={c}']=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=3000,class_weight='balanced',random_state=SEED))
    for depth in (5,None):
        candidates[f'Random Forest depth={depth}']=RandomForestClassifier(n_estimators=300,max_depth=depth,min_samples_leaf=2,class_weight='balanced',random_state=SEED,n_jobs=4)
    for c in (0.1,1.,10.):
        candidates[f'RBF SVM C={c}']=make_pipeline(StandardScaler(),SVC(C=c,class_weight='balanced',random_state=SEED))
    for depth in (3,5):
        candidates[f'XGBoost depth={depth}']=EncodedBoostingClassifier(XGBClassifier(n_estimators=200,max_depth=depth,learning_rate=.05,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=SEED,tree_method='hist'))
        candidates[f'CatBoost depth={depth}']=EncodedBoostingClassifier(CatBoostClassifier(iterations=250,depth=depth,learning_rate=.05,random_seed=SEED,thread_count=4,verbose=False,allow_writing_files=False))
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    results=[];best_model=None;best_key=None;best_name=None
    sample_weight=compute_sample_weight('balanced',y)
    for name,model in candidates.items():
        start=time.perf_counter()
        if isinstance(model,EncodedBoostingClassifier):model.fit(X,y,sample_weight=sample_weight)
        else:model.fit(X,y)
        elapsed=time.perf_counter()-start
        pred=model.predict(XV)
        result={'model':name,'training_seconds':elapsed,'validation_macro_f1':float(f1_score(yv,pred,labels=CLASSES,average='macro',zero_division=0)),
                'validation_observed_class_macro_f1':float(f1_score(yv,pred,labels=sorted(set(yv)),average='macro',zero_division=0)),
                'validation_balanced_accuracy':float(balanced_accuracy_score(yv,pred)),'validation_mae':float(mean_absolute_error(yv,pred)),
                'validation_off_by_one':float(np.mean(np.abs(yv-pred)<=1))}
        artifact={'model':model,'name':name,'features':FEATURES,'classes':classes,'artifact_version':ARTIFACT_VERSION,
                  'preprocessing_version':PREPROCESSING_VERSION,'normalization':audit['normalization'],'random_seed':SEED,'dependencies':dependencies(),
                  'split_audit':audit,'experimental_academic':True,'artificial':False,
                  'development_hashes':df[df['split'].isin(['train','val'])]['sha256'].str.lower().tolist(),
                  'development_person_ids':df[df['split'].isin(['train','val'])]['person_id'].astype(str).unique().tolist(),
                  'limitations':['Not a reliable ten-class model.','FairFace record IDs do not prove real-person independence.','Uncalibrated probabilities, when supported.'],
                  'training_classes':classes,'missing_validation_classes':sorted(set(CLASSES)-set(yv)),
                  'hyperparameters':str(model.estimator.get_params() if isinstance(model,EncodedBoostingClassifier) else model.get_params()),
                  'class_weights':{str(label):float(sample_weight[y==label][0]) for label in classes}}
        filename=name.replace(' ','_').replace('=','-')+'.joblib'
        path=output/filename;joblib.dump(artifact,path)
        # Identical validation rows and timing workload, model-only single-row calls.
        start=time.perf_counter();loaded=joblib.load(path);result['load_seconds']=time.perf_counter()-start
        for _ in range(10):loaded['model'].predict(XV[:1])
        timings=[]
        for index in range(100):
            start=time.perf_counter();loaded['model'].predict(XV[index%len(XV):index%len(XV)+1]);timings.append(time.perf_counter()-start)
        result.update(model_bytes=path.stat().st_size,median_inference_ms=float(np.median(timings)*1000),p95_inference_ms=float(np.percentile(timings,95)*1000),artifact=str(path))
        results.append(result);print(json.dumps(result),flush=True)
        key=(result['validation_macro_f1'],result['validation_balanced_accuracy'],-result['validation_mae'])
        if best_key is None or key>best_key:best_key=key;best_model=artifact;best_name=name
    joblib.dump(best_model,output/'skin_tone_model.joblib')
    (output/'model_comparison.json').write_text(json.dumps({'selection':'Validation macro F1 over fixed MST-1..10 labels; balanced accuracy then MAE break ties; test untouched.','selected':best_name,'results':results,'coverage':audit,'note':'Loading times are same-process reload timings, not isolated process cold starts. No probability calibration fitted.'},indent=2))
    return best_name


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/training_dataset.csv"
    )

    parser.add_argument(
        "--output-dir",
        required=True
    )

    parser.add_argument("--academic", action="store_true", help="Explicit limited-class local research mode; never enables production prediction.")
    args = parser.parse_args()

    if args.academic:
        # Import canonical module so custom estimators remain reloadable outside this CLI.
        from src.train import train_academic_models as run_academic
        run_academic(args.data, args.output_dir)
    else:
        train_models(args.data, args.output_dir)
