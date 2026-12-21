"""Artificial numerical/spatial fixtures only; never dataset/model integration."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from src.pseudolabel_experiment import (FEATURES, OrdinalRegressor, agreement,
    duplicate_groups, face_input, fingerprints, rounded, split_groups, weights)


class PseudolabelExperimentTests(unittest.TestCase):
    def test_original_targets_not_changed(self):
        y=np.array([.8,1.5,5.1,11.9]); original=y.copy()
        result=agreement(y,[1.,2.,5.,10.])
        np.testing.assert_array_equal(y,original)
        np.testing.assert_array_equal(rounded(y),[1,2,5,10])
        self.assertAlmostEqual(result['continuous_mae'],.675)
        self.assertEqual(result['raw_target_outside_1_10'],2)
        with self.assertRaises(ValueError): agreement([],[])

    def test_weighting_keeps_difficult_rows_and_uses_training(self):
        y=np.array([1,3,3,3,8,10.]); sd=np.array([.1,.2,.3,.4,1.,2.])
        for mode in ('unweighted','disagreement','combined'):
            w=weights(y,sd,mode)
            self.assertTrue(np.all(w>0)); self.assertAlmostEqual(float(w.mean()),1.)
        with self.assertRaises(ValueError): weights(y,[-1]*6,'combined')

    def test_duplicate_transitivity(self):
        groups,edges=duplicate_groups([(0,0,'a'),(3,3,'b'),(15,15,'c'),(2**63-1,2**62-1,'d')])
        self.assertEqual(groups[0],groups[2]); self.assertNotEqual(groups[0],groups[3])
        self.assertTrue(edges)
        exact,_=duplicate_groups([(0,0,'same'),(2**64-1,2**63-1,'same')])
        self.assertEqual(exact[0],exact[1])

    def test_partition_groups_prior_and_determinism(self):
        y=np.repeat(np.arange(1,11),12); groups=np.arange(len(y)); groups[1]=groups[0]
        prior=np.zeros(len(y),bool); prior[0]=True
        a=split_groups(y,groups,prior); b=split_groups(y,groups,prior)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0],'train'); self.assertEqual(a[1],'train')
        for c in range(1,11): self.assertEqual(set(a[y==c]),{'train','val','test'})
        for group in set(groups): self.assertEqual(len(set(a[groups==group])),1)

    def test_dark_pixels_spatial_crop_and_hash(self):
        image=np.full((80,80,3),[4,6,8],np.uint8)
        theta=np.linspace(0,2*np.pi,468,endpoint=False)
        points=np.column_stack([40+25*np.cos(theta),40+30*np.sin(theta)])
        output=face_input(image,points)
        self.assertEqual(output.shape,(224,224,3))
        self.assertTrue(np.any(np.all(output==[8,6,4],axis=2)))
        self.assertEqual(fingerprints(image),fingerprints(image.copy()))
        with self.assertRaises(ValueError): face_input(image,None)

    def test_ordinal_missing_classes_weights_and_reload(self):
        rng=np.random.default_rng(20); x=rng.normal(size=(30,len(FEATURES)))
        y=np.repeat([2.,5.,9.],10); model=OrdinalRegressor().fit(x,y,np.ones(30))
        pred=model.predict(x); self.assertTrue(np.all((pred>=1)&(pred<=10)))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic.joblib'; joblib.dump(model,path)
            np.testing.assert_allclose(joblib.load(path).predict(x),pred)

    def test_deep_schema_rejects_incompatible_input(self):
        import torch
        from src import pseudolabel_mobilenet as deep
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'partitions.csv').write_text('synthetic only')
            path=root/'synthetic.pt'
            torch.save({'image_spec':{},'partition_sha256':'bad'},path)
            with patch.object(deep,'REPORT',root):
                with self.assertRaises(ValueError): deep.load_model(path)

    def test_deep_checkpoint_roundtrip_and_input_contract(self):
        import torch
        from src import pseudolabel_mobilenet as deep
        from src.pseudolabel_experiment import digest,IMAGE_SPEC
        deep.seed_all(); model=deep.network(pretrained=False).eval()
        image=np.full((224,224,3),80,np.uint8); x=deep.normalized(image).unsqueeze(0)
        with torch.inference_mode(): expected=model(x).numpy()
        with self.assertRaises(ValueError): deep.normalized(image[:100])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'partitions.csv').write_text('artificial fixture only')
            path=root/'synthetic.pt'
            deep.atomic_torch_save({'model':model.state_dict(),'image_spec':IMAGE_SPEC,
                'partition_sha256':digest(root/'partitions.csv')},path)
            with patch.object(deep,'REPORT',root): restored=deep.load_model(path)
            with torch.inference_mode(): np.testing.assert_allclose(restored(x).numpy(),expected)

    def test_feature_artifact_schema_rejected(self):
        from src import pseudolabel_evaluation as evaluation
        from src.pseudolabel_experiment import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'partitions.csv').write_text('artificial only')
            path=root/'synthetic.joblib'
            joblib.dump({'features':list(reversed(FEATURES)),
                'partition_sha256':digest(root/'partitions.csv')},path)
            with patch.object(evaluation,'ROOT',root),patch.object(evaluation,'REPORT',root):
                with self.assertRaises(ValueError): evaluation.load('synthetic')

    def test_common_workload_readonly_pandas_index(self):
        import pandas as pd
        from src.pseudolabel_evaluation import common_indices
        frame=pd.DataFrame({'mst_r5':np.repeat(np.arange(1,11),6)},index=np.arange(100,160))
        before=frame.index.copy(); a=common_indices(frame,32); b=common_indices(frame,32)
        self.assertEqual(a,b); self.assertEqual(len(a),32); self.assertEqual(len(set(a)),32)
        self.assertEqual(set(rounded(frame.loc[a].mst_r5)),set(range(1,11)))
        self.assertTrue(frame.index.equals(before))

    def test_catboost_native_feature_schema_survives_pickle(self):
        from catboost import CatBoostRegressor
        from src import pseudolabel_evaluation as evaluation
        from src import pseudolabel_experiment as experiment
        rng=np.random.default_rng(90); x=rng.normal(size=(12,len(FEATURES))); y=np.linspace(2,8,12)
        model=CatBoostRegressor(iterations=2,depth=2,thread_count=1,verbose=False,allow_writing_files=False).fit(x,y)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/'partitions.csv').write_text('synthetic only')
            with patch.object(experiment,'REPORT',root): artifact=experiment.bundle(model,'synthetic')
            joblib.dump(artifact,root/'synthetic.joblib')
            with patch.object(evaluation,'ROOT',root),patch.object(evaluation,'REPORT',root): restored=evaluation.load('synthetic')
            np.testing.assert_allclose(restored.predict(x),model.predict(x))


if __name__=='__main__': unittest.main()
