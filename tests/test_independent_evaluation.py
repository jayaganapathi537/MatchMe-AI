"""Wholly artificial consent/schema/pixel fixtures; no real participants or ratings."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import independent_evaluation as evaluation


def participant():
    return {'participant_id':'P-artificial0001','adult_confirmed':True,'consent_confirmed':True,
        'new_capture_and_prior_experiment_exclusion_confirmed':True,'reference_lighting':'neutral_standard',
        'annotations':[{'rater_id':'R-artificial0001','mst':4,'independently_assigned':True},
                       {'rater_id':'R-artificial0002','mst':4,'independently_assigned':True}],
        'images':[{'image_id':'I-artificial0001','path':'artificial.png','lighting':'neutral_standard','camera_group':'C-artificial0001'}]}


def manifest():
    return {'schema_version':1,'study_id':'ARTIFICIAL_TEST_ONLY','cohort_kind':'new_consented_adults','participants':[participant()]}


def approval():
    return {'schema_version':1,'study_id':'ARTIFICIAL_TEST_ONLY','review_status':'approved','approval_reference':'ARTIFICIAL-NOT-AN-APPROVAL',
        'institutional_review_documented':True,'local_noncommercial_adult_photo_evaluation_permitted':True,'consent_protocol_version':'ARTIFICIAL'}


def record(person='P-artificial0001',light='neutral_standard',cnn=4.,xgb=5.,target=4,camera='C-artificial0001'):
    return {'participant_id':person,'image_id':'I-artificial0001','camera_group':camera,'lighting':light,
        'reference_mst':target,'predictions':{'mobilenet':cnn,'xgboost':xgb},'rejections':{}}


class IndependentEvaluationTests(unittest.TestCase):
    def inputs(self,root,m=None,a=None):
        mfile=root/'manifest.json'; afile=root/'approval.json'
        mfile.write_text(json.dumps(m or manifest())); afile.write_text(json.dumps(a or approval()))
        return mfile,afile

    def test_pending_approval_rejected_before_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); a=approval(); a['review_status']='pending'; m,f=self.inputs(root,a=a)
            with patch.object(evaluation.cv2,'imread',side_effect=AssertionError('Images must not be opened')):
                with self.assertRaises(ValueError): evaluation.approved_inputs(m,f,root)

    def test_adult_consent_and_extra_fields_required(self):
        for key in ('adult_confirmed','consent_confirmed','new_capture_and_prior_experiment_exclusion_confirmed'):
            data=manifest(); data['participants'][0][key]=False
            with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)
        data=manifest(); data['participants'][0]['name']='Forbidden identifying field'
        with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)
        data=manifest(); data['participants'][0]['annotations'][0]['mst']=11
        with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)

    def test_annotation_ambiguity_requires_real_adjudication_field(self):
        data=manifest(); p=data['participants'][0]; p['annotations'][0]['mst']=3
        with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)
        p.update(adjudicated_mst=4,adjudicator_id='R-artificial0003')
        self.assertEqual(evaluation.Cohort.model_validate(data).participants[0].reference(),4)
        p['adjudicator_id']='R-artificial0001'
        with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)

    def test_paths_and_escaping_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); images=root/'images'; images.mkdir(); outside=root/'outside.png'; outside.write_bytes(b'artificial')
            (images/'artificial.png').symlink_to(outside); m,a=self.inputs(root)
            with self.assertRaises(ValueError): evaluation.approved_inputs(m,a,images)
            data=manifest(); data['participants'][0]['images'][0]['path']='../outside.png'; m,a=self.inputs(root,m=data)
            with self.assertRaises(ValueError): evaluation.approved_inputs(m,a,images)

    def test_duplicate_ids_and_study_scope(self):
        data=manifest(); data['participants'].append(participant())
        with self.assertRaises(ValueError): evaluation.Cohort.model_validate(data)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); a=approval(); a['study_id']='DIFFERENT_STUDY'; m,f=self.inputs(root,a=a)
            with self.assertRaises(ValueError): evaluation.approved_inputs(m,f,root)

    def test_metrics_denominators_rejections_and_empty(self):
        rows=[record(cnn=4.),record(cnn=5.),record(cnn=None)]
        result=evaluation.metrics(rows,'mobilenet')
        self.assertAlmostEqual(result['exact_accuracy'],.5)
        self.assertAlmostEqual(result['mae'],.5); self.assertEqual(result['off_by_one'],1.)
        self.assertAlmostEqual(result['rejection_rate'],1/3); self.assertAlmostEqual(result['correct_per_attempted'],1/3)
        result=evaluation.metrics([record(cnn=None)],'mobilenet')
        self.assertIsNone(result['exact_accuracy']); self.assertEqual(result['per_class']['4']['rejected_images'],1)
        self.assertIsNone(evaluation.metrics([],'mobilenet')['rejection_rate'])

    def test_participant_weighting_avoids_photo_count_bias(self):
        rows=[record(person='one',cnn=4.) for _ in range(8)]+[record(person='two',cnn=7.)]
        self.assertAlmostEqual(evaluation.metrics(rows,'mobilenet')['exact_accuracy'],8/9)
        self.assertAlmostEqual(evaluation.participant_means(rows,'mobilenet')['exact_accuracy']['mean'],.5)

    def test_lighting_pairs_require_same_participant_and_camera(self):
        rows=[record(cnn=4.),record(light='warm',cnn=5.),record(person='other',light='warm',cnn=9.),
              record(light='cool',cnn=8.,camera='C-different0001')]
        result=evaluation.lighting_consistency(rows,'mobilenet')
        self.assertEqual(result['warm']['paired_participants'],1)
        self.assertEqual(result['warm']['mean_absolute_shift'],1.)
        self.assertEqual(result['cool']['paired_participants'],0)
        self.assertIsNone(result['cool']['rounded_consistency'])

    def test_cluster_intervals_small_n_and_reproducibility(self):
        self.assertFalse(evaluation.cluster_intervals([record()])['available'])
        rows=[record(person=str(i),cnn=4.+(i%2)) for i in range(20)]
        a=evaluation.cluster_intervals(rows,resamples=100); b=evaluation.cluster_intervals(rows,resamples=100)
        self.assertEqual(a,b); self.assertTrue(a['available'])
        self.assertEqual(a['intervals']['mobilenet.participant_weighted.exact_accuracy']['valid_resamples'],100)
        self.assertIn('paired_common.mobile_minus_xgb.exact_accuracy',a['intervals'])

    def test_conditional_intervals_need_enough_accepted_participants(self):
        rows=[record(person=str(i),cnn=4. if i==0 else None) for i in range(20)]
        result=evaluation.cluster_intervals(rows,resamples=100)
        self.assertEqual(result['accepted_participants']['mobilenet'],1)
        self.assertNotIn('mobilenet.image_weighted.exact_accuracy',result['intervals'])
        self.assertIn('mobilenet.image_weighted.rejection_rate',result['intervals'])

    def test_freeze_detects_artifact_and_preprocessing_tampering(self):
        from src.pseudolabel_experiment import digest
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); model=root/'models/pseudolabel_experiment/v3'; model.mkdir(parents=True)
            names=['mobilenet_best.pt','xgboost_1_unweighted.joblib']
            for name in names: (model/name).write_bytes(('ARTIFICIAL '+name).encode())
            report=root/'reports/pseudolabel_training/v3'; report.mkdir(parents=True)
            (report/'selection_frozen.json').write_text(json.dumps({'model_sha256':{'mobilenet_small':digest(model/names[0]),'xgboost_1_unweighted':digest(model/names[1])},'partition_sha256':'artificial'}))
            for name in ('pseudolabel_mobilenet.py','pseudolabel_experiment.py','academic_v2.py','face.py','skin.py','features.py','quality.py','ml_schema.py'):
                path=root/'src'/name; path.parent.mkdir(exist_ok=True); path.write_text('# ARTIFICIAL source\n')
            config=root/'config'; config.mkdir()
            for name in ('ML7_EVALUATION_PROTOCOL.md','ml7_cohort.schema.json'): (config/name).write_text('ARTIFICIAL')
            data=root/'data/fairface_pseudolabels/manifests'; data.mkdir(parents=True)
            (data/'image_verification.jsonl').write_text(json.dumps({'status':'verified','image_sha256':'0'*64})+'\n')
            prior=root/'reports/stw_pilot'; prior.mkdir(); (prior/'full_face_manifest.csv').write_text('sha256\n'+'1'*64+'\n')
            destination=root/'frozen'
            with patch.object(evaluation,'PROJECT',root):
                evaluation.freeze(destination); evaluation.verify_freeze(destination)
                (root/'src/skin.py').write_text('# changed synthetic preprocessing')
                with self.assertRaises(ValueError): evaluation.verify_freeze(destination)
                (root/'src/skin.py').write_text('# ARTIFICIAL source\n')
                (destination/names[0]).write_bytes(b'changed')
                with self.assertRaises(ValueError): evaluation.verify_freeze(destination)

    def test_actual_evaluator_wiring_only_artificial_pixels_and_stub_models(self):
        import torch
        from src import pseudolabel_mobilenet as deep
        from src.pseudolabel_experiment import IMAGE_SPEC,FEATURES
        class FakeCNN(torch.nn.Module):
            def forward(self,x): return torch.full((len(x),1),5.)
        class FakeXGB:
            def predict(self,x): return np.full(len(x),4.)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); images=root/'images'; images.mkdir()
            evaluation.cv2.imwrite(str(images/'artificial.png'),np.full((224,224,3),80,np.uint8))
            m,a=self.inputs(root); frozen=root/'frozen'; frozen.mkdir(); (frozen/'prior_content_hashes.json').write_text('[]')
            specification={'image_spec':IMAGE_SPEC,'model_files':{'mobilenet':'synthetic.pt','xgboost':'synthetic.joblib'},'training_partition_sha256':'synthetic'}
            (frozen/'freeze.json').write_text('{}')
            ckpt={'image_spec':IMAGE_SPEC,'partition_sha256':'synthetic','model':{}}
            artifact={'features':FEATURES,'normalization':'none','quality_policy':'crop_stable_v2','partition_sha256':'synthetic','model':FakeXGB()}
            points=np.zeros((478,2))
            def features(path,detector,requested_policy):
                detector(None)
                return {'policies':{'crop_stable_v2':{name:1. for name in FEATURES}}}
            with patch.object(evaluation,'verify_freeze',return_value=specification),patch.object(deep,'network',return_value=FakeCNN()),patch('torch.load',return_value=ckpt),patch('joblib.load',return_value=artifact),patch('src.academic_v2.development_features',side_effect=features),patch('src.face.get_landmarks',return_value=(points,None)),patch.object(evaluation,'face_input',return_value=np.full((224,224,3),80,np.uint8)):
                result=evaluation.evaluate(m,a,images,root/'output',frozen)
            self.assertEqual(result['models']['xgboost']['image_weighted']['exact_accuracy'],1.)
            self.assertEqual(result['models']['mobilenet']['image_weighted']['exact_accuracy'],0.)
            stored=(root/'output/image_results.json').read_text()
            self.assertNotIn('artificial.png',stored); self.assertNotIn('landmarks',stored)
            self.assertNotIn('features',stored); self.assertNotIn('bytes',stored)

    def test_abrupt_training_checkpoint_resume(self):
        from src.checkpoint_reliability import run
        result=run()
        self.assertEqual(result['status'],'passed')
        self.assertEqual(len(result['interruptions']),2)


if __name__=='__main__': unittest.main()
