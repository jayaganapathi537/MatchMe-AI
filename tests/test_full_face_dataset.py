"""All fixtures are artificial; reported synthetic success is not real feasibility."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from src.validate_full_face_dataset import (permission_allowed, select_pilot,
    evaluate_sample, summarize_acceptance, review_candidate_pairs, validate)
from src.batch_features import process_image


def permission(source='synthetic'):
    return {source:{'academic_training_evaluation_permitted':True,
        'local_export_provenance_verified':True,'licence':'synthetic fixture',
        'evidence':'test fixture only','local_export_evidence':'generated in TemporaryDirectory','reviewed_on':'synthetic test'}}


def row(index=0, source='synthetic', label=1):
    return {'image_path':f'artificial-{index}.png','source_dataset':source,
            'original_image_id':f'original-{index}','person_id':f'person-{index}',
            'crop_variant':'full_face','split':'train','mst':label}


class FullFaceDatasetTests(unittest.TestCase):
    def test_permission_blocks_before_read(self):
        with patch('src.validate_full_face_dataset.cv2.imread') as read:
            self.assertEqual(evaluate_sample(row(),{})['status'],'permission_blocked')
            read.assert_not_called()
        self.assertFalse(permission_allowed('synthetic',{'synthetic':{'academic_training_evaluation_permitted':True}}))
        self.assertTrue(permission_allowed('synthetic',permission()))
        wrong=permission();wrong['synthetic']['local_export_provenance_verified']=False
        self.assertFalse(permission_allowed('synthetic',wrong))
        self.assertEqual(select_pilot([row()],{}),[])

    def test_deterministic_diverse_bounded_selection(self):
        rows=[row(i,source,label) for label in range(1,11) for source in ('source-a','source-b') for i in range(40)]
        approved={**permission('source-a'),**permission('source-b')}
        picked=select_pilot(rows,approved)
        self.assertEqual(len(picked),300)
        self.assertEqual(picked,select_pilot(list(reversed(rows)),approved))
        self.assertEqual({r['source_dataset'] for r in picked},{'source-a','source-b'})
        for label in range(1,11):
            group=[r for r in picked if r['mst']==label]
            self.assertEqual(len({(r['source_dataset'],r['person_id']) for r in group}),30)
        self.assertFalse(select_pilot([{**row(),'split':'test'}],permission()))
        self.assertFalse(select_pilot([{**row(),'crop_variant':'skin_only'}],permission()))
        with self.assertRaises(ValueError):select_pilot(rows,approved,per_class=31)

    def test_stage_flow_and_existing_pipeline_parity(self):
        rng=np.random.default_rng(12)
        image=rng.integers(70,190,(300,300,3),dtype=np.uint8)
        points=np.full((468,2),150.,dtype=float);points[234]=[50,150];points[454]=[250,150]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic.png';cv2.imwrite(str(path),image)
            fixture={**row(),'image_path':str(path)}
            with patch('src.face.get_landmarks',return_value=(points,None)):
                result=evaluate_sample(fixture,permission())
            self.assertEqual(result['status'],'accepted')
            self.assertTrue(all(result[stage] is True for stage in ('readability','quality','face','skin','features')))
            self.assertGreater(result['valid_skin_pixels'],100)
            with patch('src.batch_features.get_landmarks',return_value=(points,None)):
                features=process_image(path,method='none')
            from src.features import compute_features
            with patch('src.features.compute_features',wraps=compute_features) as compute, patch('src.face.get_landmarks',return_value=(points,None)):
                result=evaluate_sample(fixture,permission())
                captured=compute_features(compute.call_args.args[0])
                self.assertEqual(captured,features)
            with patch('src.face.get_landmarks',return_value=(None,'No face found.')):
                result=evaluate_sample(fixture,permission())
                self.assertFalse(result['face']);self.assertIsNone(result['features'])
            with patch('src.face.get_landmarks',side_effect=RuntimeError('synthetic runtime unavailable')):
                self.assertEqual(evaluate_sample(fixture,permission())['status'],'processing_error')
            with patch('src.skin.extract_skin_pixels',return_value=(None,'Not enough skin pixels.')), patch('src.face.get_landmarks',return_value=(points,None)):
                self.assertEqual(evaluate_sample(fixture,permission())['status'],'skin_rejected')
            cv2.imwrite(str(path),np.full((100,100,3),100,np.uint8))
            result=evaluate_sample(fixture,permission());self.assertFalse(result['resolution']);self.assertEqual(result['status'],'quality_rejected')
            path.write_bytes(b'artificial invalid image')
            self.assertEqual(evaluate_sample(fixture,permission())['status'],'unreadable')

    def test_untested_rates_are_null(self):
        summary=summarize_acceptance([],['synthetic'])
        self.assertEqual(len(summary),20)
        self.assertTrue(all(r['face_rate'] is None and r['end_to_end_rate'] is None for r in summary))

    def test_duplicate_components_and_classification(self):
        rows=[{**row(i),'sha256':'same' if i<2 else 'other','split':'train' if i==0 else 'test'} for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pairs.csv'
            with path.open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=['left','right','hamming_distance']);writer.writeheader()
                writer.writerows([{'left':rows[0]['image_path'],'right':r['image_path'],'hamming_distance':0} for r in rows[1:]])
            summary,edges=review_candidate_pairs(path,rows)
            self.assertEqual(summary['components'],1)
            self.assertEqual(summary['exact_byte_pairs'],1)
            self.assertEqual(summary['unconfirmed_similarities'],1)
            self.assertEqual(summary['probable_duplicates'],0)
            self.assertEqual(len({e['component'] for e in edges}),1)

    def test_complete_blocked_pilot_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);images=root/'dataset/images/all_cropped_skin_only_images/1'
            images.mkdir(parents=True)
            annotation={'paths':'fixture/a.png','class':'1','dataset':'synthetic','tokens':'person','new_tokens':'person_synthetic'}
            image=images/'person_synthetica_face_1.jpg'
            cv2.imwrite(str(image),np.full((300,300,3),100,np.uint8))
            splits=root/'dataset/splits';protocol=splits/'individuals_train_test_splits';protocol.mkdir(parents=True)
            def write(path,rows,fields):
                with path.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            write(splits/'all_annotated_data.csv',[annotation],list(annotation))
            for name in ('holdout_train.csv','holdout_val.csv','test.csv'):
                write(protocol/name,[annotation] if name=='holdout_train.csv' else [],list(annotation))
            prior=root/'prior';prior.mkdir()
            write(prior/'proposed_manifest.csv',[],['image_path'])
            write(prior/'near_duplicate_candidates.csv',[],['left','right','hamming_distance'])
            with patch('src.validate_full_face_dataset.evaluate_sample') as evaluate:
                summary=validate(root/'dataset',prior,root/'output')
                evaluate.assert_not_called()
            self.assertEqual(summary['full_face_filename_matches'],1)
            self.assertEqual(summary['real_images_tested'],0)
            self.assertEqual(summary['decision'],'NO-GO')
            for filename in ('pilot_summary.json','class_acceptance.csv','readiness_report.md'):
                self.assertTrue((root/'output'/filename).exists())
            with self.assertRaises(FileExistsError):validate(root/'dataset',prior,root/'output')
