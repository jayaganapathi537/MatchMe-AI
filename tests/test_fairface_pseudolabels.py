"""ML-5 synthetic metadata and Parquet fixtures only; no real dataset access."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.fairface_pseudolabels import (SOURCE_REPO,SOURCE_CONFIG,SOURCE_SPLIT,REQUIRED,
    verify_image_bytes,select_representative,inspect_metadata,acquire_selected,
    extract_verified,phase_summary)


def row(index=0,score=4.2,sd=.2,content=None):
    content=content or f'artificial image {index}'.encode()
    return {'source_repo':SOURCE_REPO,'source_config':SOURCE_CONFIG,'source_split':SOURCE_SPLIT,
        'parquet_file':'1.25/train-fixture.parquet','row':index,
        'image_sha256':hashlib.sha256(content).hexdigest(),'mst_r5':score,'r5_member_sd':sd}


class PseudoLabelTests(unittest.TestCase):
    def test_hash_verification_rejects_mismatch(self):
        content=b'synthetic fixture';self.assertTrue(verify_image_bytes(content,hashlib.sha256(content).hexdigest()))
        with self.assertRaises(ValueError):verify_image_bytes(content,'0'*64)
        with self.assertRaises(ValueError):verify_image_bytes(None,'0'*64)

    def test_stratification_preserves_raw_scores_and_high_disagreement(self):
        frame=pd.DataFrame([row(i+20*label,score=label+.05,sd=float(i)) for label in (2,4,8) for i in range(20)])
        selected,report=select_representative(frame,limit=18)
        self.assertEqual(len(selected),18)
        self.assertEqual({r['mst_bin'] for r in selected},{2,4,8})
        self.assertEqual({r['sd_stratum'] for r in selected},{0,1,2})
        self.assertTrue(any(r['r5_member_sd']>15 for r in selected))
        self.assertTrue(all(r['mst_r5'] in (2.05,4.05,8.05) for r in selected))
        full,_=select_representative(frame,limit=60)
        self.assertEqual(selected,full[:18])
        self.assertEqual(selected,select_representative(frame.sample(frac=1,random_state=9),limit=18)[0])

    def test_invalid_metadata_duplicates_and_conflicts(self):
        rows=[row(0),row(0),row(1,score=.9),row(2,score=10.2),row(3,sd=-1),{**row(4),'source_config':'0.25'},row(5),{**row(5),'mst_r5':6.}]
        selected,report=select_representative(pd.DataFrame(rows),limit=20)
        self.assertEqual(len(selected),3)
        self.assertEqual(report['conflicting_hashes_excluded'],1)
        self.assertEqual(report['invalid_records_excluded'],2)
        outside=[r for r in selected if r['score_outside_nominal_range']]
        self.assertEqual({r['mst_r5'] for r in outside},{.9,10.2})
        self.assertEqual({r['mst_bin'] for r in outside},{1,10})
        with self.assertRaises(ValueError):select_representative(pd.DataFrame(rows),limit=10001)

    def test_metadata_report_and_derived_rounding(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metadata.parquet'
            rows=[row(0,score=4.5),row(1,score=.8),row(2,score=10.3),{**row(3),'r5_member_sd':None}]
            pq.write_table(pa.Table.from_pylist(rows),path)
            frame,report=inspect_metadata(path)
            self.assertEqual(report['actual_rows'],4)
            self.assertEqual(report['below_mst_1'],1);self.assertEqual(report['above_mst_10'],1)
            self.assertEqual(report['missing_values']['r5_member_sd'],1)
            self.assertEqual(report['rounded_half_up_without_clipping'][5],1)
            self.assertEqual(frame.iloc[0]['mst_r5'],4.5)

    def test_source_index_bytes_and_image_column_only(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from src.ml_schema import FEATURES
        content=b'synthetic source bytes';metadata=row(1,content=content)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'manifests').mkdir();(root/'images').mkdir();(root/'cache/1.25').mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([{'image':{'bytes':b'wrong row','path':None},'race':'never read'}, {'image':{'bytes':content,'path':None},'race':'never read'}]),root/'cache/1.25/train-fixture.parquet',row_group_size=1)
            selection,_=select_representative(pd.DataFrame([metadata]),limit=1)
            # Parquet source rows are only accessed with columns=['image'].
            original=pq.ParquetFile
            calls=[]
            class Spy:
                def __init__(self,path):self.inner=original(path);self.metadata=self.inner.metadata
                def iter_batches(self,**kwargs):calls.append(kwargs['columns']);return self.inner.iter_batches(**kwargs)
            with patch('pyarrow.parquet.ParquetFile',Spy):acquired=acquire_selected(selection,root,root,'synthetic')
            self.assertEqual(calls,[['image']]);self.assertEqual(acquired[0]['status'],'verified')
            self.assertEqual((root/acquired[0]['local_path']).read_bytes(),content)
            with patch('src.academic_v2.development_features',return_value={'policies':{'crop_stable_v2':dict.fromkeys(FEATURES,1.)},'seconds':.1}):
                extracted=extract_verified(acquired,root,root,'synthetic')
            self.assertEqual(extracted[0]['mst_r5'],4.2);self.assertNotIn('race',extracted[0])
            self.assertEqual(phase_summary(acquired,extracted)['features_successful'],1)
            resumed=acquire_selected(selection,root,root,'resumed');self.assertEqual(resumed[0]['status'],'verified')
            (root/acquired[0]['local_path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):acquire_selected(selection,root,root,'changed')

    def test_mismatched_and_missing_rows_not_fabricated(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'manifests').mkdir();(root/'images').mkdir();(root/'cache/1.25').mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([{'image':{'bytes':b'not expected','path':None}}]),root/'cache/1.25/train-fixture.parquet')
            selection,_=select_representative(pd.DataFrame([row(0),row(50)]),limit=2)
            records=acquire_selected(selection,root,root,'invalid')
            self.assertEqual({r['status'] for r in records},{'hash_mismatch','source_row_out_of_range'})
            self.assertFalse(list((root/'images').iterdir()))

    def test_interrupted_checkpoint_tail_is_preserved_and_resumable(self):
        from src.fairface_pseudolabels import read_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.jsonl'
            record={'image_sha256':'a'*64,'status':'verified'}
            path.write_bytes((json.dumps(record)+'\n').encode()+b'{"incomplete":')
            recovered=read_checkpoint(path)
            self.assertEqual(recovered['a'*64],record)
            self.assertEqual(path.with_name(path.name+'.incomplete_tail').read_bytes(),b'{"incomplete":')
            self.assertEqual(read_checkpoint(path)['a'*64],record)

    def test_validation_shard_is_excluded_even_when_split_claims_train(self):
        frame=pd.DataFrame([row(0),{**row(1),'parquet_file':'1.25/validation-fixture.parquet'}])
        selected,report=select_representative(frame,limit=10)
        self.assertEqual(len(selected),1)
        self.assertEqual(report['invalid_records_excluded'],1)

    def test_prior_overlap_is_image_provenance_not_person_matching(self):
        from src.fairface_pseudolabels import prior_fairface_overlap
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=root/'prior.csv'
            fields=['source_dataset','sha256','original_image_id','split']
            with manifest.open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
                writer.writerow({'source_dataset':'FairFace','sha256':'b'*64,'original_image_id':'fixture/train/3.jpg','split':'test'})
            records=[{'status':'verified','image_sha256':'a'*64,'source_image_path':'3.jpg'}]
            result=prior_fairface_overlap(records,manifest,root/'overlap.jsonl')
            self.assertEqual(result['potential_original_filename_overlap'],1)
            self.assertEqual(result['potential_previous_holdout_overlap'],1)
            self.assertEqual(result['exact_byte_overlap'],0)
            self.assertTrue(result['not_person_identity_matching'])
