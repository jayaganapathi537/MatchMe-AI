"""Synthetic fixtures only: no real dataset pixels, labels or identities."""
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from src.ml_schema import FEATURES
from src.stw_adapter import (MaskConfig, segmented_pixels, segmented_features,
    load_segmented_pixels, export_names, map_crops, assign_partitions,
    audit_manifest, near_duplicate_pairs, image_fingerprint)


class STWAdapterTests(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((64,64),np.uint8);self.mask[8:56,8:56]=255
        self.mask[22:28,20:44]=0  # Internal masked region, not just image border.
        self.image=np.zeros((64,64,3),np.uint8);self.image[self.mask>0]=(25,40,60)
        self.row={'paths':'source/a.bmp','class':'10','dataset':'synthetic','tokens':'p1','new_tokens':'p1_synthetic'}

    def test_valid_pixels_schema_and_input_unchanged(self):
        original=self.image.copy();mask=self.mask.copy()
        pixels=segmented_pixels(self.image,self.mask,provenance_verified=True)
        self.assertEqual(pixels.shape[1],3)
        self.assertTrue(np.all(pixels==[25,40,60]))
        self.assertEqual(list(segmented_features(self.image,self.mask,provenance_verified=True)),FEATURES)
        np.testing.assert_array_equal(original,self.image);np.testing.assert_array_equal(mask,self.mask)

    def test_jpeg_artifacts_and_dark_preservation(self):
        # Spatial mask exclusion works even if background artefacts are brighter
        # than valid skin; no luminance or fixed skin-colour threshold is applied.
        image=np.full_like(self.image,12);image[self.mask>0]=(1,2,3)
        pixels=segmented_pixels(image,self.mask,provenance_verified=True)
        self.assertTrue(np.all(pixels==[1,2,3]))
        ok,data=cv2.imencode('.jpg',self.image,[cv2.IMWRITE_JPEG_QUALITY,65]);self.assertTrue(ok)
        decoded=cv2.imdecode(data,cv2.IMREAD_COLOR)
        pixels=segmented_pixels(decoded,self.mask,provenance_verified=True,config=MaskConfig(erosion_pixels=4))
        self.assertTrue(len(pixels)>100)
        self.assertTrue(np.median(pixels[:,2])>40)
        image[self.mask>0]=0
        # Even zero-intensity pixels are not discarded inside a verified mask.
        self.assertTrue(np.all(segmented_pixels(image,self.mask,provenance_verified=True)==0))

    def test_invalid_masks_images_and_variants(self):
        cases=[(None,self.mask),(np.zeros((0,0,3),np.uint8),np.zeros((0,0),np.uint8)),(self.image,None),(self.image,np.zeros_like(self.mask)),(self.image,np.zeros((2,2),np.uint8)),(self.image,np.full_like(self.mask,12))]
        for image,mask in cases:
            with self.assertRaises(ValueError):segmented_pixels(image,mask,provenance_verified=True)
        with self.assertRaises(ValueError):segmented_pixels(self.image,self.mask)
        tiny=np.zeros_like(self.mask);tiny[10:12,10:12]=1
        with self.assertRaises(ValueError):segmented_pixels(self.image,tiny,provenance_verified=True)
        with self.assertRaises(ValueError):MaskConfig(variant='full_face')
        with self.assertRaises(ValueError):MaskConfig(min_pixels=0)
        self.assertTrue(len(segmented_pixels(self.image,self.mask,provenance_verified=True,config=MaskConfig(variant='cheeks_nose')))>0)

    def test_unreadable_and_lossless_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);image=root/'fixture.jpg';mask=root/'mask.png'
            image.write_bytes(b'invalid')
            with self.assertRaises(ValueError):load_segmented_pixels(image,mask,provenance_verified=True)
            cv2.imwrite(str(image),self.image);cv2.imwrite(str(mask),self.mask)
            self.assertEqual(load_segmented_pixels(image,mask,provenance_verified=True).shape[1],3)
            with self.assertRaises(ValueError):load_segmented_pixels(image,root/'mask.jpg',provenance_verified=True)

    def test_mapping_and_ambiguity(self):
        names=export_names(self.row)
        skin=Path('images/all_cropped_skin_only_images/10')/names['skin_only']
        face=skin.with_name(names['full_face'])
        rows,issues=map_crops([skin,face],[self.row])
        self.assertEqual({r['crop_variant'] for r in rows},{'skin_only','full_face'})
        self.assertFalse(issues)
        rows,issues=map_crops([skin],[self.row,{**self.row,'paths':'other/a.png'}])
        self.assertFalse(rows);self.assertEqual(issues[0]['reason'],'ambiguous annotation match')
        rows,issues=map_crops([Path('images/9')/names['skin_only']],[self.row])
        self.assertFalse(rows)
        casia={**self.row,'dataset':'Casia Face Africa','tokens':'1','paths':'CASIA/C2/image.png'}
        self.assertEqual(export_names(casia)['skin_only'],'1_C2_Casia Face Africa_image.jpg')

    def test_partition_group_and_duplicate_checks(self):
        skin=Path('images/all_cropped_skin_only_images/10')/export_names(self.row)['skin_only']
        mapped,_=map_crops([skin],[self.row])
        assigned=assign_partitions(mapped,{'train':[self.row],'test':[self.row]})
        self.assertEqual(assigned[0]['split'],'unassigned')
        rows=[{**mapped[0],'split':'train','sha256':'a','dhash':0}, {**mapped[0],'split':'test','sha256':'a','dhash':1,'image_path':'second.jpg'}]
        audit=audit_manifest(rows)
        self.assertEqual(audit['leakage_groups'],{'original':1,'identity':1,'exact_content':1})
        self.assertEqual(len(list(near_duplicate_pairs(rows))),1)
        rows[1]['dhash']=(1<<64)-1
        self.assertFalse(list(near_duplicate_pairs(rows)))
        self.assertEqual(len(audit['insufficient_test_classes']),10)

    def test_fingerprint_and_radius(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic.png';cv2.imwrite(str(path),self.image)
            self.assertEqual(image_fingerprint(path),image_fingerprint(path))
        with self.assertRaises(ValueError):list(near_duplicate_pairs([],max_distance=30))
