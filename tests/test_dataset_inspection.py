"""Synthetic fixtures only; never opens the real dataset."""
import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from src.inspect_dataset import inspect, write_reports


class DatasetInspectionTests(unittest.TestCase):
    def test_missing_root(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): inspect(directory)

    def test_inventory_and_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'images').mkdir();(root/'splits/individuals_train_test_splits').mkdir(parents=True)
            Image.new('RGB',(20,30),'red').save(root/'images/a.png')
            (root/'images/b.png').write_bytes((root/'images/a.png').read_bytes())
            (root/'images/c.png').write_bytes(b'not an image')
            rows=[{'paths':'remote/a.png','class':'1','dataset':'synthetic','new_tokens':'person1'}, {'paths':'remote/b.png','class':'10','dataset':'synthetic','new_tokens':'person1'}, {'paths':'remote/missing.png','class':'invalid','dataset':'synthetic','new_tokens':''}]
            def write(path, values):
                with path.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(values)
            write(root/'splits/all_annotated_data.csv',rows+rows[:1])
            write(root/'splits/individuals_train_test_splits/train.csv',rows[:1])
            write(root/'splits/individuals_train_test_splits/test.csv',rows[1:2])
            result=inspect(root)
            self.assertEqual(result['images'],3)
            self.assertEqual(result['corrupted_images'],1)
            self.assertEqual(result['duplicate_image_files'],1)
            self.assertEqual(result['duplicate_annotation_rows'],1)
            self.assertEqual(result['annotations_without_images'],1)
            self.assertEqual(result['invalid_labels'],1)
            self.assertEqual(result['split_overlaps'][0]['individual_overlap'],1)
            self.assertEqual(result['split_overlaps'][0]['exact_content_overlap'],1)
            write_reports(result,root/'report')
            self.assertTrue((root/'report/class_distribution.png').exists())
            with self.assertRaises(FileExistsError): write_reports(result,root/'report')
