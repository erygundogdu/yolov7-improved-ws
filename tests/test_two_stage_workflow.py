import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from detect_two_stage.extract_video_frames import crop_bounds, extract
from detect_two_stage.dino_knn import ReferenceBank


class WorkflowTests(unittest.TestCase):
    def test_crop_bounds(self):
        self.assertEqual(crop_bounds(1000, -2, 2300, 1760, 1664), (636, 0, 2300, 1664))
        with self.assertRaises(ValueError):
            crop_bounds(0, 0, 1600, 1760, 1664)

    def test_video_export_preserves_crop_and_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (96, 64))
            self.assertTrue(writer.isOpened())
            for i in range(5):
                image = np.zeros((64, 96, 3), dtype=np.uint8)
                image[:, 32:] = 120 + i * 10
                writer.write(image)
            writer.release()
            output = Path(directory) / 'out'
            with patch('detect_two_stage.extract_video_frames.choose_crop', return_value=(32, 0, 96, 64)):
                extract(source, output, size=64, every=2, save_video=True)
            files = sorted((output / 'frames').glob('*.png'))
            self.assertEqual([p.stem for p in files], ['frame_00000000', 'frame_00000002', 'frame_00000004'])
            self.assertEqual(cv2.imread(str(files[0])).shape, (64, 64, 3))
            self.assertAlmostEqual(cv2.imread(str(files[0])).mean(), 120, delta=3)
            cap = cv2.VideoCapture(str(output / 'cropped.mp4'))
            try:
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 64)
            finally:
                cap.release()

    def test_bank_accumulates_labels_across_images(self):
        from detect_two_stage import create_feature_bank as module

        class Detector:
            stride = torch.tensor([32])

            def eval(self):
                return self

            def __call__(self, tensor):
                return (None,)

        class Encoder:
            def __init__(self, *args):
                self.metadata = {'model': 'test'}

            def encode(self, image, boxes):
                return np.array([[1., 0.]]) if image.mean() < 50 else np.array([[0., 1.]])

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'images'
            folder.mkdir()
            for name, value in [('a.png', 20), ('b.png', 100)]:
                cv2.imwrite(str(folder / name), np.full((64, 64, 3), value, dtype=np.uint8))
            opt = SimpleNamespace(source=str(folder), reference_bank=str(Path(directory) / 'bank.npz'),
                                  device='cpu', det_weights='unused', img_size=64, classes=[2],
                                  dino_repository='', dino_weights='', dino_size=112, dino_batch_size=1,
                                  conf_thres=.25, iou_thres=.45)
            with patch.object(module, 'attempt_load', return_value=Detector()), \
                    patch.object(module, 'DinoEncoder', Encoder), \
                    patch.object(module, 'non_max_suppression', side_effect=lambda *a, **kw: [torch.tensor([[2., 2., 50., 50., .9, 2.]])]), \
                    patch.object(module, 'select_references', side_effect=[{0: 'T'}, {0: 'NONT'}]) as selector:
                module.create_bank(opt)
            self.assertEqual(selector.call_count, 2)
            bank = ReferenceBank.load(opt.reference_bank, {'model': 'test', 'detector_classes': [2]})
            self.assertEqual(bank.predict([[1, 0], [0, 1]]), [('yes', 1.), ('no', 1.)])


if __name__ == '__main__':
    unittest.main()
