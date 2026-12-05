import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.patch_datasets import PatchLoader, PatchSources, TileDataset, crop_labels, identity, pixel_labels
from utils.slicing import slice_windows, sliced_predictions


class Source:
    def __init__(self, paths, labels, shapes):
        self.img_files, self.labels, self.shapes = paths, labels, np.array(shapes)
        self.hyp = {}

    def __len__(self):
        return len(self.img_files)


class TileModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.stride = torch.tensor([32])
        self.names = ['ship']
        self.calls = 0

    def forward(self, image, augment=False):
        assert tuple(image.shape) == (1, 3, 640, 640)
        # Same native object seen by the two overlapping tiles of a 1024x640 source.
        center = 500 if self.calls % 2 == 0 else 116
        self.calls += 1
        return image.new_tensor([[[center, 300, 40, 20, .99, .99]]]), None


class MultiClassTileModel(TileModel):
    def __init__(self):
        super().__init__()
        self.names = {0: 'airplane', 1: 'ship', 2: 'vehicle'}

    def forward(self, image, augment=False):
        raw, _ = super().forward(image, augment)
        # Higher-scoring vehicle overlaps the ship; class filtering must happen before merging.
        scores = image.new_tensor([[[.01, .95, .99]]])
        return torch.cat((raw[:, :, :5], scores), 2), None


class PatchLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        random.seed(7)

    def tearDown(self):
        self.temp.cleanup()

    def image(self, name, height, width):
        path = self.root / name
        image = np.full((height, width, 3), (10, 20, 30), dtype=np.uint8)
        cv2.imwrite(str(path), image)
        return str(path), image

    def test_small_and_exact_images_are_padding_only(self):
        for h, w in [(200, 400), (640, 640)]:
            path, original = self.image(f'{h}.png', h, w)
            source = Source([path], [np.array([[0, .5, .5, .2, .2]], np.float32)], [(w, h)])
            dataset = PatchSources(source, 640, True)
            self.assertEqual(dataset.counts, [1])
            tensor, targets, _, _ = dataset[0][0]
            result = tensor.numpy().transpose(1, 2, 0)[:, :, ::-1]
            left, top = (640 - w) // 2, (640 - h) // 2
            np.testing.assert_array_equal(result[top:top+h, left:left+w], original)
            np.testing.assert_allclose(targets[0, 2:].numpy(), [.5, .5, .2*w/640, .2*h/640])
            if h < 640:
                self.assertTrue((result[0] == 114).all())

    def test_other_instances_and_edge_boxes_are_retained(self):
        labels = np.array([[0, .5, .5, .1, .1], [0, .8, .5, .2, .2]], np.float32)
        boxes = pixel_labels(labels, 1000, 1000)
        result = crop_labels(boxes, 200, 200, 640, 640, 640, (0, 0))
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result[1, 1:], [570/640, 300/640, 140/640, 200/640])

    def test_grid_tiles_cover_wide_source_and_apply_flips_to_padded_tiles(self):
        path, _ = self.image('wide.png', 200, 1200)
        labels = np.array([[0, .5, .3, 1/6, .2]], np.float32)
        dataset = TileDataset(Source([path], [labels], [(1200, 200)]), 640, {'fliplr': 1, 'flipud': 1})
        self.assertEqual(len(dataset), 3)
        image, target, _, _ = dataset[-1]
        self.assertEqual(tuple(image.shape), (3, 640, 640))
        self.assertTrue((image[:, :220] == 114).all())
        np.testing.assert_allclose(target[0, 2:], [1 - 70/640, 1 - 280/640, 140/640, 40/640], atol=1e-7)
        np.testing.assert_allclose(dataset.labels[-1][0, 1:], [70/640, 280/640, 140/640, 40/640], atol=1e-7)

    def test_mosaic_and_mixup_keep_square_tiles_and_valid_boxes(self):
        path, _ = self.image('square.png', 640, 640)
        labels = np.array([[0, .5, .5, .45, .45]], np.float32)
        source = Source([path], [labels], [(640, 640)])
        tile, target, _, _ = TileDataset(source, 640, {'mixup': 1})[0]
        self.assertEqual(tuple(tile.shape), (3, 640, 640))
        self.assertEqual(len(target), 2)
        tile, target, _, _ = TileDataset(source, 640, {'mixup': 1, 'mosaic': 1})[0]
        self.assertEqual(tuple(tile.shape), (3, 640, 640))
        self.assertGreater(len(target), 0)
        self.assertTrue(((target[:, 2:] >= 0) & (target[:, 2:] <= 1)).all())

    def test_instance_quota_backgrounds_and_batch_carry(self):
        paths, labels = [], []
        for i in range(3):
            path, _ = self.image(f'large{i}.png', 1400, 1400)
            paths.append(path)
            labels.append(np.array([[0, .25, .25, .04, .04],
                                    [0, .35, .25, .04, .04],
                                    [0, .25, .35, .04, .04]], np.float32))
        dataset = PatchSources(Source(paths, labels, [(1400, 1400)]*3), 640, True)
        self.assertEqual(dataset.counts, [6, 6, 6])
        for i in range(3):
            patches = dataset[i]
            self.assertTrue(all(len(p[1]) for p in patches[:3]))
            self.assertTrue(all(not len(p[1]) for p in patches[3:]))
        loader = PatchLoader(DataLoader(dataset, batch_size=None, collate_fn=identity), 16)
        batches = list(loader)
        self.assertEqual(len(loader), 2)
        self.assertEqual([len(batch[0]) for batch in batches], [16, 2])
        for images, targets, _, _ in batches:
            self.assertEqual(tuple(images.shape[1:]), (3, 640, 640))
            self.assertTrue((targets[:, 0] < len(images)).all())
        anchors = dataset.anchor_dataset()
        np.testing.assert_allclose(anchors.labels[0][:, 3:5] * 640, labels[0][:, 3:5] * 1400)

    def test_crowded_sources_never_produce_false_background(self):
        path, _ = self.image('crowded.png', 800, 800)
        dataset = PatchSources(Source([path], [np.array([[0, .5, .5, 1., 1.]], np.float32)],
                                      [(800, 800)]), 640, True)
        self.assertEqual(dataset.counts, [1])
        self.assertEqual(len(dataset[0][0][1]), 1)

    def test_sliced_native_coordinates_global_merge_and_complete_coverage(self):
        windows = slice_windows(900, 1500, 640)
        coverage = np.zeros((900, 1500), bool)
        for x0, y0, x1, y1 in windows:
            coverage[y0:y1, x0:x1] = True
        self.assertTrue(coverage.all())
        model = TileModel()
        result = sliced_predictions(model, torch.zeros((3, 640, 1024), dtype=torch.uint8),
                                    640, torch.device('cpu'), False, .001, .6)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0, :4].numpy(), [480, 290, 520, 310])

    def test_full_validation_map_uses_original_labels(self):
        import test as evaluation
        from utils.patch_datasets import create_patch_dataloader
        images = self.root / 'images'
        labels = self.root / 'labels'
        images.mkdir()
        labels.mkdir()
        cv2.imwrite(str(images / 'sample.png'), np.zeros((640, 1024, 3), np.uint8))
        (labels / 'sample.txt').write_text(f'0 {500/1024} {300/640} {40/1024} {20/640}\n')
        options = SimpleNamespace(single_cls=False, workers=0)
        loader, dataset = create_patch_dataloader(str(images), 640, 16, 32, options)
        original, target, _, shapes = next(iter(loader))
        self.assertEqual(tuple(original.shape), (1, 3, 640, 1024))
        self.assertEqual(shapes[0], ((640, 1024), ((1., 1.), (0., 0.))))
        results, _, _ = evaluation.test(dict(nc=1, names=['ship'], val=str(images)),
                                        model=TileModel(), dataloader=loader, sahi=640,
                                        plots=False, half_precision=False, save_dir=self.root)
        self.assertGreater(results[2], .99)
        self.assertGreater(results[3], .99)
        self.assertEqual(results[4:], (0., 0., 0.))

    def test_windows_worker_loading_across_epochs(self):
        from utils.patch_datasets import create_patch_dataloader
        images, labels = self.root / 'images', self.root / 'labels'
        images.mkdir()
        labels.mkdir()
        cv2.imwrite(str(images / 'sample.png'), np.zeros((1000, 1000, 3), np.uint8))
        (labels / 'sample.txt').write_text('0 .2 .2 .05 .05\n')
        loader, dataset = create_patch_dataloader(str(images), 640, 16, 32,
                                                 SimpleNamespace(single_cls=False, workers=1),
                                                 hyp={}, training=True)
        for _ in range(2):
            batches = list(loader)
            self.assertEqual(sum(len(b[0]) for b in batches), sum(dataset.counts))
            self.assertEqual(len(batches), len(loader))
        # Release persistent workers before TemporaryDirectory cleanup on Windows.
        del loader

    def test_class_selection_and_mismatch_validation(self):
        from utils.metrics import evaluation_class_settings
        model = MultiClassTileModel()
        data = dict(nc=1, names={0: 'gemi'})
        with self.assertRaisesRegex(ValueError, 'Checkpoint has 3 classes'):
            evaluation_class_settings(model, data)
        names, classes = evaluation_class_settings(model, data, model_class=1)
        self.assertEqual(names, {0: 'gemi'})
        self.assertEqual(classes, [1])
        with self.assertRaisesRegex(ValueError, 'between 0 and 2'):
            evaluation_class_settings(model, data, model_class=3)
        with self.assertRaisesRegex(ValueError, 'single-class dataset'):
            evaluation_class_settings(model, dict(nc=2, names=['a', 'b']), model_class=1)

    def test_model_class_remapping_in_both_evaluators(self):
        import importlib.util
        import test as evaluation
        spec = importlib.util.spec_from_file_location('legacy_evaluation',
                   Path(__file__).resolve().parents[1] / 'sahi' / 'test_sahi.py')
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        for evaluator, width, kwargs in ((evaluation.test, 1024, dict(sahi=640)),
                                         (legacy.test, 640, dict(sahi=False))):
            targets = torch.tensor([[0., 0., 500/width, 300/640, 40/width, 20/640]])
            loader = [(torch.zeros((1, 3, 640, width), dtype=torch.uint8), targets,
                       ['sample.png'], [((640, width), ((1., 1.), (0., 0.)))])]
            data = dict(nc=1, names={0: 'gemi'}, val=str(self.root))
            results, _, _ = evaluator(data, model=MultiClassTileModel(), dataloader=loader,
                                      model_class=1, plots=False, half_precision=False,
                                      save_dir=self.root, **kwargs)
            self.assertGreater(results[2], .99)
            self.assertGreater(results[3], .99)

    def test_background_and_mixed_batches_backpropagate_both_losses(self):
        from utils.loss import ComputeLoss, ComputeLossOTA
        head = torch.nn.Module()
        head.na, head.nc, head.nl = 3, 1, 3
        head.stride = torch.tensor([8., 16., 32.])
        head.anchors = torch.tensor([[[1., 1.], [2., 2.], [3., 3.]]] * 3)
        model = torch.nn.Module()
        model.parameter = torch.nn.Parameter(torch.zeros(1))
        model.model = torch.nn.ModuleList([head])
        model.hyp = dict(cls_pw=1., obj_pw=1., fl_gamma=0., box=.05, obj=1., cls=.3, anchor_t=4.)
        model.gr = 1.
        for criterion in (ComputeLoss, ComputeLossOTA):
            for targets in (torch.empty((0, 6)), torch.tensor([[0., 0., .5, .5, .05, .05]])):
                predictions = [torch.zeros((2, 3, n, n, 6), requires_grad=True) for n in (80, 40, 20)]
                loss_function = criterion(model)
                args = (predictions, targets, torch.zeros((2, 3, 640, 640))) if criterion is ComputeLossOTA else (predictions, targets)
                loss, _ = loss_function(*args)
                self.assertTrue(torch.isfinite(loss).all())
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in predictions))


if __name__ == '__main__':
    unittest.main()
