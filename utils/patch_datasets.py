"""Bounded on-demand patch loading; source images are never resized or cached."""
import logging
import math
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.datasets import LoadImagesAndLabels, augment_hsv, load_mosaic, random_perspective
from utils.general import xyxy2xywh
from utils.slicing import pad_tile, slice_windows

LOGGER = logging.getLogger(__name__)


def tiled_yolo_config(data, yaml_dir):
    """Accept YOLO YAMLs with a dataset root and names keyed by class ID."""
    data = data.copy()
    if data.get('path'):
        root = Path(yaml_dir) / data['path']
        for split in ('train', 'val', 'test'):
            paths = data.get(split)
            if isinstance(paths, list):
                data[split] = [str(root / path) for path in paths]
            elif paths:
                data[split] = str(root / paths)
    if isinstance(data.get('names'), dict):
        names = {int(index): name for index, name in data['names'].items()}
        if set(names) != set(range(len(names))):
            raise ValueError('YOLO class names must use consecutive IDs starting at zero')
        data['names'] = [names[index] for index in range(len(names))]
    if 'names' in data:
        data.setdefault('nc', len(data['names']))
    return data


def pixel_labels(labels, width, height):
    result = labels.copy()
    if len(result):
        centers = labels[:, 1:3] * [width, height]
        sizes = labels[:, 3:5] * [width, height]
        result[:, 1:3] = centers - sizes / 2
        result[:, 3:5] = centers + sizes / 2
    return result


def crop_labels(labels, x, y, width, height, size, padding):
    result = labels.copy()
    result[:, [1, 3]] = np.clip(result[:, [1, 3]] - x, 0, width)
    result[:, [2, 4]] = np.clip(result[:, [2, 4]] - y, 0, height)
    # Keep every visible nonzero box, including boundary objects.
    result = result[(result[:, 3] > result[:, 1]) & (result[:, 4] > result[:, 2])]
    if len(result):
        xy = (result[:, 1:3] + result[:, 3:5]) / 2 + padding
        wh = result[:, 3:5] - result[:, 1:3]
        result[:, 1:3], result[:, 3:5] = xy / size, wh / size
    return result


class TileDataset(Dataset):
    """A complete grid of overlapping, native-resolution training tiles."""
    def __init__(self, source, size, hyp):
        self.img_size = size
        self.hyp = dict.fromkeys(('degrees', 'translate', 'scale', 'shear', 'perspective',
                                  'hsv_h', 'hsv_s', 'hsv_v', 'fliplr', 'flipud',
                                  'mosaic', 'mixup', 'copy_paste', 'paste_in'), 0.0)
        self.hyp.update(hyp or {})
        self.geometry = {key: self.hyp[key] for key in ('degrees', 'translate', 'scale', 'shear', 'perspective')}
        self.hsv = tuple(self.hyp[key] for key in ('hsv_h', 'hsv_s', 'hsv_v'))
        if self.hyp['copy_paste'] or self.hyp['paste_in']:
            LOGGER.warning('Tile training uses boxes only. Set copy_paste and paste_in to 0.')
        self.mosaic_border = (-(size // 2),) * 2
        self.samples, self.img_files, self.labels = [], [], []
        for path, labels, (width, height) in zip(source.img_files, source.labels, source.shapes):
            w, h = int(width), int(height)
            boxes = pixel_labels(labels, w, h)
            for x, y, x2, y2 in slice_windows(h, w, size):
                cw, ch = x2 - x, y2 - y
                self.samples.append((w, h, x, y, x2, y2))
                self.img_files.append(path)
                self.labels.append(crop_labels(boxes, x, y, cw, ch, size, ((size-cw)//2, (size-ch)//2)))
        self.indices = range(len(self.labels))
        self.segments = [[] for _ in self.indices]  # Tile targets are horizontal boxes.
        self.shapes = np.full((len(self), 2), size, dtype=np.float64)
        LOGGER.info('Tile training: %d source images, %d overlapping %dx%d tiles (%d background).',
                    len(source.img_files), len(self), size, size, sum(not len(labels) for labels in self.labels))

    def __len__(self):
        return len(self.samples)

    def read_tile(self, index):
        w, h, x, y, x2, y2 = self.samples[index]
        path = self.img_files[index]
        image = cv2.imread(path)
        if image is None:
            raise OSError(f'Cannot decode {path}')
        if image.shape[:2] != (h, w):
            raise ValueError(f'Image dimensions do not match the dataset metadata: {path}')
        tile, _ = pad_tile(image[y:y2, x:x2], self.img_size)
        return tile, tile.shape[:2], tile.shape[:2]

    def geometric_sample(self, index):
        if random.random() < self.hyp['mosaic']:
            image, labels = load_mosaic(self, index, TileDataset.read_tile, scale_upper_extra=0)
        else:
            image, _, _ = self.read_tile(index)
            if not any(self.geometry.values()):
                return image, self.labels[index].copy()
            labels = pixel_labels(self.labels[index], self.img_size, self.img_size)
            image, labels = random_perspective(image, labels, scale_upper_extra=0, **self.geometry)
        labels[:, 1:5] = xyxy2xywh(labels[:, 1:5]) / self.img_size
        return image, labels

    def __getitem__(self, index):
        image, labels = self.geometric_sample(index)
        if random.random() < self.hyp['mixup']:
            other, other_labels = self.geometric_sample(random.randrange(len(self)))
            ratio = np.random.beta(8.0, 8.0)
            image = cv2.addWeighted(image, ratio, other, 1 - ratio, 0)
            labels = np.concatenate((labels, other_labels))
        if any(self.hsv):
            augment_hsv(image, *self.hsv)
        if random.random() < self.hyp['fliplr']:
            image = np.fliplr(image)
            labels[:, 1] = 1 - labels[:, 1]
        if random.random() < self.hyp['flipud']:
            image = np.flipud(image)
            labels[:, 2] = 1 - labels[:, 2]
        target = torch.zeros((len(labels), 6))
        target[:, 1:] = torch.from_numpy(labels)
        tensor = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)))
        return tensor, target, self.img_files[index], None


def tile_training_loader(source, size, batch_size, opt, hyp):
    dataset = TileDataset(source, size, hyp)
    workers = min(opt.workers, 2)
    kwargs = dict(num_workers=workers, collate_fn=LoadImagesAndLabels.collate_fn)
    if workers:
        kwargs.update(prefetch_factor=1, persistent_workers=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, **kwargs), dataset


class PatchSources(Dataset):
    def __init__(self, source, size, training):
        self.source, self.size, self.training = source, size, training
        self.img_files, self.labels, self.shapes = source.img_files, source.labels, source.shapes
        self.backgrounds, self.counts = [], []
        unavailable = 0
        for labels, (w, h) in zip(self.labels, self.shapes):
            if not training or max(w, h) <= size:
                self.backgrounds.append([])
                self.counts.append(1)
                continue
            boxes = pixel_labels(labels, w, h)
            # Bounded geometry-only search; no image decoding during planning.
            rng = random.Random(len(self.counts))
            candidates = [(x, y) for x, y, _, _ in slice_windows(int(h), int(w), size, 0)]
            if len(candidates) > 128:
                candidates = rng.sample(candidates, 128)
            candidates += [(rng.randint(0, max(0, int(w) - size)),
                            rng.randint(0, max(0, int(h) - size))) for _ in range(128)]
            free = []
            for x, y in candidates:
                intersects = ((boxes[:, 1] < x + size) & (boxes[:, 3] > x) &
                              (boxes[:, 2] < y + size) & (boxes[:, 4] > y))
                if not intersects.any():
                    free.append((x, y))
            self.backgrounds.append(free)
            positives = min(6, len(labels))
            negatives = (positives if positives else 6) if free else 0
            self.counts.append(positives + negatives)
            unavailable += bool(positives and not free)
        if unavailable:
            LOGGER.warning('Patch loading: %d sources have no background window in the bounded search; '
                           'their background quota is skipped (never mislabeled).', unavailable)
        LOGGER.info('Patch loading: %d originals -> %d patches/epoch; small images pass once.',
                    len(source), sum(self.counts))

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        image = cv2.imread(self.img_files[index])
        if image is None:
            raise OSError(f'Cannot decode {self.img_files[index]}')
        h, w = image.shape[:2]
        labels = pixel_labels(self.labels[index], w, h)
        if not self.training:
            target = torch.zeros((len(labels), 6))
            target[:, 1:] = torch.from_numpy(self.labels[index].copy())
            return (torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))),
                    target, self.img_files[index], ((h, w), ((1., 1.), (0., 0.))))
        windows = []
        small = max(h, w) <= self.size
        if small:
            windows = [(0, 0)]
        else:
            for ti in random.sample(range(len(labels)), min(6, len(labels))):
                box = labels[ti, 1:]
                coords = []
                for low, high, length in ((box[0], box[2], w), (box[1], box[3], h)):
                    limit = max(0, length - self.size)
                    lo, hi = max(0, math.ceil(high - self.size)), min(limit, math.floor(low))
                    coords.append(random.randint(lo, hi) if lo <= hi else
                                  int(np.clip((low + high - self.size) / 2, 0, limit)))
                windows.append(tuple(coords))
            negatives = self.counts[index] - len(windows)
            windows.extend(random.choices(self.backgrounds[index], k=negatives))
        patches = []
        for x, y in windows:
            tile = image[y:y + self.size, x:x + self.size].copy()
            ch, cw = tile.shape[:2]
            tile, padding = pad_tile(tile, self.size)
            targets = crop_labels(labels, x, y, cw, ch, self.size, padding)
            # Exact-size and smaller sources pass through with padding only.
            if not small:
                hyp = self.source.hyp
                augment_hsv(tile, hyp.get('hsv_h', 0), hyp.get('hsv_s', 0), hyp.get('hsv_v', 0))
                if random.random() < hyp.get('fliplr', 0):
                    tile = np.fliplr(tile)
                    targets[:, 1] = 1 - targets[:, 1]
                if random.random() < hyp.get('flipud', 0):
                    tile = np.flipud(tile)
                    targets[:, 2] = 1 - targets[:, 2]
            target = torch.zeros((len(targets), 6))
            target[:, 1:] = torch.from_numpy(targets)
            tensor = torch.from_numpy(np.ascontiguousarray(tile[:, :, ::-1].transpose(2, 0, 1)))
            patches.append((tensor, target, self.img_files[index], None))
        return patches

    def anchor_dataset(self):
        labels = []
        for original, shape in zip(self.labels, self.shapes):
            adjusted = original.copy()
            adjusted[:, 3:5] = np.minimum(original[:, 3:5] * shape, self.size) / self.size
            labels.append(adjusted)
        return SimpleNamespace(labels=labels, shapes=np.full_like(self.shapes, self.size))


def identity(value):
    return value


class PatchLoader:
    def __init__(self, loader, batch_size, buffer_size=64):
        self.loader, self.dataset = loader, loader.dataset
        self.batch_size, self.buffer_size = batch_size, max(buffer_size, batch_size)
        self.num_workers = loader.num_workers

    def __len__(self):
        return math.ceil(sum(self.dataset.counts) / self.batch_size)

    def __iter__(self):
        buffer, batch = [], []
        for patches in self.loader:
            buffer.extend(patches)
            while len(buffer) >= self.buffer_size:
                batch.append(buffer.pop(random.randrange(len(buffer))))
                if len(batch) == self.batch_size:
                    yield LoadImagesAndLabels.collate_fn(batch)
                    batch = []
        random.shuffle(buffer)
        for patch in buffer:
            batch.append(patch)
            if len(batch) == self.batch_size:
                yield LoadImagesAndLabels.collate_fn(batch)
                batch = []
        if batch:
            yield LoadImagesAndLabels.collate_fn(batch)


def create_patch_dataloader(path, size, batch_size, stride, opt, hyp=None, training=False, prefix='', tiled=False):
    source = LoadImagesAndLabels(path, size, batch_size, augment=training and not tiled, hyp=hyp,
                                cache_images=False, single_cls=opt.single_cls, stride=stride, prefix=prefix)
    if training and tiled:
        return tile_training_loader(source, size, batch_size, opt, hyp)
    dataset = PatchSources(source, size, training)
    workers = min(getattr(opt, 'workers', 2), 2)
    kwargs = dict(num_workers=workers, pin_memory=False)
    if workers:
        kwargs.update(prefetch_factor=1, persistent_workers=True)
    if training:
        loader = DataLoader(dataset, batch_size=None, shuffle=True, collate_fn=identity, **kwargs)
        return PatchLoader(loader, batch_size), dataset
    loader = DataLoader(dataset, batch_size=1, collate_fn=LoadImagesAndLabels.collate_fn, **kwargs)
    return loader, dataset
