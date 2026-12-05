"""On-demand 640px ship crops from DIOR, Bartin and ShipRSImageNet."""
import json
import logging
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.datasets import LoadImagesAndLabels, augment_hsv
from utils.patch_datasets import PatchSources, crop_labels, pixel_labels, tile_training_loader
from utils.shiprs import clipped_box, read_annotations
from utils.slicing import pad_tile, slice_windows

LOGGER = logging.getLogger(__name__)
SIZE = 640
BARTIN_EDGE_MARGIN = 0.15
BARTIN_BATCH_MIN_SIZE = 32


def augment_ship_geometry(image, labels, hyp, protect_bartin=False):
    """Apply random rotation, scale and translation to a crop and its YOLO boxes."""
    degrees, translate, scale = (float(hyp.get(k, 0)) for k in ('degrees', 'translate', 'scale'))
    if not all(math.isfinite(v) and v >= 0 for v in (degrees, translate, scale)) or scale >= 1:
        raise ValueError('Ship crop degrees and translate must be finite and nonnegative; scale must be in [0, 1)')
    if not (degrees or translate or scale):
        return image, labels
    # A positive Bartin crop's first box is the ship used to choose the crop.
    for _ in range(10 if protect_bartin else 1):
        angle = random.uniform(-degrees, degrees)
        factor = random.uniform(1 - scale, 1 + scale)
        matrix = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, factor)
        matrix[:, 2] += [random.uniform(-translate, translate) * SIZE,
                         random.uniform(-translate, translate) * SIZE]
        transformed = labels.copy()
        if len(labels):
            centers = labels[:, 1:3] * SIZE
            half = labels[:, 3:5] * (SIZE / 2)
            lo, hi = centers - half, centers + half
            corners = np.stack((np.column_stack((lo[:, 0], lo[:, 1])),
                                np.column_stack((hi[:, 0], lo[:, 1])),
                                np.column_stack((hi[:, 0], hi[:, 1])),
                                np.column_stack((lo[:, 0], hi[:, 1]))), axis=1)
            corners = corners @ matrix[:, :2].T + matrix[:, 2]
            mins, maxs = corners.min(axis=1), corners.max(axis=1)
            margin = SIZE * BARTIN_EDGE_MARGIN
            if protect_bartin and (np.any(mins[0] < margin) or np.any(maxs[0] > SIZE - margin)):
                continue
            mins, maxs = mins.clip(0, SIZE), maxs.clip(0, SIZE)
            keep = np.all(maxs > mins, axis=1)
            transformed = transformed[keep]
            transformed[:, 1:3] = (mins[keep] + maxs[keep]) / (2 * SIZE)
            transformed[:, 3:5] = (maxs[keep] - mins[keep]) / SIZE
        image = cv2.warpAffine(image, matrix, (SIZE, SIZE), borderValue=(114, 114, 114))
        return image, transformed
    return image, labels  # Keep the original when no attempt respects the margin.


class ShipRSSource:
    """Read the official level-0 COCO boxes directly; class 0 is ship."""
    def __init__(self, split):
        root = Path('data/ShipRSImageNet_V1.1/dataset/ShipRSImageNet')
        annotation_path = root / 'COCO_Format' / f'ShipImageNet_{split}_bnbox_level_0.json'
        image_dir = root / 'VOC_Format' / 'JPEGImages'
        with annotation_path.open(encoding='utf-8') as f:
            data = json.load(f)
        ship_ids = {c['id'] for c in data['categories'] if c['name'].strip().lower() == 'ship'}
        dock_ids = {c['id'] for c in data['categories'] if c['name'].strip().lower() == 'dock'}
        if not ship_ids:
            raise ValueError(f'No Ship category in {annotation_path}')
        if not dock_ids:
            raise ValueError(f'No DOCK category in {annotation_path}')
        annotations, excluded_ships, docks = defaultdict(list), defaultdict(list), defaultdict(list)
        for ann in data['annotations']:
            if ann['category_id'] in ship_ids:
                excluded_ships[ann['image_id']].append(ann['bbox'])
                if not ann.get('ignore', 0):
                    annotations[ann['image_id']].append(ann['bbox'])
            elif ann['category_id'] in dock_ids:
                docks[ann['image_id']].append(ann['bbox'])
        self.img_files, self.labels, self.shapes, self.ship_boxes, self.dock_boxes = [], [], [], [], []
        for image in data['images']:
            path = image_dir / image['file_name']
            if not path.is_file():
                raise FileNotFoundError(f'ShipRSImageNet image missing: {path}')
            w, h = image['width'], image['height']
            if w <= 0 or h <= 0:
                raise ValueError(f'Invalid image dimensions in {annotation_path}: {path}')
            labels = []
            for x, y, bw, bh in annotations[image['id']]:
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + bw), min(h, y + bh)
                if x2 > x1 and y2 > y1:
                    labels.append([0, (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h])
            self.img_files.append(str(path))
            self.shapes.append((w, h))
            self.labels.append(np.asarray(labels, dtype=np.float32).reshape(-1, 5))
            for dest, source_boxes in ((self.ship_boxes, excluded_ships), (self.dock_boxes, docks)):
                xyxy = [[x, y, x + bw, y + bh] for x, y, bw, bh in source_boxes[image['id']]
                        if bw > 0 and bh > 0]
                dest.append(np.asarray(xyxy, dtype=np.float32).reshape(-1, 4))
        self.shapes = np.asarray(self.shapes, dtype=np.float64)


class ShipRSDetectionSource:
    """Read one official split, retaining the configured COCO categories."""
    def __init__(self, annotation_path, names, single_cls=False):
        annotation_path = Path(annotation_path)
        data = read_annotations(annotation_path)
        image_dir = annotation_path.parent.parent / 'VOC_Format' / 'JPEGImages'
        class_ids = {name: index for index, name in enumerate(names)}
        category_ids = {category['id']: class_ids[category['name']]
                        for category in data['categories'] if category['name'] in class_ids}
        if len(category_ids) != len(names):
            raise ValueError(f'Configured class names do not match the categories in {annotation_path}')
        self.category_ids = {class_id: category_id for category_id, class_id in category_ids.items()}
        self.image_ids = {}
        by_image = defaultdict(list)
        for annotation in data['annotations']:
            by_image[annotation['image_id']].append(annotation)

        self.img_files, self.shapes, self.labels, self.all_boxes = [], [], [], []
        for image in data['images']:
            path = image_dir / image['file_name']
            if not path.is_file():
                raise FileNotFoundError(f'ShipRSImageNet image missing: {path}')
            w, h = image['width'], image['height']
            if min(w, h) <= 0:
                raise ValueError(f'Invalid image dimensions: {path}')
            labels, boxes = [], []
            for annotation in by_image[image['id']]:
                x1, y1, x2, y2 = clipped_box(annotation, image)
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append((x1, y1, x2, y2))
                class_id = category_ids.get(annotation['category_id'])
                if class_id is None or annotation.get('ignore') or annotation.get('iscrowd'):
                    continue
                labels.append([0 if single_cls else class_id, (x1+x2)/(2*w), (y1+y2)/(2*h),
                               (x2-x1)/w, (y2-y1)/h])
            self.img_files.append(str(path))
            self.image_ids[Path(path)] = image['id']
            self.shapes.append((w, h))
            self.labels.append(np.asarray(labels, dtype=np.float32).reshape(-1, 5))
            self.all_boxes.append(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        self.shapes = np.asarray(self.shapes, dtype=np.float64)

    def __len__(self):
        return len(self.img_files)


class ShipCrops(Dataset):
    def __init__(self, sources, hyp, training=True, split='train'):
        self.sources, self.hyp, self.training = sources, hyp or {}, training
        self.samples, self.labels, self.img_files = [], [], []
        self.other_indices, self.bartin_groups, self.bartin_background_indices = [], [], []
        counts = Counter({key: 0 for key in ('dior_source_ships', 'dior_positive_crops',
                                             'bartin_source_ships', 'bartin_positive_crops',
                                             'bartin_background_crops', 'bartin_background_unavailable')})
        source_summary = []
        for name, source, ship_class in sources:
            first_crop = len(self.samples)
            for i, (labels, (w, h)) in enumerate(zip(source.labels, source.shapes)):
                boxes = pixel_labels(labels, w, h)
                ships = boxes if ship_class is None else boxes[boxes[:, 0] == ship_class]
                counts[name + '_source_ships'] += len(ships)
                if ship_class is None:
                    self.add_shiprs_windows(source, i, boxes, w, h, counts)
                    continue
                if training and name == 'bartin':
                    self.add_bartin_group(source, i, boxes, ships, w, h, counts)
                    continue
                if name in ('dior', 'shiprs') and len(ships) > 15:
                    # Spread deterministic selections across the annotation order.
                    ships = ships[np.linspace(0, len(ships) - 1, 15, dtype=int)]
                for ship in ships:
                    x = int(np.clip((ship[1] + ship[3] - SIZE) / 2, 0, max(0, w - SIZE)))
                    y = int(np.clip((ship[2] + ship[4] - SIZE) / 2, 0, max(0, h - SIZE)))
                    self.add(name, i, x, y, boxes, w, h, ship_class)
                    if name in ('dior', 'shiprs'):
                        self.other_indices.append(len(self.samples) - 1)
                    counts[name + '_positive_crops'] += 1
                    if name == 'bartin':
                        candidates = []
                        for bx, by, _, _ in slice_windows(int(h), int(w), SIZE, 0.5):
                            overlap = ((boxes[:, 1] < bx + SIZE) & (boxes[:, 3] > bx) &
                                       (boxes[:, 2] < by + SIZE) & (boxes[:, 4] > by))
                            if not overlap.any():
                                candidates.append((bx, by))
                        if candidates:
                            bx, by = min(candidates, key=lambda p: (p[0]-x)**2 + (p[1]-y)**2)
                            self.add(name, i, bx, by, boxes, w, h, ship_class)
                            counts['bartin_background_crops'] += 1
                        else:
                            counts['bartin_background_unavailable'] += 1
            if training and name == 'bartin':
                self.add_empty_bartin_backgrounds(source, counts)
            if training and name == 'shiprs' and ship_class is not None:
                self.add_shiprs_backgrounds(source, counts)
            crop_samples = self.samples[first_crop:]
            crop_labels = self.labels[first_crop:]
            source_summary.append((name, len(source.img_files),
                                   len({sample[0] for sample in crop_samples}),
                                   counts[name + '_source_ships'],
                                   counts[name + '_positive_crops'],
                                   counts[name + '_background_crops'],
                                   sum(map(len, crop_labels))))
        if not self.samples:
            raise ValueError('No ship crops found in the configured training datasets')
        self.n = len(self.samples)
        self.bartin_positive_indices = {group[i] for group in self.bartin_groups for i in (0, 2)}
        self.shapes = np.full((self.n, 2), SIZE, dtype=np.float64)
        self.counts = counts
        LOGGER.info('\nShip crop analysis (%s; native %dx%d windows):', split, SIZE, SIZE)
        for name, images, used, ships, positive, backgrounds, crop_instances in source_summary:
            LOGGER.info('  %-7s images=%d, images used=%d, source instances=%d, '
                        'positive crops=%d, background crops=%d, labels in crops=%d',
                        name, images, used, ships, positive, backgrounds, crop_instances)
        LOGGER.info('  Total: crops=%d, background crops=%d, labels in crops=%d '
                    '(overlapping crops can repeat instances)', self.n,
                    sum(row[5] for row in source_summary), sum(row[6] for row in source_summary))
        if not any(name == 'bartin' for name, _, _ in sources):
            return
        if training:
            LOGGER.info('  Bartin: complete four-crop groups=%d, labeled images skipped=%d',
                        counts['bartin_groups'], counts['bartin_groups_unavailable'])
            LOGGER.info('  Bartin: skipped for 15%% edge margin or insufficient position variation=%d',
                        counts['bartin_margin_unavailable'])
            LOGGER.info('  Bartin: extra crop plans from explicitly empty label files=%d, source images=%d',
                        counts['bartin_empty_background_crops'], counts['bartin_empty_background_images'])
            LOGGER.info('  ShipRS backgrounds: dock=%d, without annotated dock=%d; '
                        'candidate windows: dock=%d, without annotated dock=%d',
                        counts['shiprs_dock_background_crops'], counts['shiprs_other_background_crops'],
                        counts['shiprs_dock_background_candidates'], counts['shiprs_other_background_candidates'])
        else:
            LOGGER.info('  Bartin: background crops unavailable=%d', counts['bartin_background_unavailable'])

    def add_shiprs_windows(self, source, index, boxes, w, h, counts):
        positions = dict.fromkeys(
            (int(np.clip((x1 + x2 - SIZE) / 2, 0, max(0, w - SIZE))),
             int(np.clip((y1 + y2 - SIZE) / 2, 0, max(0, h - SIZE))))
            for _, x1, y1, x2, y2 in boxes)
        for x, y in positions:
            self.add('shiprs', index, x, y, boxes, w, h, None)
        counts['shiprs_positive_crops'] += len(positions)

        all_boxes = source.all_boxes[index]
        for x, y, x2, y2 in slice_windows(int(h), int(w), SIZE, 0.5):
            intersects = ((all_boxes[:, 0] < x2) & (all_boxes[:, 2] > x) &
                          (all_boxes[:, 1] < y2) & (all_boxes[:, 3] > y))
            if not intersects.any():
                self.add('shiprs', index, x, y, boxes, w, h, None)
                counts['shiprs_background_crops'] += 1
                break

    def add_shiprs_backgrounds(self, source, counts):
        """Select equal counts of dock and non-dock windows without any annotated ships."""
        candidates = ([], [])  # dock, no annotated dock
        for i, (w, h) in enumerate(source.shapes):
            ships, docks = source.ship_boxes[i], source.dock_boxes[i]
            windows = {(x, y) for x, y, _, _ in slice_windows(int(h), int(w), SIZE, 0.5)}
            # Search near docks as well as on the fixed grid.
            for x1, y1, x2, y2 in docks:
                for fx in (0.1, 0.5, 0.9):
                    for fy in (0.1, 0.5, 0.9):
                        x = int(np.clip((x1+x2)/2 - fx*SIZE, 0, max(0, w-SIZE)))
                        y = int(np.clip((y1+y2)/2 - fy*SIZE, 0, max(0, h-SIZE)))
                        windows.add((x, y))
            for x, y in sorted(windows):
                def intersects(boxes):
                    return ((boxes[:, 0] < x+SIZE) & (boxes[:, 2] > x) &
                            (boxes[:, 1] < y+SIZE) & (boxes[:, 3] > y)).any()
                if not intersects(ships):
                    candidates[0 if intersects(docks) else 1].append((i, x, y))
        counts['shiprs_dock_background_candidates'] = len(candidates[0])
        counts['shiprs_other_background_candidates'] = len(candidates[1])
        # Match the number of Bartin background plans, subject to available windows.
        per_kind = min(counts['bartin_background_crops'] // 2, *(len(c) for c in candidates))
        rng = random.Random(0)
        for key, options in zip(('dock', 'other'), candidates):
            for i, x, y in rng.sample(options, per_kind):
                w, h = source.shapes[i]
                boxes = pixel_labels(source.labels[i], w, h)
                self.add('shiprs', i, x, y, boxes, w, h, 0)
                self.other_indices.append(len(self.samples) - 1)
            counts['shiprs_' + key + '_background_crops'] = per_kind
        counts['shiprs_background_crops'] = 2 * per_kind

    def add_bartin_group(self, source, index, boxes, ships, w, h, counts):
        if not len(ships):
            return
        # A group represents one source image. Choose one ship deterministically.
        ship = ships[0]
        bounds = []
        margin = SIZE * BARTIN_EDGE_MARGIN
        for lo, hi, length in ((ship[1], ship[3], w), (ship[2], ship[4], h)):
            padding = (SIZE - min(SIZE, int(length))) // 2
            start = max(0, math.ceil(hi + padding - SIZE + margin))
            end = min(max(0, int(length) - SIZE), math.floor(lo + padding - margin))
            if start > end:
                counts['bartin_groups_unavailable'] += 1
                counts['bartin_margin_unavailable'] += 1
                return
            bounds.append((start, end))
        positions = [(bounds[0][0], bounds[1][0]), (bounds[0][1], bounds[1][1])]
        if positions[0] == positions[1]:
            counts['bartin_groups_unavailable'] += 1
            counts['bartin_margin_unavailable'] += 1
            return
        candidates = []
        for x, y, _, _ in slice_windows(int(h), int(w), SIZE, 0.5):
            overlap = ((boxes[:, 1] < x + SIZE) & (boxes[:, 3] > x) &
                       (boxes[:, 2] < y + SIZE) & (boxes[:, 4] > y))
            if not overlap.any():
                candidates.append((x, y))
        if len(candidates) < 2:
            counts['bartin_groups_unavailable'] += 1
            return
        group = []
        for x, y in positions:
            bx, by = min(candidates, key=lambda p: (p[0] - x)**2 + (p[1] - y)**2)
            candidates.remove((bx, by))
            for px, py in ((x, y), (bx, by)):
                self.add('bartin', index, px, py, boxes, w, h, 0)
                group.append(len(self.samples) - 1)
        self.bartin_groups.append(group)
        self.bartin_background_indices.extend((group[1], group[3]))
        counts['bartin_positive_crops'] += 2
        counts['bartin_background_crops'] += 2
        counts['bartin_groups'] += 1

    def add_empty_bartin_backgrounds(self, source, counts):
        """Add two windows per source explicitly marked empty, not missing labels."""
        for index, (labels, (w, h), label_path) in enumerate(zip(source.labels, source.shapes, source.label_files)):
            label_file = Path(label_path)
            if len(labels) or not label_file.is_file() or label_file.read_text(encoding='utf-8').strip():
                continue
            windows = slice_windows(int(h), int(w), SIZE, 0.5)
            selected = [windows[0]] if len(windows) == 1 else [windows[0], windows[-1]]
            for x, y, _, _ in selected:
                self.add('bartin', index, x, y, np.empty((0, 5), dtype=np.float32), w, h, 0)
                self.bartin_background_indices.append(len(self.samples) - 1)
            counts['bartin_empty_background_images'] += 1
            counts['bartin_empty_background_crops'] += len(selected)
            counts['bartin_background_crops'] += len(selected)

    def add(self, name, index, x, y, boxes, w, h, ship_class):
        source = next(s for n, s, _ in self.sources if n == name)
        cw, ch = min(SIZE, int(w)-x), min(SIZE, int(h)-y)
        padding = ((SIZE-cw)//2, (SIZE-ch)//2)
        if ship_class is not None:
            boxes = boxes[boxes[:, 0] == ship_class]
        targets = crop_labels(boxes, x, y, cw, ch, SIZE, padding)
        if ship_class is not None:
            targets[:, 0] = 0
        self.samples.append((source.img_files[index], x, y))
        self.img_files.append(source.img_files[index])
        self.labels.append(targets)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        path, x, y = self.samples[index]
        image = cv2.imread(path)
        if image is None:
            raise OSError('Cannot decode ' + path)
        tile, _ = pad_tile(image[y:y+SIZE, x:x+SIZE], SIZE)
        labels = self.labels[index].copy()
        if self.training:
            tile, labels = augment_ship_geometry(tile, labels, self.hyp,
                                                  protect_bartin=index in self.bartin_positive_indices)
            augment_hsv(tile, self.hyp.get('hsv_h', 0), self.hyp.get('hsv_s', 0), self.hyp.get('hsv_v', 0))
        if self.training and random.random() < self.hyp.get('fliplr', 0):
            tile = np.fliplr(tile)
            labels[:, 1] = 1 - labels[:, 1]
        if self.training and random.random() < self.hyp.get('flipud', 0):
            tile = np.flipud(tile)
            labels[:, 2] = 1 - labels[:, 2]
        targets = torch.zeros((len(labels), 6))
        targets[:, 1:] = torch.from_numpy(labels)
        shape = ((SIZE, SIZE), ((1., 1.), (0., 0.)))
        return torch.from_numpy(np.ascontiguousarray(tile[:, :, ::-1].transpose(2, 0, 1))), targets, path, shape


class ShipBatchSampler:
    """Every batch contains one Bartin group, two extra backgrounds and other crops."""
    def __init__(self, dataset, batch_size):
        if batch_size < BARTIN_BATCH_MIN_SIZE:
            raise ValueError(f'Balanced Bartin batches require batch size at least {BARTIN_BATCH_MIN_SIZE}')
        if not dataset.other_indices or not dataset.bartin_groups or not dataset.bartin_background_indices:
            raise ValueError('Ship crop training requires non-Bartin crops and valid Bartin groups')
        self.dataset, self.batch_size = dataset, batch_size

    def __len__(self):
        return max(len(self.dataset.bartin_groups),
                   math.ceil(len(self.dataset.bartin_background_indices) / 2),
                   math.ceil(len(self.dataset.other_indices) / (self.batch_size - 6)))

    def __iter__(self):
        other, groups, backgrounds = [], [], []
        for _ in range(len(self)):
            batch = []
            while len(batch) < self.batch_size - 6:
                if not other:
                    other = random.sample(self.dataset.other_indices, len(self.dataset.other_indices))
                n = min(self.batch_size - 6 - len(batch), len(other))
                batch.extend(other[-n:])
                del other[-n:]
            if not groups:
                groups = random.sample(self.dataset.bartin_groups, len(self.dataset.bartin_groups))
            group = groups.pop()
            extra = []
            while len(extra) < 2:
                if not backgrounds:
                    backgrounds = random.sample(self.dataset.bartin_background_indices,
                                                len(self.dataset.bartin_background_indices))
                extra.append(backgrounds.pop())
            yield batch + extra + group


def create_ship_dataset(batch_size, stride, hyp, split='train'):
    if split not in ('train', 'val'):
        raise ValueError('Ship crop split must be train or val')
    sources = []
    for name, path, cls in [('dior', f'data/YOLODIOR-R/{split}/images', 1),
                            ('bartin', f'data/BARTIN_GEMI_SPLIT/{split}/images', 0)]:
        source = LoadImagesAndLabels(path, SIZE, batch_size, augment=False, hyp=hyp,
                                    single_cls=False, stride=stride, prefix=name + ': ')
        sources.append((name, source, cls))
    sources.append(('shiprs', ShipRSSource(split), 0))
    return ShipCrops(sources, hyp, training=split == 'train', split=split)


def create_ship_dataloader(batch_size, stride, opt, hyp, split='train'):
    dataset = create_ship_dataset(batch_size, stride, hyp, split)
    if split == 'train' and batch_size >= BARTIN_BATCH_MIN_SIZE:
        batch_sampler = ShipBatchSampler(dataset, batch_size)
        LOGGER.info('  Training schedule: %d batches/epoch, batch size=%d; each batch has '
                    '4 paired Bartin crops, 2 extra Bartin backgrounds and %d DIOR/ShipRS crops; '
                    'crop plans repeat as needed.', len(batch_sampler), batch_size, batch_size - 6)
        loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=opt.workers,
                            pin_memory=True, collate_fn=LoadImagesAndLabels.collate_fn)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=split == 'train', num_workers=opt.workers,
                            pin_memory=True, collate_fn=LoadImagesAndLabels.collate_fn)
    return loader, dataset


def create_shiprs_dataloader(annotation_path, names, batch_size, opt, hyp, training, tiled=False):
    source = ShipRSDetectionSource(annotation_path, names, single_cls=opt.single_cls)
    if training and tiled:
        return tile_training_loader(source, SIZE, batch_size, opt, hyp)
    if training:
        dataset = ShipCrops([('shiprs', source, None)], hyp)
    else:
        # Evaluate each original once. The evaluator merges native tile predictions.
        dataset = PatchSources(source, SIZE, training=False)
    workers = min(opt.workers, 2)
    kwargs = dict(num_workers=workers, collate_fn=LoadImagesAndLabels.collate_fn)
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=1)
    loader = DataLoader(dataset, batch_size=batch_size if training else 1, shuffle=training, **kwargs)
    return loader, dataset
