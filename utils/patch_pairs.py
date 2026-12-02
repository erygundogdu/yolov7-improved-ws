"""Build object-removal pairs from an already augmented YOLO batch."""
import random

import numpy as np
import torch

from pair_patch_debug import boxes_in_pixels, remove_with_neighbor


def make_patch_pairs(images, targets, include_labels=False):
    """Return interleaved original/removed images and [pair, x, y, w, h] targets."""
    pairs, centers, pair_labels, source_indices = [], [], [], []
    height, width = images.shape[-2:]
    targets = targets.detach().cpu()
    for image_index in targets[:, 0].long().unique().tolist():
        rows = targets[targets[:, 0].long() == image_index]
        labels = rows[:, 1:].tolist()
        boxes = boxes_in_pixels(labels, width, height)
        # Avoid losing correspondence if a malformed box was discarded.
        if len(boxes) != len(labels):
            continue
        original = images[image_index]
        image = (original.detach().clamp(0, 1).mul(255).round().byte().cpu()
                 .permute(1, 2, 0).contiguous().numpy())
        order = list(range(len(boxes)))
        random.shuffle(order)
        for selected in order:
            result = remove_with_neighbor(image, boxes, selected, random, 160, 12, 12)
            if result is None:
                continue
            edited, meta = result
            x1, y1, x2, y2 = meta['composite_region_xyxy']
            removed = original.clone()
            patch = torch.from_numpy(np.ascontiguousarray(edited[y1:y2, x1:x2].transpose(2, 0, 1)))
            removed[:, y1:y2, x1:x2] = patch.to(device=original.device, dtype=original.dtype) / 255.0
            centers.append([len(pairs) // 2, *labels[selected][1:]])
            pairs.extend((original, removed))
            if include_labels:
                positive = rows.clone()
                negative = torch.cat((rows[:selected], rows[selected + 1:])).clone()
                pair_labels.append((positive, negative))
                source_indices.append(image_index)
            break
    if not pairs:
        return (None, None, [], []) if include_labels else (None, None)
    result = (torch.stack(pairs), torch.tensor(centers, device=images.device, dtype=torch.float32))
    return (*result, pair_labels, source_indices) if include_labels else result


def paired_yolo_batches(dataloader, pair_batch_size, num_batches):
    """Stream exactly pair_batch_size pairs per batch, recycling the ordinary loader as needed."""
    iterator = iter(dataloader)
    pending = []
    for _ in range(num_batches):
        attempts = 0
        while len(pending) < pair_batch_size:
            try:
                images, targets, paths, _ = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                images, targets, paths, _ = next(iterator)
            views, _, labels, indices = make_patch_pairs(images.float() / 255.0, targets, include_labels=True)
            if views is not None:
                for pair, source in enumerate(indices):
                    pending.append((views[2*pair:2*pair+2].mul(255).round().byte(), labels[pair], paths[source]))
            attempts += 1
            if attempts >= max(10, 3 * len(dataloader)) and len(pending) < pair_batch_size:
                raise RuntimeError('Could not construct enough pairs from labeled training images; '
                                   'check labels and whether nearby unobstructed patches exist')
        selected, pending = pending[:pair_batch_size], pending[pair_batch_size:]
        images = torch.cat([item[0] for item in selected])
        targets, paths = [], []
        for pair, (_, (positive, negative), path) in enumerate(selected):
            for offset, labels in enumerate((positive, negative)):
                labels[:, 0] = 2 * pair + offset
                targets.append(labels)
                paths.append(path)
        yield images, torch.cat(targets), paths, None
