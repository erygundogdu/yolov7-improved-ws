"""Interactively collect DINOv2 T/NONT references from every image in a folder."""
import argparse
from pathlib import Path
import sys

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)

import numpy as np
import torch
from detect_two_stage.dino_knn import DinoEncoder, ReferenceBank, select_references
from models.experimental import attempt_load
from utils.datasets import LoadImages, img_formats
from utils.general import check_img_size, non_max_suppression, scale_coords, set_logging
from utils.torch_utils import select_device


def create_bank(opt):
    folder = Path(opt.source)
    if not folder.is_dir():
        raise ValueError('--source must be an image folder')
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix[1:].lower() in img_formats)
    if not images:
        raise ValueError('No supported images in source folder')
    if Path(opt.reference_bank).exists():
        raise FileExistsError('Bank already exists; choose a new --reference-bank path')
    set_logging()
    device = select_device(opt.device)
    model = attempt_load(opt.det_weights, map_location=device).eval()
    stride = int(model.stride.max())
    size = check_img_size(opt.img_size, s=stride)
    half = device.type != 'cpu'
    if half:
        model.half()
    encoder = DinoEncoder(opt.dino_repository, opt.dino_weights, device, opt.dino_size, opt.dino_batch_size)
    encoder.metadata['detector_classes'] = sorted(set(opt.classes))
    targets, non_targets = [], []
    for index, path in enumerate(images):
        _, img, original, _ = next(iter(LoadImages(str(path), img_size=size, stride=stride)))
        tensor = torch.from_numpy(img).to(device)
        tensor = (tensor.half() if half else tensor.float()).unsqueeze(0) / 255.
        with torch.no_grad():
            pred = model(tensor)[0]
            det = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes)[0]
        if len(det):
            det[:, :4] = scale_coords(tensor.shape[2:], det[:, :4], original.shape).round()
        boxes = det[:, :4].cpu().numpy()
        title = f'References {index + 1}/{len(images)}: {path.name}'
        print(f'{title}: {len(boxes)} detections. Enter twice to skip; Esc cancels the entire bank.')
        selections = select_references(original, boxes, require_both=False, title=title)
        indices = sorted(selections)
        if indices:
            features = encoder.encode(original, boxes[indices])
            targets.extend(features[i] for i, j in enumerate(indices) if selections[j] == 'T')
            non_targets.extend(features[i] for i, j in enumerate(indices) if selections[j] == 'NONT')
        print(f'Collected {len(targets)} T, {len(non_targets)} NONT')
    if not targets or not non_targets:
        raise ValueError('Select at least one T and one NONT across the folder; bank was not saved')
    ReferenceBank(np.stack(targets), np.stack(non_targets), encoder.metadata).save(opt.reference_bank)
    print(f'Saved {len(targets)} T and {len(non_targets)} NONT to {opt.reference_bank}')


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source', required=True, help='folder of reference images (nonrecursive)')
    result.add_argument('--det-weights', required=True)
    result.add_argument('--classes', type=int, nargs='+', required=True)
    result.add_argument('--reference-bank', default=str(Path(__file__).parent / 'dino_references.npz'))
    result.add_argument('--img-size', type=int, default=1664)
    result.add_argument('--conf-thres', type=float, default=.25)
    result.add_argument('--iou-thres', type=float, default=.45)
    result.add_argument('--device', default='')
    result.add_argument('--dino-repository', default=str(Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'))
    result.add_argument('--dino-weights', default=str(Path.home() / '.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth'))
    result.add_argument('--dino-size', type=int, default=112)
    result.add_argument('--dino-batch-size', type=int, default=16)
    return result


if __name__ == '__main__':
    create_bank(parser().parse_args())
