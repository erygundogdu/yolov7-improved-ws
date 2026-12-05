"""Helpers for ShipRSImageNet's horizontal COCO annotations."""
import json


def annotation_path(config, split, base):
    if not config.get(split):
        raise ValueError(f'ShipRSImageNet configuration is missing the {split} split')
    path = (base / config.get('path', '') / config[split]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'ShipRSImageNet {split} annotations missing: {path}')
    return path


def read_annotations(path):
    with path.open(encoding='utf-8-sig') as file:
        return json.load(file)


def clipped_box(annotation, image):
    x, y, w, h = annotation['bbox']
    return max(0, x), max(0, y), min(image['width'], x + w), min(image['height'], y + h)
