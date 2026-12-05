"""Helpers for ShipRSImageNet's horizontal COCO annotations."""
import json


def read_annotations(path):
    with path.open(encoding='utf-8-sig') as file:
        return json.load(file)


def clipped_box(annotation, image):
    x, y, w, h = annotation['bbox']
    return max(0, x), max(0, y), min(image['width'], x + w), min(image['height'], y + h)
