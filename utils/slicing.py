"""Native-resolution tile geometry shared by patch training and evaluation."""
import cv2
import numpy as np
import torch


def slice_windows(height, width, size, overlap=0.2):
    def starts(length):
        last = max(0, length - size)
        step = max(1, int(size * (1 - overlap)))
        return sorted(set(list(range(0, last + 1, step)) + [last]))
    return [(x, y, min(x + size, width), min(y + size, height))
            for y in starts(height) for x in starts(width)]


def pad_tile(image, size):
    """Pad only: never resize or upscale. Return left/top padding."""
    h, w = image.shape[:2]
    left, top = (size - w) // 2, (size - h) // 2
    image = cv2.copyMakeBorder(image, top, size - h - top, left, size - w - left,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return image, (left, top)


def sliced_predictions(model, image, size, device, half, conf, iou, augment=False,
                       classes=None, agnostic=False):
    """CPU CHW uint8 original -> globally merged native-coordinate detections."""
    from torchvision.ops import batched_nms
    from utils.general import non_max_suppression
    original = image.permute(1, 2, 0).numpy()
    h, w = original.shape[:2]
    predictions = []
    # One tile at a time bounds accelerator memory independently of source size.
    for x0, y0, x1, y1 in slice_windows(h, w, size):
        tile, (px, py) = pad_tile(original[y0:y1, x0:x1], size)
        tensor = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1))).unsqueeze(0).to(device)
        tensor = (tensor.half() if half else tensor.float()) / 255.0
        raw, _ = model(tensor, augment=augment)
        detections = non_max_suppression(raw, conf, iou, classes=classes,
                                         agnostic=agnostic, multi_label=True)[0]
        if len(detections):
            detections[:, [0, 2]] += x0 - px
            detections[:, [1, 3]] += y0 - py
            detections[:, :4] = torch.minimum(detections[:, :4].clamp(min=0),
                                             detections.new_tensor([w, h, w, h]))
            detections = detections[(detections[:, 2] > detections[:, 0]) &
                                    (detections[:, 3] > detections[:, 1])]
            predictions.append(detections.float())
    if not predictions:
        return torch.zeros((0, 6), device=device)
    predictions = torch.cat(predictions)
    categories = torch.zeros_like(predictions[:, 5]) if agnostic else predictions[:, 5]
    keep = batched_nms(predictions[:, :4], predictions[:, 4], categories, iou)
    return predictions[keep[:300]]
