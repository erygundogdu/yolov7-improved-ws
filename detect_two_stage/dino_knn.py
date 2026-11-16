"""DINOv2 CLS reference selection, cosine kNN and nearest-centroid verification."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


def bbox_crop(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid detection box')
    x1, y1 = max(0, min(w, int(np.floor(x1)))), max(0, min(h, int(np.floor(y1))))
    x2, y2 = max(0, min(w, int(np.ceil(x2)))), max(0, min(h, int(np.ceil(y2))))
    crop = image[y1:y2, x1:x2]
    if not crop.size:
        raise ValueError('Detection box has an empty crop')
    return crop


def normalized(features):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError('Embeddings must be a nonempty finite matrix')
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms <= 1e-8).any():
        raise ValueError('Zero embedding')
    return features / norms


class ReferenceBank:
    def __init__(self, target, non_target, metadata):
        self.target, self.non_target = normalized(target), normalized(non_target)
        if self.target.shape[1] != self.non_target.shape[1]:
            raise ValueError('Reference dimensions differ')
        self.metadata = metadata
        self.features = np.concatenate((self.target, self.non_target))
        self.labels = np.concatenate((np.ones(len(self.target)), np.zeros(len(self.non_target))))
        self.centroids = None

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as handle:
            np.savez_compressed(handle, T=self.target, NONT=self.non_target,
                                metadata=np.array(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path, expected):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata'].item()))
            if metadata != expected:
                raise ValueError('Reference bank model/preprocessing/classes differ; recreate the bank with these settings')
            return cls(data['T'], data['NONT'], metadata)

    def predict(self, features, k=1, method='knn'):
        query = normalized(features)
        if query.shape[1] != self.features.shape[1]:
            raise ValueError('Query/reference embedding dimensions differ')
        if method == 'centroid':
            if self.centroids is None:
                self.centroids = normalized(np.stack((self.target.mean(axis=0),
                                                      self.non_target.mean(axis=0))))
            similarities = np.clip(query @ self.centroids.T, -1., 1.)
            yes = similarities[:, 0] > similarities[:, 1]  # Exact ties favor NONT.
            scores = np.where(yes, similarities[:, 0], similarities[:, 1])
            return [('yes' if label else 'no', float(score)) for label, score in zip(yes, scores)]
        if method != 'knn':
            raise ValueError('Assignment method must be knn or centroid')
        if not 1 <= k <= len(self.features):
            raise ValueError(f'k must be between 1 and {len(self.features)}')
        similarities = query @ self.features.T
        neighbors = np.lexsort((np.broadcast_to(self.labels, similarities.shape), -similarities), axis=1)[:, :k]
        votes = self.labels[neighbors].mean(axis=1)
        # Majority vote; equal votes use the closest neighbor (NONT wins exact distance ties).
        nearest_t = similarities[:, :len(self.target)].max(axis=1)
        nearest_n = similarities[:, len(self.target):].max(axis=1)
        yes = np.where(votes == 0.5, nearest_t > nearest_n, votes > 0.5)
        # Score is the fraction of neighbors voting for the assigned label, not a probability.
        scores = np.where(yes, votes, 1 - votes)
        return [('yes' if label else 'no', float(score)) for label, score in zip(yes, scores)]


class DinoEncoder:
    def __init__(self, repository, weights, device, input_size=112, batch_size=16):
        if input_size <= 0 or input_size % 14 or batch_size < 1:
            raise ValueError('DINO size must be a positive multiple of 14; batch size must be positive')
        repository, weights = Path(repository).expanduser(), Path(weights).expanduser()
        if not (repository / 'hubconf.py').is_file() or not weights.is_file():
            raise FileNotFoundError('Set --dino-repository to the local official DINOv2 repo and --dino-weights to ViT-B/14 pretrained weights')
        self.device, self.input_size, self.batch_size = device, input_size, batch_size
        with weights.open('rb') as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        self.metadata = dict(version=1, model='dinov2_vitb14', weights_sha256=digest.hexdigest(),
                             embedding='x_norm_clstoken_l2', input_size=input_size,
                             crop='tight_bbox_floor_ceil_clip', resize='bicubic_antialias',
                             mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.model = torch.hub.load(str(repository), 'dinov2_vitb14', source='local', pretrained=False)
        self.model.load_state_dict(torch.load(str(weights), map_location='cpu', weights_only=True), strict=True)
        self.model.to(device).eval().requires_grad_(False)

    def preprocess(self, crop):
        tensor = TF.to_tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        tensor = TF.resize(tensor, [self.input_size, self.input_size],
                           interpolation=InterpolationMode.BICUBIC, antialias=True)
        return TF.normalize(tensor, self.metadata['mean'], self.metadata['std'])

    @torch.inference_mode()
    def encode(self, image, boxes):
        batches = []
        for start in range(0, len(boxes), self.batch_size):
            batch = torch.stack([self.preprocess(bbox_crop(image, box))
                                 for box in boxes[start:start + self.batch_size]]).to(self.device)
            cls = self.model.forward_features(batch)['x_norm_clstoken']
            batches.append(F.normalize(cls.float(), dim=1).cpu().numpy())
        return normalized(np.concatenate(batches)) if batches else np.empty((0, 768), dtype=np.float32)


def select_references(image, boxes, require_both=True, title="DINO reference selection"):
    """Click existing detections, first T then NONT. Unselected boxes are ignored."""
    if require_both and len(boxes) < 2:
        raise ValueError('Initial frame needs at least two detections of the specified class(es), including T and NONT')
    scale = min(1.0, 1400 / image.shape[1], 850 / image.shape[0])
    display = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    boxes = np.asarray(boxes, dtype=float)
    selections, phase = {}, 'T'

    def click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        x, y = x / scale, y / scale
        hits = [i for i, (x1, y1, x2, y2) in enumerate(boxes) if x1 <= x <= x2 and y1 <= y <= y2]
        if hits:
            index = min(hits, key=lambda i: (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
            if selections.get(index) == phase:
                del selections[index]
            elif index not in selections:
                selections[index] = phase

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            canvas = display.copy()
            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = np.round(box * scale).astype(int)
                label = selections.get(index, '?')
                color = (0, 255, 0) if label == 'T' else (0, 0, 255) if label == 'NONT' else (0, 255, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                cv2.putText(canvas, f'{index}: {label}', (x1, max(18, y1)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 58), (0, 0, 0), -1)
            cv2.putText(canvas, f'Click {phase} boxes; Enter: next/save; B: targets; Esc: cancel',
                        (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            cv2.putText(canvas, f'T: {list(selections.values()).count("T")}  NONT: {list(selections.values()).count("NONT")}',
                        (8, 47), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xff
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError('Reference selection cancelled; no bank saved')
            if key in (ord('b'), ord('B')):
                phase = 'T'
            if key in (10, 13):
                if phase == 'T' and (not require_both or 'T' in selections.values()):
                    phase = 'NONT'
                elif phase == 'NONT' and (not require_both or all(label in selections.values() for label in ('T', 'NONT'))):
                    return selections
    finally:
        cv2.destroyWindow(title)
