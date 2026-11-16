"""Drag a fixed-size crop on the first video frame and export cropped frames."""
import argparse
import json
from pathlib import Path

import cv2


def crop_bounds(x, y, width, height, size):
    if size < 1 or width < size or height < size:
        raise ValueError(f'Video must be at least {size}x{size}; got {width}x{height}')
    left = max(0, min(width - size, round(x)))
    top = max(0, min(height - size, round(y)))
    return left, top, left + size, top + size


def choose_crop(frame, size):
    height, width = frame.shape[:2]
    bounds = list(crop_bounds((width - size) / 2, (height - size) / 2, width, height, size))
    scale = min(1., 1400 / width, 850 / height)
    preview = cv2.resize(frame, (round(width * scale), round(height * scale)))
    drag = {}
    title = f'Drag {size}x{size} crop; Enter confirms; Esc cancels'

    def mouse(event, x, y, flags, param):
        x, y = x / scale, y / scale
        if event == cv2.EVENT_LBUTTONDOWN and bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]:
            drag['offset'] = (x - bounds[0], y - bounds[1])
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and 'offset' in drag:
            dx, dy = drag['offset']
            bounds[:] = crop_bounds(x - dx, y - dy, width, height, size)
        if event == cv2.EVENT_LBUTTONUP:
            drag.clear()

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            canvas = preview.copy()
            x1, y1, x2, y2 = bounds
            cv2.rectangle(canvas, (round(x1 * scale), round(y1 * scale)),
                          (round(x2 * scale), round(y2 * scale)), (0, 255, 0), 2)
            cv2.putText(canvas, f'{size}x{size} at ({x1}, {y1}) - drag inside box, Enter to export',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xff
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError('Crop selection cancelled; no frames exported')
            if key in (10, 13):
                return tuple(bounds)
    finally:
        cv2.destroyWindow(title)


def extract(source, output, size=1664, every=1, save_video=False):
    if every < 1:
        raise ValueError('--every must be positive')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty output directory')
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Cannot read video: {source}')
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = choose_crop(frame, size)
        output.mkdir(parents=True, exist_ok=True)
        frames_dir = output / 'frames'
        frames_dir.mkdir()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if save_video:
            if not fps > 0:
                raise ValueError('Cannot write cropped video: source FPS unavailable')
            writer = cv2.VideoWriter(str(output / 'cropped.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (size, size))
            if not writer.isOpened():
                raise RuntimeError('Cannot open cropped video writer')
        index, saved = 0, 0
        while ok:
            if frame.shape[:2] != (height, width):
                raise ValueError('Video dimensions changed during extraction')
            crop = frame[y1:y2, x1:x2]
            if index % every == 0:
                path = frames_dir / f'frame_{index:08d}.png'
                if not cv2.imwrite(str(path), crop):
                    raise OSError(f'Cannot write {path}')
                saved += 1
            if writer is not None:
                writer.write(crop)
            index += 1
            ok, frame = cap.read()
        metadata = dict(source=str(Path(source).resolve()), source_size=[width, height],
                        crop_xyxy=[x1, y1, x2, y2], crop_size=size, fps=fps,
                        source_frames=index, saved_frames=saved, every=every)
        (output / 'crop.json').write_text(json.dumps(metadata, indent=2))
        print(f'Saved {saved} native-resolution {size}x{size} frames to {frames_dir}')
        if save_video:
            print(f'Saved all {index} cropped video frames to {output / "cropped.mp4"}')
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='input video file')
    parser.add_argument('--output', required=True, help='empty output directory')
    parser.add_argument('--crop-size', type=int, default=1664)
    parser.add_argument('--every', type=int, default=1, help='export every Nth frame as PNG; video keeps all frames')
    parser.add_argument('--save-video', action='store_true', help='also export cropped.mp4 without audio')
    args = parser.parse_args()
    extract(args.source, args.output, args.crop_size, args.every, args.save_video)
