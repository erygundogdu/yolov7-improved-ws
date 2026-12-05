"""Plot YOLO detection dataset statistics beside its YAML configuration.

Usage: python data_analyze.py --data data/YOLODIOR-R/data.yaml
Areas use original image dimensions: small < 32**2 pixels, medium
32**2 <= area < 96**2 pixels, and large >= 96**2 pixels.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml
from tqdm import tqdm

from utils.shiprs import clipped_box, read_annotations


IMAGE_SUFFIXES = {'.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.mpo'}
SIZE_NAMES = ['Small', 'Medium', 'Large']


def resolve_path(value, base):
    """Prefer YAML-relative paths, with a fallback for repository-relative YAMLs."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    relative = base / path
    if relative.exists():
        return relative.resolve()
    if path.exists():
        return path.resolve()
    return relative.resolve()


def find_images(source, base):
    path = resolve_path(source, base)
    if path.is_dir():
        return [p.resolve() for p in path.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES]
    if path.is_file() and path.suffix.lower() == '.txt':
        images = []
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if line:
                image = resolve_path(line, path.parent)
                if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError(f'Invalid image in {path}: {line}')
                images.append(image.resolve())
        return images
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]
    raise FileNotFoundError(f'Image directory, image, or image-list file not found: {path}')


def label_path(image):
    parts = list(image.parts)
    # Match this repository's convention: replace the last images directory.
    positions = [i for i, part in enumerate(parts) if part == 'images']
    if positions:
        parts[positions[-1]] = 'labels'
    return Path(*parts).with_suffix('.txt')


def class_names(config):
    names = config.get('names')
    if isinstance(names, dict):
        names = {int(key): str(value) for key, value in names.items()}
        if sorted(names) != list(range(len(names))):
            raise ValueError('Class name keys must be consecutive IDs starting at zero.')
        names = [names[i] for i in range(len(names))]
    elif isinstance(names, list):
        names = [str(name) for name in names]
    else:
        raise ValueError('Dataset YAML must contain a names list or mapping.')
    if not names or int(config.get('nc', len(names))) != len(names):
        raise ValueError('nc must match the nonempty names list.')
    return names


def collect_statistics(images, names):
    counts = np.zeros((3, len(names)), dtype=np.int64)
    summary = Counter(images=len(images))

    def invalid(location, reason):
        summary['invalid_label_rows'] += 1
        if summary['invalid_label_rows'] <= 5:
            tqdm.write(f'Skipping {location}: {reason}')

    for image_path in tqdm(images, desc='Reading images and labels', unit='image'):
        label = label_path(image_path)
        if not label.exists():
            summary['missing_label_images'] += 1
            continue
        rows = label.read_text(encoding='utf-8-sig').splitlines()
        rows = [(number, row.split()) for number, row in enumerate(rows, 1) if row.strip()]
        if not rows:
            summary['empty_label_images'] += 1
            continue
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                if image.getexif().get(274) in (6, 8):
                    width, height = height, width
        except Exception as error:
            raise ValueError(f'Cannot read image {image_path}: {error}') from error
        for number, row in rows:
            location = f'{label}:{number}'
            if len(row) != 5:
                invalid(location, 'expected 5 values for an axis-aligned YOLO box')
                continue
            try:
                values = np.asarray(row, dtype=float)
            except ValueError:
                invalid(location, 'nonnumeric label')
                continue
            if not np.isfinite(values).all():
                invalid(location, 'nonfinite numbers')
                continue
            class_id, x, y, box_w, box_h = values
            if (class_id != int(class_id) or not 0 <= class_id < len(names)
                    or not 0 <= x <= 1 or not 0 <= y <= 1
                    or not 0 < box_w <= 1 or not 0 < box_h <= 1):
                invalid(location, 'invalid class ID or normalized box coordinates')
                continue
            area = box_w * width * box_h * height
            size_id = 0 if area < 32 ** 2 else 1 if area < 96 ** 2 else 2
            counts[size_id, int(class_id)] += 1
        summary['labeled_images'] += 1
    summary['instances'] = int(counts.sum())
    return counts, summary


def save_figure(counts, labels, title, denominator, path, image_summary=None):
    total = int(counts.sum())
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, len(labels)))
    rows = 2 if image_summary is not None else 1
    fig, axes = plt.subplots(rows, 2, squeeze=False,
                             figsize=(max(13, len(labels) * .6), 7 * rows))
    pie, bars = axes[0]
    fig.suptitle(title, fontsize=16)
    nonzero = counts > 0
    if total:
        wedges, _, _ = pie.pie(counts[nonzero], colors=colors[nonzero],
                               autopct=lambda pct: f'{pct:.1f}%' if pct >= 3 else '',
                               startangle=90, pctdistance=.8)
        legend = [f'{labels[i]}: {counts[i]:,} ({counts[i] / total:.1%})'
                  for i in np.flatnonzero(nonzero)]
        pie.legend(wedges, legend, loc='upper center', bbox_to_anchor=(.5, -.03),
                   fontsize=8, ncol=min(3, (len(legend) + 7) // 8))
    else:
        pie.text(.5, .5, 'No instances', ha='center', va='center', transform=pie.transAxes)
    pie.set_title(f'Ratios — {denominator}')
    rectangles = bars.bar(np.arange(len(labels)), counts, color=colors)
    bars.set_xticks(np.arange(len(labels)))
    bars.set_xticklabels(labels, rotation=45, ha='right')
    bars.set_ylabel('Number of instances')
    bars.set_title(f'Counts (total: {total:,})')
    bars.grid(axis='y', alpha=.25)
    bars.set_axisbelow(True)
    bars.set_ylim(0, max(int(counts.max()) * 1.2, 1))
    for rectangle, count in zip(rectangles, counts):
        bars.annotate(f'{count:,}', (rectangle.get_x() + rectangle.get_width() / 2, count),
                      xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
    if image_summary is not None:
        background = image_summary['empty_label_images'] + image_summary['missing_label_images']
        image_counts = [image_summary['images'] - background, background]
        image_labels = ['Foreground (with objects)', 'Background (without objects)']
        image_colors = ['#1f77b4', '#7f7f7f']
        image_pie, image_bars = axes[1]
        image_pie.pie(image_counts, labels=image_labels, colors=image_colors,
                      autopct='%1.1f%%', startangle=90, textprops={'fontsize': 9})
        image_pie.set_title('Foreground / background ratios - all images')
        rectangles = image_bars.bar(['Foreground', 'Background'], image_counts, color=image_colors)
        image_bars.set_ylabel('Number of images')
        image_bars.set_title(f'Image counts (total: {image_summary["images"]:,})')
        image_bars.set_ylim(0, max(max(image_counts) * 1.2, 1))
        for rectangle, count in zip(rectangles, image_counts):
            image_bars.annotate(f'{count:,}',
                                (rectangle.get_x() + rectangle.get_width() / 2, count),
                                xytext=(0, 4), textcoords='offset points', ha='center')
        fig.text(.5, .005, 'Object classes count boxes. Background counts images.',
                 ha='center', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def collect_shiprs_statistics(config, splits, names, base, output):
    class_ids = {name: index for index, name in enumerate(names)}
    counts = np.zeros((len(SIZE_NAMES), len(names)), dtype=int)
    split_counts, seen = {}, set()
    summary = Counter(dict.fromkeys(('images', 'labeled_images', 'empty_label_images',
                                     'missing_label_images', 'ignored_annotations', 'invalid_boxes'), 0))
    for split in splits:
        path = resolve_path(config[split], base)
        data = read_annotations(path)
        image_dir = path.parent.parent / 'VOC_Format' / 'JPEGImages'
        categories = {cat['id']: class_ids[cat['name']] for cat in data['categories']
                      if cat['name'] in class_ids}
        if len(categories) != len(names):
            raise ValueError(f'Configured class names do not match the categories in {path}')
        images = {image['id']: image for image in data['images']}
        paths = {image_id: image_dir / image['file_name'] for image_id, image in images.items()}
        missing = sum(not image.is_file() for image in paths.values())
        if missing:
            print(f'{split}: {missing:,} image files missing. Statistics use COCO metadata.')
        unique = {image_id for image_id, image in paths.items() if image not in seen}
        seen.update(paths.values())
        foreground = set()
        split_counts[split] = np.zeros(len(names), dtype=int)
        for ann in data['annotations']:
            image_id = ann['image_id']
            class_id = categories.get(ann['category_id'])
            if class_id is None or ann.get('ignore') or ann.get('iscrowd'):
                summary['ignored_annotations'] += image_id in unique
                continue
            x1, y1, x2, y2 = clipped_box(ann, images[image_id])
            if x2 <= x1 or y2 <= y1:
                summary['invalid_boxes'] += image_id in unique
                continue
            foreground.add(image_id)
            split_counts[split][class_id] += 1
            if image_id in unique:
                area = (x2-x1) * (y2-y1)
                size_id = 0 if area < 32 ** 2 else 1 if area < 96 ** 2 else 2
                counts[size_id, class_id] += 1
        summary['images'] += len(unique)
        summary['labeled_images'] += len(foreground & unique)
        summary['empty_label_images'] += len(unique - foreground)
        print(f'{split}: {len(images):,} images, {split_counts[split].sum():,} objects, '
              f'{np.count_nonzero(split_counts[split])}/{len(names)} classes present, '
              f'{len(images) - len(unique):,} images shared with earlier splits')
    summary['instances'] = int(counts.sum())
    with (output / 'class_counts.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['class', *splits, 'total', *[name.lower() for name in SIZE_NAMES]])
        for i, name in enumerate(names):
            writer.writerow([name, *[split_counts[split][i] for split in splits],
                             counts[:, i].sum(), *counts[:, i]])
    return counts, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Dataset YAML path')
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'],
                        default=['train', 'val'], help='Splits to combine (default: train val)')
    args = parser.parse_args()
    yaml_path = args.data.expanduser().resolve()
    with yaml_path.open(encoding='utf-8-sig') as file:
        config = yaml.safe_load(file)
    names = class_names(config)
    base = resolve_path(config['path'], yaml_path.parent) if config.get('path') else yaml_path.parent
    splits = list(dict.fromkeys(args.splits))
    output = base / 'data_analyse' if config.get('format') == 'shiprs_coco' else yaml_path.parent / 'data_analyse'
    for split in splits:
        if not config.get(split):
            raise ValueError(f'Dataset YAML does not define the requested {split} split.')
    output.mkdir(parents=True, exist_ok=True)
    if config.get('format') == 'shiprs_coco':
        counts, summary = collect_shiprs_statistics(config, splits, names, base, output)
    else:
        images = set()
        for split in splits:
            sources = config[split] if isinstance(config[split], list) else [config[split]]
            for source in sources:
                images.update(find_images(source, base))
        if not images:
            raise ValueError('No images found in the selected splits.')
        counts, summary = collect_statistics(sorted(images), names)
    context = f"Splits: {', '.join(splits)} | {summary['images']:,} unique images"
    save_figure(counts.sum(axis=0), names, f'Overall class distribution\n{context}',
                'all instances', output / 'class_distribution.png', image_summary=summary)
    for size_id, size_name in enumerate(SIZE_NAMES):
        save_figure(counts[size_id], names, f'{size_name} object class distribution\n{context}',
                    f'all {size_name.lower()} instances',
                    output / f'{size_name.lower()}_class_distribution.png')
    save_figure(counts.sum(axis=1), SIZE_NAMES, f'Object size distribution\n{context}',
                'all instances', output / 'size_distribution.png')
    print(f'\nSaved 5 PNG figures to {output}')
    for key, value in summary.items():
        print(f'{key.replace("_", " ")}: {value:,}')
    print('Size thresholds use original-image box area: small < 1024 px^2; '
          'medium 1024-9216 px^2 (upper bound excluded); large >= 9216 px^2.')
    print('Missing/empty label files contribute zero instances; images shared by splits are counted once.')


if __name__ == '__main__':
    main()
