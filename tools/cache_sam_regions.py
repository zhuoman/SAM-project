#!/usr/bin/env python3
"""Cache SAM masks together with predicted-IoU and stability metadata."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# VRP-SAM ships a prompt-encoder fork whose forward signature is intentionally
# incompatible with the official automatic mask generator. Proposal caching
# must therefore import the untouched upstream SAM implementation.
OFFICIAL_SAM_ROOT = PROJECT_ROOT / 'third_party' / 'segment-anything-official'
sys.path.insert(0, str(OFFICIAL_SAM_ROOT))
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def iter_images(datapath, benchmark):
    datapath = Path(datapath)
    if benchmark == 'pascal':
        yield from sorted((datapath / 'VOC2012' / 'JPEGImages').glob('*.jpg'))
        return
    coco_root = datapath / ('MSCOCO14' if (datapath / 'MSCOCO14').is_dir() else 'COCO2014')
    for split in ('train2014', 'val2014'):
        yield from sorted((coco_root / split).glob('*.jpg'))


def atomic_save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
        temporary = tmp.name
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datapath', required=True)
    parser.add_argument('--benchmark', required=True, choices=['pascal', 'coco'])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-regions', type=int, default=80)
    parser.add_argument('--mask-size', type=int, default=64)
    parser.add_argument('--points-per-side', type=int, default=32)
    parser.add_argument('--points-per-batch', type=int, default=64)
    parser.add_argument('--image-names', nargs='*', default=[],
                        help='Optional image stems to cache for a smoke test')
    parser.add_argument('--fold', type=int, choices=[0, 1, 2, 3],
                        help='Cache only train+val query images required by one fold')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    model = sam_model_registry['vit_h'](checkpoint=args.checkpoint).to(args.device).eval()
    generator = SamAutomaticMaskGenerator(
        model, points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch, output_mode='binary_mask')
    output_root = Path(args.output) / args.benchmark

    selected = set(args.image_names)
    if args.fold is not None:
        split_root = PROJECT_ROOT / 'data' / 'splits' / 'lists' / args.benchmark / 'fss_list'
        for split in ('train', 'val'):
            list_path = split_root / split / f'data_list_{args.fold}.txt'
            for line in list_path.read_text().splitlines():
                if line.strip():
                    selected.add(Path(line.split()[0]).stem)
    images = iter_images(args.datapath, args.benchmark)
    if selected:
        images = (path for path in images if path.stem in selected)
    found = set()
    for index, image_path in enumerate(images, 1):
        found.add(image_path.stem)
        output_path = output_root / f'{image_path.stem}.npz'
        if output_path.exists() and not args.overwrite:
            continue
        image = np.asarray(Image.open(image_path).convert('RGB'))
        records = sorted(generator.generate(image), key=lambda item: item['area'], reverse=True)
        records = records[:args.num_regions]
        if records:
            masks = torch.from_numpy(np.stack([item['segmentation'] for item in records]))
            masks = F.interpolate(
                masks[:, None].float(), size=(args.mask_size, args.mask_size),
                mode='nearest').squeeze(1).bool().numpy()
            predicted_iou = np.asarray(
                [item['predicted_iou'] for item in records], dtype=np.float32)
            stability = np.asarray(
                [item['stability_score'] for item in records], dtype=np.float32)
        else:
            masks = np.zeros((0, args.mask_size, args.mask_size), dtype=np.bool_)
            predicted_iou = np.zeros((0,), dtype=np.float32)
            stability = np.zeros((0,), dtype=np.float32)
        atomic_save(output_path, masks=masks, predicted_iou=predicted_iou,
                    stability_score=stability)
        if index % 100 == 0:
            print(f'cached {index}: {image_path.name}', flush=True)
    missing = selected - found
    if missing:
        raise FileNotFoundError(f'Images not found: {sorted(missing)}')


if __name__ == '__main__':
    main()
