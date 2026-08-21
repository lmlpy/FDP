import json
import os
import shutil
import argparse
from pathlib import Path


def convert_realiad_to_mvtec(json_path, source_dir, output_dir):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    category = Path(json_path).stem
    out_path = Path(output_dir) / category

    train_good = out_path / 'train' / 'good'
    test_good = out_path / 'test' / 'good'
    train_good.mkdir(parents=True, exist_ok=True)
    test_good.mkdir(parents=True, exist_ok=True)

    src_path = Path(source_dir) / category
    stats = {'train_ok': 0, 'train_ng': 0, 'test_ok': 0, 'test_ng': 0, 'defects': set()}

    for split, items in data.items():
        if not isinstance(items, list):
            continue
        for item in items:
            img_path = item.get('image_path', '')
            cls = item.get('anomaly_class', 'unknown')
            is_ok = cls == 'OK'

            src_img = src_path / img_path
            if not src_img.exists():
                continue

            if split == 'train' and is_ok:
                shutil.copy2(src_img, train_good / src_img.name)
                stats['train_ok'] += 1
            elif split == 'train':
                stats['train_ng'] += 1
                stats['defects'].add(cls)
            elif split == 'test' and is_ok:
                shutil.copy2(src_img, test_good / src_img.name)
                stats['test_ok'] += 1
            elif split == 'test':
                defect_dir = out_path / 'test' / cls
                defect_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, defect_dir / src_img.name)

                mask = item.get('mask_path', '')
                if mask:
                    src_mask = src_path / mask
                    if src_mask.exists():
                        gt_dir = out_path / 'ground_truth' / cls
                        gt_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_mask, gt_dir / src_mask.name)

                stats['test_ng'] += 1
                stats['defects'].add(cls)

    print(
        f"{category}: train({stats['train_ok']}ok/{stats['train_ng']}ng) test({stats['test_ok']}ok/{stats['test_ng']}ng) defects={','.join(stats['defects'])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json_dir', required=True, help='Directory containing JSON files')
    parser.add_argument('--source_dir', required=True, help='Source image directory')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    args = parser.parse_args()

    for json_file in Path(args.json_dir).glob('*.json'):
        print(f"\nProcessing: {json_file.name}")
        convert_realiad_to_mvtec(json_file, args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
    """
    python realiad.py --json_dir ../data/row/realiad/realiad_jsons --source_dir ../data/row/realiad/realiad_1024 --output_dir ../data/done/realiad
    """