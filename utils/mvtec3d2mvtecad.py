import os
import shutil
import argparse
from pathlib import Path
import cv2
import numpy as np
import json


def convert_mvtec3d_to_mvtecad(source_root, target_root, categories=None, convert_masks=True):
    """Convert MVTec 3D-AD format to MVTec AD format."""
    categories = categories or [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]

    for category in categories:
        print(f"Processing: {category}")
        source_dir = Path(source_root) / category
        target_dir = Path(target_root) / category

        # Create directory structure
        (target_dir / "train" / "good").mkdir(parents=True, exist_ok=True)
        (target_dir / "test").mkdir(parents=True, exist_ok=True)
        if convert_masks:
            (target_dir / "ground_truth").mkdir(parents=True, exist_ok=True)

        # Copy training images
        train_src = source_dir / "train" / "good" / "rgb"
        if train_src.exists():
            for img in train_src.glob("*.png"):
                shutil.copy(img, target_dir / "train" / "good" / img.name)

        # Copy test images
        test_src = source_dir / "test"
        if test_src.exists():
            # Good samples
            good_src = test_src / "good" / "rgb"
            if good_src.exists():
                (target_dir / "test" / "good").mkdir(exist_ok=True)
                for img in good_src.glob("*.png"):
                    shutil.copy(img, target_dir / "test" / "good" / img.name)

            # Defective samples
            for defect_dir in test_src.iterdir():
                if defect_dir.name == "good" or not defect_dir.is_dir():
                    continue

                defect_name = defect_dir.name
                (target_dir / "test" / defect_name).mkdir(exist_ok=True)

                # Copy RGB images
                for img in (defect_dir / "rgb").glob("*.png"):
                    shutil.copy(img, target_dir / "test" / defect_name / img.name)

                # Convert masks
                if convert_masks:
                    convert_3d_masks_to_2d(source_dir, target_dir, defect_name)

    create_dataset_info(target_root, categories)


def convert_3d_masks_to_2d(source_dir, target_dir, defect_name):
    """Convert 3D masks to 2D (simplified version)."""
    gt_src = source_dir / "test" / defect_name / "gt"
    mask_target = target_dir / "ground_truth" / defect_name
    mask_target.mkdir(exist_ok=True)

    # Find mask files
    mask_files = []
    for fmt in ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']:
        mask_files.extend(list((gt_src / defect_name).glob(fmt)))
        if not mask_files:
            mask_files.extend(list(gt_src.glob(f"*{fmt[1:]}")))

    # Copy masks
    for mask in mask_files:
        shutil.copy2(mask, mask_target / f"{mask.stem}_mask{mask.suffix}")


def create_dataset_info(target_root, categories):
    """Create dataset info file."""
    info = {"categories": categories}

    for category in categories:
        cat_dir = Path(target_root) / category
        info[category] = {
            "train": len(list((cat_dir / "train" / "good").glob("*.png"))),
            "test": {}
        }

        test_dir = cat_dir / "test"
        if test_dir.exists():
            for defect in test_dir.iterdir():
                if defect.is_dir():
                    info[category]["test"][defect.name] = len(list(defect.glob("*.png")))

    with open(Path(target_root) / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Source directory")
    parser.add_argument("--target", required=True, help="Target directory")
    parser.add_argument("--categories", nargs="+", help="Categories to convert")
    parser.add_argument("--no-masks", action="store_false", dest="masks", help="Skip mask conversion")
    args = parser.parse_args()

    args.categories = ['bagel', 'cable_gland', 'carrot', 'cookie', 'dowel', 'foam', 'peach', 'potato', 'rope', 'tire']
    convert_mvtec3d_to_mvtecad(
        source_root=args.source,
        target_root=args.target,
        categories=args.categories,
        convert_masks=args.masks)
    """
    python script.py --source ../data/row/mvtec_3d_anomaly_detection --target ../data/done/mvtec_3d_anomaly_detection
    """