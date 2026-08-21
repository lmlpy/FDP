from __future__ import annotations

import argparse
import os, random, sys
currentdir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(currentdir))

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image
from tqdm import tqdm

from synthetic import BiRefNetPredictor
import torch
from Configs import Config
config = Config()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
def list_images(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)

def parse_args():
    p = argparse.ArgumentParser(description="Generate MVTec training foreground masks with BiRefNet")
    p.add_argument("--data_dir", default=config.data_root,
                   help="Dataset root (default: Config.data_root, i.e. ./data/<dataset>)")
    p.add_argument("--output_root", default=config.foreground_dir,
                   help="Foreground-mask root (default: Config.foreground_dir, i.e. ./cache/<dataset>)")
    p.add_argument("--mode", choices=["multi", "single", "cross"], default="multi")
    #p.add_argument("--target-category", default=None)
    p.add_argument("--target-category", nargs='+', default=None, help="Target categories, e.g., --target-category bottle cable")
    p.add_argument("--model-id", default="ZhengPeng7/BiRefNet_512x512")
    p.add_argument("--input-size", type=int, default=512)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--strict-foreground", action="store_true", help="do not replace degenerate masks with full-image masks")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    if args.target_category is None:
        args.target_category = os.listdir(args.data_dir)
    seed_everything(args.seed)
    categories = args.target_category
    if categories is None:
        categories = [c for c in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, c))]
    device = device_from_arg(args.device)
    predictor = BiRefNetPredictor(args.model_id, device, args.input_size, args.threshold)
    root = Path(args.data_dir)
    out_root = ensure_dir(args.output_root)

    for category in categories:
        images = list_images(root / category / "train" / "good")
        category_out = ensure_dir(out_root / category / "train" / "good")
        for image_path in tqdm(images, desc=f"BiRefNet {category}"):
            out_path = category_out / f"{image_path.stem}.png"
            if out_path.exists() and not args.overwrite:
                continue
            image = Image.open(image_path).convert("RGB")
            mask = predictor.predict(image)
            ratio = float(mask.mean())
            if not args.strict_foreground and (ratio < 0.01 or ratio > 0.995):
                mask = np.ones((image.height, image.width), dtype=np.uint8)
            Image.fromarray(mask * 255).save(out_path)
    print(f"foreground masks saved to {out_root}")


if __name__ == "__main__":
    main()
