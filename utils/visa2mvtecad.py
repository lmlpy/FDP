import argparse, os, shutil, csv
from PIL import Image
import numpy as np


def mkdir(path): os.makedirs(path, exist_ok=True)


# Constants
ITEMS = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
         'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
LABEL_MAP = {'normal': 'good', 'anomaly': 'bad'}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_type', default='1cls', choices=['1cls', '2cls_highshot', '2cls_fewshot'])
    parser.add_argument('--data_dir', default='./VisA/')
    parser.add_argument('--save_dir', default='./VisA_pytorch/')
    parser.add_argument('--split_csv', default='./split_csv/1cls.csv')
    return parser.parse_args()


def create_structure(save_path, split_type):
    """Create standardized directory structure"""
    for item in ITEMS:
        if split_type == '1cls':
            # Simplified structure for 1cls
            mkdir(f"{save_path}/{item}/train/good")
            mkdir(f"{save_path}/{item}/test/good")
            mkdir(f"{save_path}/{item}/test/bad")
            mkdir(f"{save_path}/{item}/ground_truth/bad")
        else:
            # Full structure for 2cls variants
            for split in ['train', 'test']:
                mkdir(f"{save_path}/{item}/{split}/good")
                mkdir(f"{save_path}/{item}/{split}/bad")
                mkdir(f"{save_path}/{item}/ground_truth/{split}/bad")


def process_mask(mask_path, save_path):
    """Binarize and save mask"""
    mask = Image.open(mask_path)
    mask_arr = np.array(mask)
    mask_arr[mask_arr != 0] = 255
    Image.fromarray(mask_arr).save(save_path)


def main():
    args = parse_args()
    save_path = f"{args.save_dir}"
    is_1cls = args.split_type == '1cls'

    # Create directory structure
    create_structure(save_path, args.split_type)

    # Process data
    with open(args.split_csv) as f:
        next(csv.reader(f))  # Skip header
        for row in csv.reader(f):
            item, split, label, img_rel, mask_rel = row
            label = LABEL_MAP[label]

            # Copy image
            img_path = f"{args.data_dir}/{img_rel}"
            img_name = os.path.basename(img_rel)
            img_dest = f"{save_path}/{item}/{split}/{label}/{img_name}"
            shutil.copyfile(img_path, img_dest)

            # Process mask if anomalous
            if label == 'bad':
                mask_path = f"{args.data_dir}/{mask_rel}"
                mask_name = os.path.basename(mask_rel)
                if is_1cls:
                    mask_dest = f"{save_path}/{item}/ground_truth/bad/{mask_name}"
                else:
                    mask_dest = f"{save_path}/{item}/ground_truth/{split}/bad/{mask_name}"
                process_mask(mask_path, mask_dest)


if __name__ == '__main__':
    main()
    """
    python process_visa.py --split_type 1cls --data_dir ../data/row/VisA --save_dir ../data/done/VisA --split_csv ../data/row/VisA/split_csv/1cls.csv
    """