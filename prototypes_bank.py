import os.path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision.datasets import ImageFolder

from utils.tools import set_seeds
from datasetss.data_transform import get_data_transforms
from models.Encoder import FeatureExtractor
from utils.funcs_coreset import kmeans, farthest_point_sampling

from Configs import Config
config = Config()

def image2token(dataloader, model):
    """Extract and chunk patches from images"""
    patches = []
    for images, _ in tqdm(dataloader, desc="Extracting features", leave=False):
        images = images.to(config.device)
        outs = model(images)
        features, cls_token = outs['patch_token'], outs['cls_token']
        # Handle cls token
        if cls_token.dim() == 2:
            cls_token = cls_token.unsqueeze(1)
        # Expand cls token to match spatial dimensions
        bs, c, h, w = features.shape
        cls_expanded = cls_token.repeat(1, h * w, 1)
        cls_expanded = cls_expanded.permute(0, 2, 1).reshape(bs, -1, h, w)
        # Combine and chunk
        combined = torch.cat([features, cls_expanded], dim=1)
        # Chunk into patches (1x1)
        combined = combined.reshape(bs, -1, h, w)
        combined = combined.reshape(bs, -1, h // 1, 1, w // 1, 1)
        combined = combined.permute(0, 2, 4, 1, 3, 5).reshape(-1, combined.size(1), 1, 1)
        patches.append(combined.cpu())

    return torch.cat(patches).squeeze().to(config.device)  # (n, c)


def main():
    set_seeds(42)
    config.require_data()
    config.prepare_output_dirs()

    encoder = FeatureExtractor(config)
    encoder.eval()
    encoder.to(config.device)

    transform, _ = get_data_transforms(size=512, isize=448)

    for dataset_name in config.data_name_list:
        save_path = f"{config.prototype_dir}/{dataset_name}_{config.k}.pth"
        if os.path.exists(save_path):
            continue
        data_dir = os.path.join(config.data_root, dataset_name, 'train')
        dataset = ImageFolder(root=str(data_dir), transform=transform)
        loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.num_workers)
        # encoder
        patches = image2token(loader, encoder)
        print(f"{dataset_name} patch tokens number: {len(patches)}")
        # prototypes
        #prototype_bank = farthest_point_sampling(patches, k=config.k, start=0, end=config.pri_dim)
        prototype_bank = kmeans(patches, config.k, dim_range=(0, config.pri_dim))
        print(f"prototype bank shape: {prototype_bank.shape}")
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(prototype_bank, save_path)


if __name__ == "__main__":
    main()
