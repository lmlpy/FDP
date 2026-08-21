import os
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from models.FDP import FDP
from models.seghead import TCseghead
from models.Encoder import FeatureExtractor
from Configs import Config
from datasetss.dataset import MVTecDataset
from datasetss.data_transform import get_data_transforms
from utils.tools import l2_normalize, get_gaussian_kernel
from utils.metris import metrics_fast

config = Config()


def _save_visualization_samples(
    config,
    dataname,
    checkpoint_name,
    images,
    ground_truths,
    anomaly_maps,
    image_paths,
    start_index,
):
    """Save input / ground-truth / anomaly-map triplets for quick inspection."""
    import matplotlib.pyplot as plt

    output_dir = Path(config.visualization_dir) / dataname / Path(checkpoint_name).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=images.dtype).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=images.dtype).view(3, 1, 1)

    for offset in range(images.shape[0]):
        image = (images[offset].detach().cpu() * std + mean).clamp(0, 1)
        image = image.permute(1, 2, 0).numpy()
        ground_truth = ground_truths[offset, 0].detach().cpu().float().numpy()
        anomaly_map = anomaly_maps[offset, 0].detach().cpu().float().numpy()
        sample_name = Path(image_paths[offset]).stem
        save_path = output_dir / f"{start_index + offset:04d}_{sample_name}.png"

        figure, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image)
        axes[0].set_title('Input')
        axes[1].imshow(ground_truth, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Ground truth')
        axes[2].imshow(anomaly_map, cmap='inferno')
        axes[2].set_title('Anomaly map')
        for axis in axes:
            axis.axis('off')
        figure.tight_layout()
        figure.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(figure)

    return images.shape[0]

def load_prototype_bank(config, name):
    if config.mode == 'multi':
        prototype_bank = []
        for category in config.data_name_list:
            prototype_bank.append(torch.load(f"{config.prototype_dir}/{category}_{config.k}.pth"))
        prototype_bank = torch.cat(prototype_bank, dim=0)
        prototype_bank = prototype_bank.to(config.device)
    elif config.mode == 'single':
        prototype_bank = torch.load(f"{config.prototype_dir}/{name}_{config.k}.pth")
        prototype_bank = prototype_bank.to(config.device)
    elif config.mode == 'cross':
        prototype_bank = [
            torch.load(f"{config.prototype_dir}/{category}_{config.k}.pth")
            for category in config.data_name_list
            if category == name
        ]
        if not prototype_bank:
            raise ValueError('Cross-class evaluation requires at least two categories')
        prototype_bank = torch.cat(prototype_bank, dim=0).to(config.device)
    else:
        raise ValueError

    return prototype_bank

def load_trained_model(config, seghead_path, name):
    encoder = FeatureExtractor(config)
    encoder.eval()
    encoder = encoder.to(config.device)
    prototype_bank = load_prototype_bank(config, name)
    fdp = FDP(config, prototype_bank)
    fdp_state_dict = torch.load(os.path.join(config.fdp_dir, name, config.best_fdp_name), map_location='cpu')
    fdp.load_state_dict(fdp_state_dict)
    fdp.eval()
    fdp = fdp.to(config.device)
    seghead = TCseghead(in_channels=config.pri_dim+config.aux_dim)
    seghead_state_dict = torch.load(seghead_path, map_location='cpu')
    seghead.load_state_dict(seghead_state_dict)
    seghead.eval()
    seghead = seghead.to(config.device)

    return encoder, fdp, seghead

def _build_test_datasets(config):
    transform, gt_transform = get_data_transforms(config.resize_size, config.crop_size)
    datasets = {}
    for class_name in config.data_name_list:
        datasets[class_name] = MVTecDataset(
            root=str(Path(config.data_root) / class_name),
            transform=transform,
            gt_transform=gt_transform,
            phase="test",)
    return datasets


def evaluate(config, data_loader, encoder, fdp, seghead, dataname, checkpoint_name='latest'):
    gt_list_px = []; pr_list_px = []; gt_list_sp = []; pr_list_sp = []
    scores = []; segs = []
    visualized = 0
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(config.device)

    with torch.no_grad():
        for img, gt, label, img_path in data_loader:
            image = img.to(config.device)
            outs = encoder(image)  # (bs, c, h, w)
            patches, cls_token = outs['patch_token'], outs['cls_token']
            en, de = fdp(patches, cls_token)
            en, de = l2_normalize(en).detach(), l2_normalize(de).detach()
            residuals = -1 * en * de
            anomaly_map_norm = 1 + residuals.sum(dim=1, keepdim=True)
            anomaly_map = seghead(en, de)
            if config.fuse_residual_map:
                anomaly_map = anomaly_map + F.interpolate(
                    anomaly_map_norm,
                    size=anomaly_map.shape[-2:],
                    mode='bilinear',
                    align_corners=False,
                )

            if config.resize_mask is not None:
                anomaly_map = F.interpolate(anomaly_map, size=config.resize_mask, mode='bilinear', align_corners=False)
                gt = F.interpolate(gt, size=config.resize_mask, mode='nearest')

            anomaly_map = gaussian_kernel(anomaly_map)

            gt = gt.bool()
            #gt = (gt > 0.5).bool()
            if gt.shape[1] > 1:
                gt = torch.max(gt, dim=1, keepdim=True)[0]

            if config.save_visualization_samples and visualized < config.num_visualization_samples:
                remaining = config.num_visualization_samples - visualized
                saved = _save_visualization_samples(
                    config=config,
                    dataname=dataname,
                    checkpoint_name=checkpoint_name,
                    images=img[:remaining],
                    ground_truths=gt[:remaining],
                    anomaly_maps=anomaly_map[:remaining],
                    image_paths=img_path[:remaining],
                    start_index=visualized,
                )
                visualized += saved

            gt_list_px.append(gt)
            pr_list_px.append(anomaly_map)
            gt_list_sp.append(label)

            scores.append(copy.deepcopy(anomaly_map))
            segs.append(copy.deepcopy(gt))

            if config.max_ratio == 0:
                sp_score = torch.max(anomaly_map.flatten(1), dim=1)[0]
            else:
                anomaly_map = anomaly_map.flatten(1)
                sp_score = torch.sort(anomaly_map, dim=1, descending=True)[0][:, :int(anomaly_map.shape[1] * config.max_ratio)]
                sp_score = sp_score.mean(dim=1)
            pr_list_sp.append(sp_score)

        gt_list_sp = torch.cat(gt_list_sp).flatten().cpu().numpy()
        pr_list_sp = torch.cat(pr_list_sp).flatten().cpu().numpy()
        scores = torch.cat(scores, dim=0)
        segs = torch.cat(segs, dim=0)

        metric_device = torch.device(config.device)
        test_scores = scores.squeeze(1).to(metric_device)
        test_segs = segs.type(torch.uint8).squeeze(1).to(metric_device)
        test_anomaly_label = torch.as_tensor(pr_list_sp, device=metric_device)
        test_gts = torch.as_tensor(gt_list_sp, device=metric_device)
        ap_px, aupro_px, auroc_px, auroc_sp = metrics_fast(test_scores=test_anomaly_label,
                                                           test_segs=test_scores,
                                                           test_anomaly_label=test_gts,
                                                           test_gts=test_segs)

    return [auroc_sp, auroc_px, ap_px, aupro_px]

def main():
    config.require_data()
    config.prepare_output_dirs()
    datasets = _build_test_datasets(config)
    for class_name in config.data_name_list:
        dataset = datasets[class_name]
        data_loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
        seghead_names = os.listdir(os.path.join(config.seghead_dir, class_name))
        seghead_names.sort(key=lambda x: int(x.split('.')[0]))
        seghead_paths = [os.path.join(config.seghead_dir, class_name, weight_name) for weight_name in seghead_names]
        for seghead_path in seghead_paths[-config.val_num:]:
            encoder, fdp, seghead = load_trained_model(config, seghead_path, class_name)
            I_AUROC, P_AUROC, P_AP, P_PRO = evaluate(
                config, data_loader, encoder, fdp, seghead, class_name,
                checkpoint_name=Path(seghead_path).stem,
            )
            print(f"{config.mode}-class setting val on {class_name}, iteration--{Path(seghead_path).stem}: "
                  f"I-AUROC:{I_AUROC}, P-AUROC:{P_AUROC}, P-AP:{P_AP}, P-PRO:{P_PRO}")

if __name__ == '__main__':
    main()
