import os
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import ImageFolder

from datasetss.data_transform import get_data_transforms
from models.FDP import FDP
from models.Encoder import FeatureExtractor
from dinov1.utils import trunc_normal_
from optimizers import StableAdamW
from utils.Scheduler import WarmCosineScheduler
from models.seghead import TCseghead
from utils.tools import set_seeds, l2_normalize, vision_sample
from models.losses import focal_loss, l1_loss
from Configs import Config
from datasetss.dataset import MVTecDatasetFalseNG

config = Config()

warnings.filterwarnings("ignore")


def save_checkpoint(model, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cpu_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(cpu_state, save_path)


def multi_class(model, fdp, encoder, train_loader, optimizer, scheduler):
    step = 0; epoch = 0
    while step < config.max_step_phase2:
        model.train()
        losses = []
        for images, gts in train_loader:
            #vision_sample(images)
            images, gts = images.to(config.device), gts.to(config.device)
            # Feature extraction
            with torch.no_grad():
                outs = encoder(images)
                features, cls_token = outs['patch_token'], outs['cls_token']
                en, de = fdp(features, cls_token)
                en, de = l2_normalize(en).detach(), l2_normalize(de).detach()
            # Segmentation
            pred_mask = model(en=en, de=de)
            # Prepare ground truth
            gts = F.interpolate(gts, size=pred_mask.shape[-2:], mode='nearest')
            gts = (gts > 0.0).float()
            # Compute losses
            focal = focal_loss(pred_mask, gts, gamma=config.gamma)
            l1 = l1_loss(pred_mask, gts)
            loss = focal + l1
            # Backward
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            # Logging and checkpointing
            if config.lossprint_step > 0 and (step + 1) % config.lossprint_step == 0:
                avg_loss = np.mean(losses)
                print(f'Step [{step}/{config.max_step_phase2}], Loss: {avg_loss:.4f}')
                # Save checkpoint
                for idx, name in enumerate(config.data_name_list):
                    save_path = f'{config.seghead_dir}/{name}/{step + 1}.pth'
                    save_checkpoint(model, save_path)
            step += 1
            if step >= config.max_step_phase2: break

        print(f'Epoch {epoch}, Step {step}/{config.max_step_phase2}, Loss: {np.mean(np.array(losses)):.4f}')
        epoch += 1

def single_cross_class(model, fdp, encoder, train_loader, optimizer, scheduler, name):
    step = 0; epoch = 0
    while step < config.max_step_phase2:
        model.train()
        losses = []
        for images, gts in train_loader:
            images, gts = images.to(config.device), gts.to(config.device)
            # Feature extraction
            with torch.no_grad():
                outs = encoder(images)
                features, cls_token = outs['patch_token'], outs['cls_token']
                en, de = fdp(features, cls_token)
                en, de = l2_normalize(en).detach(), l2_normalize(de).detach()
            pred_mask = model(en=en, de=de)
            # Prepare ground truth
            #print(gts.shape, pred_mask.shape)
            gts = F.interpolate(gts, size=pred_mask.shape[-2:], mode='nearest')
            gts = (gts > 0.0).float()
            # Compute losses
            focal = focal_loss(pred_mask, gts, gamma=config.gamma)
            l1 = l1_loss(pred_mask, gts)
            loss = focal + l1
            # Backward
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            # Logging and checkpointing
            if config.lossprint_step > 0 and (step + 1) % config.lossprint_step == 0:
                avg_loss = np.mean(losses)
                print(f'Step [{step}/{config.max_step_phase2}], Loss: {avg_loss:.4f}')
                # Save checkpoint
                save_path = f'{config.seghead_dir}/{name}/{step + 1}.pth'
                save_checkpoint(model, save_path)
            step += 1
            if step >= config.max_step_phase2: break

        print(f'Epoch {epoch}, Step {step}/{config.max_step_phase2}, Loss: {np.mean(np.array(losses)):.4f}')
        epoch += 1

def load_fdp_model(config, prototype_bank, name):
    # Model initialization
    fdp = FDP(config, prototype_bank)
    #print(os.path.join(config.fdp_dir, name, config.best_fdp_name))
    state_dict = torch.load(os.path.join(config.fdp_dir, name, config.best_fdp_name), map_location='cpu')
    fdp.load_state_dict(state_dict)
    fdp = fdp.to(config.device)
    fdp.eval()

    return fdp

def init_model(seghead):
    # Initialize weights
    for m in seghead.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    # Optimizer & scheduler
    optimizer = StableAdamW(
        [{'params': seghead.parameters()}],
        lr=config.lr_phase2, betas=(0.9, 0.999),
        weight_decay=1e-4, amsgrad=True, eps=1e-10)
    scheduler = WarmCosineScheduler(
        optimizer,
        base_value=config.lr_phase2,
        final_value=config.lr_phase2 / 10,
        total_iters=config.max_step_phase2,
        warmup_iters=100)
    return seghead, optimizer, scheduler

def main():
    set_seeds(42)
    config.require_data()
    config.prepare_output_dirs()
    # Data preparation
    transform, gt_transform = get_data_transforms(config.resize_size, config.crop_size)

    # Feature extractor
    encoder = FeatureExtractor(config)
    encoder.eval()
    encoder.to(config.device)

    if config.mode == 'multi':
        datasets = []
        for idx, name in enumerate(config.data_name_list):
            data_path = Path(config.data_root) / name / "train" / "good"
            dataset = MVTecDatasetFalseNG(
                mvtec_dir=str(data_path),
                dtd_dir=os.path.join(config.dtd_dir, 'images'),
                transform=transform,
                gt_transform=gt_transform)
            datasets.append(dataset)
        train_dataset = ConcatDataset(datasets)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            drop_last=True)
        print(f"Multi-class setting training samples: {len(train_dataset)}")
        # Load mixed-prototype bank
        prototype_bank = []
        for idx, name in enumerate(config.data_name_list):
            prototype_bank.append(torch.load(f"{config.prototype_dir}/{name}_{config.k}.pth"))
        prototype_bank = torch.cat(prototype_bank, dim=0)
        prototype_bank = prototype_bank.to(config.device)
        print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
        # load trained fdp
        fdp = load_fdp_model(config, prototype_bank, name=config.data_name_list[0])
        # Model initialization
        seghead = TCseghead(in_channels=config.pri_dim + config.aux_dim)
        seghead.to(config.device)
        seghead, optimizer, scheduler = init_model(seghead)
        # Training loop
        multi_class(seghead, fdp, encoder, train_loader, optimizer, scheduler)

    elif config.mode == 'single':
        for idx, name in enumerate(config.data_name_list):
            data_path = Path(config.data_root) / name / "train" / "good"
            train_dataset = MVTecDatasetFalseNG(
                mvtec_dir=str(data_path),
                dtd_dir=os.path.join(config.dtd_dir, 'images'),
                transform=transform,
                gt_transform=gt_transform)
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                drop_last=True)
            print(f"Single-class({name}) setting training samples: {len(train_dataset)}")
            prototype_bank = torch.load(f"{config.prototype_dir}/{name}_{config.k}.pth")
            prototype_bank = prototype_bank.to(config.device)
            print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
            fdp = load_fdp_model(config, prototype_bank, name=name)
            seghead = TCseghead(in_channels=config.pri_dim+config.aux_dim)
            seghead.to(config.device)
            seghead, optimizer, scheduler = init_model(seghead)
            single_cross_class(seghead, fdp, encoder, train_loader, optimizer, scheduler, name)

    elif config.mode == 'cross':
        for idx, name in enumerate(config.data_name_list):
            datasets = []
            for idx, name_sub in enumerate(config.data_name_list):
                if name_sub == name:
                    continue
                data_path = Path(config.data_root) / name_sub / "train" / "good"
                dataset = MVTecDatasetFalseNG(
                    mvtec_dir=str(data_path),
                    dtd_dir=os.path.join(config.dtd_dir, 'images'),
                    transform=transform,
                    gt_transform=gt_transform)
                datasets.append(dataset)
            train_dataset = ConcatDataset(datasets)
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                drop_last=True)
            print(f"Cross-class({name}) setting training samples: {len(train_dataset)}")
            prototype_bank = []
            for idx, name_sub in enumerate(config.data_name_list):
                if name_sub == name:
                    continue
                prototype_bank.append(torch.load(f"{config.prototype_dir}/{name_sub}_{config.k}.pth"))
            prototype_bank = torch.cat(prototype_bank, dim=0)
            prototype_bank = prototype_bank.to(config.device)
            print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
            fdp = load_fdp_model(config, prototype_bank, name=name)
            seghead = TCseghead(in_channels=config.pri_dim+config.aux_dim)
            seghead.to(config.device)
            seghead, optimizer, scheduler = init_model(seghead)
            single_cross_class(seghead, fdp, encoder, train_loader, optimizer, scheduler, name)


if __name__ == '__main__':
    main()
