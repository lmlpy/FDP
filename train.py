import os
import random
import argparse
import logging
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from datasetss.data_transform import get_data_transforms
from models.FDP import FDP
from models.Encoder import FeatureExtractor
from dinov1.utils import trunc_normal_
from optimizers import StableAdamW
from utils.Scheduler import WarmCosineScheduler
from models.losses import cosine_loss
from utils.tools import set_seeds
from Configs import Config

config = Config()

warnings.filterwarnings("ignore")


def save_checkpoint(model, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cpu_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(cpu_state, save_path)


def multi_class(model, encoder, train_loader, optimizer, scheduler, trainable):
    step = 0; epoch = 0
    while step < config.max_step_phase1:
        pbar = tqdm(train_loader, desc="Training")
        model.train()
        losses = []
        for images, _ in pbar:
            images = images.to(config.device)
            with torch.no_grad():
                outs = encoder(images)
                features, cls_token = outs['patch_token'], outs['cls_token']
            en, de = model(features, cls_token)
            loss = cosine_loss(en, de)
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, max_norm=0.1)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'avg_loss': f'{np.mean(losses[-50:]):.4f}'})
            # Logging and checkpointing
            if config.lossprint_step > 0 and (step + 1) % config.lossprint_step == 0:
                avg_loss = np.mean(losses)
                #print(f'Step [{step}/{config.max_step_phase1}], Loss: {avg_loss:.4f}')
                # Save checkpoint
                for idx, name in enumerate(config.data_name_list):
                    save_path = f'{config.fdp_dir}/{name}/{step + 1}.pth'
                    save_checkpoint(model, save_path)
            step += 1
            if step >= config.max_step_phase1: break

        #print(f'Epoch {epoch}, Step {step}/{config.max_step_phase1}, Loss: {np.mean(losses):.4f}')
        epoch += 1

def single_cross_class(model, encoder, train_loader, optimizer, scheduler, trainable, name):
    step = 0; epoch = 0
    save_dir = f"{config.fdp_dir}"
    while step < config.max_step_phase1:
        pbar = tqdm(train_loader, desc="Training")
        model.train()
        losses = []
        for images, _ in pbar:
            images = images.to(config.device)
            with torch.no_grad():
                outs = encoder(images)
                features, cls_token = outs['patch_token'], outs['cls_token']
            en, de = model(features, cls_token)
            loss = cosine_loss(en, de)
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, max_norm=0.1)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'avg_loss': f'{np.mean(losses[-50:]):.4f}'})
            # Logging and checkpointing
            if config.lossprint_step > 0 and (step + 1) % config.lossprint_step == 0:
                avg_loss = np.mean(losses)
                #print(f'Step [{step}/{config.max_step_phase1}], Loss: {avg_loss:.4f}')
                # Save checkpoint
                save_path = f'{save_dir}/{name}/{step + 1}.pth'
                save_checkpoint(model, save_path)
            step += 1
            if step >= config.max_step_phase1: break

        #print(f'Epoch {epoch}, Step {step}/{config.max_step_phase1}, Loss: {np.mean(losses):.4f}')
        epoch += 1

def init_model(config, prototype_bank ):
    # Model initialization
    model = FDP(config, prototype_bank)
    model = model.to(config.device)
    # Trainable modules
    trainable = model.trainable_parameters()
    # Initialize weights
    for module in [model.cross_attn, model.norm, model.proj, model.zero_conv]:
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                trunc_normal_(layer.weight, std=0.01, a=-0.03, b=0.03)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.constant_(layer.bias, 0)
                nn.init.constant_(layer.weight, 1.0)
    nn.init.normal_(model.queries, mean=0, std=0.02)
    nn.init.constant_(model.proj.weight, 0)
    nn.init.constant_(model.proj.bias, 0)
    nn.init.zeros_(model.zero_conv.weight)
    # Optimizer & scheduler
    optimizer = StableAdamW(
        [{'params': trainable}],
        lr=config.lr_phase1, betas=(0.9, 0.999),
        weight_decay=1e-4, amsgrad=True, eps=1e-10)
    scheduler = WarmCosineScheduler(
        optimizer,
        base_value=config.lr_phase1,
        final_value=config.lr_phase1 / 10,
        total_iters=config.max_step_phase1,
        warmup_iters=100)
    return model, optimizer, scheduler, trainable

def main():
    set_seeds(42)
    config.require_data()
    config.prepare_output_dirs()
    # Data preparation
    transform, _ = get_data_transforms(config.resize_size, config.crop_size)

    # Feature extractor
    encoder = FeatureExtractor(config)
    encoder.eval()
    encoder.to(config.device)

    if config.mode == 'multi':
        datasets = []
        for idx, name in enumerate(config.data_name_list):
            data_path = Path(config.data_root) / name / 'train'
            dataset = ImageFolder(root=str(data_path), transform=transform)
            dataset.samples = [(p, idx) for p, _ in dataset.samples]  # Reassign labels
            datasets.append(dataset)
        train_dataset = ConcatDataset(datasets)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            drop_last=True)
        print(f"Multi-class(ALL) setting training samples: {len(train_dataset)}")
        # Load mixed-prototype bank
        prototype_bank = []
        for idx, name in enumerate(config.data_name_list):
            prototype_bank.append(torch.load(f"{config.prototype_dir}/{name}_{config.k}.pth"))
        prototype_bank = torch.cat(prototype_bank, dim=0)
        prototype_bank = prototype_bank.to(config.device)
        print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
        # Model initialization
        model, optimizer, scheduler, trainable = init_model(config, prototype_bank)
        # Training loop
        multi_class(model, encoder, train_loader, optimizer, scheduler, trainable)

    elif config.mode == 'single':
        for idx, name in enumerate(config.data_name_list):
            data_path = Path(config.data_root) / name / 'train'
            train_dataset = ImageFolder(root=str(data_path), transform=transform)
            train_dataset.samples = [(p, idx) for p, _ in train_dataset.samples]  # Reassign labels
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                drop_last=True)
            print(f"Single-class({name}) setting training samples: {len(train_dataset)}")
            # Load mixed-prototype bank
            prototype_bank = torch.load(f"{config.prototype_dir}/{name}_{config.k}.pth")
            prototype_bank = prototype_bank.to(config.device)
            print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
            # Model initialization
            model, optimizer, scheduler, trainable = init_model(config, prototype_bank)
            # Training loop
            single_cross_class(model, encoder, train_loader, optimizer, scheduler, trainable, name)

    elif config.mode == 'cross':
        for idx, name in enumerate(config.data_name_list):
            datasets = []
            for idx, name_sub in enumerate(config.data_name_list):
                if name_sub == name:
                    continue
                data_path = Path(config.data_root) / name_sub / 'train'
                dataset = ImageFolder(root=str(data_path), transform=transform)
                dataset.samples = [(p, idx) for p, _ in dataset.samples]  # Reassign labels
                datasets.append(dataset)
            train_dataset = ConcatDataset(datasets)
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                drop_last=True)
            print(f"Cross-class({name}) setting training samples: {len(train_dataset)}")
            # Load mixed-prototype bank
            prototype_bank = []
            for idx, name_sub in enumerate(config.data_name_list):
                if name_sub == name:
                    continue
                prototype_bank.append(torch.load(f"{config.prototype_dir}/{name_sub}_{config.k}.pth"))
            prototype_bank = torch.cat(prototype_bank, dim=0)
            prototype_bank = prototype_bank.to(config.device)
            print(f"Loaded mixed-prototype bank: size={prototype_bank.shape[0]}, dim={prototype_bank.shape[-1]}")
            # Model initialization
            model, optimizer, scheduler, trainable = init_model(config, prototype_bank)
            # Training loop
            single_cross_class(model, encoder, train_loader, optimizer, scheduler, trainable, name)


if __name__ == '__main__':
    main()
