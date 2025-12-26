"""Training script for Stage 1: Quality Assessment & Weighting."""

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config, Config
from utils.logger import setup_logger, TrainingLogger
from utils.checkpoint import CheckpointManager
from data.datasets import FVCDataset, FVCPatchDataset
from data.preprocessing import FingerprintAugmentation, PatchExtractor
from models.stage1 import FingerprintUNet, PatchQualityClassifier
from training.losses import DiceBCELoss, FocalLoss


def train_segmentation(
    config: Config,
    data_root: str,
    output_dir: str,
    device: torch.device
):
    """Train U-Net segmentation model."""
    logger = setup_logger("segmentation", Path(output_dir) / "logs")
    logger.info("Starting U-Net segmentation training")

    # Model
    model = FingerprintUNet(
        in_channels=config.segmentation.model.in_channels,
        out_channels=config.segmentation.model.out_channels,
        features=config.segmentation.model.features,
        dropout=config.segmentation.model.dropout
    ).to(device)

    # Loss
    criterion = DiceBCELoss(
        dice_weight=config.segmentation.loss.dice_weight,
        bce_weight=config.segmentation.loss.bce_weight
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.segmentation.training.lr,
        weight_decay=config.segmentation.training.weight_decay
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.segmentation.training.epochs,
        eta_min=1e-6
    )

    # Checkpoint manager
    checkpoint_mgr = CheckpointManager(
        save_dir=Path(output_dir) / "checkpoints" / "segmentation",
        max_checkpoints=5,
        metric_name="loss",
        mode="min"
    )

    # Dataset and DataLoader
    # Note: For segmentation, you'll need to create masks
    # Here we use FVC dataset with auto-generated masks
    dataset = FVCDataset(
        root=data_root,
        split="train",
        transform=None
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.segmentation.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    # Augmentation
    augmentation = FingerprintAugmentation(
        rotation_range=config.segmentation.augmentation.rotation,
        elastic_alpha=config.segmentation.augmentation.elastic_alpha,
        elastic_sigma=config.segmentation.augmentation.elastic_sigma,
        noise_std=config.segmentation.augmentation.noise_std
    )

    # Training loop
    for epoch in range(config.segmentation.training.epochs):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.segmentation.training.epochs}")
        for batch in pbar:
            images = batch['image'].unsqueeze(1).to(device)  # Add channel dim

            # Generate masks (simple thresholding for now)
            # In practice, use pre-generated ground truth masks
            with torch.no_grad():
                masks = (images > 0.1).float()

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        scheduler.step()

        avg_loss = epoch_loss / len(dataloader)
        logger.info(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

        # Save checkpoint
        is_best = checkpoint_mgr.save(
            model, optimizer, epoch + 1,
            {'loss': avg_loss},
            scheduler=scheduler
        )

        if is_best:
            logger.info("New best model saved!")

    logger.info("Segmentation training completed")
    return model


def train_classifier(
    config: Config,
    data_root: str,
    output_dir: str,
    device: torch.device
):
    """Train patch quality classifier."""
    logger = setup_logger("classifier", Path(output_dir) / "logs")
    logger.info("Starting patch quality classifier training")

    # Model
    model = PatchQualityClassifier(
        backbone=config.classifier.model.backbone,
        num_classes=config.classifier.model.num_classes,
        pretrained=config.classifier.model.pretrained,
        in_channels=config.classifier.model.in_channels
    ).to(device)

    # Loss
    class_weights = torch.tensor(
        config.classifier.loss.class_weights,
        device=device
    )
    criterion = FocalLoss(alpha=1.0, gamma=2.0, class_weights=class_weights)

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.classifier.training.lr,
        weight_decay=config.classifier.training.weight_decay
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.classifier.training.epochs,
        eta_min=1e-6
    )

    # Checkpoint manager
    checkpoint_mgr = CheckpointManager(
        save_dir=Path(output_dir) / "checkpoints" / "classifier",
        max_checkpoints=5,
        metric_name="accuracy",
        mode="max"
    )

    # Dataset
    dataset = FVCPatchDataset(
        root=data_root,
        patch_size=config.data.patch_size
    )

    # Print class distribution
    dist = dataset.get_class_distribution()
    logger.info(f"Class distribution: {dist}")

    dataloader = DataLoader(
        dataset,
        batch_size=config.classifier.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    # Training loop
    for epoch in range(config.classifier.training.epochs):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.classifier.training.epochs}")
        for batch in pbar:
            patches = batch['patch'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()

            outputs = model(patches)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # Compute accuracy
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * correct / total
            })

        scheduler.step()

        avg_loss = epoch_loss / len(dataloader)
        accuracy = 100. * correct / total

        logger.info(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")

        # Save checkpoint
        is_best = checkpoint_mgr.save(
            model, optimizer, epoch + 1,
            {'loss': avg_loss, 'accuracy': accuracy},
            scheduler=scheduler
        )

        if is_best:
            logger.info("New best model saved!")

    logger.info("Classifier training completed")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 models")
    parser.add_argument('--config', type=str, default='configs/stage1_config.yaml',
                        help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to FVC dataset root')
    parser.add_argument('--output_dir', type=str, default='outputs/stage1',
                        help='Output directory')
    parser.add_argument('--component', type=str, default='all',
                        choices=['all', 'segmentation', 'classifier'],
                        help='Which component to train')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Train components
    if args.component in ['all', 'segmentation']:
        train_segmentation(config, args.data_root, args.output_dir, device)

    if args.component in ['all', 'classifier']:
        train_classifier(config, args.data_root, args.output_dir, device)

    print("Stage 1 training completed!")


if __name__ == '__main__':
    main()
