"""Training script for Stage 2: Auto-regressive Restoration."""

import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config, Config
from utils.logger import setup_logger
from utils.checkpoint import CheckpointManager
from data.datasets import FVCDataset
from models.stage2 import FingerprintVQVAE, MaskedFingerprintTransformer
from training.losses import VQVAELoss, TransformerLoss


class TokenDataset(Dataset):
    """Dataset of tokenized fingerprints for transformer training."""

    def __init__(
        self,
        vqvae: FingerprintVQVAE,
        image_dataset: Dataset,
        device: torch.device
    ):
        self.vqvae = vqvae
        self.image_dataset = image_dataset
        self.device = device
        self.tokens = []

        # Pre-tokenize all images
        self._tokenize_all()

    def _tokenize_all(self):
        """Tokenize all images in dataset."""
        self.vqvae.eval()

        with torch.no_grad():
            for i in tqdm(range(len(self.image_dataset)), desc="Tokenizing"):
                sample = self.image_dataset[i]
                image = sample['image']

                if isinstance(image, np.ndarray):
                    image = torch.from_numpy(image).float()
                if image.dim() == 2:
                    image = image.unsqueeze(0).unsqueeze(0)

                image = image.to(self.device)
                tokens = self.vqvae.tokenize(image)
                self.tokens.append(tokens.cpu())

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        return {'tokens': self.tokens[idx].squeeze(0)}


def train_vqvae(
    config: Config,
    data_root: str,
    output_dir: str,
    device: torch.device
) -> FingerprintVQVAE:
    """Train VQ-VAE model."""
    logger = setup_logger("vqvae", Path(output_dir) / "logs")
    logger.info("Starting VQ-VAE training")

    # Model
    model = FingerprintVQVAE(
        in_channels=1,
        hidden_channels=config.vqvae.model.hidden_channels,
        embedding_dim=config.vqvae.codebook.embedding_dim,
        num_embeddings=config.vqvae.codebook.num_embeddings,
        num_residual_layers=config.vqvae.model.num_residual_layers,
        downsample_factor=config.vqvae.model.downsample_factor,
        commitment_cost=config.vqvae.codebook.commitment_cost,
        use_ema=True,
        ema_decay=config.vqvae.codebook.ema_decay
    ).to(device)

    # Loss
    criterion = VQVAELoss(
        reconstruction_weight=config.vqvae.loss.reconstruction_weight,
        vq_weight=config.vqvae.loss.vq_weight,
        perceptual_weight=config.vqvae.loss.perceptual_weight
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.vqvae.training.lr,
        weight_decay=config.vqvae.training.weight_decay
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.vqvae.training.epochs,
        eta_min=1e-6
    )

    # Checkpoint manager
    checkpoint_mgr = CheckpointManager(
        save_dir=Path(output_dir) / "checkpoints" / "vqvae",
        max_checkpoints=5,
        metric_name="loss",
        mode="min"
    )

    # Dataset
    dataset = FVCDataset(root=data_root, split="train")
    dataloader = DataLoader(
        dataset,
        batch_size=config.vqvae.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    # Training loop
    for epoch in range(config.vqvae.training.epochs):
        model.train()
        epoch_losses = {'total': 0, 'reconstruction': 0, 'vq': 0}

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.vqvae.training.epochs}")
        for batch in pbar:
            images = batch['image'].unsqueeze(1).to(device)

            optimizer.zero_grad()

            outputs = model(images)
            losses = criterion(
                outputs['reconstruction'],
                images,
                outputs['vq_loss']
            )

            losses['total'].backward()
            optimizer.step()

            for key in epoch_losses:
                epoch_losses[key] += losses[key].item()

            pbar.set_postfix({
                'recon': losses['reconstruction'].item(),
                'vq': losses['vq'].item()
            })

        scheduler.step()

        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= len(dataloader)

        logger.info(
            f"Epoch {epoch + 1}: "
            f"Total = {epoch_losses['total']:.4f}, "
            f"Recon = {epoch_losses['reconstruction']:.4f}, "
            f"VQ = {epoch_losses['vq']:.4f}"
        )

        # Save checkpoint
        is_best = checkpoint_mgr.save(
            model, optimizer, epoch + 1,
            {'loss': epoch_losses['total']},
            scheduler=scheduler
        )

        if is_best:
            logger.info("New best model saved!")

    logger.info("VQ-VAE training completed")
    return model


def train_transformer(
    config: Config,
    data_root: str,
    output_dir: str,
    device: torch.device,
    vqvae: Optional[FingerprintVQVAE] = None
) -> MaskedFingerprintTransformer:
    """Train masked transformer model."""
    logger = setup_logger("transformer", Path(output_dir) / "logs")
    logger.info("Starting Transformer training")

    # Load VQ-VAE if not provided
    if vqvae is None:
        vqvae_path = Path(output_dir) / "checkpoints" / "vqvae" / "best_model.pth"
        if not vqvae_path.exists():
            raise FileNotFoundError(f"VQ-VAE checkpoint not found: {vqvae_path}")

        vqvae = FingerprintVQVAE(
            hidden_channels=config.vqvae.model.hidden_channels,
            embedding_dim=config.vqvae.codebook.embedding_dim,
            num_embeddings=config.vqvae.codebook.num_embeddings,
            num_residual_layers=config.vqvae.model.num_residual_layers,
            downsample_factor=config.vqvae.model.downsample_factor
        )

        checkpoint = torch.load(vqvae_path, map_location=device)
        vqvae.load_state_dict(checkpoint['model_state_dict'])
        vqvae.to(device)

    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad = False

    # Transformer model
    model = MaskedFingerprintTransformer(
        vocab_size=config.vqvae.codebook.num_embeddings,
        embed_dim=config.transformer.model.embed_dim,
        num_heads=config.transformer.model.num_heads,
        num_layers=config.transformer.model.num_layers,
        mlp_ratio=config.transformer.model.mlp_ratio,
        dropout=config.transformer.model.dropout,
        max_seq_len=config.transformer.model.max_seq_len
    ).to(device)

    # Loss
    criterion = TransformerLoss(label_smoothing=0.1)

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.transformer.training.lr,
        weight_decay=config.transformer.training.weight_decay
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.transformer.training.epochs,
        eta_min=1e-6
    )

    # Checkpoint manager
    checkpoint_mgr = CheckpointManager(
        save_dir=Path(output_dir) / "checkpoints" / "transformer",
        max_checkpoints=5,
        metric_name="accuracy",
        mode="max"
    )

    # Dataset with pre-tokenized images
    image_dataset = FVCDataset(root=data_root, split="train")
    token_dataset = TokenDataset(vqvae, image_dataset, device)

    dataloader = DataLoader(
        token_dataset,
        batch_size=config.transformer.training.batch_size,
        shuffle=True,
        num_workers=0,  # Tokens already on CPU
        pin_memory=False
    )

    # Masking config
    mask_ratio_min = config.transformer.masking.min_mask_ratio
    mask_ratio_max = config.transformer.masking.max_mask_ratio

    # Training loop
    for epoch in range(config.transformer.training.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.transformer.training.epochs}")
        for batch in pbar:
            tokens = batch['tokens'].to(device)
            B, H, W = tokens.shape

            # Random masking
            mask_ratio = np.random.uniform(mask_ratio_min, mask_ratio_max)
            num_mask = int(H * W * mask_ratio)

            mask = torch.zeros(B, H, W, dtype=torch.bool, device=device)
            for b in range(B):
                indices = torch.randperm(H * W)[:num_mask]
                mask[b].view(-1)[indices] = True

            optimizer.zero_grad()

            logits = model(tokens, mask)
            losses = criterion(logits, tokens, mask)

            losses['total'].backward()
            optimizer.step()

            epoch_loss += losses['total'].item()
            epoch_acc += losses['accuracy'].item()

            pbar.set_postfix({
                'loss': losses['total'].item(),
                'acc': f"{losses['accuracy'].item():.1%}"
            })

        scheduler.step()

        avg_loss = epoch_loss / len(dataloader)
        avg_acc = epoch_acc / len(dataloader)

        logger.info(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}, Accuracy = {avg_acc:.2%}")

        # Save checkpoint
        is_best = checkpoint_mgr.save(
            model, optimizer, epoch + 1,
            {'loss': avg_loss, 'accuracy': avg_acc},
            scheduler=scheduler
        )

        if is_best:
            logger.info("New best model saved!")

    logger.info("Transformer training completed")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train Stage 2 models")
    parser.add_argument('--config', type=str, default='configs/stage2_config.yaml',
                        help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to FVC dataset root')
    parser.add_argument('--output_dir', type=str, default='outputs/stage2',
                        help='Output directory')
    parser.add_argument('--component', type=str, default='all',
                        choices=['all', 'vqvae', 'transformer'],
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
    vqvae = None
    if args.component in ['all', 'vqvae']:
        vqvae = train_vqvae(config, args.data_root, args.output_dir, device)

    if args.component in ['all', 'transformer']:
        train_transformer(config, args.data_root, args.output_dir, device, vqvae)

    print("Stage 2 training completed!")


if __name__ == '__main__':
    main()
