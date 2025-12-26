"""Checkpoint utilities for saving and loading model states."""

import torch
from pathlib import Path
from typing import Any, Dict, Optional, Union


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    save_path: Union[str, Path],
    scheduler: Optional[Any] = None,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save a training checkpoint.

    Args:
        model: PyTorch model
        optimizer: Optimizer state
        epoch: Current epoch number
        save_path: Path to save checkpoint
        scheduler: Learning rate scheduler
        metrics: Dictionary of metrics to save
        config: Configuration dictionary
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
    }

    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    if metrics is not None:
        checkpoint['metrics'] = metrics

    if config is not None:
        checkpoint['config'] = config

    torch.save(checkpoint, save_path)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
    strict: bool = True
) -> Dict[str, Any]:
    """
    Load a training checkpoint.

    Args:
        model: PyTorch model to load weights into
        checkpoint_path: Path to checkpoint file
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load checkpoint to
        strict: Whether to strictly enforce state_dict matching

    Returns:
        Dictionary containing checkpoint metadata (epoch, metrics, config)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)

    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Load scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return {
        'epoch': checkpoint.get('epoch', 0),
        'metrics': checkpoint.get('metrics', {}),
        'config': checkpoint.get('config', {})
    }


def get_latest_checkpoint(checkpoint_dir: Union[str, Path], pattern: str = "*.pth") -> Optional[Path]:
    """
    Get the latest checkpoint from a directory.

    Args:
        checkpoint_dir: Directory containing checkpoints
        pattern: Glob pattern for checkpoint files

    Returns:
        Path to the latest checkpoint or None if no checkpoints found
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    checkpoints = list(checkpoint_dir.glob(pattern))
    if not checkpoints:
        return None

    # Sort by modification time and return the latest
    return max(checkpoints, key=lambda p: p.stat().st_mtime)


class CheckpointManager:
    """Manager for handling multiple checkpoints with automatic cleanup."""

    def __init__(
        self,
        save_dir: Union[str, Path],
        max_checkpoints: int = 5,
        metric_name: str = "loss",
        mode: str = "min"
    ):
        """
        Initialize checkpoint manager.

        Args:
            save_dir: Directory to save checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            metric_name: Name of metric to track for best model
            mode: 'min' or 'max' for metric comparison
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.max_checkpoints = max_checkpoints
        self.metric_name = metric_name
        self.mode = mode

        self.best_metric = float('inf') if mode == 'min' else float('-inf')
        self.checkpoints = []

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Save checkpoint and manage checkpoint history.

        Returns:
            True if this is the best model so far
        """
        # Save regular checkpoint
        checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch:04d}.pth"
        save_checkpoint(model, optimizer, epoch, checkpoint_path, scheduler, metrics, config)

        self.checkpoints.append(checkpoint_path)

        # Cleanup old checkpoints
        while len(self.checkpoints) > self.max_checkpoints:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists():
                old_checkpoint.unlink()

        # Check if this is the best model
        current_metric = metrics.get(self.metric_name, 0)
        is_best = False

        if self.mode == 'min' and current_metric < self.best_metric:
            is_best = True
        elif self.mode == 'max' and current_metric > self.best_metric:
            is_best = True

        if is_best:
            self.best_metric = current_metric
            best_path = self.save_dir / "best_model.pth"
            save_checkpoint(model, optimizer, epoch, best_path, scheduler, metrics, config)

        return is_best
