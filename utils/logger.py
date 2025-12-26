"""Logging utilities for training and evaluation."""

import logging
import sys
from pathlib import Path
from typing import Optional, Union
from datetime import datetime


def setup_logger(
    name: str = "fingerprint",
    log_dir: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Setup a logger with file and console handlers.

    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level
        console: Whether to log to console

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Clear existing handlers
    logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f"{name}_{timestamp}.log"

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "fingerprint") -> logging.Logger:
    """
    Get an existing logger by name.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class TrainingLogger:
    """Logger specifically for training metrics."""

    def __init__(
        self,
        log_dir: Union[str, Path],
        experiment_name: str = "experiment",
        use_tensorboard: bool = True,
        use_wandb: bool = False
    ):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb

        self.step = 0
        self.epoch = 0

        # Setup tensorboard
        self.tb_writer = None
        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tb_writer = SummaryWriter(log_dir=self.log_dir / "tensorboard")

        # Setup wandb
        if use_wandb:
            import wandb
            wandb.init(project="fingerprint-model", name=experiment_name)

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None):
        """Log a scalar value."""
        step = step if step is not None else self.step

        if self.tb_writer:
            self.tb_writer.add_scalar(tag, value, step)

        if self.use_wandb:
            import wandb
            wandb.log({tag: value}, step=step)

    def log_scalars(self, tag: str, values: dict, step: Optional[int] = None):
        """Log multiple scalar values."""
        step = step if step is not None else self.step

        if self.tb_writer:
            self.tb_writer.add_scalars(tag, values, step)

        if self.use_wandb:
            import wandb
            wandb.log({f"{tag}/{k}": v for k, v in values.items()}, step=step)

    def log_image(self, tag: str, image, step: Optional[int] = None):
        """Log an image."""
        step = step if step is not None else self.step

        if self.tb_writer:
            self.tb_writer.add_image(tag, image, step)

        if self.use_wandb:
            import wandb
            wandb.log({tag: wandb.Image(image)}, step=step)

    def log_histogram(self, tag: str, values, step: Optional[int] = None):
        """Log a histogram."""
        step = step if step is not None else self.step

        if self.tb_writer:
            self.tb_writer.add_histogram(tag, values, step)

    def set_step(self, step: int):
        """Set current step."""
        self.step = step

    def set_epoch(self, epoch: int):
        """Set current epoch."""
        self.epoch = epoch

    def close(self):
        """Close all writers."""
        if self.tb_writer:
            self.tb_writer.close()

        if self.use_wandb:
            import wandb
            wandb.finish()
