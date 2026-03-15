"""Device selection utilities."""

from __future__ import annotations

import torch

from embodied_data_demo.core.logger import get_logger


LOGGER = get_logger("embodied_data_demo.device")


def get_best_device(use_mps_if_available: bool = True) -> str:
    """Select MPS on Apple Silicon when available, otherwise fall back to CPU."""

    device = "cpu"
    if use_mps_if_available:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and mps_backend.is_built():
            device = "mps"

    LOGGER.info("device: %s", device)
    return device
