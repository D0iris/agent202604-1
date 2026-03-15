"""Grounded-SAM2 adapter placeholder."""

from __future__ import annotations

import importlib.util


class GroundedSAM2Adapter:
    """Reserved adapter for integrated grounding + segmentation tracking."""

    backend_name = "grounded_sam2_reserved"

    def is_available(self) -> bool:
        if importlib.util.find_spec("transformers") is not None:
            return True
        return bool(importlib.util.find_spec("sam2")) and bool(importlib.util.find_spec("groundingdino"))
