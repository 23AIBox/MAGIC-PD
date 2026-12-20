
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
from torch import nn


def strip_data_parallel_prefix(state_dict: Mapping[str, Any]) -> Dict[str, Any]:

    return {
        (key[len("module."):] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint and isinstance(checkpoint[key], Mapping):
            return checkpoint[key]
    return checkpoint


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> nn.Module:

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = _extract_state_dict(checkpoint)
    state_dict = strip_data_parallel_prefix(state_dict)

    model_state = model.state_dict()
    compatible = {k: v for k, v in state_dict.items() if k in model_state and model_state[k].shape == v.shape}
    skipped = sorted(set(state_dict) - set(compatible))

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if skipped:
        print(f"Skipped {len(skipped)} incompatible parameters, e.g. {skipped[:3]}")
    if unexpected:
        print(f"Unexpected keys: {list(unexpected)[:3]}")
    if strict and missing:
        raise RuntimeError(f"Missing keys in strict mode: {list(missing)[:3]}")
    return model
