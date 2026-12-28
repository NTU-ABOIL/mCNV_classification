# Swin_model_factory.py

"""
Factory functions for building image classification backbones.

Supported models
----------------
- swin_tiny
- vgg16
- efficientnet_b0
"""

from typing import List
import timm
import torch.nn as nn


MODEL_NAME_MAP = {
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "vgg16": "vgg16",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "retfound": "hf-hub:bitfount/RETFound_MAE_OCT",
}


def list_supported_models() -> List[str]:
    return sorted(MODEL_NAME_MAP.keys())


def normalize_model_name(model_name: str) -> str:
    if model_name is None:
        raise ValueError("model_name cannot be None")
    model_name = str(model_name).strip().lower()
    if model_name not in MODEL_NAME_MAP:
        raise ValueError(
            f"Unsupported model_name={model_name}. "
            f"Supported: {list_supported_models()}"
        )
    return model_name


def get_backbone_name(model_name: str) -> str:
    model_name = normalize_model_name(model_name)
    return MODEL_NAME_MAP[model_name]

SUPPORTS_DROP_PATH = {"swin_tiny", "efficientnet_b0", "convnext_tiny", "retfound"}


def create_model(
    model_name: str,
    num_classes: int = 1,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    model_name = normalize_model_name(model_name)
    backbone_name = MODEL_NAME_MAP[model_name]

    drop_path_rate = float(drop_path_rate)
    if not (0.0 <= drop_path_rate < 1.0):
        raise ValueError(f"drop_path_rate must be in [0.0, 1.0); got {drop_path_rate}")

    kwargs = {
        "pretrained": pretrained,
        "num_classes": num_classes,
        "drop_rate": drop_rate,
    }
    if model_name in SUPPORTS_DROP_PATH:
        kwargs["drop_path_rate"] = drop_path_rate
    elif drop_path_rate > 0.0:
        raise ValueError(
            f"drop_path_rate={drop_path_rate} is not supported for model_name='{model_name}'"
        )

    model = timm.create_model(backbone_name, **kwargs)
    return model