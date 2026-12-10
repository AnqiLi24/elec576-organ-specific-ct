"""Hugging Face DINOv3 ViT checkpoint conversion utilities.

The native DINOv3 trainer stores fused QKV projections and uses different
module names from ``DINOv3ViTModel`` in Transformers.  This module converts a
Hugging Face backbone-only ``model.safetensors`` file into the native backbone
state-dict layout.  It deliberately does not create or restore DINO/iBOT
heads: those heads are initialized by the self-supervised trainer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor


_LAYER_PATTERN = re.compile(r"^layer\.(\d+)\.")


def _strip_supported_prefix(key: str) -> str:
    for prefix in ("model.", "dinov3."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def convert_hf_dinov3_vit_state_dict(
    state_dict: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    """Convert a Transformers DINOv3 ViT backbone to native DINOv3 keys."""

    source = {
        _strip_supported_prefix(key): tensor
        for key, tensor in state_dict.items()
    }
    output: dict[str, Tensor] = {}
    consumed: set[str] = set()

    def take(key: str) -> Tensor:
        try:
            tensor = source[key]
        except KeyError as error:
            raise KeyError(f"missing Hugging Face DINOv3 tensor {key!r}") from error
        consumed.add(key)
        return tensor

    output["cls_token"] = take("embeddings.cls_token")
    mask_token = take("embeddings.mask_token")
    if mask_token.ndim == 3 and mask_token.shape[0] == 1:
        mask_token = mask_token.squeeze(0)
    output["mask_token"] = mask_token
    output["patch_embed.proj.weight"] = take(
        "embeddings.patch_embeddings.weight"
    )
    output["patch_embed.proj.bias"] = take(
        "embeddings.patch_embeddings.bias"
    )
    if "embeddings.register_tokens" in source:
        output["storage_tokens"] = take("embeddings.register_tokens")

    layer_ids = sorted(
        {
            int(match.group(1))
            for key in source
            if (match := _LAYER_PATTERN.match(key))
        }
    )
    if not layer_ids:
        raise ValueError("checkpoint does not contain any DINOv3 transformer layers")
    if layer_ids != list(range(layer_ids[-1] + 1)):
        raise ValueError(f"non-contiguous transformer layer IDs: {layer_ids}")

    for layer_id in layer_ids:
        hf = f"layer.{layer_id}"
        native = f"blocks.{layer_id}"

        for norm_id in (1, 2):
            output[f"{native}.norm{norm_id}.weight"] = take(
                f"{hf}.norm{norm_id}.weight"
            )
            output[f"{native}.norm{norm_id}.bias"] = take(
                f"{hf}.norm{norm_id}.bias"
            )

        q_weight = take(f"{hf}.attention.q_proj.weight")
        k_weight = take(f"{hf}.attention.k_proj.weight")
        v_weight = take(f"{hf}.attention.v_proj.weight")
        output[f"{native}.attn.qkv.weight"] = torch.cat(
            (q_weight, k_weight, v_weight),
            dim=0,
        )

        q_bias = take(f"{hf}.attention.q_proj.bias")
        v_bias = take(f"{hf}.attention.v_proj.bias")
        k_bias_key = f"{hf}.attention.k_proj.bias"
        k_bias = (
            take(k_bias_key)
            if k_bias_key in source
            else torch.zeros_like(q_bias)
        )
        output[f"{native}.attn.qkv.bias"] = torch.cat(
            (q_bias, k_bias, v_bias),
            dim=0,
        )
        output[f"{native}.attn.proj.weight"] = take(
            f"{hf}.attention.o_proj.weight"
        )
        output[f"{native}.attn.proj.bias"] = take(
            f"{hf}.attention.o_proj.bias"
        )

        output[f"{native}.ls1.gamma"] = take(
            f"{hf}.layer_scale1.lambda1"
        )
        output[f"{native}.ls2.gamma"] = take(
            f"{hf}.layer_scale2.lambda1"
        )
        output[f"{native}.mlp.fc1.weight"] = take(
            f"{hf}.mlp.up_proj.weight"
        )
        output[f"{native}.mlp.fc1.bias"] = take(
            f"{hf}.mlp.up_proj.bias"
        )
        output[f"{native}.mlp.fc2.weight"] = take(
            f"{hf}.mlp.down_proj.weight"
        )
        output[f"{native}.mlp.fc2.bias"] = take(
            f"{hf}.mlp.down_proj.bias"
        )

    output["norm.weight"] = take("norm.weight")
    output["norm.bias"] = take("norm.bias")

    unexpected = sorted(set(source) - consumed)
    if unexpected:
        preview = ", ".join(unexpected[:8])
        suffix = " ..." if len(unexpected) > 8 else ""
        raise ValueError(
            "unrecognized Hugging Face DINOv3 tensors: "
            f"{preview}{suffix}"
        )
    return output


def load_hf_dinov3_vit_safetensors(
    checkpoint_path: str | Path,
) -> dict[str, Tensor]:
    """Load and convert a local Hugging Face DINOv3 safetensors checkpoint."""

    path = Path(checkpoint_path).expanduser().resolve()
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix != ".safetensors":
        raise ValueError(f"expected a .safetensors file, got {path}")
    try:
        from safetensors.torch import load_file
    except ImportError as error:
        raise RuntimeError(
            "loading Hugging Face DINOv3 weights requires the "
            "'safetensors' package"
        ) from error
    return convert_hf_dinov3_vit_state_dict(load_file(str(path), device="cpu"))
