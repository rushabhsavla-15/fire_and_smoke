"""Pure-PyTorch per-channel symmetric INT8 weight-only (W8A16) quantization helpers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _quantize_per_channel_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight tensor to symmetric per-output-channel int8 [-127, 127]."""
    w_fp = weight.detach().float()
    flat = w_fp.view(w_fp.shape[0], -1)
    max_abs = flat.abs().amax(dim=1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    view_shape = (w_fp.shape[0],) + (1,) * (w_fp.ndim - 1)
    q = torch.clamp(torch.round(w_fp / scale.float().view(view_shape)), -127, 127).to(torch.int8)
    return q, scale


class Int8WeightLinear(nn.Module):
    """Drop-in replacement for nn.Linear storing weights as INT8 with FP16 per-channel scales."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        q, scale = _quantize_per_channel_int8(linear.weight)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.view(-1, 1))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.float16))
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.qweight.to(self.scale.dtype) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class Int8WeightConv2d(nn.Module):
    """Drop-in replacement for nn.Conv2d storing weights as INT8 with FP16 per-channel scales."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        q, scale = _quantize_per_channel_int8(conv.weight)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.view(-1, 1, 1, 1))
        if conv.bias is not None:
            self.register_buffer("bias", conv.bias.detach().to(torch.float16))
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.qweight.to(self.scale.dtype) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


def quantize_module_int8_weight_only(module: nn.Module) -> nn.Module:
    """Recursively replace nn.Linear and nn.Conv2d layers with INT8 weight-only wrappers."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8WeightLinear(child))
        elif isinstance(child, nn.Conv2d):
            setattr(module, name, Int8WeightConv2d(child))
        else:
            quantize_module_int8_weight_only(child)
    return module
