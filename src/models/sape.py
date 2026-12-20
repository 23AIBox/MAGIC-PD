from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torchvision import models

from ..config import MAGICPDConfig


class SpectralAwarePatchEmbedding(nn.Module):

    def __init__(
        self,
        cnn_features_dim: int,
        block_size: Optional[Tuple[int, int]] = None,
        spec_channels: int = 1,
        fusion_dim: int = 512,
        fusion_method: str = "attention",
        max_num_blocks: int = 1000,
        pos_embedding_enable: bool = True,
    ):
        super().__init__()
        assert fusion_method in ["attention", "concat", "add"], (
            "fusion_method must be one of ['attention', 'concat', 'add']"
        )

        self.cnn_features_dim = cnn_features_dim
        self.spec_channels = spec_channels
        self.fusion_dim = fusion_dim
        self.fusion_method = fusion_method

        # 1. project the backbone feature into the fusion space
        self.cnn_proj = nn.Linear(cnn_features_dim, fusion_dim)

        # 2. lightweight CNN that encodes the raw high-resolution unit
        self.spec_embedder = self._create_spec_embedder(spec_channels, fusion_dim)

        # 3. learnable positional embedding
        self.pos_embedding_enable = pos_embedding_enable
        if self.pos_embedding_enable:
            self.pos_embedding = nn.Parameter(torch.randn(1, max_num_blocks, fusion_dim))

        # 4. fusion mechanism
        if fusion_method == "attention":
            self.fusion_attention = nn.MultiheadAttention(
                fusion_dim, num_heads=8, dropout=0.1, batch_first=True
            )
            self.fusion_norm = nn.LayerNorm(fusion_dim)
        elif fusion_method == "concat":
            self.fusion_proj = nn.Linear(fusion_dim * 2, fusion_dim)

        # 5. feature enhancement
        self.enhancement = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

    def _create_spec_embedder(self, in_channels: int, out_dim: int) -> nn.Sequential:
        """Lightweight CNN with progressive downsampling (Eq. 8)."""
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, out_dim),
        )

    def forward(self, cnn_features: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:

        B, num_blocks, _ = cnn_features.shape
        _, _, C, H_block, W_block = blocks.shape

        cnn_feat_proj = self.cnn_proj(cnn_features)

        blocks_flat = blocks.reshape(B * num_blocks, C, H_block, W_block)
        spec_feat = self.spec_embedder(blocks_flat)
        spec_feat = spec_feat.view(B, num_blocks, self.fusion_dim)

        if self.fusion_method == "attention":
            fused_feat, _ = self.fusion_attention(query=cnn_feat_proj, key=spec_feat, value=spec_feat)
            fused_feat = self.fusion_norm(fused_feat + cnn_feat_proj)
        elif self.fusion_method == "concat":
            concat_feat = torch.cat([cnn_feat_proj, spec_feat], dim=-1)
            fused_feat = self.fusion_proj(concat_feat)
        else:
            fused_feat = cnn_feat_proj + spec_feat

        enhanced_feat = self.enhancement(fused_feat)

        if self.pos_embedding_enable and num_blocks <= self.pos_embedding.shape[1]:
            enhanced_feat = enhanced_feat + self.pos_embedding[:, :num_blocks, :]

        return enhanced_feat


class PositionalEncoding(nn.Module):
    """Optional positional encoding applied before the TransformerEncoder.

    ``kind`` is ``'none'``, ``'sinusoidal'`` or ``'learnable'``.
    """

    def __init__(self, dim: int, max_len: int = 1000, kind: str = "none", dropout: float = 0.0):
        super().__init__()
        assert kind in ("none", "sinusoidal", "learnable"), f"unknown positional encoding: {kind}"
        self.kind = kind
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if kind == "sinusoidal":
            pe = torch.zeros(max_len, dim)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        elif kind == "learnable":
            self.pe = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        else:
            self.pe = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "none":
            return x
        pe = self.pe[:, : x.size(1), :].to(dtype=x.dtype, device=x.device)
        return self.dropout(x + pe)


class SensorB(nn.Module):

    def __init__(
        self,
        config: Optional[MAGICPDConfig] = None,
        num_classes: int = 2,
        base_model: str = "resnext",
        fusion_dim: int = 512,
        transformer_depth: int = 3,
        transformer_dim: int = 512,
        fusion_method: str = "concat",
        pos_embedding_enable: bool = True,
        transformer_pos_encoding: Optional[str] = None,
    ):
        super().__init__()
        config = config or MAGICPDConfig()
        transformer_pos_encoding = transformer_pos_encoding or config.gait_pos_encoding

        self.fusion_dim = fusion_dim
        self.transformer_dim = transformer_dim
        self.base_model = base_model
        self.input_size = config.input_size

        self.backbone = models.resnext101_32x8d(weights=models.ResNeXt101_32X8D_Weights.IMAGENET1K_V1)
        self.cnn_features_dim = self.backbone.fc.in_features
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        self.feature_fusion = SpectralAwarePatchEmbedding(
            cnn_features_dim=self.cnn_features_dim,
            spec_channels=3,
            fusion_dim=fusion_dim,
            fusion_method=fusion_method,
            pos_embedding_enable=pos_embedding_enable,
        )

        self.dim_adapter = (
            nn.Identity() if fusion_dim == transformer_dim else nn.Linear(fusion_dim, transformer_dim)
        )

        self.pos_encoding = PositionalEncoding(
            transformer_dim, max_len=config.max_gait_blocks, kind=transformer_pos_encoding, dropout=0.1
        )

        encoder_layer = TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=4,
            dim_feedforward=transformer_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=transformer_depth)

        self.cls_head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.ReLU(),
            nn.Linear(transformer_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, verbose: bool = False):
        B, num_windows, C, H, W = x.shape

        x_flat = x.reshape(B * num_windows, C, H, W)
        x_resized = F.interpolate(
            x_flat, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        )

        if self.base_model == "convnextv2_tiny":
            cnn_features = self._process_cnn_features(self.backbone, x_resized)
        else:
            cnn_features = self.backbone(x_resized)
        cnn_features = cnn_features.view(B, num_windows, -1)

        fused_features = self.feature_fusion(cnn_features, x)
        fused_features = self.dim_adapter(fused_features)
        fused_features = self.pos_encoding(fused_features)

        transformer_out = self.transformer(fused_features, src_key_padding_mask=mask)
        pooled = transformer_out.mean(dim=1)
        output = self.cls_head(pooled)
        if verbose:
            return output, transformer_out
        return output

    def _process_cnn_features(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        features = model.forward_features(x)
        return features.mean(dim=(-2, -1))


class AudioB(nn.Module):

    def __init__(
        self,
        config: Optional[MAGICPDConfig] = None,
        num_classes: int = 2,
        base_model: str = "EfficientNet-B0",
        fusion_dim: int = 512,
        block_height: int = 256,
        block_width: int = 256,
        overlap_ratio: float = 0.5,
        transformer_depth: int = 3,
        transformer_dim: int = 512,
        fusion_method: str = "concat",
        transformer_pos_encoding: Optional[str] = None,
    ):
        super().__init__()
        config = config or MAGICPDConfig()
        transformer_pos_encoding = transformer_pos_encoding or config.voice_pos_encoding

        self.block_size = (block_height, block_width)
        self.overlap_ratio = overlap_ratio
        self.fusion_dim = fusion_dim
        self.transformer_dim = transformer_dim
        self.input_size = config.input_size

        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.cnn_features_dim = self.backbone.classifier[1].in_features
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        self.feature_fusion = SpectralAwarePatchEmbedding(
            cnn_features_dim=self.cnn_features_dim,
            block_size=self.block_size,
            spec_channels=1,
            fusion_dim=fusion_dim,
            fusion_method=fusion_method,
        )

        self.dim_adapter = (
            nn.Identity() if fusion_dim == transformer_dim else nn.Linear(fusion_dim, transformer_dim)
        )

        self.pos_encoding = PositionalEncoding(
            transformer_dim, max_len=config.max_voice_blocks, kind=transformer_pos_encoding, dropout=0.1
        )

        encoder_layer = TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=4,
            dim_feedforward=transformer_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=transformer_depth)

        self.cls_head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.ReLU(),
            nn.Linear(transformer_dim, num_classes),
        )

    def _extract_blocks(self, x: torch.Tensor) -> Tuple[torch.Tensor, list]:
        """Partition ``[B, C, H, W]`` into overlapping ``[B, num_blocks, C, h, w]``."""
        B, C, H, W = x.shape
        blocks = []
        positions = []

        step_h = int(self.block_size[0] * (1 - self.overlap_ratio))
        step_w = int(self.block_size[1] * (1 - self.overlap_ratio))

        h_positions = list(range(0, max(1, H - self.block_size[0] + 1), step_h))
        w_positions = list(range(0, max(1, W - self.block_size[1] + 1), step_w))

        if H > self.block_size[0] and (H - self.block_size[0]) not in h_positions:
            h_positions.append(H - self.block_size[0])
        if W > self.block_size[1] and (W - self.block_size[1]) not in w_positions:
            w_positions.append(W - self.block_size[1])

        for i, h_start in enumerate(h_positions):
            for j, w_start in enumerate(w_positions):
                block = x[:, :, h_start: h_start + self.block_size[0], w_start: w_start + self.block_size[1]]
                if block.shape[2] < self.block_size[0] or block.shape[3] < self.block_size[1]:
                    pad_h = self.block_size[0] - block.shape[2]
                    pad_w = self.block_size[1] - block.shape[3]
                    block = F.pad(block, (0, pad_w, 0, pad_h), mode="constant", value=x.min().item())
                blocks.append(block)
                positions.append((i, j))

        return torch.stack(blocks, dim=1), positions

    def forward(self, x: torch.Tensor, verbose: bool = False, cnnfeatures: bool = False):
        B, C, H, W = x.shape

        blocks, _ = self._extract_blocks(x)
        num_blocks = blocks.shape[1]

        blocks_flat = blocks.reshape(B * num_blocks, C, self.block_size[0], self.block_size[1])
        blocks_resized = F.interpolate(
            blocks_flat, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        )
        blocks_3ch = blocks_resized.repeat(1, 3, 1, 1)  # channel adaptation for ImageNet backbones

        cnn_features = self.backbone(blocks_3ch)
        cnn_features = cnn_features.view(B, num_blocks, -1)

        fused_features = self.feature_fusion(cnn_features, blocks)
        fused_features = self.dim_adapter(fused_features)
        fused_features = self.pos_encoding(fused_features)

        transformer_out = self.transformer(fused_features)
        pooled = transformer_out.mean(dim=1)
        output = self.cls_head(pooled)

        if verbose:
            return output, transformer_out
        if cnnfeatures:
            return output, transformer_out, cnn_features
        return output
