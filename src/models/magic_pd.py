from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from ..config import MAGICPDConfig
from .attention import BidirectionalAttentionBlock
from .sape import AudioB, SensorB


class HierarchicalMultimodalTransformer(nn.Module):

    def __init__(self, config: MAGICPDConfig, feature_dim: int = 512):
        super().__init__()
        self.config = config

        # bidirectional cross-modal fusion
        self.bidirectional_fusion_layers = nn.ModuleList(
            [
                BidirectionalAttentionBlock(config=config, vis=False, mm=True)
                for _ in range(config.fusion_transformer_depth)
            ]
        )

        # global multimodal reasoning
        final_encoder_layer = TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=config.num_heads,
            dim_feedforward=feature_dim * config.mlp_ratio,
            dropout=config.dropout_rate,
            activation="gelu",
            batch_first=True,
        )
        self.final_transformer = TransformerEncoder(
            final_encoder_layer, num_layers=config.final_transformer_depth
        )
        self.final_norm = nn.LayerNorm(feature_dim)

    def forward(
        self,
        voice_tokens: torch.Tensor,
        gait_tokens: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        gait_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # bidirectional exchange
        fused_audio, fused_gait = voice_tokens, gait_tokens
        for layer in self.bidirectional_fusion_layers:
            fused_audio, fused_gait, _ = layer(
                fused_audio, fused_gait, audio_mask=audio_mask, gait_mask=gait_mask
            )

        # global reasoning
        combined_tokens = torch.cat([fused_audio, fused_gait], dim=1)

        combined_mask = None
        if audio_mask is not None and gait_mask is not None:
            combined_mask = torch.cat([audio_mask, gait_mask], dim=1).to(dtype=torch.bool)

        final_features = self.final_transformer(combined_tokens, src_key_padding_mask=combined_mask)

        if combined_mask is not None:
            input_mask_expanded = (~combined_mask).unsqueeze(-1).type_as(final_features)
            sum_features = (final_features * input_mask_expanded).sum(dim=1)
            sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
            pooled_features = sum_features / sum_mask
        else:
            pooled_features = final_features.mean(dim=1)

        return self.final_norm(pooled_features)


class MAGICPD(nn.Module):

    def __init__(
        self,
        config: Optional[MAGICPDConfig] = None,
        num_classes: int = 2,
        fusion_dim: int = 512,
        fusion_transformer_depth: int = 1,
        final_transformer_depth: int = 2,
        num_heads: int = 8,
        modality_dropout_rate: float = 0.2,
        modality_embedding_enable: bool = False,
    ):
        super().__init__()
        self.config = config or MAGICPDConfig(
            num_classes=num_classes,
            fusion_dim=fusion_dim,
            fusion_transformer_depth=fusion_transformer_depth,
            final_transformer_depth=final_transformer_depth,
            num_heads=num_heads,
            modality_dropout_rate=modality_dropout_rate,
            modality_embedding_enable=modality_embedding_enable,
        )
        config = self.config

        self.modality_dropout_rate = config.modality_dropout_rate

        self.audio_model = AudioB(
            config=config,
            num_classes=2,
            base_model=config.voice_backbone,
            block_height=config.voice_block_size[0],
            block_width=config.voice_block_size[1],
            overlap_ratio=config.voice_overlap_ratio,
            transformer_pos_encoding=config.voice_pos_encoding,
        )
        self.sensor_model = SensorB(
            config=config,
            num_classes=2,
            base_model=config.gait_backbone,
            pos_embedding_enable=True,
            transformer_pos_encoding=config.gait_pos_encoding,
        )

        audio_feature_dim = self.audio_model.transformer_dim
        sensor_feature_dim = self.sensor_model.transformer_dim

        # single-modal heads are replaced: classification happens after fusion
        self.audio_model.cls_head = nn.Identity()
        self.sensor_model.cls_head = nn.Identity()

        self.audio_modality_embedding = nn.Parameter(torch.randn(1, 1, audio_feature_dim))
        self.gait_modality_embedding = nn.Parameter(torch.randn(1, 1, sensor_feature_dim))

        self.pos_embedding_audio = nn.Parameter(
            torch.randn(1, config.max_voice_blocks, audio_feature_dim)
        )
        self.pos_embedding_gait = nn.Parameter(
            torch.randn(1, config.max_gait_blocks, sensor_feature_dim)
        )
        self.modality_embedding_enable = config.modality_embedding_enable
        self.pos_embedding_enable = config.pos_embedding_enable

        self.hierarchical_transformer = HierarchicalMultimodalTransformer(
            config=config, feature_dim=config.fusion_dim
        )

        self.cls_head = nn.Sequential(
            nn.Linear(config.fusion_dim, config.fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.fusion_dim // 2, config.num_classes),
        )

    def _modality_dropout(self, audio_tokens: torch.Tensor, gait_tokens: torch.Tensor):
        if not self.training or self.modality_dropout_rate <= 0:
            return audio_tokens, gait_tokens

        rand_val = torch.rand(1, device=audio_tokens.device).item()
        threshold = self.modality_dropout_rate / 2
        if rand_val < threshold:
            audio_tokens = torch.zeros_like(audio_tokens)
        elif rand_val < self.modality_dropout_rate:
            gait_tokens = torch.zeros_like(gait_tokens)
        return audio_tokens, gait_tokens

    def forward(
        self,
        audio_x: torch.Tensor,
        sensor_x: torch.Tensor,
        gait_mask: Optional[torch.Tensor] = None,
        verbose: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        _, audio_tokens = self.audio_model(audio_x, verbose=True)
        _, gait_tokens = self.sensor_model(sensor_x, gait_mask, verbose=True)

        if self.modality_embedding_enable:
            audio_tokens = audio_tokens + self.audio_modality_embedding
            gait_tokens = gait_tokens + self.gait_modality_embedding

        if self.pos_embedding_enable:
            audio_tokens = audio_tokens + self.pos_embedding_audio[:, : audio_tokens.shape[1], :]
            gait_tokens = gait_tokens + self.pos_embedding_gait[:, : gait_tokens.shape[1], :]

        audio_mask = torch.zeros(
            audio_tokens.size(0), audio_tokens.size(1), device=audio_tokens.device
        )

        audio_tokens, gait_tokens = self._modality_dropout(audio_tokens, gait_tokens)

        pooled_features = self.hierarchical_transformer(
            audio_tokens, gait_tokens, audio_mask=audio_mask, gait_mask=gait_mask
        )
        output = self.cls_head(pooled_features)

        if verbose:
            return output, pooled_features
        return output
