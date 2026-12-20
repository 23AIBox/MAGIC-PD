from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import Dropout, LayerNorm, Linear, Softmax

from timm.layers import DropPath

from ..config import MAGICPDConfig


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


class Mlp(nn.Module):
    """Two-layer feed-forward network with GELU activation."""

    def __init__(self, config: MAGICPDConfig):
        super().__init__()
        self.fc1 = Linear(config.hidden_size, config.mlp_dim)
        self.fc2 = Linear(config.mlp_dim, config.hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.dropout_rate)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class BidirectionalCrossModalAttention(nn.Module):

    def __init__(self, config: MAGICPDConfig, vis: bool = False, mm: bool = True):
        super().__init__()
        self.vis = vis
        self.alpha = config.cross_modal_alpha
        self.num_attention_heads = config.num_heads
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)

        if mm:
            self.query_text = Linear(config.hidden_size, self.all_head_size)
            self.key_text = Linear(config.hidden_size, self.all_head_size)
            self.value_text = Linear(config.hidden_size, self.all_head_size)

            self.out_text = Linear(config.hidden_size, config.hidden_size)

            self.attn_dropout_text = Dropout(config.attention_dropout_rate)
            self.attn_dropout_it = Dropout(config.attention_dropout_rate)
            self.attn_dropout_ti = Dropout(config.attention_dropout_rate)
            self.proj_dropout_text = Dropout(config.attention_dropout_rate)

        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.attention_dropout_rate)
        self.proj_dropout = Dropout(config.attention_dropout_rate)

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, N, H] -> [B, heads, N, head_dim]``."""
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def process_mask(self, mask: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """``[B, N]`` padding mask (1 = pad) -> additive ``[B, 1, 1, N]`` mask."""
        if mask is None:
            return None
        if mask.dim() == 2:
            extended_mask = mask[:, None, None, :]
            return extended_mask.to(dtype=dtype) * -1e9
        return mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        text: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ):
        dtype = hidden_states.dtype
        attention_mask = self.process_mask(attention_mask, dtype)
        text_attention_mask = self.process_mask(text_attention_mask, dtype)

        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        if text is not None:
            text_q = self.query_text(text)
            text_k = self.key_text(text)
            text_v = self.value_text(text)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        if text is not None:
            query_layer_img, key_layer_img, value_layer_img = query_layer, key_layer, value_layer
            query_layer_text = self.transpose_for_scores(text_q)
            key_layer_text = self.transpose_for_scores(text_k)
            value_layer_text = self.transpose_for_scores(text_v)

        # ------------------------------------------------------------------
        # unimodal self-attention
        # ------------------------------------------------------------------
        if text is None:
            attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            if attention_mask is not None:
                attention_scores = attention_scores + attention_mask

            attention_probs = self.softmax(attention_scores)
            weights = attention_probs if self.vis else None
            attention_probs = self.attn_dropout(attention_probs)

            context_layer = torch.matmul(attention_probs, value_layer)
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)
            attention_output = self.out(context_layer)
            attention_output = self.proj_dropout(attention_output)
            return attention_output, weights

        # ------------------------------------------------------------------
        # bidirectional cross-modal attention
        # ------------------------------------------------------------------
        attention_scores_img = torch.matmul(query_layer_img, key_layer_img.transpose(-1, -2))
        attention_scores_text = torch.matmul(query_layer_text, key_layer_text.transpose(-1, -2))
        attention_scores_it = torch.matmul(query_layer_img, key_layer_text.transpose(-1, -2))
        attention_scores_ti = torch.matmul(query_layer_text, key_layer_img.transpose(-1, -2))

        attention_scores_img = attention_scores_img / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            attention_scores_img = attention_scores_img + attention_mask
        attention_probs_img = self.softmax(attention_scores_img)
        weights = attention_probs_img if self.vis else None
        attention_probs_img = self.attn_dropout(attention_probs_img)

        attention_scores_text = attention_scores_text / math.sqrt(self.attention_head_size)
        if text_attention_mask is not None:
            attention_scores_text = attention_scores_text + text_attention_mask
        attention_probs_text = self.softmax(attention_scores_text)
        attention_probs_text = self.attn_dropout_text(attention_probs_text)

        attention_scores_it = attention_scores_it / math.sqrt(self.attention_head_size)
        if text_attention_mask is not None:
            attention_scores_it = attention_scores_it + text_attention_mask
        attention_probs_it = self.softmax(attention_scores_it)
        attention_probs_it = self.attn_dropout_it(attention_probs_it)

        attention_scores_ti = attention_scores_ti / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            attention_scores_ti = attention_scores_ti + attention_mask
        attention_probs_ti = self.softmax(attention_scores_ti)
        attention_probs_ti = self.attn_dropout_ti(attention_probs_ti)

        context_layer_img = torch.matmul(attention_probs_img, value_layer_img).permute(0, 2, 1, 3).contiguous()
        context_layer_text = torch.matmul(attention_probs_text, value_layer_text).permute(0, 2, 1, 3).contiguous()
        context_layer_it = torch.matmul(attention_probs_it, value_layer_text).permute(0, 2, 1, 3).contiguous()
        context_layer_ti = torch.matmul(attention_probs_ti, value_layer_img).permute(0, 2, 1, 3).contiguous()

        def _merge_heads(ctx: torch.Tensor) -> torch.Tensor:
            shape = ctx.size()[:-2] + (self.all_head_size,)
            return ctx.view(*shape)

        context_layer_img = _merge_heads(context_layer_img)
        context_layer_text = _merge_heads(context_layer_text)
        context_layer_it = _merge_heads(context_layer_it)
        context_layer_ti = _merge_heads(context_layer_ti)

        attention_output_img = self.out((context_layer_img + self.alpha * context_layer_it) / (1 + self.alpha))
        attention_output_text = self.out_text((context_layer_text + self.alpha * context_layer_ti) / (1 + self.alpha))

        attention_output_img = self.proj_dropout(attention_output_img)
        attention_output_text = self.proj_dropout_text(attention_output_text)

        return attention_output_img, attention_output_text, weights


class BidirectionalAttentionBlock(nn.Module):

    def __init__(self, config: MAGICPDConfig, vis: bool = False, mm: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.drop_path = DropPath(config.drop_path_rate) if config.drop_path_rate > 0.0 else nn.Identity()
        if mm:
            self.att_norm_text = LayerNorm(config.hidden_size, eps=1e-6)
            self.ffn_norm_text = LayerNorm(config.hidden_size, eps=1e-6)
            self.ffn_text = Mlp(config)
            self.drop_path_text = DropPath(config.drop_path_rate) if config.drop_path_rate > 0.0 else nn.Identity()

        self.ffn = Mlp(config)
        self.attn = BidirectionalCrossModalAttention(config, vis, mm)

    def forward(
        self,
        x_audio: torch.Tensor,
        x_gait: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        gait_mask: Optional[torch.Tensor] = None,
    ):
        if x_gait is None:
            h = x_audio
            x_audio = self.attention_norm(x_audio)
            x_audio, weights = self.attn(x_audio, attention_mask=audio_mask)
            x_audio = h + self.drop_path(x_audio)
            h = x_audio
            x_audio = self.ffn_norm(x_audio)
            x_audio = self.ffn(x_audio)
            x_audio = h + self.drop_path(x_audio)
            return x_audio, weights

        h = x_audio
        h_gait = x_gait
        x_audio = self.attention_norm(x_audio)
        x_gait = self.att_norm_text(x_gait)
        x_audio, x_gait, weights = self.attn(
            hidden_states=x_audio,
            text=x_gait,
            attention_mask=audio_mask,
            text_attention_mask=gait_mask,
        )
        x_audio = h + self.drop_path(x_audio)
        x_gait = h_gait + self.drop_path_text(x_gait)

        h = x_audio
        h_gait = x_gait
        x_audio = self.ffn_norm(x_audio)
        x_gait = self.ffn_norm_text(x_gait)
        x_audio = self.ffn(x_audio)
        x_gait = self.ffn_text(x_gait)
        x_audio = h + self.drop_path(x_audio)
        x_gait = h_gait + self.drop_path_text(x_gait)
        return x_audio, x_gait, weights
