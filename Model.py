
from math import pi, log
from functools import wraps
from typing import *
import timm
import torch
from torch import nn, einsum
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from einops import rearrange, repeat
from einops.layers.torch import Rearrange, Reduce
from torchvision.transforms.functional import resize
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from timm.layers import DropPath
from torch.nn import LayerNorm
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
import math
from torchvision import models
import torch.nn.functional as F


class FeatureFusionModule(nn.Module):


    def __init__(self, cnn_features_dim: int, block_size: tuple = None, spec_channels: int = 1,
                 fusion_dim: int = 512, fusion_method: str = 'attention', max_num_blocks: int = 1000, pos_embedding_enable: bool = True):

        super().__init__()

        assert fusion_method in ['attention', 'concat', 'add'], "fusion_method must be one of ['attention', 'concat', 'add']"

        self.cnn_features_dim = cnn_features_dim
        self.spec_channels = spec_channels
        self.fusion_dim = fusion_dim
        self.fusion_method = fusion_method

        self.cnn_proj = nn.Linear(cnn_features_dim, fusion_dim)

        self.spec_embedder = self._create_spec_embedder(spec_channels, fusion_dim)

        self.pos_embedding_enable = pos_embedding_enable
        if self.pos_embedding_enable:
            self.pos_embedding = nn.Parameter(torch.randn(1, max_num_blocks, fusion_dim))

        if fusion_method == 'attention':
            self.fusion_attention = nn.MultiheadAttention(fusion_dim, num_heads=8, dropout=0.1, batch_first=True)
            self.fusion_norm = nn.LayerNorm(fusion_dim)
        elif fusion_method == 'concat':
            self.fusion_proj = nn.Linear(fusion_dim * 2, fusion_dim)

        self.enhancement = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim)
        )
        

    def _create_spec_embedder(self, in_channels, out_dim):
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
            nn.Linear(128, out_dim) 
        )

    def forward(self, cnn_features: torch.Tensor, blocks: torch.Tensor):
        B, num_blocks, _ = cnn_features.shape
        _, _, C, H_block, W_block = blocks.shape

        cnn_feat_proj = self.cnn_proj(cnn_features)

        blocks_flat = blocks.view(B * num_blocks, C, H_block, W_block)
        spec_feat = self.spec_embedder(blocks_flat) 
        spec_feat = spec_feat.view(B, num_blocks, self.fusion_dim) 

        if self.fusion_method == 'attention':
            fused_feat, _ = self.fusion_attention(query=cnn_feat_proj, key=spec_feat, value=spec_feat)
            fused_feat = self.fusion_norm(fused_feat + cnn_feat_proj)
        elif self.fusion_method == 'concat':
            concat_feat = torch.cat([cnn_feat_proj, spec_feat], dim=-1)
            fused_feat = self.fusion_proj(concat_feat)
        elif self.fusion_method == 'add':
            fused_feat = cnn_feat_proj + spec_feat

        enhanced_feat = self.enhancement(fused_feat)

        if self.pos_embedding_enable:
            if num_blocks <= self.pos_embedding.shape[1]:
                pos_embed = self.pos_embedding[:, :num_blocks, :]
                enhanced_feat += pos_embed

        return enhanced_feat





class HybridSensor(nn.Module):
    def __init__(self, num_classes=2, base_model='resnext', fusion_dim=512,
                 transformer_depth=3, transformer_dim=512, fusion_method='concat', pos_embedding_enable=True):
        super().__init__()

        self.fusion_dim = fusion_dim
        self.transformer_dim = transformer_dim
        self.base_model = base_model
        self.backbone = models.resnext101_32x8d(weights=models.ResNeXt101_32X8D_Weights.IMAGENET1K_V1)
        self.cnn_features_dim = self.backbone.fc.in_features
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
      
        self.input_size = 224

        self.feature_fusion = FeatureFusionModule(
            cnn_features_dim=self.cnn_features_dim,
            spec_channels=3,
            fusion_dim=fusion_dim,
            fusion_method=fusion_method,
            pos_embedding_enable=pos_embedding_enable
        )


        self.dim_adapter = nn.Identity() if fusion_dim == transformer_dim else nn.Linear(fusion_dim, transformer_dim)

        encoder_layer = TransformerEncoderLayer(
            d_model=transformer_dim, nhead=4, dim_feedforward=transformer_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=transformer_depth)

        self.cls_head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.ReLU(),
            nn.Linear(transformer_dim, num_classes)
        )

        
    def forward(self, x, mask, verbose=False):
        B, num_windows, C, H, W = x.shape

        x_flat = x.view(B * num_windows, C, H, W)
        x_resized = F.interpolate(x_flat, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)

        if self.base_model == 'convnextv2_tiny':
            cnn_features = self._process_cnn_features(self.backbone, x_resized)
        else:
            cnn_features = self.backbone(x_resized)
        cnn_features = cnn_features.view(B, num_windows, -1) 
        
        fused_features = self.feature_fusion(cnn_features, x)
        
        fused_features = self.dim_adapter(fused_features)
        transformer_out = self.transformer(fused_features, src_key_padding_mask=mask)
        pooled = transformer_out.mean(dim=1)
        output = self.cls_head(pooled)
        if verbose:
            return output, transformer_out
        return output
    
    def _process_cnn_features(self, model, x):
        features = model.forward_features(x)
        tokens = features.mean(dim=(-2, -1))
        return tokens







class HybridAudio(nn.Module):

    def __init__(self, num_classes=2, base_model='EfficientNet-B0', fusion_dim=512,
                 block_height=256, block_width=256, overlap_ratio=0.5,
                 transformer_depth=3, transformer_dim=512, fusion_method='concat'):
        super().__init__()

        self.block_size = (block_height, block_width)
        self.overlap_ratio = overlap_ratio
        self.fusion_dim = fusion_dim
        self.transformer_dim = transformer_dim

        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.cnn_features_dim = self.backbone.classifier[1].in_features
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        self.input_size = 224  

        self.feature_fusion = FeatureFusionModule(
            cnn_features_dim=self.cnn_features_dim,
            block_size=self.block_size,  
            spec_channels=1,
            fusion_dim=fusion_dim,
            fusion_method=fusion_method
        )

        self.dim_adapter = nn.Identity() if fusion_dim == transformer_dim else nn.Linear(fusion_dim, transformer_dim)

        encoder_layer = TransformerEncoderLayer(
            d_model=transformer_dim, nhead=4, dim_feedforward=transformer_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=transformer_depth)

        self.cls_head = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.ReLU(),
            nn.Linear(transformer_dim, num_classes)
        )

    def _extract_blocks(self, x):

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
                block = x[:, :, h_start:h_start + self.block_size[0], w_start:w_start + self.block_size[1]]

                if block.shape[2] < self.block_size[0] or block.shape[3] < self.block_size[1]:
                    pad_h = self.block_size[0] - block.shape[2]
                    pad_w = self.block_size[1] - block.shape[3]
                    block = F.pad(block, (0, pad_w, 0, pad_h), mode='constant', value=x.min().item())

                blocks.append(block)
                positions.append((i, j))

        blocks = torch.stack(blocks, dim=1)
        return blocks, positions


    def forward(self, x, verbose=False, cnnfeatures=False):
        B, C, H, W = x.shape

        blocks, positions = self._extract_blocks(x) 
        num_blocks = blocks.shape[1]

        blocks_flat = blocks.view(B * num_blocks, C, self.block_size[0], self.block_size[1])
        blocks_resized = F.interpolate(blocks_flat, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        blocks_3ch = blocks_resized.repeat(1, 3, 1, 1) 

        cnn_features = self.backbone(blocks_3ch)
        cnn_features = cnn_features.view(B, num_blocks, -1)
        
        fused_features = self.feature_fusion(cnn_features, blocks) 

        fused_features = self.dim_adapter(fused_features)
        transformer_out = self.transformer(fused_features)
        pooled = transformer_out.mean(dim=1)
        output = self.cls_head(pooled)

        if verbose:
            return output, transformer_out
        elif cnnfeatures:
            return output, transformer_out, cnn_features
        return output


class ModelConfig:
    def __init__(self):
        self.hidden_size = 512
        self.drop_path_rate = 0.1
        self.transformer = {
            "num_heads": 8,
            "dropout_rate": 0.1,
            "attention_dropout_rate": 0.1,
            "mlp_dim": 512 * 4
        }



def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}


class Mlp(nn.Module):
    def __init__(self, config):
        super(Mlp, self).__init__()
        self.fc1 = Linear(config.hidden_size, config.transformer["mlp_dim"])
        self.fc2 = Linear(config.transformer["mlp_dim"], config.hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = Dropout(config.transformer["dropout_rate"])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class Attention(nn.Module):

    def __init__(self, config, vis, mm=True):
        super(Attention, self).__init__()
        self.vis = vis
        self.num_attention_heads = config.transformer["num_heads"]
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

            self.attn_dropout_text = Dropout(config.transformer["attention_dropout_rate"])
            self.attn_dropout_it = Dropout(config.transformer["attention_dropout_rate"]) 
            self.attn_dropout_ti = Dropout(config.transformer["attention_dropout_rate"]) 
            self.proj_dropout_text = Dropout(config.transformer["attention_dropout_rate"])  

        self.out = Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = Dropout(config.transformer["attention_dropout_rate"])  
        self.proj_dropout = Dropout(config.transformer["attention_dropout_rate"])

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size) 
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3) 
    
    def process_mask(self, mask, dtype):
        if mask is None:
            return None
        
        if mask.dim() == 2:
            extended_mask = mask[:, None, None, :]
            extended_mask = extended_mask.to(dtype=dtype) * -1e9
            return extended_mask

        return mask

    def forward(self, hidden_states, text=None, attention_mask=None, text_attention_mask=None):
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
            query_layer_img = query_layer
            key_layer_img = key_layer
            value_layer_img = value_layer

            query_layer_text = self.transpose_for_scores(text_q)
            key_layer_text = self.transpose_for_scores(text_k)
            value_layer_text = self.transpose_for_scores(text_v)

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

        else:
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

            context_layer_img = torch.matmul(attention_probs_img, value_layer_img)
            context_layer_img = context_layer_img.permute(0, 2, 1, 3).contiguous()

            context_layer_text = torch.matmul(attention_probs_text, value_layer_text)
            context_layer_text = context_layer_text.permute(0, 2, 1, 3).contiguous()

            context_layer_it = torch.matmul(attention_probs_it, value_layer_text)
            context_layer_it = context_layer_it.permute(0, 2, 1, 3).contiguous()

            context_layer_ti = torch.matmul(attention_probs_ti, value_layer_img)
            context_layer_ti = context_layer_ti.permute(0, 2, 1, 3).contiguous() 

            new_context_layer_shape = context_layer_img.size()[:-2] + (self.all_head_size,)
            context_layer_img = context_layer_img.view(*new_context_layer_shape) 
            new_context_layer_shape = context_layer_text.size()[:-2] + (self.all_head_size,)
            context_layer_text = context_layer_text.view(*new_context_layer_shape)
            new_context_layer_shape = context_layer_it.size()[:-2] + (self.all_head_size,)
            context_layer_it = context_layer_it.view(*new_context_layer_shape) 
            new_context_layer_shape = context_layer_ti.size()[:-2] + (self.all_head_size,)
            context_layer_ti = context_layer_ti.view(*new_context_layer_shape)  

            attention_output_img = self.out((context_layer_img + context_layer_it) / 2) 

            attention_output_text = self.out_text((context_layer_text + context_layer_ti) / 2)  

            attention_output_img = self.proj_dropout(attention_output_img)
            attention_output_text = self.proj_dropout_text(attention_output_text)

            return attention_output_img, attention_output_text, weights

class BidirectionalAttentionBlock(nn.Module):
    def __init__(self, config, vis, mm=False):
        super(BidirectionalAttentionBlock, self).__init__()
        self.hidden_size = config.hidden_size
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.drop_path = DropPath(config.drop_path_rate) if config.drop_path_rate > 0. else nn.Identity()
        if mm:
            self.att_norm_text = LayerNorm(config.hidden_size, eps=1e-6)
            self.ffn_norm_text = LayerNorm(config.hidden_size, eps=1e-6)
            self.ffn_text = Mlp(config)
            self.drop_path_text = DropPath(config.drop_path_rate) if config.drop_path_rate > 0. else nn.Identity()

        self.ffn = Mlp(config)
        self.attn = Attention(config, vis, mm)

    def forward(self, x_audio, x_gait=None, audio_mask=None, gait_mask=None):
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
        else:
            h = x_audio
            h_gait = x_gait
            x_audio = self.attention_norm(x_audio)
            x_gait = self.att_norm_text(x_gait)
            x_audio, x_gait, weights = self.attn(hidden_states=x_audio, text=x_gait, attention_mask=audio_mask, text_attention_mask=gait_mask)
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



class MAGIC_PD(nn.Module):

    def __init__(self, num_classes=2,
                 fusion_dim=512, fusion_transformer_depth=1,
                 final_transformer_depth=2, num_heads=8, modality_dropout_rate=0.2,
                 modality_embedding_enable=False
                 ):
        super().__init__()

        self.modality_dropout_rate = modality_dropout_rate
        
        self.audio_model = HybridAudio(num_classes=2, base_model='EfficientNet-B0', block_height=256, block_width=256, overlap_ratio=0.5)
        self.sensor_model = HybridSensor(num_classes=2, base_model='resnext', pos_embedding_enable=True)

        audio_feature_dim = self.audio_model.transformer_dim
        sensor_feature_dim = self.sensor_model.transformer_dim

        print("Replacing single-modal classification heads with nn.Identity().")
        self.audio_model.cls_head = nn.Identity()
        self.sensor_model.cls_head = nn.Identity()

        self.audio_modality_embedding = nn.Parameter(torch.randn(1, 1, audio_feature_dim))
        self.gait_modality_embedding = nn.Parameter(torch.randn(1, 1, sensor_feature_dim))

        max_audio_blocks = 500
        max_gait_blocks = 500
        self.pos_embedding_audio = nn.Parameter(torch.randn(1, max_audio_blocks, audio_feature_dim))
        self.pos_embedding_gait = nn.Parameter(torch.randn(1, max_gait_blocks, sensor_feature_dim))
        self.modality_embedding_enable = modality_embedding_enable
        
        config = ModelConfig()
        self.bidirectional_fusion_layers = nn.ModuleList([
            BidirectionalAttentionBlock(config=config, vis=False, mm=True)
            for _ in range(fusion_transformer_depth)
        ])

        final_encoder_layer = TransformerEncoderLayer(
            d_model=fusion_dim, nhead=num_heads, dim_feedforward=fusion_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.final_transformer = TransformerEncoder(final_encoder_layer, num_layers=final_transformer_depth)
        self.final_norm = nn.LayerNorm(fusion_dim)

        self.cls_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim // 2, num_classes)
        )
        

    def forward(self, audio_x, sensor_x, gait_mask=None, verbose=False):
        _, audio_tokens = self.audio_model(audio_x, verbose=True)
        _, gait_tokens = self.sensor_model(sensor_x, gait_mask, verbose=True)

        if self.modality_embedding_enable:
            audio_tokens = audio_tokens + self.audio_modality_embedding
            gait_tokens = gait_tokens + self.gait_modality_embedding
        audio_tokens = audio_tokens + self.pos_embedding_audio[:, :audio_tokens.shape[1], :]
        gait_tokens = gait_tokens + self.pos_embedding_gait[:, :gait_tokens.shape[1], :]

        audio_mask = torch.zeros(audio_tokens.size(0), audio_tokens.size(1), device=audio_tokens.device)

        if self.training and self.modality_dropout_rate > 0:
            rand_val = torch.rand(1, device=audio_x.device).item()
            threshold = self.modality_dropout_rate / 2
            if rand_val < threshold:
                audio_tokens = torch.zeros_like(audio_tokens)
            elif rand_val < self.modality_dropout_rate:
                gait_tokens = torch.zeros_like(gait_tokens)

        fused_audio = audio_tokens
        fused_gait = gait_tokens
        for layer in self.bidirectional_fusion_layers:
            fused_audio, fused_gait, _ = layer(fused_audio, fused_gait, audio_mask=audio_mask, gait_mask=gait_mask)

        combined_tokens = torch.cat([fused_audio, fused_gait], dim=1) 

        combined_mask = None
        if audio_mask is not None and gait_mask is not None:
            combined_mask = torch.cat([audio_mask, gait_mask], dim=1)
            combined_mask = combined_mask.to(dtype=torch.bool)

        final_features = self.final_transformer(combined_tokens, src_key_padding_mask=combined_mask)
        
        if combined_mask is not None:
            input_mask_expanded = (~combined_mask).unsqueeze(-1).type_as(final_features)
            sum_features = (final_features * input_mask_expanded).sum(dim=1)
            sum_mask = input_mask_expanded.sum(dim=1)
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            pooled_features = sum_features / sum_mask
        else:
            pooled_features = final_features.mean(dim=1)
        pooled_features = self.final_norm(pooled_features)
        output = self.cls_head(pooled_features)
        
        if verbose:
            return output, pooled_features
        return output