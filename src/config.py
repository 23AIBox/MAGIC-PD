from dataclasses import dataclass
from typing import Tuple


@dataclass
class MAGICPDConfig:


    num_classes: int = 2


    hidden_size: int = 512
    fusion_dim: int = 512
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout_rate: float = 0.1
    attention_dropout_rate: float = 0.1
    drop_path_rate: float = 0.1


    fusion_transformer_depth: int = 1     
    final_transformer_depth: int = 2      
    modality_dropout_rate: float = 0.2
    modality_embedding_enable: bool = False
    pos_embedding_enable: bool = True
    cross_modal_alpha: float = 1.0        


    voice_block_size: Tuple[int, int] = (256, 256)
    voice_overlap_ratio: float = 0.5
    gait_win_length: int = 224
    gait_overlap: float = 0.75
    input_size: int = 224
    max_voice_blocks: int = 500
    max_gait_blocks: int = 500
    voice_pos_encoding: str = "none"
    gait_pos_encoding: str = "none"
    voice_backbone: str = "EfficientNet-B0"
    gait_backbone: str = "resnext"


    @property
    def mlp_dim(self) -> int:
        return self.hidden_size * self.mlp_ratio
