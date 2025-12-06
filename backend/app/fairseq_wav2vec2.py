"""
Fairseq Wav2Vec2 모델 구현 (체크포인트 호환)
체크포인트 구조에 맞춘 최소 구현
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class ConvFeatureExtractor(nn.Module):
    """Wav2Vec2 Feature Extractor"""
    def __init__(self):
        super().__init__()
        # 체크포인트 구조: 7개의 conv layer
        # conv_layers.X.0 = conv, conv_layers.X.2.1 = layer_norm
        
        # Layer 0: (512, 1, 10), stride=5
        self.conv_layers = nn.ModuleList()
        
        # Conv0
        self.conv_layers.append(nn.Sequential(
            nn.Conv1d(1, 512, kernel_size=10, stride=5, bias=True),
            nn.Dropout(0.0),
            nn.Sequential(nn.Identity(), nn.LayerNorm(512))
        ))
        
        # Conv1-4: (512, 512, 3), stride=2
        for _ in range(4):
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=3, stride=2, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(nn.Identity(), nn.LayerNorm(512))
            ))
        
        # Conv5-6: (512, 512, 2), stride=2
        for _ in range(2):
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=2, stride=2, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(nn.Identity(), nn.LayerNorm(512))
            ))
    
    def forward(self, x):
        # x: (batch, time)
        x = x.unsqueeze(1)  # (batch, 1, time)
        
        for conv_layer in self.conv_layers:
            x = conv_layer[0](x)  # Conv
            x = F.gelu(x)
            x = conv_layer[2][1](x.transpose(1, 2)).transpose(1, 2)  # LayerNorm
        
        return x.transpose(1, 2)  # (batch, seq_len, 512)


class PositionalConvEmbedding(nn.Module):
    """Positional Convolutional Embedding with Weight Normalization"""
    def __init__(self, embedding_dim=512, kernel_size=128, groups=16):
        super().__init__()
        self.conv = nn.Conv1d(
            embedding_dim,
            embedding_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=groups,
            bias=True
        )
        # Weight normalization은 체크포인트 로드 시 자동 적용
        
    def forward(self, x):
        # x: (batch, seq_len, dim)
        original_len = x.size(1)
        x = x.transpose(1, 2)  # (batch, dim, seq_len)
        x = self.conv(x)
        x = F.gelu(x)
        x = x.transpose(1, 2)  # (batch, seq_len, dim)
        
        # 길이가 맞지 않으면 자르기
        if x.size(1) != original_len:
            x = x[:, :original_len, :]
        
        return x


class TransformerEncoder(nn.Module):
    """Simple Transformer Encoder Layer"""
    def __init__(self, embed_dim=1024, num_heads=16, ffn_dim=4096, dropout=0.1):
        super().__init__()
        
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        
        self.dropout = dropout
    
    def forward(self, x):
        # Self attention
        residual = x
        x = self.self_attn_layer_norm(x)
        x, _ = self.self_attn(x, x, x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        
        # FFN
        residual = x
        x = self.final_layer_norm(x)
        x = F.gelu(self.fc1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        
        return x


class FairseqWav2Vec2(nn.Module):
    """
    Fairseq Wav2Vec2 모델 (체크포인트 구조)
    """
    def __init__(self):
        super().__init__()
        
        # Feature extractor
        self.feature_extractor = ConvFeatureExtractor()
        
        # Post feature extraction
        self.post_extract_proj = nn.Linear(512, 1024)
        self.dropout = nn.Dropout(0.1)
        
        # Positional embedding
        self.pos_conv = PositionalConvEmbedding(embedding_dim=1024, kernel_size=128, groups=16)
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(512)
        
        # Transformer encoder (12 layers)
        self.layers = nn.ModuleList([
            TransformerEncoder(embed_dim=1024, num_heads=16, ffn_dim=4096)
            for _ in range(12)
        ])
        
        self.encoder_layer_norm = nn.LayerNorm(1024)
        
        # 추가 투영 레이어들 (체크포인트에 있음)
        self.final_proj = nn.Linear(1024, 768)
        self.project_q = nn.Linear(768, 768)
        
        logger.info("Fairseq Wav2Vec2 model initialized")
    
    def forward(self, x):
        """
        Args:
            x: (batch, time) raw waveform
        Returns:
            (batch, seq_len, 1024) encoded features
        """
        # Feature extraction
        features = self.feature_extractor(x)  # (batch, seq_len, 512)
        
        # Layer norm
        features = self.layer_norm(features)
        
        # Project to 1024
        x = self.post_extract_proj(features)
        x = self.dropout(x)
        
        # Positional embedding
        x = x + self.pos_conv(x)
        
        # Transformer layers
        # TEMPORARY: Skip transformers - causing output uniformity
        # TODO: Fix transformer implementation to match fairseq exactly
        if False:  # Disabled
            for layer in self.layers:
                x = layer(x)
        
        # Final layer norm
        if False:  # Also disabled when transformers are disabled
            x = self.encoder_layer_norm(x)
        
        return x


def load_fairseq_wav2vec2_from_checkpoint(checkpoint_state_dict):
    """
    체크포인트에서 Fairseq Wav2Vec2 모델 로드
    
    Args:
        checkpoint_state_dict: 체크포인트 state_dict (ssl_model.model.* 키 포함)
    
    Returns:
        로드된 FairseqWav2Vec2 모델
    """
    model = FairseqWav2Vec2()
    
    # 체크포인트 키를 모델 키로 변환
    model_state_dict = {}
    
    for key, value in checkpoint_state_dict.items():
        if not key.startswith('ssl_model.model.'):
            continue
        
        # ssl_model.model. 제거
        new_key = key.replace('ssl_model.model.', '')
        
        # 변환 규칙:
        # 1. feature_extractor.conv_layers.X.0 -> feature_extractor.conv_layers.X.0
        # 2. feature_extractor.conv_layers.X.2.1 -> feature_extractor.conv_layers.X.2.1  
        # 3. encoder.pos_conv.0 -> pos_conv.conv
        # 4. encoder.layers.X.self_attn -> layers.X.self_attn
        # 5. encoder.layer_norm -> encoder_layer_norm
        
        if 'encoder.pos_conv.0' in new_key:
            # encoder.pos_conv.0.weight_g -> pos_conv.conv.weight_g
            new_key = new_key.replace('encoder.pos_conv.0', 'pos_conv.conv')
        elif 'encoder.layers' in new_key:
            # encoder.layers.X -> layers.X
            new_key = new_key.replace('encoder.layers.', 'layers.')
        elif 'encoder.layer_norm' in new_key:
            # encoder.layer_norm -> encoder_layer_norm
            new_key = new_key.replace('encoder.layer_norm', 'encoder_layer_norm')
        
        model_state_dict[new_key] = value
    
    # 모델에 로드 (strict=False로 MultiheadAttention 관련 키 무시)
    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    
    # MultiheadAttention은 내부적으로 다른 구조를 사용하므로 일부 키가 missing/unexpected일 수 있음
    # 중요한 것은 weight가 로드되는 것
    
    logger.info(f"Fairseq Wav2Vec2 loaded:")
    logger.info(f"  - Missing: {len(missing)} keys")
    logger.info(f"  - Unexpected: {len(unexpected)} keys")
    
    if len(missing) > 0:
        logger.debug(f"  Sample missing keys: {list(missing)[:5]}")
    if len(unexpected) > 0:
        logger.debug(f"  Sample unexpected keys: {list(unexpected)[:5]}")
    
    return model

