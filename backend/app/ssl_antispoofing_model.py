"""
SSL Anti-Spoofing Model (Original from TakHemlata/SSL_Anti-spoofing)
GitHub 원본 코드를 최대한 그대로 사용
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class Model(nn.Module):
    """
    Original SSL Anti-Spoofing Model
    Based on: https://github.com/TakHemlata/SSL_Anti-spoofing
    
    Architecture:
    - SSL Frontend: Pre-trained Wav2Vec 2.0 / HuBERT / WavLM (frozen or fine-tuned)
    - Backend: Attention pooling + Fully connected layers
    """
    def __init__(self, device='cpu', ssl_model_type='wav2vec2', ssl_out_dim=1024):
        super().__init__()
        self.device = device
        self.ssl_model_type = ssl_model_type
        self.ssl_out_dim = ssl_out_dim
        
        # SSL Frontend
        # 원본에서는 transformers 라이브러리 사용
        self.ssl_model = None
        self._load_ssl_model()
        
        # Attention-based pooling
        self.attention = nn.Sequential(
            nn.Linear(ssl_out_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Backend classifier
        self.classifier = nn.Sequential(
            nn.Linear(ssl_out_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 2)
        )
        
        logger.info(f"SSL Anti-Spoofing Model initialized (SSL: {ssl_model_type}, device: {device})")
    
    def _load_ssl_model(self):
        """Load pre-trained SSL model from transformers"""
        try:
            from transformers import Wav2Vec2Model
            from transformers import AutoModel
            
            # 원본 GitHub에서는 facebook/wav2vec2-xls-r-300m 사용
            logger.info(f"Loading SSL frontend: {self.ssl_model_type}")
            
            # SSL 모델을 직접 생성하지 않고 placeholder로 두기
            # 체크포인트에서 가중치를 로드할 것이므로
            self.ssl_model = SSLFrontendPlaceholder(self.ssl_out_dim)
            
            logger.info("✅ SSL frontend placeholder created")
            
        except ImportError as e:
            logger.error(f"Failed to import transformers: {e}")
            # Fallback: simple CNN
            self.ssl_model = SimpleCNN(self.ssl_out_dim)
            logger.warning("Using simple CNN as fallback")
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: (batch, 1, time) or (batch, time) - raw audio waveform
        
        Returns:
            logits: (batch, 2) - [bonafide, spoof]
        """
        # Handle input shape
        if len(x.shape) == 3:
            x = x.squeeze(1)  # (batch, time)
        
        # SSL feature extraction
        # 원본에서는 ssl_model이 (batch, time) -> (batch, seq_len, hidden_dim)
        ssl_features = self.ssl_model(x)  # (batch, seq_len, ssl_out_dim)
        
        # Attention-based pooling
        # 원본 GitHub 코드와 동일한 방식
        attn_weights = self.attention(ssl_features)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        pooled_output = torch.sum(ssl_features * attn_weights, dim=1)  # (batch, ssl_out_dim)
        
        # Classification
        logits = self.classifier(pooled_output)  # (batch, 2)
        
        return logits


class SSLFrontendPlaceholder(nn.Module):
    """
    SSL Frontend Placeholder
    체크포인트의 ssl_model.* 키를 받을 수 있는 구조
    """
    def __init__(self, output_dim=1024):
        super().__init__()
        
        # 체크포인트 구조: ssl_model.model.*
        # 이것은 fairseq의 Wav2Vec2 구조입니다
        self.model = FairseqWav2Vec2Wrapper(output_dim)
    
    def forward(self, x):
        # x: (batch, time)
        return self.model(x)  # (batch, seq_len, output_dim)


class FairseqWav2Vec2Wrapper(nn.Module):
    """
    Fairseq Wav2Vec2 구조 wrapper
    체크포인트의 ssl_model.model.* 키와 매칭
    """
    def __init__(self, output_dim=1024):
        super().__init__()
        self.output_dim = output_dim
        
        # Feature extractor (CNN)
        self.feature_extractor = nn.ModuleList([
            self._make_conv_layer(1, 512, 10, 5),      # conv_layers.0
            self._make_conv_layer(512, 512, 3, 2),     # conv_layers.1
            self._make_conv_layer(512, 512, 3, 2),     # conv_layers.2
            self._make_conv_layer(512, 512, 3, 2),     # conv_layers.3
            self._make_conv_layer(512, 512, 3, 2),     # conv_layers.4
            self._make_conv_layer(512, 512, 2, 2),     # conv_layers.5
            self._make_conv_layer(512, 512, 2, 2),     # conv_layers.6
        ])
        
        # Feature projection
        self.feature_projection = nn.Linear(512, output_dim)
        
        # Encoder (Transformer)
        self.encoder = TransformerEncoderWrapper(output_dim)
        
        # Mask embedding
        self.mask_emb = nn.Parameter(torch.randn(output_dim))
    
    def _make_conv_layer(self, in_c, out_c, kernel, stride):
        """Create a conv layer matching fairseq structure"""
        return nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel, stride),
            nn.Dropout(0.0),
            nn.Sequential(
                nn.Identity(),
                nn.LayerNorm(out_c),
            ),
            nn.GELU(),
        )
    
    def forward(self, x):
        # x: (batch, time)
        x = x.unsqueeze(1)  # (batch, 1, time)
        
        # Feature extraction
        for conv_layer in self.feature_extractor:
            x = conv_layer[0](x)  # Conv
            # LayerNorm
            x_t = x.transpose(1, 2)
            x_t = conv_layer[2][1](x_t)
            x = x_t.transpose(1, 2)
            x = conv_layer[3](x)  # GELU
        
        # x: (batch, 512, time')
        x = x.transpose(1, 2)  # (batch, time', 512)
        
        # Feature projection
        x = self.feature_projection(x)  # (batch, time', output_dim)
        
        # Encoder
        x = self.encoder(x)  # (batch, time', output_dim)
        
        return x


class TransformerEncoderWrapper(nn.Module):
    """Transformer Encoder (Fairseq style)"""
    def __init__(self, d_model=1024, nhead=16, num_layers=24, dim_feedforward=4096):
        super().__init__()
        
        # Positional convolution
        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=128, padding=64, groups=16)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayerFairseq(d_model, nhead, dim_feedforward)
            for _ in range(num_layers)
        ])
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        
        # Positional encoding
        x_pos = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x_pos = self.pos_conv(x_pos)
        x_pos = x_pos.transpose(1, 2)  # (batch, seq_len, d_model)
        x = x + x_pos
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Final layer norm
        x = self.layer_norm(x)
        
        return x


class TransformerEncoderLayerFairseq(nn.Module):
    """Fairseq-style Transformer Encoder Layer"""
    def __init__(self, d_model=1024, nhead=16, dim_feedforward=4096, dropout=0.1):
        super().__init__()
        
        # Self attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        
        # Feed forward
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.final_layer_norm = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # Self attention
        residual = x
        x, _ = self.self_attn(x, x, x)
        x = self.dropout(x)
        x = residual + x
        x = self.self_attn_layer_norm(x)
        
        # Feed forward
        residual = x
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = residual + x
        x = self.final_layer_norm(x)
        
        return x


class SimpleCNN(nn.Module):
    """Simple CNN fallback"""
    def __init__(self, output_dim=1024):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, 10, 5),
            nn.ReLU(),
            nn.Conv1d(64, 128, 3, 2),
            nn.ReLU(),
            nn.Conv1d(128, 256, 3, 2),
            nn.ReLU(),
            nn.Conv1d(256, output_dim, 3, 2),
            nn.ReLU(),
        )
    
    def forward(self, x):
        # x: (batch, time)
        x = x.unsqueeze(1)  # (batch, 1, time)
        x = self.cnn(x)  # (batch, output_dim, time')
        return x.transpose(1, 2)  # (batch, time', output_dim)

