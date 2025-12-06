"""
SSL-Only Model
체크포인트의 SSL 부분만 사용 (나머지는 간단한 classifier)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class SSLOnlyModel(nn.Module):
    """
    SSL frontend + Simple backend
    체크포인트의 ssl_model.* 키만 로드
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        # SSL frontend placeholder (체크포인트에서 로드)
        self.ssl_model = self._create_ssl_structure()
        
        # Simple backend (새로 학습)
        self.backend = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )
        
        logger.info(f"SSL-Only Model initialized on {device}")
    
    def _create_ssl_structure(self):
        """
        Fairseq Wav2Vec2 structure
        키: ssl_model.model.*
        """
        class SSLFrontend(nn.Module):
            def __init__(self):
                super().__init__()
                # Model wrapper
                self.model = FairseqWav2Vec2()
            
            def forward(self, x):
                return self.model(x)
        
        class FairseqWav2Vec2(nn.Module):
            def __init__(self):
                super().__init__()
                # Mask embedding
                self.mask_emb = nn.Parameter(torch.randn(1024))
                
                # Feature extractor (CNN)
                self.feature_extractor = self._create_cnn()
                
                # Feature projection
                self.feature_projection = nn.Sequential(
                    nn.Linear(512, 1024),
                    nn.Dropout(0.0),
                )
                
                # Transformer encoder
                self.encoder = TransformerEncoder()
            
            def _create_cnn(self):
                """7-layer CNN feature extractor"""
                class ConvLayer(nn.Module):
                    def __init__(self, in_c, out_c, kernel, stride):
                        super().__init__()
                        # 체크포인트 키 구조에 맞춤
                        # conv_layers.i.0 = Conv1d
                        # conv_layers.i.2.1 = LayerNorm
                        self.conv = nn.Conv1d(in_c, out_c, kernel, stride)
                        self.norm = nn.LayerNorm(out_c)
                        self.act = nn.GELU()
                    
                    def forward(self, x):
                        x = self.conv(x)  # (B, C, T)
                        # LayerNorm expects (B, T, C)
                        x = x.transpose(1, 2)
                        x = self.norm(x)
                        x = x.transpose(1, 2)
                        x = self.act(x)
                        return x
                
                class ConvLayers(nn.Module):
                    def __init__(self):
                        super().__init__()
                        # 체크포인트 구조: conv_layers[0-6]
                        config = [
                            (1, 512, 10, 5),     # 0
                            (512, 512, 3, 2),    # 1
                            (512, 512, 3, 2),    # 2
                            (512, 512, 3, 2),    # 3
                            (512, 512, 3, 2),    # 4
                            (512, 512, 2, 2),    # 5
                            (512, 512, 2, 2),    # 6
                        ]
                        
                        # ModuleList with each layer as a Sequential
                        self.conv_layers = nn.ModuleList()
                        for in_c, out_c, k, s in config:
                            # 체크포인트: conv_layers.i.0.weight/bias
                            #              conv_layers.i.2.1.weight/bias (LayerNorm)
                            layer = nn.Sequential(
                                nn.Conv1d(in_c, out_c, k, s),  # .0
                                nn.Identity(),  # .1 (placeholder)
                                nn.Sequential(  # .2
                                    nn.Identity(),  # .2.0 (placeholder)
                                    nn.LayerNorm(out_c),  # .2.1
                                ),
                                nn.GELU(),  # .3
                            )
                            self.conv_layers.append(layer)
                    
                    def forward(self, x):
                        # x: (B, 1, T)
                        for conv_layer in self.conv_layers:
                            x = conv_layer[0](x)  # Conv
                            # LayerNorm
                            x_t = x.transpose(1, 2)
                            x_t = conv_layer[2][1](x_t)
                            x = x_t.transpose(1, 2)
                            x = conv_layer[3](x)  # GELU
                        return x
                
                return ConvLayers()
            
            def forward(self, x):
                # x: (B, T)
                x = x.unsqueeze(1)  # (B, 1, T)
                
                # CNN feature extraction
                x = self.feature_extractor(x)  # (B, 512, T')
                
                x = x.transpose(1, 2)  # (B, T', 512)
                
                # Feature projection
                x = self.feature_projection(x)  # (B, T', 1024)
                
                # Transformer encoder
                x = self.encoder(x)  # (B, T', 1024)
                
                return x
        
        return SSLFrontend()
    
    def forward(self, x):
        """
        Args:
            x: (batch, 1, time) - raw audio
        Returns:
            logits: (batch, 2)
        """
        # SSL features
        x_inp = x.squeeze(1)  # (batch, time)
        features = self.ssl_model(x_inp)  # (batch, time', 1024)
        
        # Global average pooling
        features = features.mean(dim=1)  # (batch, 1024)
        
        # Backend classification
        logits = self.backend(features)  # (batch, 2)
        
        return logits


class TransformerEncoder(nn.Module):
    """Fairseq-style Transformer Encoder"""
    def __init__(self, d_model=1024, nhead=16, num_layers=24):
        super().__init__()
        
        # Positional convolution
        # 체크포인트: encoder.pos_conv.0.*
        self.pos_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=128, padding=64, groups=16),
        )
        
        # Transformer layers
        # 체크포인트: encoder.layers.i.*
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        # 체크포인트: encoder.layer_norm.*
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: (B, T, 1024)
        
        # Positional encoding
        x_conv = x.transpose(1, 2)  # (B, 1024, T)
        x_conv = self.pos_conv[0](x_conv)
        x_conv = x_conv.transpose(1, 2)  # (B, T, 1024)
        x = x + x_conv
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Final layer norm
        x = self.layer_norm(x)
        
        return x


class TransformerEncoderLayer(nn.Module):
    """Single Transformer Encoder Layer (Fairseq style)"""
    def __init__(self, d_model=1024, nhead=16, dim_feedforward=4096):
        super().__init__()
        
        # Multi-head self-attention
        # 체크포인트: layers.i.self_attn.*
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        
        # Layer norm after attention
        # 체크포인트: layers.i.self_attn_layer_norm.*
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        
        # Feed-forward network
        # 체크포인트: layers.i.fc1.*, layers.i.fc2.*
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        
        # Final layer norm
        # 체크포인트: layers.i.final_layer_norm.*
        self.final_layer_norm = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # Self-attention block
        residual = x
        x, _ = self.self_attn(x, x, x)
        x = self.dropout(x)
        x = residual + x
        x = self.self_attn_layer_norm(x)
        
        # Feed-forward block
        residual = x
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = residual + x
        x = self.final_layer_norm(x)
        
        return x

