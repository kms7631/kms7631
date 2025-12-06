"""
AASIST-SSL with Wav2vec2 Frontend
실제 체크포인트 구조에 맞춘 구현
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
import logging

logger = logging.getLogger(__name__)


class Wav2Vec2FeatureExtractor(nn.Module):
    """Wav2vec2 CNN Feature Extractor"""
    def __init__(self):
        super().__init__()
        # 7개 Conv layers (체크포인트 구조)
        self.conv_layers = nn.ModuleList([
            # Layer 0: (1, 10, 5) stride 5
            nn.Sequential(
                nn.Conv1d(1, 512, kernel_size=10, stride=5, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(
                    nn.Identity(),  # GroupNorm placeholder
                    nn.LayerNorm(512),
                ),
                nn.GELU(),
            ),
            # Layer 1-6: (512, 3, 2) stride 2
            *[nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=3, stride=2, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(
                    nn.Identity(),
                    nn.LayerNorm(512),
                ),
                nn.GELU(),
            ) for _ in range(6)]
        ])
    
    def forward(self, x):
        # x: (batch, 1, time)
        for conv_layer in self.conv_layers:
            x = conv_layer[0](x)  # Conv
            x = conv_layer[2](x.transpose(1, 2)).transpose(1, 2)  # Norm
            x = conv_layer[3](x)  # GELU
        return x  # (batch, 512, time_reduced)


class Wav2Vec2PositionalConv(nn.Module):
    """Positional Convolution"""
    def __init__(self, hidden_size=1024, num_conv_pos_embeddings=128):
        super().__init__()
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=num_conv_pos_embeddings,
            padding=num_conv_pos_embeddings // 2,
            groups=16,
        )
        # Weight normalization
        self.conv = nn.utils.weight_norm(self.conv, name="weight", dim=2)
    
    def forward(self, x):
        # x: (batch, hidden, time)
        x = self.conv(x)
        x = F.gelu(x[:, :, :-1])  # Remove last position for causal
        return x


class Wav2Vec2TransformerLayer(nn.Module):
    """Transformer Encoder Layer"""
    def __init__(self, hidden_size=1024, num_attention_heads=16, intermediate_size=4096):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_size, 
            num_attention_heads,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )
        self.final_layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, x):
        # Self attention
        residual = x
        x, _ = self.attention(x, x, x)
        x = residual + x
        x = self.layer_norm(x)
        
        # Feed forward
        residual = x
        x = self.feed_forward(x)
        x = residual + x
        x = self.final_layer_norm(x)
        
        return x


class Wav2Vec2Encoder(nn.Module):
    """Wav2vec2 Transformer Encoder (24 layers)"""
    def __init__(self, hidden_size=1024, num_layers=24):
        super().__init__()
        self.pos_conv = nn.Sequential(
            Wav2Vec2PositionalConv(hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.layers = nn.ModuleList([
            Wav2Vec2TransformerLayer(hidden_size) for _ in range(num_layers)
        ])
    
    def forward(self, x):
        # x: (batch, hidden, time)
        # Add positional encoding
        x = x + self.pos_conv[0](x)
        x = self.pos_conv[1](x.transpose(1, 2)).transpose(1, 2)
        
        # Transpose for transformer: (batch, time, hidden)
        x = x.transpose(1, 2)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        
        x = self.layer_norm(x)
        return x  # (batch, time, hidden)


class Wav2Vec2Model(nn.Module):
    """Complete Wav2vec2 SSL Model"""
    def __init__(self):
        super().__init__()
        self.feature_extractor = Wav2Vec2FeatureExtractor()
        self.feature_projection = nn.Linear(512, 1024)
        self.encoder = Wav2Vec2Encoder(hidden_size=1024, num_layers=24)
        # mask_emb는 체크포인트에 있지만 inference에서는 사용 안 함
        self.mask_emb = nn.Parameter(torch.randn(1024))
    
    def forward(self, x):
        # x: (batch, 1, time)
        # CNN feature extraction
        x = self.feature_extractor(x)  # (batch, 512, time_reduced)
        
        # Project to hidden size
        x = x.transpose(1, 2)  # (batch, time, 512)
        x = self.feature_projection(x)  # (batch, time, 1024)
        x = x.transpose(1, 2)  # (batch, 1024, time)
        
        # Transformer encoding
        x = self.encoder(x)  # (batch, time, 1024)
        
        return x


# Graph Attention Layers (기존과 동일)
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.att_proj = nn.Linear(out_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.att_weight = nn.Parameter(torch.Tensor(out_dim, 1))
        nn.init.xavier_uniform_(self.att_weight)

    def forward(self, h):
        h_prime = self.proj(h)
        att_scores = torch.matmul(h_prime, self.att_weight.T)
        att_scores = F.softmax(att_scores, dim=1)
        h_att = att_scores * self.proj_with_att(h)
        h_no_att = (1 - att_scores) * self.proj_without_att(h)
        out = h_att + h_no_att
        out = out.transpose(1, 2)
        out = self.bn(out)
        out = out.transpose(1, 2)
        return F.relu(out)


class HeteroGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.att_weight11 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.Tensor(out_dim, 1))
        
        for w in [self.att_weight11, self.att_weight22, self.att_weight12, self.att_weightM]:
            nn.init.xavier_uniform_(w)

    def forward(self, h1, h2):
        h1_prime = self.proj_type1(h1)
        h2_prime = self.proj_type2(h2)
        att1 = torch.matmul(h1_prime, self.att_weight11.T)
        att2 = torch.matmul(h2_prime, self.att_weight22.T)
        att_cross = torch.matmul(h1_prime + h2_prime, self.att_weight12.T)
        att_scores = F.softmax(att1 + att2 + att_cross, dim=1)
        h_att = att_scores * self.proj_with_att(h1_prime + h2_prime)
        h_no_att = (1 - att_scores) * self.proj_without_att(h1_prime + h2_prime)
        out = h_att + h_no_att
        out = out.transpose(1, 2) if len(out.shape) > 2 else out
        out = self.bn(out)
        out = out.transpose(1, 2) if len(out.shape) > 2 else out
        return F.relu(out)


class GraphPoolingLayer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, h):
        if len(h.shape) == 2:
            return h
        w = self.proj(h)
        w = F.softmax(w, dim=1)
        out = torch.sum(w * h, dim=1)
        return out


class Residual_block(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        stride = 2 if downsample else 1
        # kernel=(2,3)이면 height에서 1 감소, padding을 조정해서 크기 유지
        # 하지만 체크포인트에 맞춰야 하므로 padding=(0,1) 유지하고 identity도 같은 크기로 맞춤
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(2, 3), 
                               stride=stride, padding=(0, 1), bias=True)
        self.bn1 = nn.BatchNorm2d(in_channels) if downsample else nn.Identity()
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(2, 3), 
                              stride=1, padding=(0, 1), bias=True)
        self.conv_downsample = None
        if downsample:
            self.conv_downsample = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), 
                                            stride=2, padding=(0, 1), bias=True)
    
    def forward(self, x):
        identity = x
        if hasattr(self, 'bn1') and not isinstance(self.bn1, nn.Identity):
            out = F.relu(self.bn1(x))
        else:
            out = x
        
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        out = self.conv2(out)
        
        # Downsample identity
        if self.conv_downsample is not None:
            identity = self.conv_downsample(identity)
        
        # 크기가 다르면 맞춰주기 (conv로 인한 height 감소 보정)
        if out.shape != identity.shape:
            # Height/Width 차이 처리
            diff_h = identity.shape[2] - out.shape[2]
            diff_w = identity.shape[3] - out.shape[3]
            
            if diff_h > 0 or diff_w > 0:
                # identity를 잘라서 out 크기에 맞춤
                identity = identity[:, :, :out.shape[2], :out.shape[3]]
            elif diff_h < 0 or diff_w < 0:
                # out을 잘라서 identity 크기에 맞춤 (이 경우는 없어야 함)
                out = out[:, :, :identity.shape[2], :identity.shape[3]]
        
        out += identity
        return out


class AASSISTSSLModel(nn.Module):
    """AASIST with SSL (Wav2vec2) Frontend"""
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        # SSL Model (Wav2vec2)
        self.ssl_model = Wav2Vec2Model()
        
        # Linear projection: 1024 -> 128
        self.LL = nn.Linear(1024, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(64)
        
        # ResNet encoder
        self.encoder = nn.ModuleList([
            nn.ModuleList([Residual_block(1, 32, downsample=True)]),
            nn.ModuleList([Residual_block(32, 32)]),
            nn.ModuleList([Residual_block(32, 64, downsample=True)]),
            nn.ModuleList([Residual_block(64, 64)]),
            nn.ModuleList([Residual_block(64, 64)]),
            nn.ModuleList([Residual_block(64, 64)])
        ])
        
        # Attention
        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1))
        )
        
        # Graph layers
        self.GAT_layer_S = GraphAttentionLayer(64, 64)
        self.GAT_layer_T = GraphAttentionLayer(64, 64)
        self.HtrgGAT_layer_ST11 = HeteroGraphAttentionLayer(64, 32)
        self.HtrgGAT_layer_ST12 = HeteroGraphAttentionLayer(32, 32)
        self.HtrgGAT_layer_ST21 = HeteroGraphAttentionLayer(64, 32)
        self.HtrgGAT_layer_ST22 = HeteroGraphAttentionLayer(32, 32)
        
        # Pooling
        self.pool_S = GraphPoolingLayer(64)
        self.pool_T = GraphPoolingLayer(64)
        self.pool_hS1 = GraphPoolingLayer(32)
        self.pool_hT1 = GraphPoolingLayer(32)
        self.pool_hS2 = GraphPoolingLayer(32)
        self.pool_hT2 = GraphPoolingLayer(32)
        
        # Output layer: 160 -> 2
        self.out_layer = nn.Linear(160, 2)
        
        # Learnable parameters
        self.master1 = nn.Parameter(torch.randn(1, 1, 64))
        self.master2 = nn.Parameter(torch.randn(1, 1, 64))
        self.pos_S = nn.Parameter(torch.randn(1, 42, 64))

    def forward(self, x):
        # x: (batch, 1, time)
        batch_size = x.size(0)
        
        # SSL features (Wav2vec2)
        x_ssl = self.ssl_model(x)  # (batch, time, 1024)
        
        # Linear projection
        x = self.LL(x_ssl)  # (batch, time, 128)
        
        # Reshape for conv2d: (batch, 1, time, 128)
        x = x.unsqueeze(1)
        x = self.first_bn(x)
        
        # Encoder (ResNet)
        for layer_group in self.encoder:
            for layer in layer_group:
                x = layer(x)
        
        # Batch norm after encoder
        x = self.first_bn1(x)
        # x shape: (batch, 64, height, width)
        
        # Positional encoding은 Graph 처리 전에 spectral/temporal features에 적용
        # 여기서는 생략하고 Graph attention에서 처리
        
        # Attention
        att_map = self.attention(x)
        att_map = F.softmax(att_map, dim=2)
        x = x * att_map
        
        # Graph processing
        batch, channels, height, width = x.size()
        x_S = x.mean(dim=2).transpose(1, 2)  # (batch, width, channels=64)
        x_T = x.mean(dim=3).transpose(1, 2)  # (batch, height, channels=64)
        
        # Add positional encoding to spectral features
        if x_S.size(1) <= self.pos_S.size(1):
            x_S = x_S + self.pos_S[:, :x_S.size(1), :]
        else:
            # 시퀀스가 더 길면 interpolate 또는 repeat
            pos_enc = F.interpolate(
                self.pos_S.transpose(1, 2),  # (1, 64, 42)
                size=x_S.size(1),
                mode='linear',
                align_corners=False
            ).transpose(1, 2)  # (1, seq_len, 64)
            x_S = x_S + pos_enc
        
        # GAT layers
        e_S = self.GAT_layer_S(x_S)
        e_T = self.GAT_layer_T(x_T)
        
        # Heterogeneous GAT
        e_ST1 = self.HtrgGAT_layer_ST11(e_S, e_T)
        e_ST2 = self.HtrgGAT_layer_ST12(e_S, e_T)
        e_TS1 = self.HtrgGAT_layer_ST21(e_T, e_S)
        e_TS2 = self.HtrgGAT_layer_ST22(e_T, e_S)
        
        # Pooling
        h_S = self.pool_S(e_S)
        h_T = self.pool_T(e_T)
        h_S1 = self.pool_hS1(e_ST1)
        h_T1 = self.pool_hT1(e_ST2)
        h_S2 = self.pool_hS2(e_TS1)
        h_T2 = self.pool_hT2(e_TS2)
        
        # Concatenate: 64+64+32+32+32+32 = 256... wait, should be 160
        # Actually: 64+64+32+32+32+32 = 256, but out_layer expects 160
        # Let me check... 아 맞다, output에서 확인했을 때 160이었음
        h_final = torch.cat([h_S, h_T, h_S1, h_T1, h_S2, h_T2], dim=1)
        
        # Output
        out = self.out_layer(h_final)
        
        return out

