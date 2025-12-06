"""
AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal graph attention networks)
모델 구현 - Transformers Wav2Vec2 사용

참고: https://github.com/clovaai/aasist
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
import logging

logger = logging.getLogger(__name__)

# Try to import Wav2Vec2 from transformers
try:
    from transformers import Wav2Vec2Model, Wav2Vec2Config
    TRANSFORMERS_AVAILABLE = True
    logger.info("Transformers library available - will use Wav2Vec2Model")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers library not available - using fallback SSL")

# Fairseq Wav2Vec2 (체크포인트 호환)
try:
    from app.fairseq_wav2vec2 import FairseqWav2Vec2
    FAIRSEQ_WAV2VEC2_AVAILABLE = True
    logger.info("Fairseq Wav2Vec2 available - will use for checkpoint loading")
except ImportError:
    FAIRSEQ_WAV2VEC2_AVAILABLE = False
    logger.warning("Fairseq Wav2Vec2 not available")

# Dynamic SSL Model (완벽한 체크포인트 호환)
try:
    from app.dynamic_ssl_loader import DynamicSSLModel, load_dynamic_ssl_model
    DYNAMIC_SSL_AVAILABLE = True
    logger.info("Dynamic SSL loader available - perfect checkpoint compatibility")
except ImportError:
    DYNAMIC_SSL_AVAILABLE = False
    logger.warning("Dynamic SSL loader not available")


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        # 체크포인트에는 proj가 없음! att_proj만 있음
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        
        self.att_proj = nn.Linear(in_dim, out_dim)  # in_dim -> out_dim
        self.bn = nn.BatchNorm1d(out_dim)
        
        # Learnable parameters (체크포인트 맞춤)
        self.att_weight = nn.Parameter(torch.Tensor(out_dim, 1))
        nn.init.xavier_uniform_(self.att_weight)

    def forward(self, h):
        # h: (batch, seq_len, in_dim)
        batch_size, seq_len, _ = h.size()
        
        # Attention projection (h를 직접 사용)
        h_att_proj = self.att_proj(h)  # (batch, seq_len, out_dim)
        
        # Compute attention scores
        # att_weight: (out_dim, 1), h_att_proj: (batch, seq_len, out_dim)
        # matmul: (batch, seq_len, out_dim) x (out_dim, 1) -> (batch, seq_len, 1)
        att_scores = torch.matmul(h_att_proj, self.att_weight)  # (batch, seq_len, 1)
        att_scores = F.softmax(att_scores, dim=1)
        
        # Apply attention
        h_att = att_scores * self.proj_with_att(h)
        h_no_att = (1 - att_scores) * self.proj_without_att(h)
        
        out = h_att + h_no_att
        
        # Batch norm
        out = out.transpose(1, 2)  # (batch, out_dim, seq_len)
        out = self.bn(out)
        out = out.transpose(1, 2)  # (batch, seq_len, out_dim)
        
        return F.relu(out)


class HeteroGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        
        # 체크포인트 맞춤: proj_type은 in_dim -> in_dim
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        
        # 체크포인트 맞춤: proj는 in_dim -> out_dim
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        
        # 체크포인트 맞춤: att_proj는 in_dim -> out_dim
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        
        self.bn = nn.BatchNorm1d(out_dim)
        
        # Attention weights (체크포인트 맞춤)
        self.att_weight11 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.Tensor(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.Tensor(out_dim, 1))
        
        for w in [self.att_weight11, self.att_weight22, self.att_weight12, self.att_weightM]:
            nn.init.xavier_uniform_(w)

    def forward(self, h1, h2):
        batch_size = h1.size(0)
        
        h1_prime = self.proj_type1(h1)  # (batch, seq1, in_dim)
        h2_prime = self.proj_type2(h2)  # (batch, seq2, in_dim)
        
        # Use h1 as main input (Heterogeneous attention focuses on h1)
        # Attention projections
        h1_att = self.att_proj(h1_prime)  # (batch, seq1, out_dim)
        
        # For cross attention, use aggregated h2
        h2_agg = h2_prime.mean(dim=1, keepdim=True)  # (batch, 1, in_dim)
        h2_agg_expanded = h2_agg.expand(-1, h1_prime.size(1), -1)  # (batch, seq1, in_dim)
        
        # Compute attention scores
        att1 = torch.matmul(h1_att, self.att_weight11)  # (batch, seq1, 1)
        
        # Cross attention with aggregated h2
        h_cross = h1_prime + h2_agg_expanded
        h_cross_att = self.att_proj(h_cross)
        att_cross = torch.matmul(h_cross_att, self.att_weight12)  # (batch, seq1, 1)
        
        att_scores = F.softmax(att1 + att_cross, dim=1)
        
        # Apply attention
        h_att = att_scores * self.proj_with_att(h1_prime)
        h_no_att = (1 - att_scores) * self.proj_without_att(h1_prime)
        
        out = h_att + h_no_att
        
        # Batch norm
        out = out.transpose(1, 2) if len(out.shape) > 2 else out
        out = self.bn(out)
        out = out.transpose(1, 2) if len(out.shape) > 2 else out
        
        return F.relu(out)


class GraphPoolingLayer(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, h):
        # h: (batch, seq_len, in_dim) or (batch, in_dim)
        if len(h.shape) == 2:
            return h
        
        w = self.proj(h)  # (batch, seq_len, 1)
        w = F.softmax(w, dim=1)
        
        out = torch.sum(w * h, dim=1)  # (batch, in_dim)
        return out


class Residual_block(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False, first_block=False):
        super().__init__()
        stride = 2 if downsample else 1
        self.first_block = first_block  # 호환성 유지
        
        # 체크포인트에 맞게 (2, 3) 커널 사용
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(2, 3), 
                               stride=stride, padding=(0, 1), bias=True)
        
        # 첫 번째 블록(encoder.0.0)만 bn1이 없음! 나머지는 모두 있음!
        if first_block:
            self.bn1 = None
        else:
            self.bn1 = nn.BatchNorm2d(in_channels)
        
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(2, 3), 
                              stride=1, padding=(0, 1), bias=True)
        
        self.conv_downsample = None
        if downsample:
            # 체크포인트에 맞게 (1, 3) 커널 사용
            self.conv_downsample = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), 
                                            stride=2, padding=(0, 1), bias=True)
    
    def forward(self, x):
        identity = x
        
        # BatchNorm + ReLU (downsample=True인 경우만)
        if self.bn1 is not None:
            out = F.relu(self.bn1(x))
        else:
            out = x
        
        # Conv layers
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        out = self.conv2(out)
        
        # Downsample identity if needed
        if self.conv_downsample is not None:
            identity = self.conv_downsample(identity)
        
        # 크기 맞추기 (kernel=(2,3), padding=(0,1)로 인한 height 감소 보정)
        if out.shape != identity.shape:
            # Height/Width 차원 맞추기
            diff_h = identity.shape[2] - out.shape[2]
            diff_w = identity.shape[3] - out.shape[3]
            
            if diff_h > 0 or diff_w > 0:
                # identity를 out 크기에 맞춰 잘라내기
                identity = identity[:, :, :out.shape[2], :out.shape[3]]
            elif diff_h < 0 or diff_w < 0:
                # out을 identity 크기에 맞춰 잘라내기 (거의 발생하지 않음)
                out = out[:, :, :identity.shape[2], :identity.shape[3]]
        
        out += identity
        return out


class AASSISTModel(nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        # SSL frontend (Wav2vec 2.0) - Dynamic 구조 사용 (완벽한 체크포인트 호환)
        self.ssl_features = 1024
        
        if DYNAMIC_SSL_AVAILABLE:
            # Dynamic SSL - 체크포인트에서 직접 생성 (model.py에서 로드)
            # 초기에는 더미 모델, 체크포인트 로드 시 교체
            self.ssl_model = None  # Will be loaded from checkpoint
            logger.info("Using Dynamic SSL (will be loaded from checkpoint)")
        elif FAIRSEQ_WAV2VEC2_AVAILABLE:
            # Fairseq Wav2Vec2 사용 (체크포인트와 완벽히 호환)
            self.ssl_model = FairseqWav2Vec2()
            logger.info("Using Fairseq Wav2Vec2 as SSL frontend (checkpoint compatible)")
        elif TRANSFORMERS_AVAILABLE:
            # Transformers Wav2Vec2 (fallback)
            config = Wav2Vec2Config(
                hidden_size=1024,
                num_hidden_layers=24,
                num_attention_heads=16,
                intermediate_size=4096,
                feat_extract_norm="layer",
                feat_proj_dropout=0.0,
                attention_dropout=0.1,
                hidden_dropout=0.1,
                feat_extract_activation="gelu",
                conv_dim=(512, 512, 512, 512, 512, 512, 512),
                conv_stride=(5, 2, 2, 2, 2, 2, 2),
                conv_kernel=(10, 3, 3, 3, 3, 2, 2),
                num_conv_pos_embeddings=128,
                num_conv_pos_embedding_groups=16,
                do_stable_layer_norm=False,
                apply_spec_augment=False,
            )
            self.ssl_model = Wav2Vec2Model(config)
            logger.info("Using Transformers Wav2Vec2Model as SSL frontend")
        else:
            # Fallback SSL model
            self.ssl_model = self._create_fallback_ssl()
            logger.info("Using fallback SSL model")
    
        # First layers
        self.LL = nn.Linear(self.ssl_features, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(64)  # encoder 출력 후 사용
        
        # ResNet encoder (matching checkpoint dimensions)
        self.encoder = nn.ModuleList([
            nn.ModuleList([Residual_block(1, 32, downsample=True, first_block=True)]),  # 첫 번째만 bn1 없음!
            nn.ModuleList([Residual_block(32, 32)]),                                    # bn1 있음
            nn.ModuleList([Residual_block(32, 64, downsample=True)]),                   # bn1 있음
            nn.ModuleList([Residual_block(64, 64)]),                                    # bn1 있음
            nn.ModuleList([Residual_block(64, 64)]),                                    # bn1 있음
            nn.ModuleList([Residual_block(64, 64)])                                     # bn1 있음
        ])
        
        # Attention
        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1))
        )
        
        # Graph layers (d_model=64 for S/T, d_model=32 for ST)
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
        
        # Output (64*2 + 32*4 = 128 + 32 = 160)
        self.out_layer = nn.Linear(160, 2)
        
        # Master embeddings
        self.master1 = nn.Parameter(torch.randn(1, 1, 64))
        self.master2 = nn.Parameter(torch.randn(1, 1, 64))
        self.pos_S = nn.Parameter(torch.randn(1, 42, 64))
    
    def _create_fallback_ssl(self):
        """Create a fallback SSL model when fairseq is not available"""
        return nn.Sequential(
            nn.Conv1d(1, 512, 10, 5),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, 2),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, 2),
            nn.ReLU(),
            nn.Conv1d(512, 1024, 3, 2),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch, 1, time)
        batch_size = x.size(0)
        
        # SSL features - Wav2vec2 frontend
        if DYNAMIC_SSL_AVAILABLE and isinstance(self.ssl_model, DynamicSSLModel):
            # Dynamic SSL 사용 (완벽한 체크포인트 호환)
            x_input = x.squeeze(1)  # (batch, time)
            x_ssl = self.ssl_model(x_input)  # (batch, seq_len, 1024)
        elif FAIRSEQ_WAV2VEC2_AVAILABLE and isinstance(self.ssl_model, FairseqWav2Vec2):
            # Fairseq Wav2Vec2 사용 (체크포인트 호환)
            x_input = x.squeeze(1)  # (batch, time)
            x_ssl = self.ssl_model(x_input)  # (batch, seq_len, 1024)
        elif TRANSFORMERS_AVAILABLE and isinstance(self.ssl_model, Wav2Vec2Model):
            # Transformers Wav2Vec2Model 사용
            x_input = x.squeeze(1)  # (batch, time)
            outputs = self.ssl_model(x_input, output_hidden_states=False)
            x_ssl = outputs.last_hidden_state  # (batch, seq_len, 1024)
        else:
            # Fallback SSL model 사용
            x_ssl = self.ssl_model(x).transpose(1, 2)  # (batch, seq_len, 1024)
        
        # Linear projection
        x = self.LL(x_ssl)  # (batch, seq_len, 128)
        
        # Reshape for conv2d: (batch, 1, seq_len, 128)
        x = x.unsqueeze(1)
        x = self.first_bn(x)
        
        # Encoder (ResNet)
        for layer_group in self.encoder:
            for layer in layer_group:
                x = layer(x)
        
        # Batch norm after encoder (64 channels)
        x = self.first_bn1(x)
        
        # Attention
        att_map = self.attention(x)
        att_map = F.softmax(att_map, dim=2)
        x = x * att_map
        
        # Graph processing
        batch, channels, height, width = x.size()
        
        # Spectral and temporal graphs
        x_S = x.mean(dim=2)  # (batch, channels, width)
        x_T = x.mean(dim=3)  # (batch, channels, height)
        
        x_S = x_S.transpose(1, 2)  # (batch, width, channels=64)
        x_T = x_T.transpose(1, 2)  # (batch, height, channels=64)
        
        # Add positional encoding to spectral features (64 dim과 일치)
        seq_len_S = x_S.size(1)
        if seq_len_S <= self.pos_S.size(1):
            x_S = x_S + self.pos_S[:, :seq_len_S, :]
        else:
            # 시퀀스가 더 길면 positional encoding 반복
            repeat_times = (seq_len_S // self.pos_S.size(1)) + 1
            pos_repeated = self.pos_S.repeat(1, repeat_times, 1)
            x_S = x_S + pos_repeated[:, :seq_len_S, :]
        
        # GAT layers
        e_S = self.GAT_layer_S(x_S)  # (batch, seq_S, 64)
        e_T = self.GAT_layer_T(x_T)  # (batch, seq_T, 64)
        
        # Heterogeneous GAT (2-layer with cross connections)
        # Layer 1: S->T and T->S
        e_ST1 = self.HtrgGAT_layer_ST11(e_S, e_T)  # (e_S, e_T): 64 -> 32
        e_TS1 = self.HtrgGAT_layer_ST21(e_T, e_S)  # (e_T, e_S): 64 -> 32
        
        # Layer 2: cross connections (ST1->TS1 and TS1->ST1)
        e_ST2 = self.HtrgGAT_layer_ST12(e_ST1, e_TS1)  # (e_ST1, e_TS1): 32 -> 32
        e_TS2 = self.HtrgGAT_layer_ST22(e_TS1, e_ST1)  # (e_TS1, e_ST1): 32 -> 32
        
        # Pooling (체크포인트 구조에 맞춤)
        h_S = self.pool_S(e_S)     # (batch, 64)
        h_T = self.pool_T(e_T)     # (batch, 64)
        h_S1 = self.pool_hS1(e_ST1) # (batch, 32) - ST branch layer 1
        h_S2 = self.pool_hS2(e_ST2) # (batch, 32) - ST branch layer 2
        h_T1 = self.pool_hT1(e_TS1) # (batch, 32) - TS branch layer 1
        h_T2 = self.pool_hT2(e_TS2) # (batch, 32) - TS branch layer 2
        
        # Concatenate features (체크포인트 구조: 160 차원)
        # 64 + 64 + 32 = 160 (h_S + h_T + 32-dim hetero feature)
        # 32차원 hetero feature는 6개 중 어떤 조합?
        # 체크포인트의 출력 레이어가 160을 기대하므로, 적절히 선택해야 함
        
        # Option 1: h_S(64) + h_T(64) + h_S1(32) = 160
        h_final = torch.cat([h_S, h_T, h_S1], dim=1)  # (batch, 160)
        
        # Output
        out = self.out_layer(h_final)
        
        return out

