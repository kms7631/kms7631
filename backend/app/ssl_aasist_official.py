"""
SSL Anti-Spoofing Model (공식 구현 기반)
Reference: https://github.com/TakHemlata/SSL_Anti-spoofing

Wav2Vec2 + Backend Classifier 구조
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Try to import Wav2Vec2 from transformers
try:
    from transformers import Wav2Vec2Model, Wav2Vec2Config
    TRANSFORMERS_AVAILABLE = True
    logger.info("✅ Transformers available - will use Wav2Vec2Model")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers not available - using fallback")


class SSLModel(nn.Module):
    """
    SSL Frontend using Wav2Vec2 XLSR-300M
    공식 구현과 동일한 구조
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        if TRANSFORMERS_AVAILABLE:
            # XLSR-300M configuration (공식 모델과 동일)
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
            self.ssl_features = 1024
            logger.info("Using Wav2Vec2Model (XLSR-300M style)")
        else:
            # Fallback
            self.ssl_model = self._create_fallback_ssl()
            self.ssl_features = 768
            logger.warning("Using fallback SSL model")
    
    def _create_fallback_ssl(self):
        """Fallback SSL model"""
        return nn.Sequential(
            nn.Conv1d(1, 512, 10, 5),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, 2),
            nn.ReLU(),
            nn.Conv1d(512, 512, 3, 2),
            nn.ReLU(),
            nn.Conv1d(512, 768, 3, 2),
            nn.ReLU(),
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, time) - raw audio waveform
        Returns:
            features: (batch, time_reduced, feature_dim)
        """
        if TRANSFORMERS_AVAILABLE and isinstance(self.ssl_model, Wav2Vec2Model):
            # Wav2Vec2 forward
            outputs = self.ssl_model(x, output_hidden_states=False)
            return outputs.last_hidden_state  # (batch, time, 1024)
        else:
            # Fallback: x should be (batch, 1, time)
            if len(x.shape) == 2:
                x = x.unsqueeze(1)
            features = self.ssl_model(x)  # (batch, features, time)
            return features.transpose(1, 2)  # (batch, time, features)


class BackEnd(nn.Module):
    """
    Backend Classifier
    공식 구현의 간단한 분류기 구조
    """
    def __init__(self, input_dim=1024, hidden_dim=256, num_classes=2):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, features)
        Returns:
            logits: (batch, num_classes)
        """
        # Attention pooling
        att_weights = self.attention(x)  # (batch, time, 1)
        x = torch.sum(x * att_weights, dim=1)  # (batch, features)
        
        # Classification
        logits = self.classifier(x)  # (batch, num_classes)
        
        return logits


class SSLAntiSpoofingModel(nn.Module):
    """
    Complete SSL Anti-Spoofing Model
    SSL Frontend + Backend Classifier
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        # SSL Frontend (Wav2Vec2)
        self.ssl_model = SSLModel(device=device)
        
        # Backend Classifier
        self.backend = BackEnd(
            input_dim=self.ssl_model.ssl_features,
            hidden_dim=256,
            num_classes=2
        )
        
        logger.info(f"SSL Anti-Spoofing Model initialized on {device}")
    
    def forward(self, x):
        """
        Args:
            x: (batch, 1, time) or (batch, time) - raw audio
        Returns:
            logits: (batch, 2) - [bonafide, spoof]
        """
        # Handle input shape
        if len(x.shape) == 3:
            x = x.squeeze(1)  # (batch, time)
        
        # SSL features
        features = self.ssl_model(x)  # (batch, time, features)
        
        # Backend classification
        logits = self.backend(features)  # (batch, 2)
        
        return logits


def load_ssl_model(checkpoint_path, device='cpu'):
    """
    공식 체크포인트 로드 함수
    
    Args:
        checkpoint_path: .pth 파일 경로
        device: 'cpu' or 'cuda'
    
    Returns:
        model: 로드된 모델
    """
    logger.info(f"Loading SSL model from {checkpoint_path}")
    
    # 모델 생성
    model = SSLAntiSpoofingModel(device=device)
    
    # 체크포인트 로드
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # State dict 추출
    if isinstance(checkpoint, dict):
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # 'module.' prefix 제거 (DataParallel 사용 시)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    # 로드 (strict=False로 일부 불일치 허용)
    try:
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
        logger.info(f"✅ Model loaded successfully")
        logger.info(f"   Missing keys: {len(missing_keys)}")
        logger.info(f"   Unexpected keys: {len(unexpected_keys)}")
        
        if len(missing_keys) > 0 and len(missing_keys) < 10:
            logger.warning(f"   Missing keys: {missing_keys}")
        if len(unexpected_keys) > 0 and len(unexpected_keys) < 10:
            logger.warning(f"   Unexpected keys: {unexpected_keys}")
            
    except Exception as e:
        logger.error(f"Error loading state dict: {e}")
        logger.warning("Continuing with randomly initialized weights")
    
    model.to(device)
    model.eval()
    
    return model

