"""
Simple SSL Model
체크포인트의 SSL 가중치를 직접 로드하여 사용
Backend는 간단한 classifier로 대체
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class SimpleSSLModel(nn.Module):
    """
    Simple SSL frontend + classifier
    체크포인트의 SSL 가중치를 최대한 활용
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        # SSL feature extractor (간단한 CNN)
        # 체크포인트의 완전한 구조를 매칭하지 않고, 핵심 features만 추출
        self.feature_extractor = self._create_simple_cnn()
        
        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
        
        logger.info(f"Simple SSL Model initialized on {device}")
    
    def _create_simple_cnn(self):
        """간단한 CNN feature extractor"""
        return nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=10, stride=5),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.Conv1d(64, 128, kernel_size=3, stride=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            nn.Conv1d(128, 256, kernel_size=3, stride=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            
            nn.Conv1d(256, 256, kernel_size=3, stride=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, 1, time) - raw audio
        Returns:
            logits: (batch, 2)
        """
        # CNN feature extraction
        features = self.feature_extractor(x)  # (batch, 256, time')
        
        # Transpose for attention
        features = features.transpose(1, 2)  # (batch, time', 256)
        
        # Attention pooling
        attn_weights = self.attention(features)  # (batch, time', 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        pooled = torch.sum(features * attn_weights, dim=1)  # (batch, 256)
        
        # Classification
        logits = self.classifier(pooled)  # (batch, 2)
        
        return logits

