"""
SSL Anti-Spoofing Model
Based on: https://github.com/TakHemlata/SSL_Anti-spoofing
Paper: "Automatic speaker verification spoofing and deepfake detection 
        using wav2vec 2.0 and data augmentation"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

# Try to import Wav2Vec2
try:
    from transformers import Wav2Vec2Model, Wav2Vec2Config
    TRANSFORMERS_AVAILABLE = True
    logger.info("✅ Transformers available")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers not available")


class Wav2VecWrapper(nn.Module):
    """
    Wrapper for Wav2Vec2Model to match checkpoint structure
    체크포인트의 ssl_model.model.* 구조에 맞추기 위한 래퍼
    """
    def __init__(self, config):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.model = Wav2Vec2Model(config)
    
    def forward(self, x):
        outputs = self.model(x, output_hidden_states=False)
        return outputs.last_hidden_state


class SSLModel(nn.Module):
    """
    Complete SSL Anti-Spoofing Model
    Wav2Vec2 XLSR + Attention Pooling + Classifier
    체크포인트 구조와 일치:
      - ssl_model.model.* (Wav2Vec2 가중치)
      - attention.* (Attention pooling)
      - classifier.* (Final classifier)
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
        if TRANSFORMERS_AVAILABLE:
            # Wav2Vec2 XLSR-300M configuration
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
            # ssl_model.model.* 구조로 매칭
            self.ssl_model = Wav2VecWrapper(config)
            self.ssl_features = 1024
            logger.info("Using Wav2Vec2Model (XLSR-300M)")
        else:
            # Fallback
            self.ssl_model = self._create_fallback()
            self.ssl_features = 768
            logger.warning("Using fallback SSL model")
        
        # Attention pooling (체크포인트의 attention.*과 매칭)
        self.attention = nn.Sequential(
            nn.Linear(self.ssl_features, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Final classifier (체크포인트의 classifier.*와 매칭)
        self.classifier = nn.Linear(self.ssl_features, 2)
        
        logger.info(f"SSL Model initialized on {device}")
    
    def _create_fallback(self):
        """Fallback SSL model if transformers not available"""
        class FallbackWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Sequential(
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
                if len(x.shape) == 2:
                    x = x.unsqueeze(1)
                out = self.model(x)
                return out.transpose(1, 2)
        
        return FallbackWrapper()
    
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
        
        # SSL features extraction
        features = self.ssl_model(x)  # (batch, time, 1024)
        
        # Attention pooling
        attn_weights = self.attention(features)  # (batch, time, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        x_pooled = torch.sum(features * attn_weights, dim=1)  # (batch, 1024)
        
        # Classification
        logits = self.classifier(x_pooled)  # (batch, 2)
        
        return logits

