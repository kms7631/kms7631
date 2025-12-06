"""
간단한 딥페이크 탐지 모델 - 실제 저장된 모델을 래핑
"""

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class SimpleWrapperModel(nn.Module):
    """
    저장된 모델을 래핑하는 간단한 래퍼
    실제 AASIST 모델 가중치를 직접 사용
    """
    def __init__(self):
        super().__init__()
        self.loaded_model = None
        
    def load_from_checkpoint(self, checkpoint_path, device='cpu'):
        """체크포인트에서 모델 로드"""
        try:
            logger.info(f"📦 Loading checkpoint from {checkpoint_path}")
            
            # 전체 체크포인트 로드
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            
            # DataParallel로 학습된 모델의 'module.' 프리픽스 제거
            if isinstance(checkpoint, dict):
                has_module_prefix = any(key.startswith('module.') for key in checkpoint.keys())
                
                if has_module_prefix:
                    new_checkpoint = {}
                    for key, value in checkpoint.items():
                        if key.startswith('module.'):
                            new_key = key[7:]  # 'module.' 제거
                            new_checkpoint[new_key] = value
                            logger.debug(f"Renamed: {key} -> {new_key}")
                        else:
                            new_checkpoint[key] = value
                    
                    checkpoint = new_checkpoint
                    logger.info("✅ Removed 'module.' prefix from checkpoint keys")
            
            # 체크포인트 구조 확인
            if isinstance(checkpoint, nn.Module):
                # 모델 객체가 직접 저장된 경우
                self.loaded_model = checkpoint
                logger.info("✅ Loaded model object directly")
            elif isinstance(checkpoint, dict):
                logger.info(f"📋 Checkpoint keys: {list(checkpoint.keys())[:10]}...")
                
                # 실제 AASIST 모델 구조 동적 생성
                try:
                    from app.aasist_model import AASSISTModel
                    self.loaded_model = AASSISTModel(device=device)
                    
                    # state_dict 로드 (strict=False로 부분 로딩 허용)
                    missing, unexpected = self.loaded_model.load_state_dict(checkpoint, strict=False)
                    
                    logger.info(f"📊 State dict loading results:")
                    logger.info(f"   ✅ Loaded parameters: {len(checkpoint) - len(missing)}")
                    logger.info(f"   ⚠️  Missing keys: {len(missing)}")
                    logger.info(f"   ⚠️  Unexpected keys: {len(unexpected)}")
                    
                    if len(missing) > 0:
                        logger.warning(f"⚠️  Missing keys (first 5): {missing[:5]}")
                    if len(unexpected) > 0:
                        logger.warning(f"⚠️  Unexpected keys (first 5): {unexpected[:5]}")
                    
                    # Missing keys가 너무 많으면 경고
                    if len(missing) > len(checkpoint) * 0.5:
                        logger.error(f"❌ Too many missing keys ({len(missing)}/{len(checkpoint)})! Model may not work correctly!")
                        logger.error("❌ This means the checkpoint doesn't match the model structure!")
                    
                except Exception as e:
                    logger.warning(f"❌ Failed to load with AASIST: {e}")
                    # Fallback: 간단한 모델 사용
                    self.loaded_model = self._create_simple_model()
                    logger.warning("⚠️  Using simple fallback model (random weights)")
            else:
                raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")
            
            self.loaded_model.eval()
            self.loaded_model.to(device)
            logger.info(f"✅ Model loaded and ready on {device}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading checkpoint: {e}", exc_info=True)
            # Fallback model
            self.loaded_model = self._create_simple_model()
            self.loaded_model.eval()
            self.loaded_model.to(device)
            logger.error("❌ Using fallback model with RANDOM WEIGHTS - predictions will be unreliable!")
            return False
    
    def _create_simple_model(self):
        """간단한 fallback 모델 생성"""
        class SimpleCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv1d(1, 64, 80, 4),
                    nn.ReLU(),
                    nn.BatchNorm1d(64),
                    nn.MaxPool1d(4),
                    nn.Conv1d(64, 128, 3, 1),
                    nn.ReLU(),
                    nn.BatchNorm1d(128),
                    nn.MaxPool1d(4),
                    nn.Conv1d(128, 256, 3, 1),
                    nn.ReLU(),
                    nn.BatchNorm1d(256),
                    nn.AdaptiveAvgPool1d(1)
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, 2)
                )
            
            def forward(self, x):
                if len(x.shape) == 4:  # (batch, 1, 1, time)
                    x = x.squeeze(1)  # (batch, 1, time)
                features = self.features(x)
                return self.classifier(features)
        
        return SimpleCNN()
    
    def forward(self, x):
        """Forward pass"""
        if self.loaded_model is None:
            raise RuntimeError("Model not loaded")
        
        try:
            return self.loaded_model(x)
        except Exception as e:
            logger.error(f"Error in forward pass: {e}", exc_info=True)
            # 에러 발생 시 더미 출력 (배치 크기 유지)
            batch_size = x.size(0)
            return torch.zeros(batch_size, 2, device=x.device)

