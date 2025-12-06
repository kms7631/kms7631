import torch
import torch.nn as nn
from pathlib import Path
from typing import Literal, Union
import logging

logger = logging.getLogger(__name__)

# Import simple wrapper model
try:
    from app.simple_model import SimpleWrapperModel
    SIMPLE_MODEL_AVAILABLE = True
except ImportError:
    logger.warning("Simple model not available")
    SIMPLE_MODEL_AVAILABLE = False

# Try to import AASIST model (체크포인트 구조에 맞춤)
try:
    from app.aasist_model import AASSISTModel
    AASIST_AVAILABLE = True
    logger.info("✅ AASIST model (체크포인트 구조) imported successfully")
except ImportError as e:
    logger.warning(f"⚠️ AASIST model not available: {e}, using fallback CNN model")
    AASIST_AVAILABLE = False

# GitHub 원본 AASIST-SSL 모델 래퍼 (SSL_Anti-spoofing/model.py 기반)
try:
    from app.github_aasist_loader import create_github_aasist_model, GithubAASISTWrapper
    GITHUB_AASIST_AVAILABLE = True
    logger.info("✅ GitHub AASIST-SSL wrapper imported successfully")
except Exception as e:  # pragma: no cover - import error logging
    logger.warning(f"⚠️ GitHub AASIST-SSL wrapper not available: {e}")
    GITHUB_AASIST_AVAILABLE = False


class DeepfakeDetectionModel(nn.Module):
    """
    딥페이크 탐지 모델 래퍼 - AASIST (체크포인트 구조)
    """
    def __init__(self, model_type: Literal["LA", "DF"] = "LA", use_aasist=True, device='cpu'):
        super().__init__()
        self.model_type = model_type
        self.use_aasist = use_aasist and AASIST_AVAILABLE
        
        if self.use_aasist:
            logger.info(f"✅ Using AASIST model (체크포인트 구조) for {model_type}")
            self.model = AASSISTModel(device=device)
        else:
            logger.info(f"Using fallback CNN model for {model_type}")
            # Fallback CNN model
            self.feature_extractor = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1)
            )
            
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 2)  # bonafide vs spoof
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, 1, audio_length) 형태의 텐서
        Returns:
            (batch_size, 2) 형태의 로짓
        """
        if self.use_aasist:
            return self.model(x)
        else:
            features = self.feature_extractor(x)
            logits = self.classifier(features)
            return logits


class ModelLoader:
    """모델 로더 클래스"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 기존 AASIST 래퍼 기반 모델
        self.la_model: Union[DeepfakeDetectionModel, 'SimpleWrapperModel', None] = None
        self.df_model: Union[DeepfakeDetectionModel, 'SimpleWrapperModel', None] = None
        # GitHub 원본 AASIST-SSL 모델 (LA 전용)
        self.github_la_model: Union[GithubAASISTWrapper, None] = None
        logger.info(f"Using device: {self.device}")
    
    def load_model(
        self,
        model_path: Path,
        model_type: Literal["LA", "DF"] = "LA"
    ) -> Union[DeepfakeDetectionModel, 'SimpleWrapperModel']:
        """
        모델 로드 - AASIST-SSL Wav2vec2 체크포인트 지원
        
        Args:
            model_path: 모델 파일 경로 (.pth)
            model_type: 모델 타입 (LA 또는 DF)
        
        Returns:
            로드된 모델
        """
        # ⚠️ 주의: GitHub 원본 AASIST-SSL(fairseq 기반)은 현재 Python/NumPy 버전과
        # 호환성 문제가 있어, 여러 번의 패치에도 안정적으로 로드되지 않습니다.
        # 전시/서비스 환경에서는 내부 AASIST 래퍼만 사용하는 것이 안전하므로,
        # GitHub 모델 로딩 경로는 비활성화하고 바로 내부 구현을 사용합니다.
        try:
            # Path 객체로 변환
            if isinstance(model_path, str):
                model_path = Path(model_path)
            
            if not model_path.exists():
                logger.warning(f"Model file not found: {model_path}. Using random weights.")
                model = DeepfakeDetectionModel(model_type, use_aasist=False, device=str(self.device))
                model.to(self.device)
                model.eval()
                return model
            
            logger.info(f"Loading SSL model from {model_path}")
            
            # AASIST 모델 생성 (체크포인트 구조)
            if AASIST_AVAILABLE:
                logger.info(f"✅ Creating AASIST model (체크포인트 구조) for {model_type}")
                model = DeepfakeDetectionModel(model_type, use_aasist=True, device=str(self.device))
                
                # 체크포인트 로드
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                
                # state_dict 추출
                if isinstance(checkpoint, dict):
                    if "model_state_dict" in checkpoint:
                        state_dict = checkpoint["model_state_dict"]
                        logger.info("Loaded from 'model_state_dict' key")
                    elif "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                        logger.info("Loaded from 'state_dict' key")
                    elif "model" in checkpoint:
                        state_dict = checkpoint["model"]
                        logger.info("Loaded from 'model' key")
                    else:
                        state_dict = checkpoint
                        logger.info("Using checkpoint directly as state_dict")
                else:
                    state_dict = checkpoint
                    logger.info("Checkpoint is already a state_dict")
                
                # 'module.' prefix 제거 (DataParallel로 학습된 경우)
                new_state_dict = {}
                has_module_prefix = any(k.startswith('module.') for k in state_dict.keys())
                
                if has_module_prefix:
                    logger.info("Removing 'module.' prefix from state_dict keys")
                    for k, v in state_dict.items():
                        if k.startswith('module.'):
                            new_state_dict[k[7:]] = v  # Remove 'module.' (7 chars)
                        else:
                            new_state_dict[k] = v
                    state_dict = new_state_dict
                
                # 체크포인트 키 변환: 체크포인트 구조에 완벽히 맞추기
                logger.info("Converting checkpoint keys to match model structure...")
                mapped_state_dict = {}
                
                for k, v in state_dict.items():
                    new_key = k
                    
                    # SSL 모델 키 변환
                    if new_key.startswith('ssl_model.model.'):
                        import re
                        
                        # 1. feature_extractor 키 변환
                        if 'feature_extractor.conv_layers' in new_key:
                            # .X.0.weight → .X.conv.weight
                            new_key = re.sub(r'\.(\d+)\.0\.(weight|bias)', r'.\1.conv.\2', new_key)
                            # .X.2.1.weight → .X.layer_norm.weight
                            new_key = re.sub(r'\.(\d+)\.2\.1\.(weight|bias)', r'.\1.layer_norm.\2', new_key)
                        
                        # 2. encoder.layers 키 변환
                        elif 'encoder.layers' in new_key:
                            new_key = new_key.replace('.self_attn.', '.attention.')
                            new_key = new_key.replace('.fc1.', '.feed_forward.intermediate_dense.')
                            new_key = new_key.replace('.fc2.', '.feed_forward.output_dense.')
                            new_key = new_key.replace('.self_attn_layer_norm.', '.layer_norm.')
                        
                        # 3. encoder.pos_conv weight normalization 키 변환
                        elif 'encoder.pos_conv' in new_key:
                            # ssl_model.model.encoder.pos_conv.0.weight_g -> encoder.pos_conv_embed.conv.weight_g
                            # ssl_model.model.encoder.pos_conv.0.weight_v -> encoder.pos_conv_embed.conv.weight_v
                            # ssl_model.model.encoder.pos_conv.0.bias -> encoder.pos_conv_embed.conv.bias
                            new_key = new_key.replace('encoder.pos_conv.0', 'encoder.pos_conv_embed.conv')
                        
                        # 4. encoder.layer_norm 유지
                        
                        # 4. mask_emb → masked_spec_embed
                        if 'mask_emb' in new_key:
                            new_key = new_key.replace('mask_emb', 'masked_spec_embed')
                        
                        # 5. post_extract_proj → feature_projection.projection
                        elif 'post_extract_proj' in new_key:
                            new_key = new_key.replace('post_extract_proj', 'feature_projection.projection')
                        
                        # 6. layer_norm (SSL root) → feature_projection.layer_norm
                        elif new_key == 'ssl_model.model.layer_norm.weight':
                            new_key = 'ssl_model.model.feature_projection.layer_norm.weight'
                        elif new_key == 'ssl_model.model.layer_norm.bias':
                            new_key = 'ssl_model.model.feature_projection.layer_norm.bias'
                        
                        # Remove 'model.' from 'ssl_model.model.' → 'ssl_model.'
                        new_key = new_key.replace('ssl_model.model.', 'model.ssl_model.')
                    
                    # 나머지 키들: model. 접두사만 추가
                    else:
                        if not new_key.startswith('model.'):
                            new_key = 'model.' + new_key
                    
                    mapped_state_dict[new_key] = v
                
                logger.info(f"   Mapped keys: {len(mapped_state_dict)}")
                
                # state_dict 로드 (strict=False)
                try:
                    # Fairseq Wav2Vec2 로드 (우선순위)
                    ssl_loaded = False
                    try:
                        from app.fairseq_wav2vec2 import load_fairseq_wav2vec2_from_checkpoint, FairseqWav2Vec2
                        
                        if hasattr(model, 'model'):
                            logger.info("Loading Fairseq Wav2Vec2 from checkpoint (primary method)...")
                            model.model.ssl_model = load_fairseq_wav2vec2_from_checkpoint(state_dict)
                            logger.info("✅ Fairseq Wav2Vec2 loaded successfully!")
                            ssl_loaded = True
                    except Exception as e:
                        logger.warning(f"Could not load Fairseq Wav2Vec2: {e}")
                        
                        # Fallback: Dynamic SSL
                        try:
                            from app.dynamic_ssl_loader import load_dynamic_ssl_model, DynamicSSLModel
                            
                            if hasattr(model, 'model') and model.model.ssl_model is None:
                                logger.info("Loading Dynamic SSL from checkpoint (fallback)...")
                                model.model.ssl_model = load_dynamic_ssl_model(state_dict)
                                logger.info("✅ Dynamic SSL loaded successfully!")
                                ssl_loaded = True
                        except Exception as e2:
                            logger.warning(f"Could not load Dynamic SSL: {e2}")
                    
                    # SSL 모델이 별도로 로드되었으면, mapped_state_dict에서 SSL 키 제거
                    # (덮어쓰기 방지)
                    if ssl_loaded:
                        logger.info("Removing SSL keys from mapped_state_dict to prevent overwriting...")
                        aasist_only_dict = {k: v for k, v in mapped_state_dict.items() 
                                          if not k.startswith('model.ssl_model.')}
                        logger.info(f"  Kept {len(aasist_only_dict)}/{len(mapped_state_dict)} keys (AASIST only)")
                        mapped_state_dict = aasist_only_dict
                    
                    missing_keys, unexpected_keys = model.load_state_dict(mapped_state_dict, strict=False)
                    logger.info(f"✅ AASIST model loaded!")
                    logger.info(f"   - Missing keys: {len(missing_keys)}")
                    logger.info(f"   - Unexpected keys: {len(unexpected_keys)}")
                    
                    # 매칭률 계산
                    matched = len(mapped_state_dict) - len(unexpected_keys)
                    match_rate = (matched / len(mapped_state_dict)) * 100
                    logger.info(f"   - Match rate: {match_rate:.1f}%")
                    
                    if match_rate < 70:
                        logger.warning(f"⚠️  Warning: Only {match_rate:.1f}% keys matched!")
                    
                    # 상세 키 로그
                    if missing_keys:
                        logger.info(f"   Missing keys ({len(missing_keys)}):")
                        for key in list(missing_keys)[:15]:
                            logger.info(f"      - {key}")
                    
                    if unexpected_keys:
                        logger.info(f"   Unexpected keys ({len(unexpected_keys)}):")
                        for key in list(unexpected_keys)[:15]:
                            logger.info(f"      - {key}")
                        
                except RuntimeError as e:
                    logger.error(f"Failed to load state_dict: {e}")
                    raise
                
                model.to(self.device)
                model.eval()
                logger.info(f"✅ SSL model ready on {self.device}")
                return model
            
            else:
                # AASIST 모델을 사용할 수 없으면 Fallback CNN 모델 사용
                logger.warning("⚠️ AASIST model not available, using fallback CNN model")
                model = DeepfakeDetectionModel(model_type, use_aasist=False, device=str(self.device))
                
                try:
                    checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                    if isinstance(checkpoint, dict):
                        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
                    else:
                        state_dict = checkpoint
                    
                    model.load_state_dict(state_dict, strict=False)
                    logger.info("Fallback model loaded with checkpoint")
                except Exception as e:
                    logger.warning(f"Failed to load checkpoint into fallback model: {e}")
                
                model.to(self.device)
                model.eval()
                return model
            
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {e}", exc_info=True)
            logger.warning("Using model with random weights")
            model = DeepfakeDetectionModel(model_type, use_aasist=False, device=str(self.device))
            model.to(self.device)
            model.eval()
            return model
    
    def load_all_models(self, la_path: Path, df_path: Path) -> None:
        """모든 모델 로드"""
        logger.info("Loading models...")
        self.la_model = self.load_model(la_path, "LA")
        self.df_model = self.load_model(df_path, "DF")
        logger.info("All models loaded successfully")
    
    def get_model(self, model_type: Literal["LA", "DF"] = "LA") -> Union[DeepfakeDetectionModel, 'SimpleWrapperModel']:
        """모델 가져오기"""
        if model_type == "LA":
            if self.la_model is None:
                raise ValueError("LA model not loaded")
            return self.la_model
        else:
            if self.df_model is None:
                raise ValueError("DF model not loaded")
            return self.df_model
    
    @property
    def is_ready(self) -> bool:
        """모델이 준비되었는지 확인"""
        return self.la_model is not None and self.df_model is not None


# 전역 모델 로더 인스턴스
model_loader = ModelLoader()



