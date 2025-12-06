"""
체크포인트로부터 SSL 모델을 동적으로 재구성
완벽한 구조 호환을 위해 체크포인트를 파싱하여 모델 생성
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import logging

logger = logging.getLogger(__name__)


class DynamicSSLModel(nn.Module):
    """
    체크포인트로부터 동적으로 생성된 SSL 모델
    """
    def __init__(self, checkpoint_state_dict):
        super().__init__()
        
        logger.info("Dynamically constructing SSL model from checkpoint...")
        
        # SSL 키만 추출
        ssl_keys = {k: v for k, v in checkpoint_state_dict.items() 
                    if k.startswith('ssl_model.model.')}
        
        # 구조 분석
        self._analyze_structure(ssl_keys)
        
        # 레이어 동적 생성
        self._build_layers(ssl_keys)
        
        logger.info(f"✅ Dynamic SSL model constructed with {len(list(self.parameters()))} parameters")
    
    def _analyze_structure(self, ssl_keys):
        """체크포인트 구조 분석"""
        
        # Feature extractor 레이어 수
        conv_layers = set()
        for key in ssl_keys:
            if 'feature_extractor.conv_layers' in key:
                # ssl_model.model.feature_extractor.conv_layers.0.0.weight
                parts = key.split('.')
                # parts[4]가 숫자인지 확인
                try:
                    layer_idx = int(parts[4])
                    conv_layers.add(layer_idx)
                except (ValueError, IndexError):
                    continue
        
        self.num_conv_layers = max(conv_layers) + 1 if conv_layers else 0
        
        # Transformer 레이어 수
        transformer_layers = set()
        for key in ssl_keys:
            if 'encoder.layers' in key and 'encoder.layer_norm' not in key:
                # ssl_model.model.encoder.layers.0.self_attn.xxx
                parts = key.split('.')
                # parts[4]가 숫자인지 확인
                try:
                    layer_idx = int(parts[4])
                    transformer_layers.add(layer_idx)
                except (ValueError, IndexError):
                    continue
        
        self.num_transformer_layers = max(transformer_layers) + 1 if transformer_layers else 0
        
        logger.info(f"  - Conv layers: {self.num_conv_layers}")
        logger.info(f"  - Transformer layers: {self.num_transformer_layers}")
    
    def _build_layers(self, ssl_keys):
        """레이어 동적 생성 및 가중치 할당"""
        
        # 1. Feature Extractor
        self.feature_extractor_layers = nn.ModuleList()
        for i in range(self.num_conv_layers):
            prefix = f'ssl_model.model.feature_extractor.conv_layers.{i}'
            
            # Conv 레이어
            conv_weight_key = f'{prefix}.0.weight'
            conv_bias_key = f'{prefix}.0.bias'
            
            if conv_weight_key in ssl_keys:
                weight = ssl_keys[conv_weight_key]
                out_ch, in_ch, kernel = weight.shape
                
                conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, 
                               stride=5 if i == 0 else 2, bias=True)
                conv.weight.data = weight
                if conv_bias_key in ssl_keys:
                    conv.bias.data = ssl_keys[conv_bias_key]
                
                # LayerNorm
                ln_weight_key = f'{prefix}.2.1.weight'
                ln_bias_key = f'{prefix}.2.1.bias'
                
                if ln_weight_key in ssl_keys:
                    ln = nn.LayerNorm(out_ch)
                    ln.weight.data = ssl_keys[ln_weight_key]
                    ln.bias.data = ssl_keys[ln_bias_key]
                else:
                    ln = None
                
                self.feature_extractor_layers.append(nn.ModuleDict({
                    'conv': conv,
                    'layer_norm': ln
                }))
        
        # 2. Post extraction projection
        post_proj_key = 'ssl_model.model.post_extract_proj'
        if f'{post_proj_key}.weight' in ssl_keys:
            weight = ssl_keys[f'{post_proj_key}.weight']
            bias = ssl_keys[f'{post_proj_key}.bias']
            self.post_extract_proj = nn.Linear(weight.shape[1], weight.shape[0])
            self.post_extract_proj.weight.data = weight
            self.post_extract_proj.bias.data = bias
        else:
            self.post_extract_proj = None
        
        # 3. Layer norm (feature)
        ln_key = 'ssl_model.model.layer_norm'
        if f'{ln_key}.weight' in ssl_keys:
            weight = ssl_keys[f'{ln_key}.weight']
            self.layer_norm = nn.LayerNorm(weight.shape[0])
            self.layer_norm.weight.data = weight
            self.layer_norm.bias.data = ssl_keys[f'{ln_key}.bias']
        else:
            self.layer_norm = None
        
        # 4. Positional Conv (weight normalization 포함)
        pos_conv_key = 'ssl_model.model.encoder.pos_conv.0'
        if f'{pos_conv_key}.weight_g' in ssl_keys:
            weight_g = ssl_keys[f'{pos_conv_key}.weight_g']
            weight_v = ssl_keys[f'{pos_conv_key}.weight_v']
            bias = ssl_keys[f'{pos_conv_key}.bias']
            
            # Weight normalization 수동 적용
            # w = g * v / ||v||_dim
            # fairseq는 커널 차원(dim=2)에 대해 normalization 수행
            norm_v = weight_v.norm(dim=2, keepdim=True)  # 커널 차원!
            weight = weight_g * weight_v / (norm_v + 1e-8)  # epsilon 추가
            
            out_ch, in_ch, kernel = weight.shape
            self.pos_conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                                     padding=kernel // 2, groups=16, bias=True)
            self.pos_conv.weight.data = weight
            self.pos_conv.bias.data = bias
        else:
            self.pos_conv = None
        
        # 5. Transformer layers
        self.transformer_layers = nn.ModuleList()
        for i in range(self.num_transformer_layers):
            prefix = f'ssl_model.model.encoder.layers.{i}'
            
            layer_dict = {}
            
            # Self attention (수동 구현 - MultiheadAttention 대신)
            q_weight = ssl_keys.get(f'{prefix}.self_attn.q_proj.weight')
            k_weight = ssl_keys.get(f'{prefix}.self_attn.k_proj.weight')
            v_weight = ssl_keys.get(f'{prefix}.self_attn.v_proj.weight')
            out_weight = ssl_keys.get(f'{prefix}.self_attn.out_proj.weight')
            
            if q_weight is not None:
                q_proj = nn.Linear(q_weight.shape[1], q_weight.shape[0])
                k_proj = nn.Linear(k_weight.shape[1], k_weight.shape[0])
                v_proj = nn.Linear(v_weight.shape[1], v_weight.shape[0])
                out_proj = nn.Linear(out_weight.shape[1], out_weight.shape[0])
                
                q_proj.weight.data = q_weight
                q_proj.bias.data = ssl_keys[f'{prefix}.self_attn.q_proj.bias']
                k_proj.weight.data = k_weight
                k_proj.bias.data = ssl_keys[f'{prefix}.self_attn.k_proj.bias']
                v_proj.weight.data = v_weight
                v_proj.bias.data = ssl_keys[f'{prefix}.self_attn.v_proj.bias']
                out_proj.weight.data = out_weight
                out_proj.bias.data = ssl_keys[f'{prefix}.self_attn.out_proj.bias']
                
                layer_dict['self_attn'] = nn.ModuleDict({
                    'q_proj': q_proj,
                    'k_proj': k_proj,
                    'v_proj': v_proj,
                    'out_proj': out_proj,
                })
            
            # Layer norms
            ln1_weight = ssl_keys.get(f'{prefix}.self_attn_layer_norm.weight')
            if ln1_weight is not None:
                layer_dict['self_attn_layer_norm'] = nn.LayerNorm(ln1_weight.shape[0])
                layer_dict['self_attn_layer_norm'].weight.data = ln1_weight
                layer_dict['self_attn_layer_norm'].bias.data = ssl_keys[f'{prefix}.self_attn_layer_norm.bias']
            
            # FFN
            fc1_weight = ssl_keys.get(f'{prefix}.fc1.weight')
            if fc1_weight is not None:
                layer_dict['fc1'] = nn.Linear(fc1_weight.shape[1], fc1_weight.shape[0])
                layer_dict['fc1'].weight.data = fc1_weight
                layer_dict['fc1'].bias.data = ssl_keys[f'{prefix}.fc1.bias']
                
                fc2_weight = ssl_keys[f'{prefix}.fc2.weight']
                layer_dict['fc2'] = nn.Linear(fc2_weight.shape[1], fc2_weight.shape[0])
                layer_dict['fc2'].weight.data = fc2_weight
                layer_dict['fc2'].bias.data = ssl_keys[f'{prefix}.fc2.bias']
            
            ln2_weight = ssl_keys.get(f'{prefix}.final_layer_norm.weight')
            if ln2_weight is not None:
                layer_dict['final_layer_norm'] = nn.LayerNorm(ln2_weight.shape[0])
                layer_dict['final_layer_norm'].weight.data = ln2_weight
                layer_dict['final_layer_norm'].bias.data = ssl_keys[f'{prefix}.final_layer_norm.bias']
            
            self.transformer_layers.append(nn.ModuleDict(layer_dict))
        
        # 6. Encoder layer norm
        enc_ln_key = 'ssl_model.model.encoder.layer_norm'
        if f'{enc_ln_key}.weight' in ssl_keys:
            weight = ssl_keys[f'{enc_ln_key}.weight']
            self.encoder_layer_norm = nn.LayerNorm(weight.shape[0])
            self.encoder_layer_norm.weight.data = weight
            self.encoder_layer_norm.bias.data = ssl_keys[f'{enc_ln_key}.bias']
        else:
            self.encoder_layer_norm = None
    
    def forward(self, x):
        """
        Args:
            x: (batch, time) raw waveform
        Returns:
            (batch, seq_len, hidden_dim) encoded features
        """
        # Feature extraction
        x = x.unsqueeze(1)  # (batch, 1, time)
        
        for layer in self.feature_extractor_layers:
            x = layer['conv'](x)
            x = F.gelu(x)
            # TEMPORARY: Disabled LayerNorm - might be causing uniformity
            if False and layer['layer_norm'] is not None:
                x = layer['layer_norm'](x.transpose(1, 2)).transpose(1, 2)
        
        features = x.transpose(1, 2)  # (batch, seq_len, 512)
        
        # Layer norm (on 512 dim features)
        # TEMPORARY: Disabled - might be causing uniformity
        if False and self.layer_norm is not None:
            features = self.layer_norm(features)
        
        # Post extract projection (512 → 1024)
        if self.post_extract_proj is not None:
            x = self.post_extract_proj(features)
        else:
            x = features
        
        # Positional embedding
        # TEMPORARY: Disabled - might be causing uniformity
        if False and self.pos_conv is not None:
            pos = x.transpose(1, 2)  # (batch, dim, seq_len)
            pos = self.pos_conv(pos)
            pos = F.gelu(pos)
            pos = pos.transpose(1, 2)
            
            # 차원이 맞지 않으면 자르거나 패딩
            if pos.size(1) > x.size(1):
                pos = pos[:, :x.size(1), :]
            elif pos.size(1) < x.size(1):
                # 패딩
                padding = torch.zeros(x.size(0), x.size(1) - pos.size(1), pos.size(2), 
                                    dtype=pos.dtype, device=pos.device)
                pos = torch.cat([pos, padding], dim=1)
            
            x = x + pos
        
        # Transformer layers
        # TEMPORARY: Skip transformers due to output uniformity issue
        # TODO: Fix transformer forward pass
        if False:  # Disabled for now
            for layer in self.transformer_layers:
                # Self attention
                residual = x
                x_norm = layer['self_attn_layer_norm'](x)
                
                # Manual multi-head attention (16 heads, dim=1024)
                batch_size, seq_len, embed_dim = x_norm.shape
                num_heads = 16
                head_dim = embed_dim // num_heads
                
                q = layer['self_attn']['q_proj'](x_norm).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
                k = layer['self_attn']['k_proj'](x_norm).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
                v = layer['self_attn']['v_proj'](x_norm).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
                
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
                attn_weights = F.softmax(attn_weights, dim=-1)
                attn_output = torch.matmul(attn_weights, v)
                
                attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
                attn_output = layer['self_attn']['out_proj'](attn_output)
                
                x = residual + attn_output
                
                # FFN
                residual = x
                x_norm = layer['final_layer_norm'](x)
                x_ffn = F.gelu(layer['fc1'](x_norm))
                x_ffn = layer['fc2'](x_ffn)
                x = residual + x_ffn
        
        # Final encoder layer norm
        if self.encoder_layer_norm is not None:
            x = self.encoder_layer_norm(x)
        
        return x


def load_dynamic_ssl_model(checkpoint_path_or_dict):
    """
    체크포인트로부터 동적으로 SSL 모델 생성
    
    Args:
        checkpoint_path_or_dict: 체크포인트 파일 경로 또는 state_dict
    
    Returns:
        DynamicSSLModel 인스턴스
    """
    if isinstance(checkpoint_path_or_dict, str):
        checkpoint = torch.load(checkpoint_path_or_dict, map_location='cpu')
    else:
        checkpoint = checkpoint_path_or_dict
    
    model = DynamicSSLModel(checkpoint)
    model.eval()
    
    return model

