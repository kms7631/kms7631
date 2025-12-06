"""
AASIST-SSL 체크포인트 구조 확인 스크립트
"""
import torch
from pathlib import Path
import sys

def check_checkpoint(checkpoint_path):
    """체크포인트 파일 구조 분석"""
    print(f"\n{'='*80}")
    print(f"체크포인트 분석: {checkpoint_path}")
    print(f"{'='*80}\n")
    
    if not checkpoint_path.exists():
        print(f"❌ 파일이 존재하지 않습니다: {checkpoint_path}")
        return
    
    try:
        # 체크포인트 로드
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # 타입 확인
        print(f"📦 체크포인트 타입: {type(checkpoint)}")
        
        if isinstance(checkpoint, dict):
            print(f"📋 총 키 개수: {len(checkpoint)}")
            print("\n" + "="*80)
            print("주요 키 구조:")
            print("="*80 + "\n")
            
            # 키를 그룹으로 분류
            key_groups = {}
            for key in checkpoint.keys():
                # 첫 번째 점(.) 이전의 prefix 추출
                if '.' in key:
                    prefix = key.split('.')[0]
                else:
                    prefix = key
                
                if prefix not in key_groups:
                    key_groups[prefix] = []
                key_groups[prefix].append(key)
            
            # 그룹별로 출력
            for prefix, keys in sorted(key_groups.items()):
                print(f"\n🔹 {prefix.upper()} ({len(keys)} keys)")
                print("-" * 60)
                
                # 처음 5개와 마지막 2개 키 출력
                if len(keys) <= 7:
                    for key in keys:
                        shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                        dtype = checkpoint[key].dtype if hasattr(checkpoint[key], 'dtype') else type(checkpoint[key])
                        print(f"  {key:50s} {str(shape):20s} {dtype}")
                else:
                    for key in keys[:5]:
                        shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                        dtype = checkpoint[key].dtype if hasattr(checkpoint[key], 'dtype') else type(checkpoint[key])
                        print(f"  {key:50s} {str(shape):20s} {dtype}")
                    print(f"  ... ({len(keys) - 7} more keys)")
                    for key in keys[-2:]:
                        shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                        dtype = checkpoint[key].dtype if hasattr(checkpoint[key], 'dtype') else type(checkpoint[key])
                        print(f"  {key:50s} {str(shape):20s} {dtype}")
            
            # 중요 컴포넌트 확인
            print("\n" + "="*80)
            print("🔍 중요 컴포넌트 체크:")
            print("="*80 + "\n")
            
            ssl_keys = [k for k in checkpoint.keys() if 'ssl_model' in k.lower() or 'wav2vec' in k.lower()]
            encoder_keys = [k for k in checkpoint.keys() if 'encoder' in k.lower() or 'resnet' in k.lower()]
            gat_keys = [k for k in checkpoint.keys() if 'gat' in k.lower() or 'graph' in k.lower()]
            attention_keys = [k for k in checkpoint.keys() if 'attention' in k.lower() and 'gat' not in k.lower()]
            output_keys = [k for k in checkpoint.keys() if 'out_layer' in k.lower() or 'output' in k.lower() or 'fc' in k.lower() or 'classifier' in k.lower()]
            
            print(f"✓ SSL Frontend (Wav2vec2):    {len(ssl_keys):3d} keys {'✅' if ssl_keys else '❌'}")
            print(f"✓ Encoder (ResNet):            {len(encoder_keys):3d} keys {'✅' if encoder_keys else '❌'}")
            print(f"✓ Graph Attention Layers:      {len(gat_keys):3d} keys {'✅' if gat_keys else '❌'}")
            print(f"✓ Attention Module:            {len(attention_keys):3d} keys {'✅' if attention_keys else '❌'}")
            print(f"✓ Output Layer:                {len(output_keys):3d} keys {'✅' if output_keys else '❌'}")
            
            # Output layer 차원 확인
            if output_keys:
                print(f"\n📊 Output Layer 구조:")
                for key in output_keys:
                    if hasattr(checkpoint[key], 'shape'):
                        print(f"  {key}: {checkpoint[key].shape}")
            
            # SSL model 일부 키 출력
            if ssl_keys:
                print(f"\n🎯 SSL Frontend 키 샘플 (처음 10개):")
                for key in ssl_keys[:10]:
                    shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                    print(f"  {key:60s} {shape}")
            
            # Encoder 키 일부 출력
            if encoder_keys:
                print(f"\n🏗️ Encoder 키 샘플 (처음 10개):")
                for key in encoder_keys[:10]:
                    shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                    print(f"  {key:60s} {shape}")
            
            # GAT 키 일부 출력
            if gat_keys:
                print(f"\n🕸️ Graph Attention 키 샘플:")
                for key in gat_keys[:10]:
                    shape = checkpoint[key].shape if hasattr(checkpoint[key], 'shape') else 'N/A'
                    print(f"  {key:60s} {shape}")
        
        else:
            print(f"⚠️ 체크포인트가 딕셔너리가 아닙니다: {type(checkpoint)}")
        
        print("\n" + "="*80)
        print("분석 완료")
        print("="*80 + "\n")
        
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 모델 파일 경로
    model_dir = Path("models")
    
    models_to_check = [
        model_dir / "Best_LA_model_for_DF.pth",
        model_dir / "LA_model.pth"
    ]
    
    for model_path in models_to_check:
        if model_path.exists():
            check_checkpoint(model_path)
        else:
            print(f"\n⚠️ 파일이 없습니다: {model_path}")

