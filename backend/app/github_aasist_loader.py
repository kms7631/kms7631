import sys
from pathlib import Path
from types import SimpleNamespace
import logging

import torch
import torch.nn as nn

"""
GitHub 원본 SSL_Anti-spoofing 레포의 AASIST-SSL 모델을 그대로 로드해서
우리 FastAPI 백엔드에서 사용할 수 있게 하는 래퍼.

- backend/SSL_Anti-spoofing/model.py 의 Model 클래스를 그대로 사용
- checkpoint(예: models/LA_model.pth)를 원본 코드와 동일하게 load_state_dict로 로드
- fairseq는 레포 안에 vendored 되어 있으므로 해당 경로를 sys.path 에 추가해서 사용
"""

logger = logging.getLogger(__name__)


def _prepare_sys_path() -> None:
    """
    Python import 경로에 GitHub 레포와 vendored fairseq를 추가.
    """
    base_dir = Path(__file__).resolve().parent.parent  # backend/
    repo_dir = base_dir / "SSL_Anti-spoofing"
    fairseq_root = repo_dir / "fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1"

    # vendored fairseq가 우선 사용되도록 sys.path 앞쪽에 추가
    if fairseq_root.exists():
        fairseq_path = str(fairseq_root)
        if fairseq_path not in sys.path:
            sys.path.insert(0, fairseq_path)
    else:
        logger.warning("Fairseq directory not found inside SSL_Anti-spoofing; 'import fairseq' may fail.")

    # SSL_Anti-spoofing 루트 추가 (여기 안에 model.py 가 있음)
    repo_path = str(repo_dir)
    if repo_dir.exists() and repo_path not in sys.path:
        sys.path.insert(0, repo_path)


class GithubAASISTWrapper(nn.Module):
    """
    GitHub 원본 `Model`을 감싸는 간단한 래퍼.

    - 입력: (batch, 1, time) 또는 (batch, time)
    - 출력: (batch, 2) logits  [bonafide, spoof]
    """

    def __init__(self, checkpoint_path: Path, device: torch.device):
        super().__init__()
        _prepare_sys_path()

        try:
            # SSL_Anti-spoofing/model.py 안의 Model 클래스
            import model as github_model  # type: ignore
        except Exception as e:  # pragma: no cover - import error logging
            logger.error(f"GitHub model import 실패: {e}")
            raise

        self.device = device

        # 원본 Model 은 args, device 를 인자로 받지만, 현재 코드에서는 args 를 사용하지 않음
        dummy_args = SimpleNamespace()
        logger.info("⚙️  Initializing GitHub AASIST-SSL Model(Model from SSL_Anti-spoofing/model.py)")
        self.model = github_model.Model(dummy_args, device=self.device)

        # checkpoint 로드 (원본 main_SSL_LA.py 와 동일한 방식)
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"GitHub AASIST checkpoint not found: {checkpoint_path}")

        state = torch.load(checkpoint_path, map_location=self.device)

        # 원본 코드는 torch.load(args.model_path) 를 그대로 load_state_dict 에 넣음
        # 여기서도 동일하게 처리
        if isinstance(state, dict) and "state_dict" in state:
            state_dict = state["state_dict"]
        else:
            state_dict = state

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            logger.warning(f"GitHub AASIST state_dict 불일치 - missing: {len(missing)}, unexpected: {len(unexpected)}")
            logger.debug(f"Missing keys: {missing}")
            logger.debug(f"Unexpected keys: {unexpected}")
        else:
            logger.info("✅ GitHub AASIST weights loaded successfully (no missing/unexpected keys)")

        self.model.to(self.device)
        self.model.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, time) 또는 (batch, time)
        Returns:
            (batch, 2) logits
        """
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)  # (batch, time)
        return self.model(x.to(self.device))


def create_github_aasist_model(model_path: Path, device: torch.device) -> GithubAASISTWrapper:
    """
    외부에서 호출하는 편의 함수.
    """
    return GithubAASISTWrapper(model_path, device=device)


