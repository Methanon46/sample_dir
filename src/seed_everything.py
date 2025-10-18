import os
import random
import numpy as np
import torch

def seed_everything(seed: int):
    """
    指定されたシード値で、Python, NumPy, PyTorchの乱数シードを固定する。
    CUDA (NVIDIA GPU) および MPS (Apple Silicon GPU) の有無を自動検出し、
    それぞれに対応したシード固定と決定論的動作の設定を行う。

    Args:
        seed (int): 固定するシード値
    """
    
    # 1. 基本的なライブラリのシード固定
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    # 2. PyTorch (CPU) のシード固定
    torch.manual_seed(seed)
    
    # 3. CUDA (NVIDIA GPU) が利用可能な場合のシード固定
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 複数のGPUがある場合
        
        # 決定論的動作の強制
        # 注意: これにより再現性が高まるが、計算速度が低下する可能性がある
        torch.backends.cudnn.deterministic = True
        
        # cuDNNのベンチマークモード
        # Falseに設定 (Trueだと入力サイズによって異なるアルゴリズムが選ばれ、非決定論的になる)
        torch.backends.cudnn.benchmark = False
        
    # 4. MPS (Apple Silicon GPU) が利用可能な場合のシード固定
    # hasattrでtorch.backends.mpsが存在するかを確認し、その後is_available()を呼ぶ
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    # 5. PyTorchの決定論的アルゴリズムの使用を強制 (バージョン 1.8.0 以降)
    # これにより、一部の操作がCPU上でも決定論的になる
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)
        # 決定論的アルゴリズム使用時に必要な環境変数 (CUDA関連)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# --- モジュールインポート時に自動実行 ---

# 1. デフォルトのシード値を設定
DEFAULT_SEED = 42

# 2. 環境変数 'SEED_EVERYTHING_SEED' からシード値を取得
#    設定されていない場合はデフォルト値 (42) を使用
try:
    seed_value = int(os.environ.get('SEED_EVERYTHING_SEED', DEFAULT_SEED))
except ValueError:
    print(f"Warning: Invalid SEED_EVERYTHING_SEED. Using default seed {DEFAULT_SEED}.")
    seed_value = DEFAULT_SEED

# 3. シード固定関数を実行
seed_everything(seed_value)

# 4. (任意) シードが固定されたことをコンソールに表示
# print(f"Global seed set to {seed_value}")