import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
import numpy as np

# --- 1. デバイスの確認 (MPS) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"✅ MPS (Apple GPU) が利用可能です。デバイス: {device}")
else:
    device = torch.device("cpu")
    print("⚠️ MPSが利用できません。CPUを使用します。")

# --- 2. MNISTデータの準備 (PIL Imageとしてロード) ---
# 後で変換処理を動的に行うため、ここでは transform=None にします
try:
    mnist_data = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=None)
except Exception as e:
    print(f"MNISTデータのダウンロード/ロードに失敗しました: {e}")
    print("ネットワーク接続を確認するか、既存の './data' フォルダを削除してみてください。")
    exit()

# データを数字ごとに整理 (PIL Imageのまま)
data_by_label = [[] for _ in range(10)]
for img, label in mnist_data:
    data_by_label[label].append(img)

print(f"MNISTデータの準備完了。合計{len(mnist_data)}枚。")

# --- 3. 仮想MILデータセットクラスの定義 (Bagサイズ固定) ---
class VirtualMILDataset(Dataset):
    """
    仮想マルチモーダルMILデータセット (バッグサイズ固定)
    """
    def __init__(self, num_bags=1000, bag_size=100):
        self.num_bags = num_bags
        self.bag_size = bag_size # 固定サイズ
        
        # 共通の変換処理
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize((0.1307,), (0.3081,)) # MNISTの標準正規化
        
        self.bags = []
        self.tabular_data = []
        self.labels = []
        
        self._create_dataset()

    def _create_dataset(self):
        print(f"{self.num_bags}個の仮想バッグ（サイズ{self.bag_size}）を作成します...")
        
        for i in range(self.num_bags):
            # 属性データ1: バッグごとのseed値
            bag_seed = i 
            np.random.seed(bag_seed) # Python/Numpyの乱数シード
            # torch.manual_seed(bag_seed) # torchの乱数はこちら

            # 1. ターゲットとなる数字を決定 (0-9)
            target_digit = np.random.randint(0, 10)
            
            # 2. 正解ラベル (0-4なら0, 5-9なら1)
            label = 0 if target_digit <= 4 else 1

            # 3. 属性データ2: 白黒反転フィルタの使用（確率0.7）
            use_invert = np.random.rand() < 0.7
            
            # 4. バッグ（スライス群）の作成
            bag_images = []
            
            for _ in range(self.bag_size): # 固定回数ループ
                # 確率的にターゲット数字を高く抽出
                if np.random.rand() < 0.6: # 60%の確率でターゲット数字
                    digit_to_sample = target_digit
                else: # 40%の確率で他の数字（ノイズ）
                    digit_to_sample = np.random.randint(0, 10)
                
                # 画像をランダムに取得 (PIL Image)
                img_idx = np.random.randint(0, len(data_by_label[digit_to_sample]))
                pil_img = data_by_label[digit_to_sample][img_idx]
                
                # PIL -> Tensor
                img_tensor = self.to_tensor(pil_img)
                
                # 属性データに基づいてフィルタ（白黒反転）を適用
                if use_invert:
                    img_tensor = TF.invert(img_tensor)
                
                # 最後に正規化
                img_tensor_normalized = self.normalize(img_tensor)
                
                bag_images.append(img_tensor_normalized)
            
            # (bag_size, C, H, W) のテンソルにまとめる
            self.bags.append(torch.stack(bag_images)) # (100, 1, 28, 28)
            
            # 属性データ (seed値, フィルタ使用(1 or 0))
            self.tabular_data.append(torch.tensor([float(bag_seed), 1.0 if use_invert else 0.0], dtype=torch.float32)) # (2,)
            
            # ラベル (2クラス分類用)
            self.labels.append(torch.tensor(label, dtype=torch.float32).unsqueeze(0)) # (1,)

    def __len__(self):
        return self.num_bags

    def __getitem__(self, idx):
        # バッグ、属性データ、ラベルを返す
        return self.bags[idx], self.tabular_data[idx], self.labels[idx]

# --- 4. DataLoaderの実装 ---
BATCH_SIZE = 32 # バッチサイズは任意

# データセットのインスタンス化
# (データセットの作成は__init__内で行われる)
train_dataset = VirtualMILDataset(num_bags=1000, bag_size=100)

# DataLoaderのインスタンス化
# バッグサイズが固定なので、カスタムcollate_fnは不要
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True, # 学習時には通常True
    num_workers=0 # MPS使用時は0推奨
)

print("\n--- 5. DataLoaderの動作確認 ---")

# 1バッチ分のデータを取得してみる
try:
    # iter()でイテレータを作成し、next()で最初のバッチを取得
    batch_bags, batch_tabular, batch_labels = next(iter(train_loader))

    print(f"バッチサイズ: {BATCH_SIZE}")
    print(f"取得したバッチの形状 (CPU):")
    print(f"  画像バッグ (Batch, BagSize, C, H, W): {batch_bags.shape}")
    print(f"  属性データ (Batch, TabularFeatures):   {batch_tabular.shape}")
    print(f"  ラベル (Batch, Label):               {batch_labels.shape}")

    # --- MPSデバイスへの転送 ---
    print(f"\nバッチを '{device}' デバイスに転送します...")
    batch_bags = batch_bags.to(device)
    batch_tabular = batch_tabular.to(device)
    batch_labels = batch_labels.to(device)

    print(f"取得したバッチの形状 ({device}):")
    print(f"  画像バッグ (デバイス): {batch_bags.shape} on {batch_bags.device}")
    print(f"  属性データ (デバイス):   {batch_tabular.shape} on {batch_tabular.device}")
    print(f"  ラベル (デバイス):       {batch_labels.shape} on {batch_labels.device}")
    
    print("\n✅ DataLoaderは正常に動作しています。")
    print("この 'train_loader' を使ってモデルの学習ループを開始できます。")

except Exception as e:
    print(f"\n❌ DataLoaderのテスト中にエラーが発生しました: {e}")