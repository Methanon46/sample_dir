import comet_ml  # Comet MLをインポート

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader, random_split
from torchinfo import summary
from tensorboardX import SummaryWriter

from timm.scheduler import CosineLRScheduler
import seed_everything

import pandas as pd
import numpy as np
import json

import sys
from tqdm import tqdm # 学習の進捗表示
# 必要モジュールのインポート
import os
from dotenv import load_dotenv
# .envファイルの内容を読み込見込む
load_dotenv()
# os.environを用いて環境変数を表示させます
print(os.environ['COMET_API_KEY'])

# --- 0. Comet ML 実験の初期化 ---
try:
    # COMET_API_KEYが環境変数に設定されていれば自動で読み込まれます
    # COMET_PROJECT_NAME, COMET_WORKSPACE も環境変数で設定可能
    experiment = comet_ml.Experiment(
        project_name="mil-mnist-experiment" # プロジェクト名を指定
    )
    print("✅ Comet ML experiment initialized.")
except ImportError:
    print("❌ 'comet_ml' がインストールされていません。'pip install comet-ml' を実行してください。")
    sys.exit(1)
except Exception as e:
    print(f"❌ Comet MLの初期化に失敗しました: {e}")
    print("APIキーが正しく設定されているか確認してください。")
    sys.exit(1)

# --- 1. デバイスの確認 (MPS) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"✅ MPS (Apple GPU) が利用可能です。デバイス: {device}")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ CUDA (NVIDIA GPU) が利用可能です。デバイス: {device}")
else:
    device = torch.device("cpu")
    print("⚠️ GPUが利用できません。CPUを使用します。")

# --- 2. MNISTデータの準備 (PIL Imageとしてロード) ---
try:
    mnist_data = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=None)
except Exception as e:
    print(f"MNISTデータのダウンロード/ロードに失敗しました: {e}")
    sys.exit(1)

# データを数字ごとに整理 (PIL Imageのまま)
data_by_label = [[] for _ in range(10)]
for img, label in mnist_data:
    data_by_label[label].append(img)
print(f"MNISTデータの準備完了。合計{len(mnist_data)}枚。")

# --- 3. 仮想MILデータセットクラスの定義 (陽性率コントロール版) ---
class VirtualMILDataset(Dataset):
    def __init__(self, num_bags=1000, bag_size=100, positive_ratio=0.5):
        """
        Args:
            num_bags (int): 作成するバッグの総数
            bag_size (int): 1バッグあたりのインスタンス（画像）数
            positive_ratio (float): バッグのラベルが1（陽性）である割合 (0.0 ~ 1.0)
            random_seed (int, optional): 乱数シード。再現性のために使用。
        """
        self.num_bags = num_bags
        self.bag_size = bag_size 
        self.positive_ratio = positive_ratio
        
        
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize((0.1307,), (0.3081,))
        self.bags = []
        self.tabular_data = []
        self.labels = []
        
        # データセット作成の実行
        self._create_dataset()

    def _create_dataset(self):
        print(f"{self.num_bags}個の仮想バッグ（サイズ{self.bag_size}、陽性率{self.positive_ratio}）を作成します...")
        
        # 1. 必要な陽性・陰性バッグの数を計算
        num_positive_bags = int(self.num_bags * self.positive_ratio)
        num_negative_bags = self.num_bags - num_positive_bags

        # 2. 作成するバッグのラベルリストを作成
        # [0, 0, ..., 1, 1, ...] というリストを作る
        target_labels = [0] * num_negative_bags + [1] * num_positive_bags
        
        # 3. リストをシャッフルし、バッグの生成順序をランダムにする
        np.random.shuffle(target_labels)

        # 4. 事前に決めたラベルに基づいてバッグを生成
        for label in target_labels:
            
            # 5. ラベルからtarget_digitを決定する
            # ラベルが0なら、ターゲット数字は 0-4
            # ラベルが1なら、ターゲット数字は 5-9
            if label == 0:
                target_digit = np.random.randint(0, 5) # 0, 1, 2, 3, 4 のいずれか
            else:
                target_digit = np.random.randint(5, 10) # 5, 6, 7, 8, 9 のいずれか

            # --- (以下は元のコードとほぼ同じ) ---
            
            use_invert = np.random.rand() < 0.7
            bag_images = []
            
            for _ in range(self.bag_size):
                # 60%の確率でターゲット数字を、40%の確率でランダムな数字を選ぶ
                digit_to_sample = target_digit if np.random.rand() < 0.6 else np.random.randint(0, 10)
                
                # data_by_labelからランダムに画像を選択
                img_idx = np.random.randint(0, len(data_by_label[digit_to_sample]))
                pil_img = data_by_label[digit_to_sample][img_idx]
                
                # 画像の前処理
                img_tensor = self.to_tensor(pil_img)
                if use_invert:
                    img_tensor = TF.invert(img_tensor)
                img_tensor_normalized = self.normalize(img_tensor)
                bag_images.append(img_tensor_normalized)
            
            self.bags.append(torch.stack(bag_images)) # (bag_size, 1, 28, 28)
            self.tabular_data.append(torch.tensor([np.random.rand(), 1.0 if use_invert else 0.0], dtype=torch.float32))
            self.labels.append(torch.tensor(label, dtype=torch.float32).unsqueeze(0))
        
        print("データセット作成完了。")
        # 実際のラベル比率を確認
        label_counts = np.bincount([int(l.item()) for l in self.labels])
        if len(label_counts) == 1: # 0か1のどちらかしかない場合
            if target_labels[0] == 0:
                print(f"ラベル 0: {label_counts[0]}個, ラベル 1: 0個")
            else:
                print(f"ラベル 0: 0個, ラベル 1: {label_counts[0]}個")
        else:
             print(f"ラベル 0: {label_counts[0]}個, ラベル 1: {label_counts[1]}個")

    def __len__(self):
        return self.num_bags

    def __getitem__(self, idx):
        return self.bags[idx], self.tabular_data[idx], self.labels[idx]

# --- 3. データセットを画像とCSVで保存する関数 ---
def save_mil_dataset_preview(dataset, num_bags_to_save, base_dir):
    """
    データセットの最初の数バッグを画像ファイルとメタデータCSVとして保存する
    
    Args:
        dataset (Dataset): 保存対象のVirtualMILDatasetインスタンス
        num_bags_to_save (int): 保存するバッグの数
        base_dir (str): 保存先のベースディレクトリ名
    """
    # 正規化を元に戻すための平均と標準偏差
    mean = 0.1307
    std = 0.3081
    
    # ベースディレクトリを作成
    os.makedirs(base_dir, exist_ok=True)
    print(f"'{base_dir}' ディレクトリにデータセットのプレビューを保存します...")

    metadata_list = []

    # 指定された数のバッグをループ処理
    for i in range(min(num_bags_to_save, len(dataset))):
        # データセットからi番目のバッグを取得
        bag_tensors, tabular_data, label = dataset[i]
        
        # バッグごとのサブディレクトリを作成
        bag_dir = os.path.join(base_dir, f"bag_{i}")
        os.makedirs(bag_dir, exist_ok=True)
        
        # メタデータを辞書形式で収集
        metadata = {
            'bag_id': i,
            'label': int(label.item()),
            'random_attribute': tabular_data[0].item(),
            'is_inverted': int(tabular_data[1].item()),
            'directory': bag_dir
        }
        metadata_list.append(metadata)

        # バッグ内の各画像を保存
        for j, img_tensor in enumerate(bag_tensors):
            # 1. 正規化を元に戻す (un-normalize)
            unnormalized_tensor = img_tensor * std + mean
            
            # 2. TensorをPIL Imageに変換
            #    clamp(0, 1)で値を0-1の範囲に収める
            img = TF.to_pil_image(unnormalized_tensor.clamp(0, 1))
            
            # 3. 画像を保存
            img_path = os.path.join(bag_dir, f"instance_{j}.png")
            img.save(img_path)

    # 収集したメタデータをDataFrameに変換
    df = pd.DataFrame(metadata_list)
    
    # CSVファイルとして保存
    csv_path = os.path.join(base_dir, "metadata.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"完了: {num_bags_to_save}個のバッグの画像とメタデータを保存しました。")
    print(f"メタデータファイル: {csv_path}")

# --- 4. MILモデルの定義 (Gated Attention) ---

class InstanceEncoder(nn.Module):
    """MNISTスライス(28x28)から特徴量を抽出するCNN"""
    def __init__(self, feature_dim=128):
        super(InstanceEncoder, self).__init__()
        self.feature_dim = feature_dim
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # 28x28 -> 14x14
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # 14x14 -> 7x7
        
        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 256),
            nn.ReLU(),
            nn.Linear(256, self.feature_dim),
            nn.ReLU()
        )
        
    def forward(self, x):
        # x shape: (B * BagSize, C, H, W)
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc(x) # (B * BagSize, feature_dim)
        return x

class AttributeEncoder(nn.Module):
    """属性データ(2次元)から特徴量を抽出するMLP"""
    def __init__(self, input_dim=2, feature_dim=128):
        super(AttributeEncoder, self).__init__()
        self.feature_dim = feature_dim
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.feature_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        # x shape: (B, input_dim)
        return self.fc(x) # (B, feature_dim)

class GatedAttention(nn.Module):
    """属性データでゲートをかけるアテンション機構"""
    def __init__(self, feature_dim=128):
        super(GatedAttention, self).__init__()
        self.feature_dim = feature_dim
        
        # Gated Attention Layers
        self.V_h = nn.Linear(feature_dim, feature_dim, bias=False)
        self.V_t = nn.Linear(feature_dim, feature_dim, bias=False)
        self.W_a = nn.Linear(feature_dim, 1, bias=False) # アテンションスコア

    def forward(self, h_instance, h_tabular):
        # h_instance (画像特徴): (B, BagSize, feature_dim)
        # h_tabular (属性特徴): (B, feature_dim)
        
        B, K, D = h_instance.shape
        
        # 1. 属性特徴を拡張 (B, feature_dim) -> (B, 1, feature_dim)
        h_tab_expanded = h_tabular.unsqueeze(1)
        
        # 2. 特徴量の射影
        h_i_proj = self.V_h(h_instance) # (B, K, D)
        h_t_proj = self.V_t(h_tab_expanded) # (B, 1, D)
        
        # 3. ゲート機構 (要素ごとの積)
        # h_t_projがブロードキャストされ、全インスタンスに適用される
        gated_features = torch.tanh(h_i_proj * h_t_proj) # (B, K, D)
        
        # 4. アテンションスコアの計算
        attention_scores = self.W_a(gated_features) # (B, K, 1)
        
        # 5. アテンション重みの計算 (Softmax)
        attention_weights = F.softmax(attention_scores, dim=1) # (B, K, 1)
        
        return attention_weights

class MultimodalMILModel(nn.Module):
    def __init__(self, img_feature_dim=128, tab_feature_dim=128, dropout=0.3):
        super(MultimodalMILModel, self).__init__()
        self.img_feature_dim = img_feature_dim
        self.tab_feature_dim = tab_feature_dim

        # 1. 各エンコーダ
        self.instance_encoder = InstanceEncoder(feature_dim=img_feature_dim)
        self.attribute_encoder = AttributeEncoder(input_dim=2, feature_dim=tab_feature_dim)
        
        # 2. アテンション
        # (簡単化のため、img_feature_dimとtab_feature_dimは同一と仮定)
        assert img_feature_dim == tab_feature_dim
        self.attention = GatedAttention(feature_dim=img_feature_dim)
        
        # 3. 最終分類器 (MLP)
        self.classifier = nn.Sequential(
            nn.Linear(img_feature_dim + tab_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1) # 2クラス分類のためのLogits
        )

    def forward(self, x_bag, x_tab):
        # x_bag (画像): (B, BagSize, C, H, W)
        # x_tab (属性): (B, TabFeatures)
        
        B, K, C, H, W = x_bag.shape
        
        # --- 画像側 ---
        # 1. (B, K, C, H, W) -> (B*K, C, H, W)
        x_bag_flat = x_bag.view(B * K, C, H, W)
        
        # 2. インスタンス特徴抽出
        h_instance_flat = self.instance_encoder(x_bag_flat) # (B*K, D_img)
        
        # 3. (B*K, D_img) -> (B, K, D_img)
        h_instance = h_instance_flat.view(B, K, self.img_feature_dim)
        
        # --- 属性側 ---
        # 1. 属性特徴抽出
        h_tabular = self.attribute_encoder(x_tab) # (B, D_tab)
        
        # --- 融合 (Gated Attention) ---
        # 1. アテンション重みの計算
        attention_weights = self.attention(h_instance, h_tabular) # (B, K, 1)
        
        # 2. 画像特徴の集約 (重み付き和)
        # (B, K, 1) * (B, K, D_img) -> (B, K, D_img)
        # torch.sum(..., dim=1) -> (B, D_img)
        H_img_agg = torch.sum(attention_weights * h_instance, dim=1)
        
        # --- 分類 ---
        # 1. 最終特徴ベクトルの連結
        H_final = torch.cat([H_img_agg, h_tabular], dim=1) # (B, D_img + D_tab)
        
        # 2. 予測
        logits = self.classifier(H_final) # (B, 1)
        
        return logits, attention_weights


# --- 5. 学習の準備 ---

# ハイパーパラメータ
HP = {
    "NUM_BAGS": 2000,
    "BAG_SIZE": 100,
    "POSITIVE_RATIO": 0.4,
    "BATCH_SIZE": 128,
    "EPOCHS": 20,
    "LR": 1e-4,
    "IMG_FEATURE_DIM": 128,
    "TAB_FEATURE_DIM": 128,
    "DROPOUT": 0.1,
    "VAL_SPLIT": 0.2, # ★ 2. 検証データの割合 (20%)
    "SEED": 42       # ★ 3. 分割を固定するためのシード
}

# Comet MLにハイパーパラメータを記録
experiment.log_parameters(HP)

# ★ 4. まず「全データセット」を作成
full_dataset = VirtualMILDataset(num_bags=HP["NUM_BAGS"], bag_size=HP["BAG_SIZE"],positive_ratio=HP["POSITIVE_RATIO"])
print(f"\nTotal dataset created: {len(full_dataset)} bags.")

# 最初の5バッグ分を画像とCSVで出力
save_mil_dataset_preview(
    dataset=full_dataset, 
    num_bags_to_save=5, 
    base_dir="mnist_mil_dataset_test"
)

# ★ 5. 訓練用と検証用に分割
dataset_size = len(full_dataset)
val_size = int(dataset_size * HP["VAL_SPLIT"])
train_size = dataset_size - val_size

train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

print(f"Train/Validation split: {train_size} train, {val_size} val")
experiment.log_parameter("train_size", train_size)
experiment.log_parameter("val_size", val_size)

# ★ 6. 訓練用と検証用のDataLoaderをそれぞれ作成
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=HP["BATCH_SIZE"],
    shuffle=True, # 訓練データはシャッフル
    num_workers=0
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=HP["BATCH_SIZE"],
    shuffle=False, # 検証データはシャッフル不要
    num_workers=0
)
print("\n✅ Train/Validation DataLoaderの準備完了。")

# モデル、損失関数、オプティマイザ
model = MultimodalMILModel(
    img_feature_dim=HP["IMG_FEATURE_DIM"],
    tab_feature_dim=HP["TAB_FEATURE_DIM"],
    dropout=HP["DROPOUT"]
).to(device)

criterion = nn.BCEWithLogitsLoss() 
optimizer = optim.AdamW(model.parameters(), lr=HP["LR"])
# timmのCosineLR scheduling
# t_initioal = total epoch
scheduler = CosineLRScheduler(optimizer, t_initial=HP["EPOCHS"], lr_min=HP["LR"], 
                              warmup_t=HP["EPOCHS"] // 4, warmup_lr_init=5e-5, warmup_prefix=True)

# (Comet MLへのグラフ記録コード ... log_graph ... はここに)
print("Comet MLにモデルグラフを記録します...")
try:
    dummy_bag = torch.randn(1, HP["BAG_SIZE"], 1, 28, 28).to(device)
    dummy_tab = torch.randn(1, 2).to(device) 
    experiment.log_graph(model, (dummy_bag, dummy_tab))
    print("✅ モデルグラフを記録しました。")
except Exception as e:
    print(f"⚠️ モデルグラフの記録に失敗しました: {e}. 学習は続行します。")


# --- 6. 学習ループの実行 (★ 修正) ---

print("🚀 学習を開始します...")
global_step = 0

for epoch in range(HP["EPOCHS"]):
    experiment.log_current_epoch(epoch)
    
    # --- 訓練フェーズ ---
    model.train() # モデルを学習モードに
    train_loss = 0.0
    train_correct_preds = 0
    train_total_preds = 0
    
    pbar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{HP['EPOCHS']} [Train]", unit="batch")
    
    for batch_bags, batch_tabular, batch_labels in pbar_train:
        batch_bags = batch_bags.to(device)
        batch_tabular = batch_tabular.to(device)
        batch_labels = batch_labels.to(device)
        
        optimizer.zero_grad()
        logits, _ = model(batch_bags, batch_tabular)
        loss = criterion(logits, batch_labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        preds = torch.sigmoid(logits) > 0.5
        train_correct_preds += (preds == batch_labels).sum().item()
        train_total_preds += batch_labels.size(0)
        
        experiment.log_metric("batch_loss", loss.item(), step=global_step)
        global_step += 1
        pbar_train.set_postfix(loss=f"{loss.item():.4f}")
        
    # エポックごとの訓練メトリクス
    epoch_train_loss = train_loss / len(train_loader)
    epoch_train_acc = train_correct_preds / train_total_preds
    experiment.log_metric("train_loss", epoch_train_loss, epoch=epoch)
    experiment.log_metric("train_accuracy", epoch_train_acc, epoch=epoch)

    # --- 検証フェーズ ---
    model.eval() # モデルを評価モードに (Dropoutなどを無効化)
    val_loss = 0.0
    val_correct_preds = 0
    val_total_preds = 0
    
    pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{HP['EPOCHS']} [Valid]", unit="batch", leave=False)

    with torch.no_grad(): # 勾配計算を無効化
        for batch_bags, batch_tabular, batch_labels in pbar_val:
            batch_bags = batch_bags.to(device)
            batch_tabular = batch_tabular.to(device)
            batch_labels = batch_labels.to(device)
            
            logits, _ = model(batch_bags, batch_tabular)
            loss = criterion(logits, batch_labels)
            
            val_loss += loss.item()
            preds = torch.sigmoid(logits) > 0.5
            val_correct_preds += (preds == batch_labels).sum().item()
            val_total_preds += batch_labels.size(0)
            pbar_val.set_postfix(loss=f"{loss.item():.4f}")

    # エポックごとの検証メトリクス
    epoch_val_loss = val_loss / len(val_loader)
    epoch_val_acc = val_correct_preds / val_total_preds
    experiment.log_metric("val_loss", epoch_val_loss, epoch=epoch)
    experiment.log_metric("val_accuracy", epoch_val_acc, epoch=epoch)
    
    # 学習率の取得とロギング
    current_lr = optimizer.param_groups[0]["lr"]
    experiment.log_metric("learning_rate", current_lr, epoch=epoch)

    # コンソールに進捗を表示
    print(f"Epoch {epoch+1} done: Train Loss={epoch_train_loss:.4f}, Train Acc={epoch_train_acc:.4f} | "
          f"Val Loss={epoch_val_loss:.4f}, Val Acc={epoch_val_acc:.4f} | LR={current_lr}")
    
    scheduler.step(epoch=epoch+1)

print("🏁 学習が完了しました。")
experiment.end()
print("Comet MLの実験結果が保存されました。")

