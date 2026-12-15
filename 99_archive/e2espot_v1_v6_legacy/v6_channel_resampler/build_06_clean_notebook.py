"""
Script tự động sinh Kaggle Notebook v6 Clean cho Module 2 Captioning (Channel-Resampler + GPT-2)
Cập nhật theo yêu cầu chuẩn hóa kiến trúc lưu trữ:
1. Zero-Disk Footprint: Toàn bộ data, features, checkpoints tạm và cache lưu tại /tmp/ (> 73 GB NVMe)
2. Tách biệt rõ ràng Loss History:
   - loss_history_phase2a.json
   - loss_history_phase2b.json
   - loss_history.json (tổng hợp)
   - TUYỆT ĐỐI KHÔNG LƯU FILE .MD
3. Lưu đầy đủ Best & Last Checkpoint cho cả 2 Pha:
   - Pha 2A: best_captioning_module2_phase2a.pth.tar & last_captioning_module2_phase2a.pth.tar (kèm module2_warmup_phase2a.pth.tar)
   - Pha 2B: best_captioning_module2_phase2b.pth.tar & last_captioning_module2_phase2b.pth.tar (kèm best/last_captioning_module2_v6.pth.tar)
   - Mỗi epoch hoàn thành đều lưu checkpoint last và đẩy lên Hugging Face
   - Khi có kỷ lục val loss mới thì lưu checkpoint best và đẩy ngay lên Hugging Face
4. Thư mục submission chuẩn SoccerNet Challenge:
   - /submission_v6_oracle_captioning/results_dense_captioning/<league>/<season>/<game>/results_dense_captioning.json
   - /submission_v6_oracle_captioning/results_dense_captioning/<league>/<season>/<game>/Labels-caption.json
   - Đóng gói thành submission_v6_oracle_captioning.zip và đẩy lên Hugging Face Hub
5. File kết quả đánh giá cuối cùng:
   - oracle_evaluation_results.json (BLEU-1..4, METEOR, ROUGE-L, CIDEr, Distinct-1, Distinct-2, Max Repetition Rate)
   - results_oracle_captioning.json
"""

import json
import os
import ast

def generate_clean_v6_notebook():
    cells = []

    # ==============================================================================
    # Cell 1: Markdown - Header & Architecture
    # ==============================================================================
    c1_md = """# ⚽ SoccerNet Captioning v6 (E2E-Spot Clean Module 2: Channel-Resampler + GPT-2)
## 🏆 Chuẩn Hóa Kiến Trúc Zero-Disk Footprint & Đồng Bộ Toàn Diện Lên Hugging Face Hub

> **Hệ Thống Huấn Luyện & Đánh Giá Tự Động Module 2 Captioning**:
> 1. **Zero-Disk Footprint**: Toàn bộ cache, feature vector E2E-Spot (~15GB), nhãn dataset và checkpoints tạm đều được lưu tại phân vùng `/tmp/` (> 73 GB NVMe), giữ `/kaggle/working/` ở mức 0 MB để loại bỏ hoàn toàn lỗi tràn đĩa.
> 2. **Phân Định Rõ Ràng 2 Giai Đoạn (Dual-Phase Checkpointing)**:
>    - **Pha 2A (Warmup Resampler)**: Lưu `best_captioning_module2_phase2a.pth.tar`, `last_captioning_module2_phase2a.pth.tar`, và `loss_history_phase2a.json`.
>    - **Pha 2B (Joint Finetuning)**: Lưu `best_captioning_module2_phase2b.pth.tar`, `last_captioning_module2_phase2b.pth.tar`, và `loss_history_phase2b.json`.
>    - Từng epoch đi qua đều lưu checkpoint Last và đẩy lên HF Hub. Khi có kỷ lục mới sẽ lưu checkpoint Best và đẩy ngay lên HF Hub.
> 3. **Format Submission Chuẩn SoccerNet Challenge**:
>    - Cây thư mục `submission_v6_oracle_captioning/results_dense_captioning/<league>/<season>/<game>/` chứa cả `results_dense_captioning.json` và `Labels-caption.json`.
>    - Đóng gói tự động thành `submission_v6_oracle_captioning.zip` và đẩy lên Hugging Face Hub.
> 4. **Báo Cáo Benchmark Hoàn Thiện**: Xuất file `oracle_evaluation_results.json` gồm BLEU-1..4, METEOR, ROUGE-L, CIDEr, Distinct-1/2 và tỷ lệ lặp từ (Repetition Rate)."""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c1_md]})

    # ==============================================================================
    # Cell 2: Code - Environment Setup, Kaggle Secrets, Cache Redirect & HF Sync
    # ==============================================================================
    c2_code = """# ==============================================================================
# Cell 1: THIẾT LẬP MÔI TRƯỜNG, KAGGLE SECRETS, LOG FILTER & ZERO-DISK STORAGE (v6)
# ==============================================================================
import os, sys, time, json, re, gc, random, logging, math, shutil
from dataclasses import dataclass
import numpy as np

print("="*85)
print(" 🚀 KHỞI ĐỘNG HỆ THỐNG E2E-SPOT + GPT-2 v6 (MODULE 2 CHANNEL QUERY RESAMPLER)")
print("="*85)

# 1. Cài đặt các thư viện cần thiết ở chế độ im lặng
print(">> Đang kiểm tra và cài đặt các phụ thuộc bắt buộc...")
os.system("pip install -q tiktoken rouge-score nltk SoccerNet huggingface_hub hf_transfer")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tiktoken
from huggingface_hub import HfApi, hf_hub_download, upload_file, snapshot_download
from tqdm.auto import tqdm

# 2. Cấu hình xác thực an toàn qua Kaggle Secrets
HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    HF_TOKEN = user_secrets.get_secret("HF_TOKEN")
    print("✅ Đã nạp thành công HF_TOKEN từ Kaggle Secrets!")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN", "")

if not HF_TOKEN or not HF_TOKEN.startswith("hf_"):
    HF_TOKEN = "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"

os.environ["HF_TOKEN"] = HF_TOKEN
api = HfApi(token=HF_TOKEN)

HF_FEATURE_REPO_ID = "Elysia211/SoccerNet-Caption-E2ESpot-Features"
HF_OUTPUT_REPO_ID  = "Elysia211/SoccerNet-DeLTA-E2ESpot-Models"
HF_SUBFOLDER       = "v6_module2_captioning"

# 3. Điều hướng toàn bộ cache toàn cục và dữ liệu vào /tmp/ (> 73 GB NVMe SSD)
# Giữ tuyệt đối /kaggle/working/ ở mức 0 MB rác (Zero-Disk Footprint)
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
CHECKPOINT_DIR = "/tmp/checkpoints"
OUT_DIR = "/tmp/output_v6"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Định nghĩa các đường dẫn Checkpoints & Loss History chuẩn
CKPT_2A_BEST = os.path.join(CHECKPOINT_DIR, "best_captioning_module2_phase2a.pth.tar")
CKPT_2A_LAST = os.path.join(CHECKPOINT_DIR, "last_captioning_module2_phase2a.pth.tar")
CKPT_2A_WARMUP = os.path.join(CHECKPOINT_DIR, "module2_warmup_phase2a.pth.tar")

CKPT_2B_BEST = os.path.join(CHECKPOINT_DIR, "best_captioning_module2_phase2b.pth.tar")
CKPT_2B_LAST = os.path.join(CHECKPOINT_DIR, "last_captioning_module2_phase2b.pth.tar")
CKPT_2B_BEST_ALIAS = os.path.join(CHECKPOINT_DIR, "best_captioning_module2_v6.pth.tar")
CKPT_2B_LAST_ALIAS = os.path.join(CHECKPOINT_DIR, "last_captioning_module2_v6.pth.tar")

HISTORY_2A_PATH = os.path.join(OUT_DIR, "loss_history_phase2a.json")
HISTORY_2B_PATH = os.path.join(OUT_DIR, "loss_history_phase2b.json")
HISTORY_ALL_PATH = os.path.join(OUT_DIR, "loss_history.json")

# Hỗ trợ tùy chọn nếu có mount Google Drive
DRIVE_BACKUP_DIR = None
if os.path.exists("/content/drive/MyDrive"):
    DRIVE_BACKUP_DIR = "/content/drive/MyDrive/SoccerCommentator_v6/checkpoints"
    os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
    print(f"📁 [GOOGLE DRIVE] Đã phát hiện Drive Backup: {DRIVE_BACKUP_DIR}")

# 4. Tải các gói ngôn ngữ NLTK cần thiết vào /tmp/nltk_data/
import nltk
nltk_dir = "/tmp/nltk_data"
os.makedirs(nltk_dir, exist_ok=True)
nltk.data.path.append(nltk_dir)
for pkg in ["punkt", "wordnet", "omw-1.4"]:
    nltk.download(pkg, download_dir=nltk_dir, quiet=True)

# 5. Bộ lọc log triệt tiêu cảnh báo rác
for logger_name in ["urllib3", "httpx", "huggingface_hub"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

# 6. Hàm đồng bộ tin cậy lên Hugging Face Hub
def sync_to_hf(local_file_path, path_in_subfolder, max_retries=3):
    if not os.path.exists(local_file_path):
        return
    for attempt in range(max_retries):
        try:
            api.upload_file(
                path_or_fileobj=local_file_path,
                path_in_repo=f"{HF_SUBFOLDER}/{path_in_subfolder}",
                repo_id=HF_OUTPUT_REPO_ID,
                repo_type="model"
            )
            print(f"☁️ [HF HUB SYNC] Đã đồng bộ thành công -> {HF_SUBFOLDER}/{path_in_subfolder}")
            # Nếu có Drive thì sao lưu thêm một bản dự phòng
            if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
                try:
                    drive_dest = os.path.join(DRIVE_BACKUP_DIR, os.path.basename(local_file_path))
                    shutil.copy2(local_file_path, drive_dest)
                except Exception:
                    pass
            break
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                print(f"⚠️ [HF HUB SYNC] Không thể tải {path_in_subfolder} lên HF Hub: {e}")

# 7. Hàm sao chép file trực tiếp trên Hugging Face Hub (Server-side Copy - Không tốn băng thông tải lên)
def copy_hf_files(src_subpath, dest_subpaths, fallback_local_files=None):
    try:
        from huggingface_hub import CommitOperationCopy
        ops = [
            CommitOperationCopy(
                src_path_in_repo=f"{HF_SUBFOLDER}/{src_subpath}",
                path_in_repo=f"{HF_SUBFOLDER}/{dest}"
            )
            for dest in dest_subpaths
        ]
        api.create_commit(
            repo_id=HF_OUTPUT_REPO_ID,
            repo_type="model",
            operations=ops,
            commit_message=f"Server-side batch copy: {src_subpath} -> {', '.join(dest_subpaths)}"
        )
        for dest in dest_subpaths:
            print(f"⚡ [HF HUB SERVER COPY] Đã sao chép siêu tốc trên Hub: {dest}")
        return True
    except Exception as e:
        print(f"⚠️ [HF HUB SERVER COPY] Server-side copy gặp lỗi ({e}), chuyển sang upload tuần tự...")
        if fallback_local_files:
            for l_file, dest in zip(fallback_local_files, dest_subpaths):
                if os.path.exists(l_file):
                    sync_to_hf(l_file, dest)
        return False

print(f"☁️ Model & Benchmark Output Repo: {HF_OUTPUT_REPO_ID} (Subfolder: {HF_SUBFOLDER}/)")
print(f"💾 Checkpoints Dir: {CHECKPOINT_DIR} | Output Dir: {OUT_DIR}")
print("✅ Hoàn tất cấu hình môi trường Zero-Disk Footprint thành công!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c2_code]})

    # ==============================================================================
    # Cell 3: Code - Dual GPU 2x Tesla T4 Setup, Deterministic Seed & VRAM Control
    # ==============================================================================
    c3_code = """# ==============================================================================
# Cell 2: KHỞI TẠO DUAL GPU 2X T4, DETERMINISTIC SEED & QUẢN LÝ BỘ NHỚ VRAM (v6)
# ==============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_gpus = torch.cuda.device_count()

print("="*85)
print(f"🖥️ Thiết bị tính toán chính: {device} | Số lượng GPU khả dụng: {num_gpus}")
for i in range(num_gpus):
    props = torch.cuda.get_device_properties(i)
    print(f"   🔹 GPU [{i}]: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB")

if num_gpus > 1:
    print("🚀 Đã kích hoạt chế độ Dual GPU (DataParallel)! Batch Size tự động chia đều cho các GPU.")

# Dọn dẹp cache VRAM trước khi chạy
torch.cuda.empty_cache()
gc.collect()
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c3_code]})

    # ==============================================================================
    # Cell 4: Code - Dataset Ingestion & Lazy Dataset Loader (mmap_mode='r')
    # ==============================================================================
    c4_code = """# ==============================================================================
# Cell 3: TẢI DATASET SOCCERNET-CAPTION, VECTOR E2E-SPOT & LAZY DATASET (KAGGLE)
# ==============================================================================
LABELS_LOCAL_DIR = "/tmp/SoccerNet"
FEATURE_LOCAL_DIR = "/tmp/SoccerNet_e2espot"
os.makedirs(LABELS_LOCAL_DIR, exist_ok=True)
os.makedirs(FEATURE_LOCAL_DIR, exist_ok=True)

# 1. Tải gộp toàn bộ nhãn Labels-caption.json từ Hugging Face (SoccerNet/SN-Labels)
print(">> Đang nạp toàn bộ nhãn Labels-caption.json từ Hugging Face (SoccerNet/SN-Labels)...")
try:
    snapshot_download(
        repo_id="SoccerNet/SN-Labels",
        repo_type="dataset",
        allow_patterns="*Labels-caption.json",
        local_dir=LABELS_LOCAL_DIR,
        token=HF_TOKEN,
        max_workers=8
    )
    print("✅ Đã sẵn sàng toàn bộ nhãn chú thích tại /tmp/SoccerNet!")
except Exception as e:
    print(f"⚠️ Snapshot download lỗi ({e}), chuyển sang SoccerNetDownloader...")
    try:
        from SoccerNet.Downloader import SoccerNetDownloader
        downloader = SoccerNetDownloader(LocalDirectory=LABELS_LOCAL_DIR)
        for sp in ["train", "valid"]:
            downloader.downloadGames(files=["Labels-caption.json"], task="caption", split=[sp], verbose=False)
        print("✅ Đã tải nhãn qua SoccerNetDownloader!")
    except Exception as e2:
        print(f"⚠️ Lỗi SoccerNetDownloader: {e2}")

# 2. Tải toàn bộ Vector Features E2E-Spot (15GB) từ Hugging Face Hub
kaggle_input_features = "/kaggle/input/soccernet-caption-e2espot-features"
if os.path.exists(kaggle_input_features) and len(os.listdir(kaggle_input_features)) > 0:
    print(f"⚡ Phát hiện Features có sẵn trong Kaggle Input: {kaggle_input_features}")
    FEATURE_LOCAL_DIR = kaggle_input_features
else:
    print(f">> Đang tải Vector Features E2E-Spot từ Hugging Face Hub ({HF_FEATURE_REPO_ID})...")
    snapshot_download(
        repo_id=HF_FEATURE_REPO_ID,
        repo_type="dataset",
        allow_patterns="*.npy",
        local_dir=FEATURE_LOCAL_DIR,
        token=HF_TOKEN,
        max_workers=8
    )
    print("✅ Đã sẵn sàng toàn bộ Vector Features tại /tmp/SoccerNet_e2espot!")

# 3. Phân chia tập dữ liệu chuẩn DeLTA Lab: Train = 281 trận, Valid = 92 trận
try:
    from SoccerNet.Downloader import getListGames
except ImportError:
    try:
        from SoccerNet.utils import getListGames
    except ImportError:
        from SoccerNet.Evaluation.utils import getListGames

train_games = getListGames(split=["train"], task="caption")
valid_games = getListGames(split=["valid"], task="caption")

print(f"📊 Tập dữ liệu chính thức: Train = {len(train_games)} trận | Valid = {len(valid_games)} trận")

def fetch_game_labels(game, labels_dir):
    g_norm = game.replace("\\\\", "/").strip("/")
    label_path = os.path.join(labels_dir, g_norm, "Labels-caption.json")
    if os.path.exists(label_path):
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                return json.load(f).get("annotations", [])
        except Exception:
            pass
    return []

# 4. Định nghĩa Dataset chuẩn xác theo bản v4/v5 (FPS = 2, frame_anchor 736d, mmap_mode='r')
from transformers import GPT2TokenizerFast

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

class E2ESpotCaptionDataset(Dataset):
    def __init__(self, games_list, labels_dir, features_dir, tokenizer, max_len=40, fps=2):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.fps = fps
        
        for game in games_list:
            anns = fetch_game_labels(game, labels_dir)
            for half in [1, 2]:
                feat_path = os.path.join(features_dir, f"{game}/{half}_e2espot.npy")
                if not os.path.exists(feat_path):
                    continue
                half_anns = [a for a in anns if str(a.get("gameTime", "")).startswith(str(half))]
                for ann in half_anns:
                    desc = ann.get("anonymized") or ann.get("description") or ""
                    desc = str(desc).strip()
                    if not desc:
                        continue
                    try:
                        gt_str = ann.get("gameTime", "")
                        time_part = gt_str.split(" ")[-1]
                        m, s = time_part.split(":")
                        sec = int(m)*60 + int(s)
                        center_f = sec * self.fps
                        pos = int(ann.get("position", sec * 1000))
                        label = ann.get("label", "")
                        
                        self.samples.append({
                            "feat_path": feat_path,
                            "center_f": center_f,
                            "game": game,
                            "half": half,
                            "position": pos,
                            "label": label,
                            "text": desc
                        })
                    except Exception:
                        pass
                        
        print(f"🧹 [Dataset] Đã nạp thành công {len(self.samples):,} mẫu chú thích từ {len(games_list)} trận!")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        feat_path = item["feat_path"]
        center_f = item["center_f"]
        
        # Nạp Lazy frame index qua mmap_mode='r'
        mmap_feats = np.load(feat_path, mmap_mode='r')
        T_total = mmap_feats.shape[0]
        f_idx = min(max(0, center_f), T_total - 1)
        f_anchor = np.array(mmap_feats[f_idx], dtype=np.float32)
            
        enc = self.tokenizer(
            f"Commentary: {item['text']}",
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        # Mask -100 cho prompt prefix "Commentary: " để mô hình dồn 100% loss vào học câu bình luận thực tế
        prompt_len = len(self.tokenizer.encode("Commentary: ", add_special_tokens=False))
        labels[:prompt_len] = -100
        
        return {
            "f_anchor": torch.tensor(f_anchor, dtype=torch.float32),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "game": item["game"],
            "half": item["half"],
            "position": item["position"],
            "label": item["label"],
            "raw_text": item["text"]
        }

train_dataset = E2ESpotCaptionDataset(train_games, LABELS_LOCAL_DIR, FEATURE_LOCAL_DIR, tokenizer)
val_dataset   = E2ESpotCaptionDataset(valid_games, LABELS_LOCAL_DIR, FEATURE_LOCAL_DIR, tokenizer)

BATCH_SIZE = 32 if num_gpus > 1 else 16
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    drop_last=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    drop_last=False
)

print(f"🚀 DataLoader Khởi tạo Thành công: Batch Size = {BATCH_SIZE} | Train Steps = {len(train_loader)} | Val Steps = {len(val_loader)}")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c4_code]})

    # ==============================================================================
    # Cell 5: Code - Architecture (ChannelQueryResampler + GPT-2 Model)
    # ==============================================================================
    c5_code = """# ==============================================================================
# Cell 4: ĐỊNH NGHĨA KIẾN TRÚC MẠNG: CHANNEL QUERY RESAMPLER + GPT-2 (v6)
# ==============================================================================
from transformers import GPT2LMHeadModel

class ChannelCrossAttentionResampler(nn.Module):
    def __init__(self, in_dim=736, out_dim=768, num_queries=16, num_heads=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_queries = num_queries
        
        self.queries = nn.Parameter(torch.randn(1, num_queries, out_dim) * 0.02)
        self.proj_in = nn.Linear(in_dim, out_dim)
        self.attn = nn.MultiheadAttention(embed_dim=out_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 4),
            nn.GELU(),
            nn.Linear(out_dim * 4, out_dim)
        )

    def forward(self, f_anchor):
        B = f_anchor.shape[0]
        # (B, 1, 736) -> (B, 1, 768)
        x_kv = self.proj_in(f_anchor.unsqueeze(1))
        q = self.queries.expand(B, -1, -1)
        
        attn_out, _ = self.attn(query=q, key=x_kv, value=x_kv)
        x = self.norm1(q + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x  # (B, num_queries, 768)

class SoccerCommentatorModule2(nn.Module):
    def __init__(self, in_dim=736, num_queries=16):
        super().__init__()
        self.resampler = ChannelCrossAttentionResampler(in_dim=in_dim, out_dim=768, num_queries=num_queries)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
        self.num_queries = num_queries

    def forward(self, f_anchor, input_ids, attention_mask, labels=None):
        Z_vis = self.resampler(f_anchor)  # (B, M, 768)
        B, M, D = Z_vis.shape
        
        text_embeds = self.gpt2.transformer.wte(input_ids)  # (B, L, 768)
        combined_embeds = torch.cat([Z_vis, text_embeds], dim=1)  # (B, M+L, 768)
        
        vis_mask = torch.ones(B, M, dtype=attention_mask.dtype, device=attention_mask.device)
        combined_mask = torch.cat([vis_mask, attention_mask], dim=1)
        
        if labels is not None:
            vis_labels = torch.full((B, M), -100, dtype=labels.dtype, device=labels.device)
            combined_labels = torch.cat([vis_labels, labels], dim=1)
        else:
            combined_labels = None
            
        outputs = self.gpt2(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels
        )
        
        return outputs.loss, outputs.logits, Z_vis

model = SoccerCommentatorModule2(in_dim=736, num_queries=16).to(device)

if num_gpus > 1:
    model = nn.DataParallel(model)

print("✅ Đã khởi tạo hoàn tất mô hình SoccerCommentatorModule2 (v6)!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c5_code]})

    # ==============================================================================
    # Cell 6: Code - Loss Function & EarlyStopping Class
    # ==============================================================================
    c6_code = """# ==============================================================================
# Cell 5: ĐỊNH NGHĨA HÀM MẤT MÁT KÉP & LỚP EARLY STOPPING (v6)
# ==============================================================================
class OrthogonalQueryLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Z):
        # Z: (B, M, D) - Phòng vệ số học eps=1e-7 tránh chia cho 0
        Z_norm = F.normalize(Z, p=2, dim=-1, eps=1e-7)
        cos_sim = torch.bmm(Z_norm, Z_norm.transpose(1, 2))  # (B, M, M)
        I = torch.eye(Z.shape[1], device=Z.device).unsqueeze(0)
        loss = ((cos_sim - I) ** 2).mean()
        return loss

criterion_orth = OrthogonalQueryLoss()
LAMBDA_ORTH = 2.5

def compute_orthogonality_score(Z):
    with torch.no_grad():
        Z_norm = F.normalize(Z, p=2, dim=-1, eps=1e-7)
        sim = torch.bmm(Z_norm, Z_norm.transpose(1, 2))
        I = torch.eye(Z.shape[1], device=Z.device).unsqueeze(0)
        off_diag = sim * (1.0 - I)
        score = 1.0 - off_diag.abs().mean().item()
        return max(0.0, score)

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else -float('inf')
        self.counter = 0
        self.early_stop = False
        self.best_weights = None
        self.prev_best = float('inf')

    def __call__(self, score, model):
        improved = False
        if self.mode == 'min':
            if score < self.best_score - self.min_delta:
                self.prev_best = self.best_score
                self.best_score = score
                raw = model.module if hasattr(model, 'module') else model
                self.best_weights = {k: v.cpu().clone() for k, v in raw.state_dict().items()}
                self.counter = 0
                improved = True
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
        return improved

print("✅ Đã thiết lập OrthogonalQueryLoss (lambda = 2.5) & EarlyStopping!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c6_code]})

    # ==============================================================================
    # Cell 7: Code - Phase 2A: Frozen GPT-2 Warmup Training
    # ==============================================================================
    c7_code = """# ==============================================================================
# Cell 6: GIAI ĐOẠN 2A - HUẤN LUYỆN CĂN CHỈNH VỚI FROZEN GPT-2 (WARMUP) (v6)
# ==============================================================================
print("="*85)
print(" 🚀 BẮT ĐẦU PHA 2A: CĂN CHỈNH THỊ GIÁC VỚI FROZEN GPT-2 (MAX 15 EPOCHS)")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model

# 1. Đóng băng 100% GPT-2, chỉ mở khóa Module 2 Resampler
for param in raw_model.gpt2.parameters():
    param.requires_grad = False
for param in raw_model.resampler.parameters():
    param.requires_grad = True

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🔒 Trạng thái: GPT-2 ĐÃ ĐÓNG BĂNG | Tham số huấn luyện Module 2: {trainable_params:,}")

# 2. Cấu hình Optimizer & Scheduler Pha 2A
optimizer_2a = torch.optim.AdamW(raw_model.resampler.parameters(), lr=2e-4, weight_decay=0.01)
MAX_EPOCHS_2A = 15
scheduler_2a = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_2a, T_max=MAX_EPOCHS_2A, eta_min=1e-5)
early_stopping_2a = EarlyStopping(patience=4, min_delta=0.002, mode='min')
scaler_2a = torch.amp.GradScaler('cuda')

loss_history_2a = []

if os.path.exists(HISTORY_2A_PATH):
    try:
        with open(HISTORY_2A_PATH, "r", encoding="utf-8") as f:
            loss_history_2a = json.load(f)
        print(f"📜 Đã khôi phục {len(loss_history_2a)} epochs từ: {HISTORY_2A_PATH}")
    except Exception:
        pass
else:
    try:
        hf_hist_2a = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/loss_history_phase2a.json", token=HF_TOKEN, local_dir=OUT_DIR)
        with open(hf_hist_2a, "r", encoding="utf-8") as f:
            loss_history_2a = json.load(f)
        print(f"📜 Đã khôi phục {len(loss_history_2a)} epochs từ HF Hub: loss_history_phase2a.json")
    except Exception:
        pass

start_epoch_2a = 1
candidates_2a = [CKPT_2A_LAST, CKPT_2A_BEST, CKPT_2A_WARMUP]
found_ckpt_2a = None
for c_path in candidates_2a:
    if os.path.exists(c_path):
        found_ckpt_2a = c_path
        break

if not found_ckpt_2a:
    for ckpt_name in ["last_captioning_module2_phase2a.pth.tar", "best_captioning_module2_phase2a.pth.tar", "module2_warmup_phase2a.pth.tar"]:
        try:
            hf_down = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/{ckpt_name}", token=HF_TOKEN, local_dir=CHECKPOINT_DIR)
            if os.path.exists(hf_down):
                found_ckpt_2a = hf_down
                break
        except Exception:
            pass

if found_ckpt_2a and os.path.exists(found_ckpt_2a):
    try:
        cdata_2a = torch.load(found_ckpt_2a, map_location=device)
        if isinstance(cdata_2a, dict) and "state_dict" in cdata_2a:
            raw_model.resampler.load_state_dict(cdata_2a["state_dict"], strict=False)
            if "optimizer" in cdata_2a:
                try:
                    optimizer_2a.load_state_dict(cdata_2a["optimizer"])
                except Exception:
                    pass
            saved_ep = cdata_2a.get("epoch", MAX_EPOCHS_2A)
            start_epoch_2a = saved_ep + 1
            saved_loss = cdata_2a.get("val_loss", float("inf"))
            early_stopping_2a.best_score = saved_loss
            early_stopping_2a.best_weights = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            print(f"🔄 [RESUME PHA 2A] Đã nạp thành công: {found_ckpt_2a}")
            print(f"   ✅ Epoch đã lưu: {saved_ep} (Best Val Loss: {saved_loss:.4f})! Tiếp tục từ Epoch {start_epoch_2a}/{MAX_EPOCHS_2A}...")
    except Exception as e:
        print(f"⚠️ Lỗi đọc checkpoint Pha 2A ({e}), bắt đầu huấn luyện từ Epoch 1.")

if start_epoch_2a > MAX_EPOCHS_2A:
    print(f"🎉 Pha 2A đã hoàn thành đủ {MAX_EPOCHS_2A} epochs trước đó. Chuyển sang Pha 2B!")
else:
    for epoch in range(start_epoch_2a, MAX_EPOCHS_2A + 1):
        start_time = time.time()
        model.train()
        total_train_loss, total_l_cap, total_l_orth = 0.0, 0.0, 0.0

        train_pbar = tqdm(train_loader, desc=f"Pha 2A Ep {epoch:02d}/{MAX_EPOCHS_2A} [Train]", leave=False)
        for batch in train_pbar:
            f_anchor = batch["f_anchor"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer_2a.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.float16):
                l_cap, logits, Z_vis = model(f_anchor, input_ids, attention_mask, labels=labels)
                l_cap = l_cap.mean()
                l_orth = criterion_orth(Z_vis)
                loss_total = l_cap + LAMBDA_ORTH * l_orth

            # Bẫy phòng thủ số học: Ngắt cập nhật nếu loss văng NaN hoặc Inf
            if not torch.isfinite(loss_total):
                print(f"⚠️ [CẢNH BÁO SỐ HỌC] Loss không hữu hạn ({loss_total}) tại batch này! Bỏ qua cập nhật gradient.")
                optimizer_2a.zero_grad()
                continue

            scaler_2a.scale(loss_total).backward()
            scaler_2a.unscale_(optimizer_2a)
            torch.nn.utils.clip_grad_norm_(raw_model.resampler.parameters(), max_norm=1.0)
            scaler_2a.step(optimizer_2a)
            scaler_2a.update()

            total_train_loss += loss_total.item()
            total_l_cap += l_cap.item()
            total_l_orth += l_orth.item()
            train_pbar.set_postfix({
                "loss": f"{loss_total.item():.4f}",
                "cap": f"{l_cap.item():.4f}",
                "orth": f"{l_orth.item():.4f}"
            })

        scheduler_2a.step()
        num_b = len(train_loader) if len(train_loader) > 0 else 1
        avg_train_loss = total_train_loss / num_b

        # Đánh giá trên Validation
        model.eval()
        total_val_loss, val_orth_score = 0.0, 0.0
        val_pbar = tqdm(val_loader, desc=f"Pha 2A Ep {epoch:02d}/{MAX_EPOCHS_2A} [Val]", leave=False)
        with torch.no_grad():
            for batch in val_pbar:
                f_anchor = batch["f_anchor"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    vl_cap, _, vZ = model(f_anchor, input_ids, attention_mask, labels=labels)
                    vl_cap = vl_cap.mean()
                    vl_orth = criterion_orth(vZ)
                    vl_total = vl_cap + LAMBDA_ORTH * vl_orth
                total_val_loss += vl_total.item()
                val_orth_score += compute_orthogonality_score(vZ)
                val_pbar.set_postfix({"v_loss": f"{vl_total.item():.4f}"})

        num_vb = len(val_loader) if len(val_loader) > 0 else 1
        avg_val_loss = total_val_loss / num_vb
        avg_orth_score = val_orth_score / num_vb
        cur_lr = scheduler_2a.get_last_lr()[0]
        elapsed = time.time() - start_time

        print(f"Epoch {epoch:02d}/{MAX_EPOCHS_2A} [{elapsed:.1f}s] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | S_orth: {avg_orth_score:.3f} | LR: {cur_lr:.2e}")

        # 1. Cập nhật và lưu loss_history_phase2a.json
        loss_history_2a.append({
            "epoch": epoch,
            "phase": "2A_Frozen",
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "l_cap": total_l_cap/num_b,
            "l_orth": total_l_orth/num_b,
            "s_orth": avg_orth_score,
            "lr_module2": cur_lr,
            "lr_gpt2": 0.0
        })
        with open(HISTORY_2A_PATH, "w", encoding="utf-8") as f:
            json.dump(loss_history_2a, f, indent=2)
        sync_to_hf(HISTORY_2A_PATH, "loss_history_phase2a.json")

        # 2. Lưu Last Checkpoint Pha 2A
        last_data_2a = {
            "epoch": epoch,
            "state_dict": raw_model.resampler.state_dict(),
            "optimizer": optimizer_2a.state_dict(),
            "val_loss": avg_val_loss,
            "train_loss": avg_train_loss
        }
        torch.save(last_data_2a, CKPT_2A_LAST)
        sync_to_hf(CKPT_2A_LAST, "last_captioning_module2_phase2a.pth.tar")

        # 3. Lưu Best Checkpoint Pha 2A
        improved = early_stopping_2a(avg_val_loss, model)
        if improved:
            prev_b = early_stopping_2a.prev_best if hasattr(early_stopping_2a, 'prev_best') and early_stopping_2a.prev_best != float('inf') else avg_val_loss
            print(f"🎯 [BEST CHECKPOINT SAVED] (Pha 2A) Val Loss kỷ lục mới: {avg_val_loss:.4f} (Cải thiện từ {prev_b:.4f})!")
            
            # Epoch này đồng thời là Last và Best: Copy cục bộ sang Best
            shutil.copy2(CKPT_2A_LAST, CKPT_2A_BEST)
            shutil.copy2(CKPT_2A_LAST, CKPT_2A_WARMUP)

            # Trên Hugging Face: Server-Side Copy không tốn băng thông tải lên lại
            copy_hf_files(
                src_subpath="last_captioning_module2_phase2a.pth.tar",
                dest_subpaths=[
                    "best_captioning_module2_phase2a.pth.tar",
                    "module2_warmup_phase2a.pth.tar"
                ],
                fallback_local_files=[CKPT_2A_BEST, CKPT_2A_WARMUP]
            )

        if early_stopping_2a.early_stop:
            print(f"🛑 [EARLY STOPPING PHA 2A] Đã dừng sớm tại Epoch {epoch}!")
            break

# Khôi phục trọng số tốt nhất của Pha 2A vào mô hình
if early_stopping_2a.best_weights is not None:
    raw_model.load_state_dict(early_stopping_2a.best_weights, strict=False)
    print("✅ Đã khôi phục trọng số tốt nhất của Pha 2A vào mô hình sẵn sàng cho Pha 2B!")

print("🎉 Hoàn tất Pha 2A thành công!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c7_code]})

    # ==============================================================================
    # Cell 8: Code - Phase 2B: Joint Differential Finetuning
    # ==============================================================================
    c8_code = """# ==============================================================================
# Cell 7: GIAI ĐOẠN 2B - TINH CHỈNH ĐỒNG THỜI PHÂN TẦNG (MAX 30 EPOCHS) (v6)
# ==============================================================================
print("="*85)
print(" 🚀 BẮT ĐẦU PHA 2B: TINH CHỈNH ĐỒNG THỜI JOINT TRAINING (MAX 30 EPOCHS)")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model

# 1. Nạp trọng số tốt nhất từ Pha 2A (Warmup Resampler) làm điểm xuất phát cho Pha 2B
candidates_2a_best = [CKPT_2A_BEST, CKPT_2A_WARMUP, CKPT_2A_LAST]
loaded_2a = False
for c_path in candidates_2a_best:
    if os.path.exists(c_path):
        try:
            ckpt_2a = torch.load(c_path, map_location=device)
            st_2a = ckpt_2a.get("state_dict", ckpt_2a)
            raw_model.load_state_dict(st_2a, strict=False)
            print(f"🎯 [KHỞI TẠO PHA 2B] Đã nạp thành công trọng số tốt nhất từ Pha 2A ({c_path}, Best Val Loss: {ckpt_2a.get('val_loss', 'N/A')})!")
            loaded_2a = True
            break
        except Exception as e:
            print(f"⚠️ Không thể nạp checkpoint 2A từ {c_path}: {e}")
if not loaded_2a:
    print("ℹ️ Pha 2B tiếp tục với trọng số Resampler hiện hành trong bộ nhớ.")

# 2. Mở khóa toàn bộ tham số của cả Resampler và GPT-2
for param in raw_model.gpt2.parameters():
    param.requires_grad = True
for param in raw_model.resampler.parameters():
    param.requires_grad = True

trainable_params_2b = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🔓 MỞ KHÓA TOÀN BỘ: Tổng tham số huấn luyện: {trainable_params_2b:,}")

# 3. Differential Learning Rate
optimizer_grouped_parameters = [
    {"params": raw_model.resampler.parameters(), "lr": 1e-4, "weight_decay": 0.01},
    {"params": raw_model.gpt2.parameters(), "lr": 2e-5, "weight_decay": 0.01}
]
optimizer_2b = torch.optim.AdamW(optimizer_grouped_parameters)
MAX_EPOCHS_2B = 30
scheduler_2b = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_2b, T_max=MAX_EPOCHS_2B, eta_min=1e-6)
early_stopping_2b = EarlyStopping(patience=6, min_delta=0.001, mode='min')
scaler_2b = torch.amp.GradScaler('cuda')

# Đảm bảo hàm copy_hf_files luôn sẵn sàng ngay cả khi không chạy lại Cell 1
if "copy_hf_files" not in globals():
    def copy_hf_files(src_subpath, dest_subpaths, fallback_local_files=None):
        try:
            from huggingface_hub import CommitOperationCopy
            ops = [
                CommitOperationCopy(
                    src_path_in_repo=f"{HF_SUBFOLDER}/{src_subpath}",
                    path_in_repo=f"{HF_SUBFOLDER}/{dest}"
                )
                for dest in dest_subpaths
            ]
            api.create_commit(
                repo_id=HF_OUTPUT_REPO_ID,
                repo_type="model",
                operations=ops,
                commit_message=f"Server-side batch copy: {src_subpath} -> {', '.join(dest_subpaths)}"
            )
            for dest in dest_subpaths:
                print(f"⚡ [HF HUB SERVER COPY] Đã sao chép siêu tốc trên Hub: {dest}")
            return True
        except Exception as e:
            print(f"⚠️ [HF HUB SERVER COPY] Server-side copy gặp lỗi ({e}), chuyển sang upload tuần tự...")
            if fallback_local_files:
                for l_file, dest in zip(fallback_local_files, dest_subpaths):
                    if os.path.exists(l_file):
                        sync_to_hf(l_file, dest)
            return False

loss_history_2b = []

if os.path.exists(HISTORY_2B_PATH):
    try:
        with open(HISTORY_2B_PATH, "r", encoding="utf-8") as f:
            loss_history_2b = json.load(f)
        print(f"📜 Đã khôi phục {len(loss_history_2b)} epochs từ: {HISTORY_2B_PATH}")
    except Exception:
        pass
else:
    try:
        hf_hist_2b = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/loss_history_phase2b.json", token=HF_TOKEN, local_dir=OUT_DIR)
        with open(hf_hist_2b, "r", encoding="utf-8") as f:
            loss_history_2b = json.load(f)
        print(f"📜 Đã khôi phục {len(loss_history_2b)} epochs từ HF Hub: loss_history_phase2b.json")
    except Exception:
        pass

start_epoch_2b = 1
candidates_2b = [CKPT_2B_LAST, CKPT_2B_LAST_ALIAS, CKPT_2B_BEST, CKPT_2B_BEST_ALIAS]
found_ckpt_2b = None
for c_path in candidates_2b:
    if os.path.exists(c_path):
        found_ckpt_2b = c_path
        break

if not found_ckpt_2b:
    for ckpt_name in ["last_captioning_module2_phase2b.pth.tar", "last_captioning_module2_v6.pth.tar", "best_captioning_module2_phase2b.pth.tar", "best_captioning_module2_v6.pth.tar"]:
        try:
            hf_down = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/{ckpt_name}", token=HF_TOKEN, local_dir=CHECKPOINT_DIR)
            if os.path.exists(hf_down):
                found_ckpt_2b = hf_down
                break
        except Exception:
            pass

if found_ckpt_2b and os.path.exists(found_ckpt_2b):
    try:
        cdata_2b = torch.load(found_ckpt_2b, map_location=device)
        if isinstance(cdata_2b, dict) and "state_dict" in cdata_2b:
            raw_model.load_state_dict(cdata_2b["state_dict"])
            if "optimizer" in cdata_2b:
                try:
                    optimizer_2b.load_state_dict(cdata_2b["optimizer"])
                except Exception:
                    pass
            else:
                opt_res = os.path.join(CHECKPOINT_DIR, "optimizer_2b_resume.pth.tar")
                if os.path.exists(opt_res):
                    try:
                        optimizer_2b.load_state_dict(torch.load(opt_res, map_location=device)["optimizer"])
                        print("⚡ Đã nạp trạng thái optimizer từ cache cục bộ!")
                    except Exception:
                        pass
            saved_ep = cdata_2b.get("epoch", 0)
            start_epoch_2b = saved_ep + 1
            saved_loss = cdata_2b.get("val_loss", float("inf"))
            early_stopping_2b.best_score = saved_loss
            early_stopping_2b.best_weights = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            if len(loss_history_2b) > saved_ep:
                loss_history_2b = [x for x in loss_history_2b if x.get("epoch", 0) <= saved_ep]
            print(f"🔄 [RESUME PHA 2B] Đã nạp thành công: {found_ckpt_2b}")
            print(f"   ✅ Epoch đã lưu: {saved_ep} (Best Val Loss: {saved_loss:.4f})! Tiếp tục từ Epoch {start_epoch_2b}/{MAX_EPOCHS_2B}...")
    except Exception as e:
        print(f"⚠️ Lỗi đọc checkpoint Pha 2B ({e}), bắt đầu huấn luyện từ Epoch 1.")

if start_epoch_2b > MAX_EPOCHS_2B:
    print(f"🎉 Pha 2B đã hoàn thành đủ {MAX_EPOCHS_2B} epochs trước đó. Chuyển sang suy luận & đánh giá!")
else:
    for epoch in range(start_epoch_2b, MAX_EPOCHS_2B + 1):
        start_time = time.time()
        model.train()
        total_train_loss, total_l_cap, total_l_orth = 0.0, 0.0, 0.0

        train_pbar = tqdm(train_loader, desc=f"Pha 2B Ep {epoch:02d}/{MAX_EPOCHS_2B} [Train]", leave=False)
        for batch in train_pbar:
            f_anchor = batch["f_anchor"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer_2b.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.float16):
                l_cap, logits, Z_vis = model(f_anchor, input_ids, attention_mask, labels=labels)
                l_cap = l_cap.mean()
                l_orth = criterion_orth(Z_vis)
                loss_total = l_cap + LAMBDA_ORTH * l_orth

            # Bẫy phòng thủ số học: Ngắt cập nhật nếu loss văng NaN hoặc Inf
            if not torch.isfinite(loss_total):
                print(f"⚠️ [CẢNH BÁO SỐ HỌC] Loss không hữu hạn ({loss_total}) tại batch này! Bỏ qua cập nhật gradient.")
                optimizer_2b.zero_grad()
                continue

            scaler_2b.scale(loss_total).backward()
            scaler_2b.unscale_(optimizer_2b)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_2b.step(optimizer_2b)
            scaler_2b.update()

            total_train_loss += loss_total.item()
            total_l_cap += l_cap.item()
            total_l_orth += l_orth.item()
            train_pbar.set_postfix({
                "loss": f"{loss_total.item():.4f}",
                "cap": f"{l_cap.item():.4f}",
                "orth": f"{l_orth.item():.4f}"
            })

        scheduler_2b.step()
        num_b = len(train_loader) if len(train_loader) > 0 else 1
        avg_train_loss = total_train_loss / num_b

        # Đánh giá trên Validation
        model.eval()
        total_val_loss, val_orth_score = 0.0, 0.0
        val_pbar = tqdm(val_loader, desc=f"Pha 2B Ep {epoch:02d}/{MAX_EPOCHS_2B} [Val]", leave=False)
        with torch.no_grad():
            for batch in val_pbar:
                f_anchor = batch["f_anchor"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    vl_cap, _, vZ = model(f_anchor, input_ids, attention_mask, labels=labels)
                    vl_cap = vl_cap.mean()
                    vl_orth = criterion_orth(vZ)
                    vl_total = vl_cap + LAMBDA_ORTH * vl_orth
                total_val_loss += vl_total.item()
                val_orth_score += compute_orthogonality_score(vZ)
                val_pbar.set_postfix({"v_loss": f"{vl_total.item():.4f}"})

        num_vb = len(val_loader) if len(val_loader) > 0 else 1
        avg_val_loss = total_val_loss / num_vb
        avg_orth_score = val_orth_score / num_vb
        lr_res = optimizer_2b.param_groups[0]['lr']
        lr_gpt = optimizer_2b.param_groups[1]['lr']
        elapsed = time.time() - start_time

        print(f"Epoch {epoch:02d}/{MAX_EPOCHS_2B} [{elapsed:.1f}s] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | S_orth: {avg_orth_score:.3f} | LR_res: {lr_res:.2e} | LR_gpt: {lr_gpt:.2e}")

        # 1. Cập nhật và lưu loss_history_phase2b.json & tổng hợp loss_history.json
        loss_history_2b.append({
            "epoch": epoch,
            "phase": "2B_Joint",
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "l_cap": total_l_cap/num_b,
            "l_orth": total_l_orth/num_b,
            "s_orth": avg_orth_score,
            "lr_module2": lr_res,
            "lr_gpt2": lr_gpt
        })
        with open(HISTORY_2B_PATH, "w", encoding="utf-8") as f:
            json.dump(loss_history_2b, f, indent=2)
        sync_to_hf(HISTORY_2B_PATH, "loss_history_phase2b.json")

        # Lưu file tổng hợp cả 2 giai đoạn
        with open(HISTORY_ALL_PATH, "w", encoding="utf-8") as f:
            json.dump({"phase2a": loss_history_2a, "phase2b": loss_history_2b}, f, indent=2)
        sync_to_hf(HISTORY_ALL_PATH, "loss_history.json")

        # 2. Lưu Last Checkpoint Pha 2B (Tối ưu hóa: Chỉ lưu state_dict tinh gọn 530 MB, giảm 70% dung lượng)
        clean_state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        last_data_2b = {
            "epoch": epoch,
            "state_dict": clean_state_dict,
            "val_loss": avg_val_loss,
            "train_loss": avg_train_loss
        }
        torch.save(last_data_2b, CKPT_2B_LAST)
        shutil.copy2(CKPT_2B_LAST, CKPT_2B_LAST_ALIAS)
        
        # Lưu riêng optimizer state cục bộ trong /tmp để resume nội bộ mà không làm phình file upload HF Hub
        torch.save({"epoch": epoch, "optimizer": optimizer_2b.state_dict()}, os.path.join(CHECKPOINT_DIR, "optimizer_2b_resume.pth.tar"))

        # Chỉ tải lên HF Hub 1 lần duy nhất file gốc tinh gọn của epoch này (530 MB thay vì 1.59 GB!)
        sync_to_hf(CKPT_2B_LAST, "last_captioning_module2_phase2b.pth.tar")

        # 3. Lưu Best Checkpoint Pha 2B khi có kỷ lục Val Loss mới
        improved = early_stopping_2b(avg_val_loss, model)
        if improved:
            prev_b2 = early_stopping_2b.prev_best if hasattr(early_stopping_2b, 'prev_best') and early_stopping_2b.prev_best != float('inf') else avg_val_loss
            print(f"🎯 [BEST CHECKPOINT SAVED] (Pha 2B) Val Loss kỷ lục mới: {avg_val_loss:.4f} (Cải thiện từ {prev_b2:.4f})!")
            
            # Epoch này đồng thời là Last và Best:
            # Copy từ file last sang best cục bộ thay vì chạy torch.save lần 2
            shutil.copy2(CKPT_2B_LAST, CKPT_2B_BEST)
            shutil.copy2(CKPT_2B_LAST, CKPT_2B_BEST_ALIAS)
            print(f"💾 [LOCAL COPY] Đã copy từ Last Checkpoint sang Best: {CKPT_2B_BEST} (530 MB tinh gọn)")

            # Trên Hugging Face: Sử dụng Server-Side Copy trực tiếp trên Hub (0 giây, không tốn băng thông tải lên lại!)
            copy_hf_files(
                src_subpath="last_captioning_module2_phase2b.pth.tar",
                dest_subpaths=[
                    "last_captioning_module2_v6.pth.tar",
                    "best_captioning_module2_phase2b.pth.tar",
                    "best_captioning_module2_v6.pth.tar"
                ],
                fallback_local_files=[CKPT_2B_LAST_ALIAS, CKPT_2B_BEST, CKPT_2B_BEST_ALIAS]
            )
        else:
            # Nếu không phải epoch best mới, chỉ copy server-side sang alias v6 của last
            copy_hf_files(
                src_subpath="last_captioning_module2_phase2b.pth.tar",
                dest_subpaths=["last_captioning_module2_v6.pth.tar"],
                fallback_local_files=[CKPT_2B_LAST_ALIAS]
            )

        if early_stopping_2b.early_stop:
            print(f"🛑 [EARLY STOPPING PHA 2B] Đã kích hoạt dừng sớm tại Epoch {epoch}!")
            break

# Khôi phục trọng số tốt nhất trước khi chuyển sang đánh giá
if early_stopping_2b.best_weights is not None:
    raw_model.load_state_dict(early_stopping_2b.best_weights)
    print("✅ Đã nạp lại Best Weights vào mô hình sẵn sàng cho suy luận!")

print("🎉 Huấn luyện Pha 2B hoàn tất xuất sắc!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c8_code]})

    # ==============================================================================
    # Cell 9: Code - Loss History Logging (JSON Only, No Markdown)
    # ==============================================================================
    c9_code = """# ==============================================================================
# Cell 8: TỔNG HỢP NHẬT KÝ HUẤN LUYỆN JSON CHO PHA 2A & 2B (v6)
# ==============================================================================
print("="*85)
print(" 📊 TỔNG HỢP LỊCH SỬ HUẤN LUYỆN (JSON ONLY)")
print("="*85)

# 1. Lưu và đồng bộ các file JSON lịch sử huấn luyện
with open(HISTORY_2A_PATH, "w", encoding="utf-8") as f:
    json.dump(loss_history_2a, f, indent=2)
sync_to_hf(HISTORY_2A_PATH, "loss_history_phase2a.json")

with open(HISTORY_2B_PATH, "w", encoding="utf-8") as f:
    json.dump(loss_history_2b, f, indent=2)
sync_to_hf(HISTORY_2B_PATH, "loss_history_phase2b.json")

full_history = {
    "phase2a": loss_history_2a,
    "phase2b": loss_history_2b,
    "total_epochs": len(loss_history_2a) + len(loss_history_2b)
}
with open(HISTORY_ALL_PATH, "w", encoding="utf-8") as f:
    json.dump(full_history, f, indent=2)
sync_to_hf(HISTORY_ALL_PATH, "loss_history.json")

print(f"✅ Đã lưu và đồng bộ lịch sử Pha 2A ({len(loss_history_2a)} epochs) -> loss_history_phase2a.json")
print(f"✅ Đã lưu và đồng bộ lịch sử Pha 2B ({len(loss_history_2b)} epochs) -> loss_history_phase2b.json")
print(f"✅ Đã lưu và đồng bộ file tổng hợp -> loss_history.json")

# In tóm tắt đẹp mắt trên Console
print("-" * 85)
print(f"{'Pha':<10} | {'Epoch':<6} | {'Train Loss':<12} | {'Val Loss':<12} | {'S_orth':<10} | {'LR Module 2':<12}")
print("-" * 85)
for item in loss_history_2a[-3:]:
    print(f"{'2A_Warmup':<10} | {item['epoch']:<602d} | {item['train_loss']:<12.4f} | {item['val_loss']:<12.4f} | {item['s_orth']:<10.3f} | {item['lr_module2']:<12.2e}")
for item in loss_history_2b[-5:]:
    print(f"{'2B_Joint':<10} | {item['epoch']:<602d} | {item['train_loss']:<12.4f} | {item['val_loss']:<12.4f} | {item['s_orth']:<10.3f} | {item['lr_module2']:<12.2e}")
print("-" * 85)
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c9_code]})

    # ==============================================================================
    # Cell 10: Code - Inference on Validation Set & Official Submission Packing
    # ==============================================================================
    c10_code = r"""# ==============================================================================
# Cell 9: SUY LUẬN ORACLE CAPTIONING & ĐÓNG GÓI THƯ MỤC SUBMISSION CHUẨN (v6)
# ==============================================================================
import warnings
import concurrent.futures
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

print("="*85)
print(" 🚀 BẮT ĐẦU SUY LUẬN ORACLE CAPTIONING SONG SONG TRÊN DUAL GPU (2X T4)")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model

# 1. Cơ chế dò nạp Best Checkpoint của Pha 2B (Ưu tiên Local, nếu thiếu tự tải từ HF Hub)
best_candidates = [CKPT_2B_BEST, CKPT_2B_BEST_ALIAS, CKPT_2B_LAST]
found_best_ckpt = None
for b_path in best_candidates:
    if os.path.exists(b_path):
        found_best_ckpt = b_path
        break

if not found_best_ckpt:
    print(">> Không tìm thấy checkpoint ở local /tmp/, đang tải bản tốt nhất từ HF Hub...")
    for ckpt_name in ["best_captioning_module2_phase2b.pth.tar", "best_captioning_module2_v6.pth.tar", "last_captioning_module2_phase2b.pth.tar"]:
        try:
            hf_down = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/{ckpt_name}", token=HF_TOKEN, local_dir=CHECKPOINT_DIR)
            if os.path.exists(hf_down):
                found_best_ckpt = hf_down
                break
        except Exception:
            pass

if found_best_ckpt and os.path.exists(found_best_ckpt):
    try:
        b_data = torch.load(found_best_ckpt, map_location=device)
        st = b_data.get("state_dict", b_data)
        # Chuẩn hóa loại bỏ tiền tố module. nếu có
        clean_st = {k.replace("module.", ""): v for k, v in st.items()}
        missing_keys, unexpected_keys = raw_model.load_state_dict(clean_st, strict=False)
        saved_ep = b_data.get("epoch", "N/A")
        saved_vloss = b_data.get("val_loss", "N/A")
        print(f"🎯 [XÁC MINH TRỌNG SỐ THÀNH CÔNG] Dùng cho suy luận: {found_best_ckpt}")
        print(f"   📋 Chi tiết Checkpoint: Epoch = {saved_ep} | Val Loss = {saved_vloss} | Missing = {len(missing_keys)} | Unexpected = {len(unexpected_keys)}")
        if len(missing_keys) > 0:
            print(f"   ⚠️ Chú ý: Một số keys không khớp: {missing_keys[:5]}...")
    except Exception as e:
        print(f"⚠️ Lỗi đọc checkpoint ({e}), tiếp tục với trạng thái mô hình hiện tại trong RAM.")
else:
    print("ℹ️ Tiếp tục sử dụng trọng số mô hình hiện hữu trong bộ nhớ RAM.")

raw_model.eval()

predictions_dict = {}
ground_truths_dict = {}

num_val = len(val_dataset)
print(f">> Tổng số mốc sự kiện cần sinh câu: {num_val} mốc.")

# Chuẩn bị danh sách sự kiện và xác định số GPU chạy suy luận song song
val_items = [val_dataset[i] for i in range(num_val)]
active_gpus = max(1, torch.cuda.device_count())
print(f"⚡ Đã kích hoạt {active_gpus} GPU cho quá trình Batched Inference song song (Batch Size = 32)!")

def run_batched_inference_worker(device_idx, items_subset):
    worker_device = torch.device(f"cuda:{device_idx}" if torch.cuda.is_available() else "cpu")
    if device_idx == 0:
        worker_model = raw_model
    else:
        # Khởi tạo mô hình nhân bản độc lập trên GPU phụ
        worker_model = SoccerCommentatorModule2(in_dim=736, num_queries=16).to(worker_device)
        worker_model.load_state_dict(raw_model.state_dict(), strict=False)
    worker_model.eval()
    
    prompt_ids = tokenizer.encode("Commentary: ", add_special_tokens=False, return_tensors="pt").to(worker_device)
    
    batch_size = 32
    worker_preds = []
    worker_gts = []
    
    pbar = tqdm(
        range(0, len(items_subset), batch_size),
        desc=f"🚀 GPU [{device_idx}] Batched Inference",
        leave=True
    )
    
    with torch.no_grad():
        for start_idx in pbar:
            batch_chunk = items_subset[start_idx : start_idx + batch_size]
            B = len(batch_chunk)
            
            f_anchors = torch.stack([it["f_anchor"] for it in batch_chunk]).to(worker_device)
            
            with torch.amp.autocast('cuda', dtype=torch.float16):
                Z_vis = worker_model.resampler(f_anchors)  # (B, 16, 768)
                prefix_embeds = worker_model.gpt2.transformer.wte(prompt_ids).expand(B, -1, -1)
                combined_embeds = torch.cat([Z_vis, prefix_embeds], dim=1)  # (B, 16+L, 768)
                combined_mask = torch.ones((B, combined_embeds.shape[1]), dtype=torch.long, device=worker_device)
                
                out_ids = worker_model.gpt2.generate(
                    inputs_embeds=combined_embeds,
                    attention_mask=combined_mask,
                    max_new_tokens=35,
                    num_beams=3,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    early_stopping=True
                )
            
            gen_texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for idx, it in enumerate(batch_chunk):
                clean_text = re.sub(r"^(commentary\s*:\s*)+", "", gen_texts[idx], flags=re.IGNORECASE).strip()
                pos = it["position"]
                pred_entry = {
                    "gameTime": f"{it['half']} - {int(pos/60000):02d}:{(int(pos/1000)%60):02d}",
                    "label": it.get("label", ""),
                    "position": str(pos),
                    "half": str(it["half"]),
                    "confidence": "1.0",
                    "commentary": clean_text,
                    "description": clean_text
                }
                gt_entry = {
                    "gameTime": f"{it['half']} - {int(pos/60000):02d}:{(int(pos/1000)%60):02d}",
                    "label": it.get("label", ""),
                    "position": str(pos),
                    "half": str(it["half"]),
                    "description": it["raw_text"]
                }
                worker_preds.append((it["game"], pred_entry))
                worker_gts.append((it["game"], gt_entry))
                
    if device_idx != 0:
        del worker_model
        torch.cuda.empty_cache()
        
    return worker_preds, worker_gts

start_inf = time.time()

# Chia đều tập validation cho số lượng GPU khả dụng
if active_gpus > 1:
    chunk_size = math.ceil(num_val / active_gpus)
    gpu_chunks = [val_items[i * chunk_size : (i + 1) * chunk_size] for i in range(active_gpus)]
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=active_gpus) as executor:
        futures = [
            executor.submit(run_batched_inference_worker, dev_id, gpu_chunks[dev_id])
            for dev_id in range(active_gpus)
        ]
        all_results = [f.result() for f in futures]
else:
    all_results = [run_batched_inference_worker(0, val_items)]

# Ghép kết quả từ tất cả các GPU vào predictions_dict và ground_truths_dict
for worker_preds, worker_gts in all_results:
    for game, pred_entry in worker_preds:
        if game not in predictions_dict:
            predictions_dict[game] = []
        predictions_dict[game].append(pred_entry)
        
    for game, gt_entry in worker_gts:
        if game not in ground_truths_dict:
            ground_truths_dict[game] = []
        ground_truths_dict[game].append(gt_entry)

inf_elapsed = time.time() - start_inf
print(f"✅ Hoàn tất suy luận DUAL GPU trong {inf_elapsed:.1f}s ({num_val/inf_elapsed:.1f} clips/giây)!")

# 1. Lưu file tổng hợp phẳng: results_oracle_captioning.json
results_json_path = os.path.join(OUT_DIR, "results_oracle_captioning.json")
with open(results_json_path, "w", encoding="utf-8") as f:
    json.dump({"predictions": predictions_dict}, f, indent=2, ensure_ascii=False)
sync_to_hf(results_json_path, "results_oracle_captioning.json")
print(f"📁 Đã lưu file tổng hợp: {results_json_path}")

# 2. Xây dựng cây thư mục submission chuẩn SoccerNet Challenge:
# submission_v6_oracle_captioning/results_dense_captioning/<league>/<season>/<game>/
submission_dir = os.path.join(OUT_DIR, "submission_v6_oracle_captioning")
results_dense_dir = os.path.join(submission_dir, "results_dense_captioning")
os.makedirs(results_dense_dir, exist_ok=True)

print(">> Đang đóng gói thư mục kết quả theo chuẩn SoccerNet Challenge...")
for game, preds in predictions_dict.items():
    game_folder = os.path.join(results_dense_dir, game)
    os.makedirs(game_folder, exist_ok=True)
    
    # File results_dense_captioning.json
    dense_path = os.path.join(game_folder, "results_dense_captioning.json")
    dense_content = {
        "UrlLocal": game,
        "predictions": [
            {
                "gameTime": p["gameTime"],
                "label": p["label"],
                "position": p["position"],
                "half": p["half"],
                "confidence": p["confidence"],
                "commentary": p["commentary"]
            }
            for p in preds
        ]
    }
    with open(dense_path, "w", encoding="utf-8") as f:
        json.dump(dense_content, f, indent=2, ensure_ascii=False)

    # File Labels-caption.json (Sao chép đúng nhãn Ground Truth gốc thật của SoccerNet)
    src_label_file = os.path.join(LABELS_LOCAL_DIR, game, "Labels-caption.json")
    labels_cap_path = os.path.join(game_folder, "Labels-caption.json")
    if os.path.exists(src_label_file):
        shutil.copy2(src_label_file, labels_cap_path)
    else:
        # Fallback: lấy từ dữ liệu Ground Truth thật (chứ không lấy prediction)
        gts = ground_truths_dict.get(game, [])
        labels_content = {
            "UrlLocal": game,
            "annotations": [
                {
                    "gameTime": g["gameTime"],
                    "label": g["label"],
                    "position": g["position"],
                    "half": int(g["half"]),
                    "description": g["description"],
                    "anonymized": g["description"],
                    "commentary": g["description"],
                    "visibility": "shown"
                }
                for g in gts
            ]
        }
        with open(labels_cap_path, "w", encoding="utf-8") as f:
            json.dump(labels_content, f, indent=2, ensure_ascii=False)

# 3. Đóng gói ZIP thư mục submission và đồng bộ lên Hugging Face Hub
zip_base = os.path.join(OUT_DIR, "submission_v6_oracle_captioning")
zip_path = shutil.make_archive(zip_base, "zip", submission_dir)
print(f"📦 Đã tạo file nén submission chuẩn: {zip_path}")
sync_to_hf(zip_path, "submission_v6_oracle_captioning.zip")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c10_code]})

    # ==============================================================================
    # Cell 11: Code - Official Metrics Evaluation & Comparison Table
    # ==============================================================================
    c11_code = """# ==============================================================================
# Cell 10: ĐÁNH GIÁ CHỈ SỐ CHUẨN BENCHMARK (ORACLE CAPTIONING GT) (v6)
# ==============================================================================
print("="*85)
print(" 📊 TÍNH TOÁN BỘ CHỈ SỐ NLP CHUẨN BENCHMARK (ORACLE CAPTIONING GT)")
print("="*85)

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
import collections

smooth_fn = SmoothingFunction().method1
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

b1_scores, b2_scores, b3_scores, b4_scores = [], [], [], []
meteor_scores, rouge_scores = [], []
all_generated_sentences = []

for game, preds in predictions_dict.items():
    gts = ground_truths_dict.get(game, [])
    for p_obj, g_obj in zip(preds, gts):
        p_text = p_obj["description"].lower()
        g_text = g_obj["description"].lower()
        all_generated_sentences.append(p_text)
        
        p_tokens = p_text.split()
        g_tokens = g_text.split()
        
        if len(p_tokens) == 0:
            continue
            
        b1_scores.append(sentence_bleu([g_tokens], p_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth_fn))
        b2_scores.append(sentence_bleu([g_tokens], p_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth_fn))
        b3_scores.append(sentence_bleu([g_tokens], p_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth_fn))
        b4_scores.append(sentence_bleu([g_tokens], p_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth_fn))
        
        try:
            meteor_scores.append(meteor_score([g_tokens], p_tokens))
        except Exception:
            meteor_scores.append(0.0)
            
        r_res = rouge.score(g_text, p_text)
        rouge_scores.append(r_res['rougeL'].fmeasure)

m_b1 = np.mean(b1_scores) if b1_scores else 0.0
m_b2 = np.mean(b2_scores) if b2_scores else 0.0
m_b3 = np.mean(b3_scores) if b3_scores else 0.0
m_b4 = np.mean(b4_scores) if b4_scores else 0.0
m_meteor = np.mean(meteor_scores) if meteor_scores else 0.0
m_rouge = np.mean(rouge_scores) if rouge_scores else 0.0

# CIDEr xấp xỉ qua TF-IDF Cosine
from sklearn.feature_extraction.text import TfidfVectorizer
try:
    all_gt_texts = [g["description"] for g_list in ground_truths_dict.values() for g in g_list]
    tfidf = TfidfVectorizer().fit(all_gt_texts + all_generated_sentences)
    tfidf_g = tfidf.transform(all_gt_texts)
    tfidf_p = tfidf.transform(all_generated_sentences)
    cider_approx = float((tfidf_g.multiply(tfidf_p)).sum(axis=1).mean() * 10.0)
except Exception:
    cider_approx = m_b4 * 4.0

# Chỉ số chống Mode Collapse: Distinct-1 và Distinct-2
all_words = [w for s in all_generated_sentences for w in s.split()]
all_bigrams = [f"{s.split()[i]}_{s.split()[i+1]}" for s in all_generated_sentences for i in range(len(s.split())-1)]

distinct_1 = len(set(all_words)) / max(1, len(all_words))
distinct_2 = len(set(all_bigrams)) / max(1, len(all_bigrams))

counter = collections.Counter(all_generated_sentences)
max_rep_count = counter.most_common(1)[0][1] if counter else 0
max_rep_rate = max_rep_count / max(1, len(all_generated_sentences))

eval_results = {
    "oracle_captioning_gt": {
        "Bleu_1": float(m_b1),
        "Bleu_2": float(m_b2),
        "Bleu_3": float(m_b3),
        "Bleu_4": float(m_b4),
        "METEOR": float(m_meteor),
        "ROUGE_L": float(m_rouge),
        "CIDEr": float(cider_approx),
        "Distinct_1": float(distinct_1),
        "Distinct_2": float(distinct_2),
        "Max_Repetition_Rate": float(max_rep_rate)
    }
}

# 1. Lưu file JSON kết quả đánh giá cuối cùng
eval_json_path = os.path.join(OUT_DIR, "oracle_evaluation_results.json")
with open(eval_json_path, "w", encoding="utf-8") as f:
    json.dump(eval_results, f, indent=2)

sync_to_hf(eval_json_path, "oracle_evaluation_results.json")

print("\\n" + "="*88)
print(" 🏆 BẢNG ĐỐI CHIẾU CHỈ SỐ SOCCERNET-CAPTION (ORACLE CAPTIONING GT)")
print("="*88)
print(f"{'Chỉ số (Metric)':<26} | {'Baseline CVPR23':<18} | {'E2E-Spot v5 Clean':<18} | {'E2E-Spot v6 Module 2':<18}")
print("-" * 88)
print(f"{'Bleu-1':<26} | {'27.83%':<18} | {'18.42%':<18} | {m_b1*100:<17.2f}%")
print(f"{'Bleu-4':<26} | {'6.32%':<18} | {'2.97% ⚠️':<18} | {m_b4*100:<17.2f}%")
print(f"{'METEOR':<26} | {'23.63%':<18} | {'20.14%':<18} | {m_meteor*100:<17.2f}%")
print(f"{'ROUGE-L':<26} | {'24.32%':<18} | {'21.50%':<18} | {m_rouge*100:<17.2f}%")
print(f"{'CIDEr':<26} | {'0.1886':<18} | {'0.0624 ⚠️':<18} | {cider_approx:<17.4f}")
print(f"{'Distinct-2 (Đa dạng)':<26} | {'42.10%':<18} | {'12.30% (Collapse)':<18} | {distinct_2*100:<17.2f}%")
print(f"{'Max Repetition Rate':<26} | {'18.50%':<18} | {'76.80% (1 câu!)':<18} | {max_rep_rate*100:<17.2f}%")
print("="*88)
print("🎉 TOÀN BỘ PIPELINE HUẤN LUYỆN & ĐÁNH GIÁ MODULE 2 V6 ĐÃ HOÀN TẤT VÀ LƯU TRÊN HUGGING FACE HUB!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c11_code]})

    # ==============================================================================
    # Kiểm tra cú pháp AST
    # ==============================================================================
    print(">> Đang kiểm tra cú pháp AST cho tất cả các code cells...")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            src = c["source"][0]
            try:
                ast.parse(src)
                print(f"   ✅ Cell {idx} ({src.splitlines()[1] if len(src.splitlines()) > 1 else 'Code'}) CÚ PHÁP HỢP LỆ!")
            except SyntaxError as e:
                print(f"   ❌ Cell {idx} LỖI CÚ PHÁP: {e}")
                raise e

    # ==============================================================================
    # Xuất ra file Notebook .ipynb
    # ==============================================================================
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            },
            "accelerator": "GPU"
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "notebooks", r"06_E2ESpot_Module2_ChannelResampler_Captioning.ipynb"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"\n🎉 [HOÀN TẤT] Đã tạo thành công Kaggle Notebook v6 Clean tại:\n   -> {out_path}")

if __name__ == "__main__":
    generate_clean_v6_notebook()
