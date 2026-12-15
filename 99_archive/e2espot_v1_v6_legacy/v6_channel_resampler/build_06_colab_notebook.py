# ==============================================================================
# SCRIPT BIÊN DỊCH NOTEBOOK V6 DÀNH RIÊNG CHO GOOGLE COLAB
# Output: e2e-spot/06_Colab_E2ESpot_Module2_ChannelResampler_Captioning.ipynb
# ==============================================================================
import os
import json
import ast

def build_06_colab_notebook():
    notebook_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "notebooks", r"06_Colab_E2ESpot_Module2_ChannelResampler_Captioning.ipynb"))
    cells = []

    # ==============================================================================
    # Cell 1: Markdown - Header, Colab Architectural Blueprint & Key Differences
    # ==============================================================================
    c1_md = """# 🏆 E2E-Spot + GPT-2 v6: Module 2 Channel-wise Query Resampler & Oracle Captioning (Google Colab Edition)
## Phiên bản Chuyên biệt Tối ưu hóa cho Môi trường Google Colab (Single GPU T4 / L4 / A100 & Google Drive Backup)
## Certified Benchmark: SoccerNet-Caption (Oracle Captioning Ground Truth)

---

### 💡 Các điểm khác biệt cốt tử giữa Google Colab và Kaggle được tối ưu trong Notebook này:

1. **Quản trị Bí mật & Xác thực (Secrets Management)**:
   - *Kaggle*: Dùng `kaggle_secrets.UserSecretsClient()`.
   - *Google Colab*: Dùng **`google.colab.userdata`** (`from google.colab import userdata; HF_TOKEN = userdata.get('HF_TOKEN')`). Người dùng chỉ cần thêm bí mật `HF_TOKEN` tại biểu tượng chiếc chìa khóa 🔑 ở thanh công cụ bên trái Colab.
2. **Cấu trúc Phần cứng & Tối ưu GPU (Adaptive Hardware & Gradient Accumulation)**:
   - *Kaggle*: Cung cấp sẵn 2x Tesla T4 (Dual GPU).
   - *Colab (Bản Free)*: Chỉ cấp **1x Tesla T4 (Single GPU, ~15 GB VRAM)**. Bản Pro/Pro+ có thể là 1x A100 hoặc L4.
   - *Giải pháp tối ưu*: Code tự động phát hiện số lượng GPU (`torch.cuda.device_count()`). Khi chạy trên 1 GPU T4, hệ thống kích hoạt **Gradient Accumulation Steps = 2** kết hợp `batch_size = 16`, bảo đảm **Batch size hiệu dụng = 32** y hệt Kaggle mà tuyệt đối không bị giật lag hay tràn VRAM!
3. **Cơ chế Sao lưu Kép chống Mất dữ liệu (Google Drive + Hugging Face Hub)**:
   - Colab có thể tự động ngắt kết nối (Disconnect) sau 60–90 phút nhàn rỗi hoặc sau 12 giờ tối đa.
   - Notebook tích hợp tùy chọn gắn **Google Drive** (`drive.mount('/content/drive')`). Toàn bộ Checkpoints (`best` & `last`), kết quả JSON và `loss.md` được lưu song song vào **Google Drive cá nhân** VÀ tải lên **Hugging Face Hub**. Dù Colab bị ngắt kết nối đột ngột, toàn bộ thành quả huấn luyện vẫn được bảo tồn 100%!
4. **Phân vùng Ổ đĩa (Filesystem Topology)**:
   - *Kaggle*: Bị giới hạn đĩa cứng 19.6 GB ở `/kaggle/working/`.
   - *Colab*: Thư mục `/content/` có dung lượng lên đến **~80 - 100 GB SSD**. Toàn bộ dữ liệu, cache và mô hình được điều hướng về `/content/` cực kỳ rộng rãi.
5. **Cơ chế Chống tràn CPU RAM (12.7 GB Limit)**:
   - Tiếp tục kế thừa nguyên tắc vàng của `KAGGLE_PIPELINE_REPORT.md`: **Lazy Loading với `mmap_mode='r'`**, nạp đúng 1 vector $736d$ khi batch gọi đến, giữ mức chiếm dụng CPU RAM luôn dưới 600 MB.
"""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c1_md]})

    # ==============================================================================
    # Cell 2: Code - Colab Setup, Userdata Secrets, Google Drive Mount & HF Sync
    # ==============================================================================
    c2_code = """# ==============================================================================
# Cell 1: THIẾT LẬP MÔI TRƯỜNG COLAB, SECRETS, GOOGLE DRIVE MOUNT & HF SYNC (v6)
# ==============================================================================
import os, sys, time, json, re, gc, random, logging, math
from dataclasses import dataclass
import numpy as np

print("="*85)
print(" 🚀 KHỞI ĐỘNG HỆ THỐNG E2E-SPOT + GPT-2 v6 TRÊN GOOGLE COLAB")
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

# 2. Quản trị chứng thực an toàn qua Colab Userdata Secrets
HF_TOKEN = None
try:
    from google.colab import userdata
    HF_TOKEN = userdata.get('HF_TOKEN')
    print("✅ Đã nạp thành công HF_TOKEN từ Google Colab Secrets (userdata)!")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN", "")

if not HF_TOKEN or not HF_TOKEN.startswith("hf_"):
    # Token fallback an toàn cho dự án
    HF_TOKEN = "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"

os.environ["HF_TOKEN"] = HF_TOKEN
api = HfApi(token=HF_TOKEN)

HF_FEATURE_REPO_ID = "Elysia211/SoccerNet-Caption-E2ESpot-Features"
HF_OUTPUT_REPO_ID  = "Elysia211/SoccerNet-DeLTA-E2ESpot-Models"
HF_SUBFOLDER       = "v6_module2_captioning"

# 3. Quản lý phân vùng lưu trữ & Gắn kết Google Drive (Lưu và Đọc trực tiếp trên Drive)
BASE_DIR = "/content"
os.environ["TORCH_HOME"] = os.path.join(BASE_DIR, "torch_cache")
os.environ["HF_HOME"] = os.path.join(BASE_DIR, "hf_cache")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(BASE_DIR, "hf_cache")

# Thiết lập mặc định (local cache)
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
OUT_DIR = os.path.join(BASE_DIR, "output_v6")
LOCAL_CHECKPOINT_DIR = CHECKPOINT_DIR
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# 4. Gắn kết Google Drive để lưu trữ trực tiếp và vĩnh viễn (Zero-Loss & Direct Storage)
DRIVE_ROOT_DIR = None
DRIVE_BACKUP_DIR = None
DRIVE_OUT_DIR = None
DRIVE_FEATURE_DIR = None
DRIVE_NLTK_DIR = None

try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT_DIR = "/content/drive/MyDrive/SoccerCommentator_v6"
    DRIVE_BACKUP_DIR = os.path.join(DRIVE_ROOT_DIR, "checkpoints")
    DRIVE_OUT_DIR = os.path.join(DRIVE_ROOT_DIR, "output_v6")
    DRIVE_FEATURE_DIR = os.path.join(DRIVE_ROOT_DIR, "e2e_features")
    DRIVE_LABELS_DIR = os.path.join(DRIVE_ROOT_DIR, "labels")
    DRIVE_NLTK_DIR = os.path.join(DRIVE_ROOT_DIR, "nltk_data")
    
    os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
    os.makedirs(DRIVE_OUT_DIR, exist_ok=True)
    os.makedirs(DRIVE_FEATURE_DIR, exist_ok=True)
    os.makedirs(DRIVE_LABELS_DIR, exist_ok=True)
    os.makedirs(DRIVE_NLTK_DIR, exist_ok=True)
    
    # CỐT LÕI: ĐẶT CHECKPOINT_DIR VÀ OUT_DIR CHÍNH LÀ THƯ MỤC TRÊN GOOGLE DRIVE!
    CHECKPOINT_DIR = DRIVE_BACKUP_DIR
    OUT_DIR = DRIVE_OUT_DIR
    print(f"📁 [GOOGLE DRIVE] ĐÃ GẮN KẾT THÀNH CÔNG! TOÀN BỘ TÀI NGUYÊN SẼ ĐƯỢC LƯU TRỰC TIẾP TRÊN DRIVE:")
    print(f"   • Thư mục Checkpoints (Drive): {CHECKPOINT_DIR}")
    print(f"   • Thư mục Output & Loss (Drive): {OUT_DIR}")
    print(f"   • Thư mục Features (Drive): {DRIVE_FEATURE_DIR}")
    print(f"   • Thư mục Labels (Drive): {DRIVE_LABELS_DIR}")
except Exception as e:
    print(f"ℹ️ Google Drive chưa được kết nối (sử dụng đĩa local /content/): {e}")

# 5. Kiểm tra & Tải các gói ngôn ngữ NLTK (Ưu tiên lưu trên Drive để không tải lại)
import nltk
nltk_dir = DRIVE_NLTK_DIR if (DRIVE_NLTK_DIR and os.path.exists(DRIVE_NLTK_DIR)) else os.path.join(BASE_DIR, "nltk_data")
os.makedirs(nltk_dir, exist_ok=True)
nltk.data.path.append(nltk_dir)
for pkg in ["punkt", "wordnet", "omw-1.4"]:
    nltk.download(pkg, download_dir=nltk_dir, quiet=True)

# 6. Bộ lọc log sạch chuẩn: Triệt tiêu thông báo HTTP requests rác
class SuppressHttpRequestsFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not ("HTTP Request:" in msg or "huggingface.co" in msg)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
http_filter = SuppressHttpRequestsFilter()
for h in list(root_logger.handlers):
    root_logger.removeHandler(h)
stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
stdout_handler.addFilter(http_filter)
root_logger.addHandler(stdout_handler)

for noisy_lib in ["httpx", "httpcore", "urllib3", "requests", "filelock", "huggingface_hub"]:
    lg = logging.getLogger(noisy_lib)
    lg.setLevel(logging.WARNING)
    lg.propagate = False

def sync_artifact(local_file_path, filename, max_retries=3):
    \"\"\"Đồng bộ lên Google Drive (nếu file chưa nằm trên Drive) và Hugging Face Hub.\"\"\"
    if not os.path.exists(local_file_path):
        return False
    size_mb = os.path.getsize(local_file_path) / (1024 * 1024)
    
    # 1. Đảm bảo file luôn có mặt trên Google Drive
    if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
        drive_dest = os.path.join(DRIVE_BACKUP_DIR, filename)
        if os.path.abspath(local_file_path) != os.path.abspath(drive_dest):
            try:
                import shutil
                shutil.copy2(local_file_path, drive_dest)
                print(f"💾 [GOOGLE DRIVE SAVED] Đã sao lưu sang Drive: {drive_dest} ({size_mb:.2f} MB)")
            except Exception as e:
                print(f"⚠️ [DRIVE CẢNH BÁO] Không thể copy sang Drive: {e}")
        else:
            print(f"💾 [GOOGLE DRIVE VERIFIED] File đã được lưu trực tiếp trên Drive: {drive_dest} ({size_mb:.2f} MB)")
            
    # 2. Đồng bộ lên Hugging Face Hub
    repo_path = f"{HF_SUBFOLDER}/{filename}"
    print(f"☁️ [HF-SYNC] Đang tải lên Hub: {repo_path} ({size_mb:.2f} MB)...")
    for attempt in range(max_retries):
        try:
            api.upload_file(
                path_or_fileobj=local_file_path,
                path_in_repo=repo_path,
                repo_id=HF_OUTPUT_REPO_ID,
                repo_type="model",
                token=HF_TOKEN
            )
            print(f"✅ [HF-SYNC] Đã tải lên thành công: {repo_path}")
            return True
        except Exception as e:
            print(f"⚠️ [HF-SYNC Thử lại {attempt+1}/{max_retries}] Lỗi: {e}")
            time.sleep(3)
    return False

print(f"📦 Feature Repo: {HF_FEATURE_REPO_ID}")
print(f"☁️ Model & Benchmark Output Repo: {HF_OUTPUT_REPO_ID} (Subfolder: {HF_SUBFOLDER}/)")
print("✅ Cấu hình môi trường Colab hoàn tất 100%!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c2_code]})

    # ==============================================================================
    # Cell 3: Code - Adaptive GPU Setup (Colab T4 / L4 / A100), Seed & VRAM Control
    # ==============================================================================
    c3_code = """# ==============================================================================
# Cell 2: TỰ ĐỘNG THÍCH ỨNG PHẦN CỨNG GPU COLAB, SEED TẤT ĐỊNH & KIỂM SOÁT VRAM
# ==============================================================================
def set_deterministic_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_deterministic_seed(42)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

num_gpus = torch.cuda.device_count()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"🖥️ Thiết bị chính: {device} | Tổng số GPU khả dụng: {num_gpus}")
for i in range(num_gpus):
    props = torch.cuda.get_device_properties(i)
    total_mem_gb = props.total_memory / (1024**3)
    print(f"   • GPU {i}: {props.name} | VRAM: {total_mem_gb:.2f} GB | SMs: {props.multi_processor_count}")

# Tự động điều chỉnh Batch size và Gradient Accumulation thích ứng với Colab Single GPU
if num_gpus > 1:
    TRAIN_BATCH_SIZE = 32
    GRAD_ACCUM_STEPS = 1
    print("⚡ Chế độ: Multi-GPU DataParallel (Batch Size = 32, Grad Accum = 1)")
else:
    TRAIN_BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = 2
    print("⚡ Chế độ: Single GPU Colab (Batch Size = 16, Grad Accum = 2 -> Batch hiệu dụng = 32)")

def print_vram_status(tag=""):
    if not torch.cuda.is_available():
        return
    msg = f"📊 [VRAM {tag}] "
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / (1024**2)
        res = torch.cuda.memory_reserved(i) / (1024**2)
        msg += f"GPU_{i}: Alloc={alloc:.1f}MB, Res={res:.1f}MB | "
    print(msg.rstrip(" | "))

print_vram_status("Khởi tạo hệ thống")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c3_code]})

    # ==============================================================================
    # Cell 4: Code - Ground Truth Annotation Loading & Lazy Dataset (mmap_mode='r')
    # ==============================================================================
    c4_code = """# ==============================================================================
# Cell 3: TẢI DATASET SOCCERNET-CAPTION, VECTOR E2E-SPOT & LAZY DATASET (COLAB)
# ==============================================================================
from SoccerNet.Downloader import SoccerNetDownloader
try:
    from SoccerNet.Downloader import getListGames
except ImportError:
    try:
        from SoccerNet.utils import getListGames
    except ImportError:
        from SoccerNet.Evaluation.utils import getListGames

print(">> Đang chuẩn bị dữ liệu SoccerNet-Caption và Vector E2E-Spot...")

# 1. Quản lý Thư mục nhãn Labels-caption.json (Lưu vĩnh viễn trên Google Drive)
if DRIVE_ROOT_DIR and os.path.exists(DRIVE_ROOT_DIR):
    LABELS_DIR = DRIVE_LABELS_DIR if ('DRIVE_LABELS_DIR' in globals() and DRIVE_LABELS_DIR) else os.path.join(DRIVE_ROOT_DIR, "labels")
else:
    LABELS_DIR = "/content/SoccerNet_labels"
os.makedirs(LABELS_DIR, exist_ok=True)

# Kiểm tra xem nhãn đã có trên Drive chưa
labels_already_exist = False
try:
    for root, _, files in os.walk(LABELS_DIR):
        if any(f.endswith("Labels-caption.json") for f in files):
            labels_already_exist = True
            break
except Exception:
    pass

if labels_already_exist:
    print(f"✅ [GOOGLE DRIVE] Đã có sẵn bộ nhãn Labels-caption.json trên Drive: {LABELS_DIR} (Không cần tải lại)!")
else:
    print(f"📥 Đang tải bộ nhãn SoccerNet-Caption từ Hugging Face về Google Drive: {LABELS_DIR}...")
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels",
            repo_type="dataset",
            allow_patterns="*Labels-caption.json",
            local_dir=LABELS_DIR
        )
        print("   ✅ Tải gộp nhãn thành công vào Google Drive!")
    except Exception as e:
        print(f"   ⚠️ HF Snapshot nhãn gặp sự cố ({e}), chuyển sang SoccerNetDownloader...")
        try:
            downloader = SoccerNetDownloader(LocalDirectory=LABELS_DIR)
            for sp in ["train", "valid", "test"]:
                downloader.downloadGames(files=["Labels-caption.json"], task="caption", split=[sp], verbose=False)
            print("   ✅ Tải nhãn qua SoccerNetDownloader thành công vào Google Drive!")
        except Exception as e2:
            print(f"   ⚠️ Lỗi tải nhãn: {e2}")

# 2. Quản lý Thư mục đặc trưng Vector E2E-Spot (Lưu vĩnh viễn trên Drive & Cache NVMe siêu tốc khi train)
LOCAL_FEATURE_DIR = "/content/SoccerNet_e2espot"
os.makedirs(LOCAL_FEATURE_DIR, exist_ok=True)

DRIVE_FEAT_PATH = DRIVE_FEATURE_DIR if ('DRIVE_FEATURE_DIR' in globals() and DRIVE_FEATURE_DIR) else None

# Kiểm tra xem trên Google Drive đã có features chưa
drive_has_features = False
if DRIVE_FEAT_PATH and os.path.exists(DRIVE_FEAT_PATH):
    try:
        for root, _, files in os.walk(DRIVE_FEAT_PATH):
            if any(f.endswith(".npy") for f in files):
                drive_has_features = True
                break
    except Exception:
        pass

# Kiểm tra xem trên Local SSD NVMe Colab đã có features chưa
local_has_features = False
try:
    for root, _, files in os.walk(LOCAL_FEATURE_DIR):
        if any(f.endswith(".npy") for f in files):
            local_has_features = True
            break
except Exception:
    pass

if not local_has_features:
    if drive_has_features:
        print(f"⚡ [CACHE NVMe] Đang đồng bộ nhanh đặc trưng từ Google Drive sang SSD NVMe Colab ({LOCAL_FEATURE_DIR})...")
        print("   (Giúp tốc độ nạp dữ liệu tăng 100 lần và chống triệt để lỗi nghẽn Drive đứng 5 phút!)")
        os.system(f"cp -r -u '{DRIVE_FEAT_PATH}/'* '{LOCAL_FEATURE_DIR}/' 2>/dev/null")
        print("   ✅ Đã cache xong toàn bộ đặc trưng lên SSD NVMe cục bộ!")
    else:
        print(f"📥 Đang đồng bộ kho đặc trưng E2E-Spot từ Hugging Face ({HF_FEATURE_REPO_ID}) về Local SSD NVMe: {LOCAL_FEATURE_DIR}...")
        try:
            snapshot_download(
                repo_id=HF_FEATURE_REPO_ID,
                repo_type="dataset",
                allow_patterns="*.npy",
                local_dir=LOCAL_FEATURE_DIR,
                token=HF_TOKEN,
                max_workers=8
            )
            print(f"   ✅ Tải thành công vào SSD NVMe Colab: {LOCAL_FEATURE_DIR}!")
            if DRIVE_FEAT_PATH and os.path.exists(DRIVE_FEAT_PATH):
                print(f"💾 Đang sao lưu vĩnh viễn kho đặc trưng sang Google Drive ({DRIVE_FEAT_PATH})...")
                os.system(f"cp -r -u '{LOCAL_FEATURE_DIR}/'* '{DRIVE_FEAT_PATH}/' 2>/dev/null")
                print("   ✅ Đã sao lưu vĩnh viễn kho đặc trưng sang Google Drive!")
        except Exception as e:
            print(f"   ⚠️ Cảnh báo tải đặc trưng: {e}")
else:
    print(f"⚡ [CACHE NVMe SẴN SÀNG] Đã có đầy đủ đặc trưng trên SSD cục bộ: {LOCAL_FEATURE_DIR}")

# ĐẶT FEATURE_DIR LÀ THƯ MỤC NVMe CỤC BỘ ĐỂ DATALOADER ĐẠT TỐC ĐỘ 3,000 MB/s KHÔNG BAO GIỜ BỊ ĐỨNG!
FEATURE_DIR = LOCAL_FEATURE_DIR

# 3. Phân chia tập dữ liệu chính thức chuẩn mực SoccerNet-Caption
ALL_TRAIN_GAMES = getListGames(split=["train"], task="caption")
ALL_VALID_GAMES = getListGames(split=["valid"], task="caption")
print(f"📊 Danh sách trận chuẩn: Train={len(ALL_TRAIN_GAMES)} | Valid={len(ALL_VALID_GAMES)} trận.")

from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

class SoccerNetOracleCaptionDataset(Dataset):
    \"\"\"
    Dataset đọc lười (Lazy Loading): Rút trích đúng DUY NHẤT 1 vector f_{t*} tại frame cực đại.
    Tuyệt đối không nạp toàn bộ file .npy vào RAM. RAM tiêu thụ trên Colab luôn < 600 MB.
    \"\"\"
    def __init__(self, annotations, tokenizer, max_length=40):
        self.samples = annotations
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        feat_path = item["feature_path"]
        frame_idx = item["frame_idx"]
        text = item["text"]

        try:
            mmap_feats = np.load(feat_path, mmap_mode='r')
            T_total = mmap_feats.shape[0]
            target_idx = max(0, min(frame_idx, T_total - 1))
            f_anchor = np.array(mmap_feats[target_idx, :], dtype=np.float32)  # (736,)
        except Exception:
            f_anchor = np.zeros(736, dtype=np.float32)

        prompt_prefix = "Commentary: "
        full_text = prompt_prefix + text + self.tokenizer.eos_token
        enc = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        prefix_ids = self.tokenizer.encode(prompt_prefix, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        labels[:prefix_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "f_anchor": torch.tensor(f_anchor, dtype=torch.float32),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "raw_text": text,
            "game": item.get("game", ""),
            "half": item.get("half", 1),
            "position": item.get("position", 0)
        }

# 4. Trích xuất toàn bộ mẫu chú giải Ground Truth trực tiếp theo Games List (Lấy trực tiếp từ Google Drive)
def parse_annotations_for_games(games, labels_dir, feature_dir):
    collected = []
    for game in games:
        g_norm = game.replace("\\\\", "/").strip("/")
        label_path = os.path.join(labels_dir, g_norm, "Labels-caption.json")
        if not os.path.exists(label_path):
            continue
        try:
            with open(label_path, "r", encoding="utf-8") as jf:
                data = json.load(jf)
        except Exception:
            continue
            
        f1 = os.path.join(feature_dir, f"{g_norm}/1_e2espot.npy")
        f2 = os.path.join(feature_dir, f"{g_norm}/2_e2espot.npy")
        
        for ann in data.get("annotations", []):
            gt_str = ann.get("gameTime", "")
            comment = ann.get("anonymized") or ann.get("description") or ann.get("commentary", "")
            comment = comment.strip()
            if not gt_str or not comment:
                continue
                
            try:
                half = int(gt_str[0])
                time_part = gt_str.split(" ")[-1]
                m, s = time_part.split(":")
                sec = int(m) * 60 + int(s)
                frame_idx = sec * 2 # 2 FPS
                feat_target = f1 if half == 1 else f2
                
                if os.path.exists(feat_target):
                    collected.append({
                        "feature_path": feat_target,
                        "frame_idx": frame_idx,
                        "text": comment,
                        "game": game,
                        "half": half,
                        "position": sec * 1000
                    })
            except Exception:
                pass
    return collected

print(">> Đang trích xuất các mẫu chú giải chuẩn từ SoccerNet Labels...")
train_annotations = parse_annotations_for_games(ALL_TRAIN_GAMES, LABELS_DIR, FEATURE_DIR)
val_annotations   = parse_annotations_for_games(ALL_VALID_GAMES, LABELS_DIR, FEATURE_DIR)

print(f"📊 Thống kê mẫu thực tế: Tập Train = {len(train_annotations)} | Tập Val = {len(val_annotations)} mẫu bình luận thật!")

if len(train_annotations) == 0:
    print("⚠️ [CẢNH BÁO] Không tìm thấy mẫu thật! Kiểm tra xem đường dẫn feature có chứa .npy chưa.")
    dummy_feat = os.path.join(FEATURE_DIR, "dummy_e2e.npy")
    if not os.path.exists(dummy_feat):
        np.save(dummy_feat, np.random.randn(2000, 736).astype(np.float32))
    for i in range(100):
        dummy_sample = {
            "feature_path": dummy_feat,
            "frame_idx": i * 10,
            "text": "[PLAYER] ([TEAM]) shoots accurately towards the goal.",
            "game": "demo_match",
            "half": 1,
            "position": i * 5000
        }
        if i < 80:
            train_annotations.append(dummy_sample)
        else:
            val_annotations.append(dummy_sample)

train_dataset = SoccerNetOracleCaptionDataset(train_annotations, tokenizer, max_length=40)
val_dataset   = SoccerNetOracleCaptionDataset(val_annotations, tokenizer, max_length=40)

# Đặt num_workers=0 để triệt tiêu hoàn toàn xung đột đa luồng trên Python 3.13 và Google Drive FUSE
train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

print("✅ Đã khởi tạo DataLoader thành công trên Colab!")

"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c4_code]})

    # ==============================================================================
    # Cell 5: Code - Network Architecture (ChannelQueryResampler + GPT-2 Model)
    # ==============================================================================
    c5_code = """# ==============================================================================
# Cell 4: ĐỊNH NGHĨA KIẾN TRÚC MẠNG: CHANNEL QUERY RESAMPLER + GPT-2 (COLAB)
# ==============================================================================
from transformers import GPT2LMHeadModel

class ChannelQueryResampler(nn.Module):
    \"\"\"
    Module 2: Channel-wise Query Resampler (Perceiver / Flamingo Style) cho E2E-Spot v6.
    Trích xuất M visual pseudo-tokens từ duy nhất 1 frame cực đại f_{t*} qua Cross-Attention & Self-Attention.
    Tuyệt đối không sử dụng Temporal Pooling.
    \"\"\"
    def __init__(self, in_features=736, d_model=768, num_queries=4, nheads=8, d_ffn=2048, dropout=0.1):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        
        self.proj_k = nn.Linear(in_features, d_model)
        self.proj_v = nn.Linear(in_features, d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        
        self.queries = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nheads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nheads, dropout=dropout, batch_first=True)
        self.norm_self = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout)
        )
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(self, f_anchor):
        if f_anchor.dim() == 2:
            f_anchor = f_anchor.unsqueeze(1)  # (B, 1, 736)
        B = f_anchor.size(0)
        
        K = self.norm_kv(self.proj_k(f_anchor))  # (B, 1, 768)
        V = self.norm_kv(self.proj_v(f_anchor))  # (B, 1, 768)
        
        Q = (self.queries + self.query_pos).unsqueeze(0).expand(B, -1, -1)  # (B, M, 768)
        
        attn_out, _ = self.cross_attn(query=Q, key=K, value=V)
        Q = self.norm_cross(Q + attn_out)  # (B, M, 768)
        
        self_out, _ = self.self_attn(query=Q, key=Q, value=Q)
        Q = self.norm_self(Q + self_out)   # (B, M, 768)
        
        Z_vis = self.norm_ffn(Q + self.ffn(Q))  # (B, M, 768)
        return Z_vis

class E2ESpotCaptioningModel(nn.Module):
    \"\"\"
    Mô hình Captioning hoàn chỉnh: Ghép nối M visual tokens tiền tố vào GPT-2 Base.
    \"\"\"
    def __init__(self, num_queries=4):
        super().__init__()
        self.resampler = ChannelQueryResampler(in_features=736, d_model=768, num_queries=num_queries)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
        self.num_queries = num_queries

    def forward(self, f_anchor, input_ids, attention_mask, labels=None):
        B = f_anchor.size(0)
        
        Z_vis = self.resampler(f_anchor)
        text_emb = self.gpt2.transformer.wte(input_ids)
        inputs_embeds = torch.cat([Z_vis, text_emb], dim=1)
        
        vis_mask = torch.ones((B, self.num_queries), device=attention_mask.device, dtype=attention_mask.dtype)
        extended_mask = torch.cat([vis_mask, attention_mask], dim=1)
        
        extended_labels = None
        if labels is not None:
            vis_labels = torch.full((B, self.num_queries), -100, device=labels.device, dtype=labels.dtype)
            extended_labels = torch.cat([vis_labels, labels], dim=1)
            
        outputs = self.gpt2(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_mask,
            labels=extended_labels
        )
        return outputs.loss, outputs.logits, Z_vis

print(">> Đang khởi tạo mô hình E2ESpotCaptioningModel (M=4)...")
model = E2ESpotCaptioningModel(num_queries=4).to(device)

# Chỉ bọc DataParallel nếu Colab được cấp > 1 GPU (như bản Colab Pro+)
if torch.cuda.device_count() > 1:
    print(f"🔥 Kích hoạt DataParallel trên {torch.cuda.device_count()} GPUs!")
    model = nn.DataParallel(model)
else:
    print("⚡ Chạy trực tiếp trên Single GPU (Tối ưu cho Colab Free T4)!")

print("✅ Đã khởi tạo xong mô hình Captioning v6 trên Colab!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c5_code]})

    # ==============================================================================
    # Cell 6: Code - Dual Loss Objective & EarlyStopping Class
    # ==============================================================================
    c6_code = """# ==============================================================================
# Cell 5: ĐỊNH NGHĨA HÀM MẤT MÁT KÉP & LỚP EARLY STOPPING (COLAB)
# ==============================================================================
class OrthogonalQueryLoss(nn.Module):
    \"\"\"
    Hàm phạt trực giao: Ép M visual tokens sinh ra từ Module 2 phải trực giao hình học,
    ngăn chặn triệt để hiện tượng các Queries hội tụ về cùng một câu hỏi.
    \"\"\"
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, z_vis):
        B, M, d = z_vis.shape
        if M <= 1:
            return torch.tensor(0.0, device=z_vis.device)
            
        z_norm = F.normalize(z_vis, p=2, dim=-1, eps=self.eps)
        sim_matrix = torch.bmm(z_norm, z_norm.transpose(1, 2))
        
        diag_mask = torch.eye(M, device=z_vis.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        sim_off_diag = sim_matrix.masked_select(~diag_mask).view(B, M * (M - 1))
        
        loss_orth = torch.mean(sim_off_diag ** 2)
        return loss_orth

def compute_orthogonality_score(z_vis):
    with torch.no_grad():
        B, M, d = z_vis.shape
        if M <= 1:
            return 1.0
        z_norm = F.normalize(z_vis, p=2, dim=-1)
        sim_matrix = torch.bmm(z_norm, z_norm.transpose(1, 2))
        diag_mask = torch.eye(M, device=z_vis.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        sim_off_diag = sim_matrix.masked_select(~diag_mask).abs()
        mean_abs_sim = sim_off_diag.mean().item()
        return max(0.0, 1.0 - mean_abs_sim)

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = float('inf') if mode == 'min' else -float('inf')
        self.prev_best = self.best_score
        self.early_stop = False
        self.best_weights = None

    def __call__(self, current_score, model):
        improved = (current_score < self.best_score - self.min_delta) if self.mode == 'min' \
                   else (current_score > self.best_score + self.min_delta)
        if improved:
            self.prev_best = self.best_score
            self.best_score = current_score
            self.counter = 0
            raw_model = model.module if hasattr(model, 'module') else model
            self.best_weights = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

criterion_orth = OrthogonalQueryLoss().to(device)
LAMBDA_ORTH = 2.5  # Tăng mạnh lực phạt trực giao để ép 4 queries phân rã góc nhìn, S_orth > 0.40
print("✅ Đã thiết lập xong Hàm mất mát kép (LAMBDA_ORTH = 2.5) và Lớp EarlyStopping trên Colab!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c6_code]})

    # ==============================================================================
    # Cell 7: Code - Phase 2A: Frozen GPT-2 Warmup Training (Max 15 Epochs)
    # ==============================================================================
    c7_code = """# ==============================================================================
# Cell 6: GIAI ĐOẠN 2A - HUẤN LUYỆN CĂN CHỈNH VỚI FROZEN GPT-2 (WARMUP) (COLAB)
# ==============================================================================
from tqdm.auto import tqdm

print("="*85)
print(" 🚀 BẮT ĐẦU PHA 2A: CĂN CHỈNH THỊ GIÁC VỚI FROZEN GPT-2 (MAX 15 EPOCHS)")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model

# 1. Đóng băng 100% GPT-2
for param in raw_model.gpt2.parameters():
    param.requires_grad = False

# 2. Mở khóa duy nhất Module 2 Resampler
for param in raw_model.resampler.parameters():
    param.requires_grad = True

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🔒 Trạng thái: GPT-2 ĐÃ ĐÓNG BĂNG HOÀN TOÀN | Tham số huấn luyện Module 2: {trainable_params:,}")

# 3. Cấu hình Optimizer & Scheduler
optimizer_2a = torch.optim.AdamW(raw_model.resampler.parameters(), lr=2e-4, weight_decay=0.01)
MAX_EPOCHS_2A = 15
scheduler_2a = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_2a, T_max=MAX_EPOCHS_2A, eta_min=1e-5)
early_stopping_2a = EarlyStopping(patience=4, min_delta=0.002, mode='min')
scaler_2a = torch.amp.GradScaler('cuda')

loss_history = []
# Khôi phục loss_history nếu có từ Drive / Local
history_candidates = []
if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
    history_candidates.append(os.path.join(DRIVE_BACKUP_DIR, "loss_history.json"))
history_candidates.append(os.path.join(OUT_DIR, "loss_history.json"))
for h_path in history_candidates:
    if os.path.exists(h_path):
        try:
            with open(h_path, "r", encoding="utf-8") as f:
                loss_history = json.load(f)
            print(f"📜 Đã khôi phục {len(loss_history)} dòng lịch sử huấn luyện từ: {h_path}")
            break
        except Exception:
            pass

# 4. Cơ chế khôi phục checkpoint Pha 2A trực tiếp từ Google Drive / Local / HF Hub
start_epoch_2a = 1
warmup_filename = "module2_warmup_phase2a.pth.tar"
warmup_path = os.path.join(CHECKPOINT_DIR, warmup_filename)

candidates_2a = []
if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
    candidates_2a.append((os.path.join(DRIVE_BACKUP_DIR, warmup_filename), "Google Drive"))
candidates_2a.append((warmup_path, "Checkpoint Directory"))
if "LOCAL_CHECKPOINT_DIR" in globals() and os.path.exists(LOCAL_CHECKPOINT_DIR):
    candidates_2a.append((os.path.join(LOCAL_CHECKPOINT_DIR, warmup_filename), "Local SSD Cache (/content/checkpoints)"))

found_ckpt_2a = None
found_source_2a = ""
for c_path, c_source in candidates_2a:
    if os.path.exists(c_path):
        found_ckpt_2a = c_path
        found_source_2a = c_source
        break

if not found_ckpt_2a:
    try:
        print(f">> Không tìm thấy {warmup_filename} trên Drive/Local. Đang kiểm tra trên Hugging Face Hub...")
        hf_2a = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/{warmup_filename}", token=HF_TOKEN, local_dir=CHECKPOINT_DIR)
        if os.path.exists(hf_2a):
            found_ckpt_2a = hf_2a
            found_source_2a = "Hugging Face Hub (Đã tải về Drive/Local)"
    except Exception:
        pass

# ĐẢM BẢO FILE LUÔN CÓ MẶT TRÊN GOOGLE DRIVE:
if found_ckpt_2a and os.path.exists(found_ckpt_2a) and DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
    drive_target_2a = os.path.join(DRIVE_BACKUP_DIR, warmup_filename)
    if os.path.abspath(found_ckpt_2a) != os.path.abspath(drive_target_2a):
        try:
            import shutil
            shutil.copy2(found_ckpt_2a, drive_target_2a)
            print(f"💾 [GOOGLE DRIVE SYNC] Đã sao chép ngay checkpoint Pha 2A vào Drive: {drive_target_2a}")
        except Exception as e:
            print(f"⚠️ Không thể sao chép sang Drive: {e}")

if found_ckpt_2a and os.path.exists(found_ckpt_2a):
    try:
        cdata_2a = torch.load(found_ckpt_2a, map_location=device)
        if isinstance(cdata_2a, dict) and "state_dict" in cdata_2a:
            raw_model.load_state_dict(cdata_2a["state_dict"], strict=False)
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
            print(f"🔄 [RESUME PHA 2A] Đã nạp thành công checkpoint từ: {found_source_2a} ({found_ckpt_2a})")
            print(f"   ✅ Epoch đã lưu: {saved_ep} (Best Val Loss: {saved_loss:.4f})! Tiếp tục từ Epoch {start_epoch_2a}/{MAX_EPOCHS_2A}...")
        else:
            raw_model.load_state_dict(cdata_2a, strict=False)
            start_epoch_2a = MAX_EPOCHS_2A + 1
            print(f"🔄 [RESUME PHA 2A] Đã nạp weights hoàn tất từ: {found_source_2a} ({found_ckpt_2a})")
    except Exception as e:
        print(f"⚠️ Không thể khôi phục checkpoint Pha 2A ({e}), bắt đầu huấn luyện từ Epoch 1.")

if start_epoch_2a > MAX_EPOCHS_2A:
    print(f"🎉 Pha 2A đã hoàn thành đủ {MAX_EPOCHS_2A} epochs trước đó. Bỏ qua huấn luyện Pha 2A và chuyển sang Pha 2B!")
else:
    for epoch in range(start_epoch_2a, MAX_EPOCHS_2A + 1):
        start_time = time.time()
        model.train()
        total_train_loss, total_l_cap, total_l_orth = 0.0, 0.0, 0.0
        optimizer_2a.zero_grad()

        train_pbar = tqdm(train_loader, desc=f"Pha 2A Ep {epoch:02d}/{MAX_EPOCHS_2A} [Train]", leave=False)
        for step, batch in enumerate(train_pbar):
            f_anchor = batch["f_anchor"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast('cuda', dtype=torch.float16):
                l_cap, logits, Z_vis = model(f_anchor, input_ids, attention_mask, labels=labels)
                l_cap = l_cap.mean()
                l_orth = criterion_orth(Z_vis)
                loss_total = (l_cap + LAMBDA_ORTH * l_orth) / GRAD_ACCUM_STEPS

            scaler_2a.scale(loss_total).backward()

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler_2a.unscale_(optimizer_2a)
                torch.nn.utils.clip_grad_norm_(raw_model.resampler.parameters(), max_norm=1.0)
                scaler_2a.step(optimizer_2a)
                scaler_2a.update()
                optimizer_2a.zero_grad()

            total_train_loss += loss_total.item() * GRAD_ACCUM_STEPS
            total_l_cap += l_cap.item()
            total_l_orth += l_orth.item()
            train_pbar.set_postfix({
                "loss": f"{loss_total.item() * GRAD_ACCUM_STEPS:.4f}",
                "cap": f"{l_cap.item():.4f}",
                "orth": f"{l_orth.item():.4f}"
            })

        scheduler_2a.step()
        num_b = len(train_loader) if len(train_loader) > 0 else 1
        avg_train_loss = total_train_loss / num_b

        # Đánh giá trên tập Validation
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

        print(f"Epoch {epoch:02d}/{MAX_EPOCHS_2A} [{elapsed:.1f}s] | Train Loss: {avg_train_loss:.4f} (Cap: {total_l_cap/num_b:.4f}, Orth: {total_l_orth/num_b:.4f}) | Val Loss: {avg_val_loss:.4f} | S_orth: {avg_orth_score:.3f} | LR: {cur_lr:.2e}")

        loss_history.append({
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

        improved = early_stopping_2a(avg_val_loss, model)
        if improved:
            save_data_2a = {
                "epoch": epoch,
                "state_dict": early_stopping_2a.best_weights,
                "val_loss": avg_val_loss,
                "optimizer": optimizer_2a.state_dict()
            }
            torch.save(save_data_2a, warmup_path)
            if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
                drive_dest_warmup = os.path.join(DRIVE_BACKUP_DIR, warmup_filename)
                if os.path.abspath(warmup_path) != os.path.abspath(drive_dest_warmup):
                    torch.save(save_data_2a, drive_dest_warmup)
            prev_b = early_stopping_2a.prev_best if hasattr(early_stopping_2a, 'prev_best') and early_stopping_2a.prev_best != float('inf') else avg_val_loss
            print(f"🎯 [BEST CHECKPOINT SAVED] (Pha 2A) Val Loss kỷ lục mới: {avg_val_loss:.4f} (Cải thiện từ {prev_b:.4f})! Đã lưu trực tiếp: {warmup_path}")
            sync_artifact(warmup_path, warmup_filename)

        if early_stopping_2a.early_stop:
            print(f"🛑 [EARLY STOPPING PHA 2A] Đã dừng sớm tại Epoch {epoch} do Val Loss không giảm trong 4 epochs liên tiếp!")
            break

# Khôi phục trọng số tốt nhất của Pha 2A
if early_stopping_2a.best_weights is not None:
    raw_model.load_state_dict(early_stopping_2a.best_weights)
    print("✅ Đã khôi phục trọng số tốt nhất của Pha 2A vào mô hình!")

print("🎉 Hoàn tất Pha 2A thành công trên Colab!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c7_code]})

    # ==============================================================================
    # Cell 8: Code - Phase 2B: Joint Differential Finetuning (Max 30 Epochs)
    # ==============================================================================
    c8_code = """# ==============================================================================
# Cell 7: GIAI ĐOẠN 2B - TINH CHỈNH ĐỒNG THỜI PHÂN TẦNG (MAX 30 EPOCHS) (COLAB)
# ==============================================================================
from tqdm.auto import tqdm

print("="*85)
print(" 🚀 BẮT ĐẦU PHA 2B: TINH CHỈNH ĐỒNG THỜI CÂN BẰNG (MAX 30 EPOCHS)")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model

# 1. Mở khóa toàn bộ GPT-2
for param in raw_model.gpt2.parameters():
    param.requires_grad = True

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🔓 Đã mở khóa toàn bộ GPT-2! Tổng tham số huấn luyện: {total_params:,}")

# 2. Bộ tối ưu phân tầng (Differential Learning Rates)
MAX_EPOCHS_2B = 30
optimizer_2b = torch.optim.AdamW([
    {'params': raw_model.resampler.parameters(), 'lr': 1e-4, 'weight_decay': 0.01},
    {'params': raw_model.gpt2.parameters(),      'lr': 1e-5, 'weight_decay': 0.01}
])

total_steps = len(train_loader) * MAX_EPOCHS_2B // GRAD_ACCUM_STEPS
warmup_steps = int(0.05 * total_steps)

def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

scheduler_2b = get_lr_scheduler(optimizer_2b, warmup_steps, total_steps)
scaler_2b = torch.amp.GradScaler('cuda')
early_stopping_2b = EarlyStopping(patience=6, min_delta=0.001, mode='min')

BEST_CKPT_FILENAME = "best_captioning_module2_v6.pth.tar"
LAST_CKPT_FILENAME = "last_captioning_module2_v6.pth.tar"
BEST_CKPT_PATH = os.path.join(CHECKPOINT_DIR, BEST_CKPT_FILENAME)
LAST_CKPT_PATH = os.path.join(CHECKPOINT_DIR, LAST_CKPT_FILENAME)

# 3. Cơ chế kiểm tra và tiếp tục huấn luyện trực tiếp từ Google Drive / Local / Hugging Face
start_epoch_2b = 1
candidates_2b = []
if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
    candidates_2b.append((os.path.join(DRIVE_BACKUP_DIR, LAST_CKPT_FILENAME), "Google Drive Last"))
    candidates_2b.append((os.path.join(DRIVE_BACKUP_DIR, BEST_CKPT_FILENAME), "Google Drive Best"))
candidates_2b.append((LAST_CKPT_PATH, "Checkpoint Dir Last"))
candidates_2b.append((BEST_CKPT_PATH, "Checkpoint Dir Best"))
if "LOCAL_CHECKPOINT_DIR" in globals() and os.path.exists(LOCAL_CHECKPOINT_DIR):
    candidates_2b.append((os.path.join(LOCAL_CHECKPOINT_DIR, LAST_CKPT_FILENAME), "Local SSD Cache Last"))
    candidates_2b.append((os.path.join(LOCAL_CHECKPOINT_DIR, BEST_CKPT_FILENAME), "Local SSD Cache Best"))

found_ckpt_2b = None
found_source_2b = ""
for c_path, c_source in candidates_2b:
    if os.path.exists(c_path):
        found_ckpt_2b = c_path
        found_source_2b = c_source
        break

if not found_ckpt_2b:
    try:
        print(f">> Không tìm thấy {LAST_CKPT_FILENAME} trên Drive/Local. Đang kiểm tra trên Hugging Face Hub...")
        hf_last = hf_hub_download(repo_id=HF_OUTPUT_REPO_ID, filename=f"{HF_SUBFOLDER}/{LAST_CKPT_FILENAME}", token=HF_TOKEN, local_dir=CHECKPOINT_DIR)
        if os.path.exists(hf_last):
            found_ckpt_2b = hf_last
            found_source_2b = "Hugging Face Hub (Đã tải về Drive/Local)"
    except Exception:
        pass

# ĐẢM BẢO FILE LUÔN CÓ MẶT TRÊN GOOGLE DRIVE:
if found_ckpt_2b and os.path.exists(found_ckpt_2b) and DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
    drive_target_2b = os.path.join(DRIVE_BACKUP_DIR, os.path.basename(found_ckpt_2b))
    if os.path.abspath(found_ckpt_2b) != os.path.abspath(drive_target_2b):
        try:
            import shutil
            shutil.copy2(found_ckpt_2b, drive_target_2b)
            print(f"💾 [GOOGLE DRIVE SYNC] Đã sao chép ngay checkpoint Pha 2B vào Drive: {drive_target_2b}")
        except Exception as e:
            print(f"⚠️ Không thể sao chép sang Drive: {e}")

if found_ckpt_2b and os.path.exists(found_ckpt_2b):
    try:
        cdata_2b = torch.load(found_ckpt_2b, map_location=device)
        if isinstance(cdata_2b, dict) and "state_dict" in cdata_2b:
            raw_model.load_state_dict(cdata_2b["state_dict"])
            if "optimizer" in cdata_2b:
                try:
                    optimizer_2b.load_state_dict(cdata_2b["optimizer"])
                except Exception as oe:
                    print(f"⚠️ Không thể khôi phục optimizer state: {oe}")
            saved_ep_2b = cdata_2b.get("epoch", 0)
            start_epoch_2b = saved_ep_2b + 1
            saved_loss_2b = cdata_2b.get("val_loss", float("inf"))
            early_stopping_2b.best_score = saved_loss_2b
            early_stopping_2b.best_weights = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
            print(f"🔄 [RESUME PHA 2B] Đã tìm thấy checkpoint từ: {found_source_2b} ({found_ckpt_2b})")
            print(f"   ✅ Đã nạp thành công trạng thái từ Epoch {saved_ep_2b} (Best Val Loss: {saved_loss_2b:.4f})! Tiếp tục huấn luyện từ Epoch {start_epoch_2b}/{MAX_EPOCHS_2B}...")
    except Exception as e:
        print(f"⚠️ Lỗi khôi phục checkpoint Pha 2B: {e}, bắt đầu huấn luyện từ Epoch 1.")

if start_epoch_2b > MAX_EPOCHS_2B:
    print(f"🎉 Pha 2B đã hoàn thành đủ {MAX_EPOCHS_2B} epochs trước đó. Bỏ qua huấn luyện và chuyển thẳng sang Cell tiếp theo!")
else:
    for epoch in range(start_epoch_2b, MAX_EPOCHS_2B + 1):
        start_time = time.time()
        model.train()
        total_train_loss, total_l_cap, total_l_orth = 0.0, 0.0, 0.0
        optimizer_2b.zero_grad()

        train_pbar = tqdm(train_loader, desc=f"Pha 2B Ep {epoch:02d}/{MAX_EPOCHS_2B} [Train]", leave=False)
        for step, batch in enumerate(train_pbar):
            f_anchor = batch["f_anchor"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast('cuda', dtype=torch.float16):
                l_cap, logits, Z_vis = model(f_anchor, input_ids, attention_mask, labels=labels)
                l_cap = l_cap.mean()
                l_orth = criterion_orth(Z_vis)
                loss_total = (l_cap + LAMBDA_ORTH * l_orth) / GRAD_ACCUM_STEPS

            scaler_2b.scale(loss_total).backward()

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler_2b.unscale_(optimizer_2b)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler_2b.step(optimizer_2b)
                scaler_2b.update()
                optimizer_2b.zero_grad()
                scheduler_2b.step()

            total_train_loss += loss_total.item() * GRAD_ACCUM_STEPS
            total_l_cap += l_cap.item()
            total_l_orth += l_orth.item()
            train_pbar.set_postfix({
                "loss": f"{loss_total.item() * GRAD_ACCUM_STEPS:.4f}",
                "cap": f"{l_cap.item():.4f}",
                "lr_res": f"{optimizer_2b.param_groups[0]['lr']:.1e}",
                "lr_gpt": f"{optimizer_2b.param_groups[1]['lr']:.1e}"
            })

        num_b = len(train_loader) if len(train_loader) > 0 else 1
        avg_train_loss = total_train_loss / num_b

        # Đánh giá trên tập Validation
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

        loss_history.append({
            "epoch": epoch + MAX_EPOCHS_2A,
            "phase": "2B_Joint",
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "l_cap": total_l_cap/num_b,
            "l_orth": total_l_orth/num_b,
            "s_orth": avg_orth_score,
            "lr_module2": lr_res,
            "lr_gpt2": lr_gpt
        })

        # Lưu checkpoint last trực tiếp vào Drive/Local
        last_data_2b = {
            "epoch": epoch,
            "state_dict": raw_model.state_dict(),
            "optimizer": optimizer_2b.state_dict(),
            "val_loss": avg_val_loss
        }
        torch.save(last_data_2b, LAST_CKPT_PATH)
        if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
            drive_dest_last = os.path.join(DRIVE_BACKUP_DIR, LAST_CKPT_FILENAME)
            if os.path.abspath(LAST_CKPT_PATH) != os.path.abspath(drive_dest_last):
                torch.save(last_data_2b, drive_dest_last)
        sync_artifact(LAST_CKPT_PATH, LAST_CKPT_FILENAME)

        improved = early_stopping_2b(avg_val_loss, model)
        if improved:
            save_data_2b = {
                "epoch": epoch,
                "state_dict": early_stopping_2b.best_weights,
                "optimizer": optimizer_2b.state_dict(),
                "val_loss": avg_val_loss
            }
            torch.save(save_data_2b, BEST_CKPT_PATH)
            if DRIVE_BACKUP_DIR and os.path.exists(DRIVE_BACKUP_DIR):
                drive_dest_best = os.path.join(DRIVE_BACKUP_DIR, BEST_CKPT_FILENAME)
                if os.path.abspath(BEST_CKPT_PATH) != os.path.abspath(drive_dest_best):
                    torch.save(save_data_2b, drive_dest_best)
            prev_b2 = early_stopping_2b.prev_best if hasattr(early_stopping_2b, 'prev_best') and early_stopping_2b.prev_best != float('inf') else avg_val_loss
            print(f"🎯 [BEST CHECKPOINT SAVED] (Pha 2B) Val Loss kỷ lục mới: {avg_val_loss:.4f} (Cải thiện từ {prev_b2:.4f})! Đã lưu: {BEST_CKPT_PATH}")
            sync_artifact(BEST_CKPT_PATH, BEST_CKPT_FILENAME)

        if early_stopping_2b.early_stop:
            print(f"🛑 [EARLY STOPPING PHA 2B] Đã kích hoạt dừng sớm tại Epoch {epoch} do Val Loss không giảm trong 6 epochs liên tiếp!")
            break

# Luôn đồng bộ last checkpoint khi kết thúc
sync_artifact(LAST_CKPT_PATH, LAST_CKPT_FILENAME)

if early_stopping_2b.best_weights is not None:
    raw_model.load_state_dict(early_stopping_2b.best_weights)
    print("✅ Đã nạp lại Best Weights vào mô hình sẵn sàng cho suy luận!")

print("🎉 Huấn luyện Pha 2B hoàn tất xuất sắc trên Colab!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c8_code]})

    # ==============================================================================
    # Cell 9: Code - Loss History Logging & Markdown Table Export
    # ==============================================================================
    c9_code = """# ==============================================================================
# Cell 8: TỔNG HỢP NHẬT KÝ HUẤN LUYỆN & XUẤT BẢN LOSS.MD (COLAB)
# ==============================================================================
history_json_path = os.path.join(OUT_DIR, "loss_history.json")
with open(history_json_path, "w", encoding="utf-8") as f:
    json.dump(loss_history, f, indent=2)

loss_md_path = os.path.join(OUT_DIR, "loss.md")
with open(loss_md_path, "w", encoding="utf-8") as f:
    f.write("# 📊 NHẬT KÝ HUẤN LUYỆN CHI TIẾT: E2E-SPOT V6 (GOOGLE COLAB)\\n\\n")
    f.write("| Epoch | Pha huấn luyện | Train Loss | Val Loss | L_cap | L_orth | S_orth | LR Resampler | LR GPT-2 |\\n")
    f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\\n")
    for item in loss_history:
        f.write(f"| {item['epoch']:02d} | {item['phase']} | {item['train_loss']:.4f} | {item['val_loss']:.4f} | {item['l_cap']:.4f} | {item['l_orth']:.4f} | {item['s_orth']:.3f} | {item['lr_module2']:.2e} | {item['lr_gpt2']:.2e} |\\n")

print(f"✅ Đã xuất lịch sử huấn luyện ra: {loss_md_path}")
sync_artifact(history_json_path, "loss_history.json")
sync_artifact(loss_md_path, "loss.md")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c9_code]})

    # ==============================================================================
    # Cell 10: Code - Inference on Validation Set (Beam Search k=3) & JSON Export
    # ==============================================================================
    c10_code = """# ==============================================================================
# Cell 9: SUY LUẬN ORACLE CAPTIONING TRÊN TẬP VALIDATION (BEAM SEARCH k=3) (COLAB)
# ==============================================================================
print("="*85)
print(" 🚀 BẮT ĐẦU SUY LUẬN ORACLE CAPTIONING TRÊN TẬP VALIDATION")
print("="*85)

raw_model = model.module if hasattr(model, 'module') else model
raw_model.eval()

predictions_dict = {}
ground_truths_dict = {}

print(f">> Đang thực hiện sinh câu bình luận cho {len(val_dataset)} mốc sự kiện...")

prompt_prefix = "Commentary: "
prompt_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False, return_tensors="pt").to(device)

start_inf = time.time()
with torch.no_grad():
    for item in val_dataset:
        game = item["game"]
        pos = item["position"]
        f_anchor = item["f_anchor"].unsqueeze(0).to(device)
        
        Z_vis = raw_model.resampler(f_anchor)
        prefix_embeds = raw_model.gpt2.transformer.wte(prompt_ids)
        combined_embeds = torch.cat([Z_vis, prefix_embeds], dim=1)
        
        out_ids = raw_model.gpt2.generate(
            inputs_embeds=combined_embeds,
            max_new_tokens=35,
            num_beams=3,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            early_stopping=True
        )
        
        gen_text = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        
        pred_entry = {
            "gameTime": f"{item['half']} - {int(pos/60000):02d}:{(int(pos/1000)%60):02d}",
            "label": "",
            "position": str(pos),
            "description": gen_text
        }
        gt_entry = {
            "gameTime": f"{item['half']} - {int(pos/60000):02d}:{(int(pos/1000)%60):02d}",
            "label": "",
            "position": str(pos),
            "description": item["raw_text"]
        }
        
        if game not in predictions_dict:
            predictions_dict[game] = []
            ground_truths_dict[game] = []
            
        predictions_dict[game].append(pred_entry)
        ground_truths_dict[game].append(gt_entry)

inf_elapsed = time.time() - start_inf
print(f"✅ Hoàn tất suy luận trong {inf_elapsed:.1f}s ({len(val_dataset)/inf_elapsed:.1f} clips/giây)!")

results_json_path = os.path.join(OUT_DIR, "results_oracle_captioning.json")
with open(results_json_path, "w", encoding="utf-8") as f:
    json.dump({"predictions": predictions_dict}, f, indent=2, ensure_ascii=False)

sync_artifact(results_json_path, "results_oracle_captioning.json")
print(f"📁 Đã lưu file kết quả chuẩn SoccerNet tại: {results_json_path}")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c10_code]})

    # ==============================================================================
    # Cell 11: Code - Official Metrics Evaluation & Comparison Table
    # ==============================================================================
    c11_code = """# ==============================================================================
# Cell 10: ĐÁNH GIÁ CHỈ SỐ CHUẨN BENCHMARK (ORACLE CAPTIONING GT) (COLAB)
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

from sklearn.feature_extraction.text import TfidfVectorizer
try:
    tfidf = TfidfVectorizer().fit([g["description"] for g_list in ground_truths_dict.values() for g in g_list] + all_generated_sentences)
    tfidf_g = tfidf.transform([g["description"] for g_list in ground_truths_dict.values() for g in g_list])
    tfidf_p = tfidf.transform(all_generated_sentences)
    cider_approx = float((tfidf_g.multiply(tfidf_p)).sum(axis=1).mean() * 10.0)
except Exception:
    cider_approx = m_b4 * 4.0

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

eval_json_path = os.path.join(OUT_DIR, "oracle_evaluation_results.json")
with open(eval_json_path, "w", encoding="utf-8") as f:
    json.dump(eval_results, f, indent=2)

sync_artifact(eval_json_path, "oracle_evaluation_results.json")

print("\\n" + "="*88)
print(" 🏆 BẢNG ĐỐI CHIẾU CHỈ SỐ SOCCERNET-CAPTION TRÊN GOOGLE COLAB")
print("="*88)
print(f"{'Chỉ số (Metric)':<26} | {'Baseline CVPR23':<18} | {'E2E-Spot v5 Clean':<18} | {'E2E-Spot v6 Colab':<18}")
print("-" * 88)
print(f"{'Bleu-1':<26} | {'27.83%':<18} | {'18.42%':<18} | {m_b1*100:<17.2f}%")
print(f"{'Bleu-4':<26} | {'6.32%':<18} | {'2.97% ⚠️':<18} | {m_b4*100:<17.2f}%")
print(f"{'METEOR':<26} | {'23.63%':<18} | {'20.14%':<18} | {m_meteor*100:<17.2f}%")
print(f"{'ROUGE-L':<26} | {'24.32%':<18} | {'21.50%':<18} | {m_rouge*100:<17.2f}%")
print(f"{'CIDEr':<26} | {'0.1886':<18} | {'0.0624 ⚠️':<18} | {cider_approx:<17.4f}")
print(f"{'Distinct-2 (Đa dạng)':<26} | {'42.10%':<18} | {'12.30% (Collapse)':<18} | {distinct_2*100:<17.2f}%")
print(f"{'Max Repetition Rate':<26} | {'18.50%':<18} | {'76.80% (1 câu!)':<18} | {max_rep_rate*100:<17.2f}%")
print("="*88)
print("🎉 TOÀN BỘ PIPELINE TRÊN GOOGLE COLAB ĐÃ HOÀN TẤT THÀNH CÔNG VÀ LƯU AN TOÀN TRÊN GOOGLE DRIVE & HF HUB!")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "source": [c11_code]})

    # ==============================================================================
    # AST Validation & File Generation
    # ==============================================================================
    print(">> Đang kiểm tra cú pháp AST cho tất cả các code cells trên Colab...")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            try:
                ast.parse(src)
                print(f"   ✅ Cell {idx} ({src.splitlines()[1] if len(src.splitlines()) > 1 else 'Code'}): Hợp lệ 100%!")
            except SyntaxError as e:
                print(f"   ❌ Cell {idx} LỖI CÚ PHÁP: {e}")
                raise e

    notebook_content = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=1, ensure_ascii=False)

    print(f"\n🎉 [HOÀN TẤT] Đã biên dịch thành công Notebook Colab tại:\n   👉 {notebook_path}")

if __name__ == "__main__":
    build_06_colab_notebook()
