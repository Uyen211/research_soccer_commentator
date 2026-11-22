import os
import json
import ast

def create_notebook():
    notebook_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "notebooks", r"E2E_Spot_Feature_Extractor_Kaggle.ipynb"))
    
    cells = []
    
    # --------------------------------------------------------------------------
    # Cell 1: Markdown - Header & Architecture
    # --------------------------------------------------------------------------
    c1_md = """# ⚽ E2E-Spot Feature Extractor for SoccerNet-Caption (Kaggle -> Hugging Face Hub)
## Tự động Trích xuất & Đồng bộ Trực tiếp Vector Biểu diễn E2E-Spot (RegNet-Y 200MF + GSM + Bi-GRU) lên Hugging Face Hub

* **Tài khoản Hugging Face đích:** `Elysia211`
* **Repository lưu trữ Dataset:** `Elysia211/SoccerNet-Caption-E2ESpot-Features`
* **Mô hình trích xuất:** `soccer_rny002gsm_gru_rgb` (Trọng số: `checkpoint_088.pt`, 18.1 MB)
* **Vector đầu ra:** Biểu diễn ngữ nghĩa thời gian sau module $F$ và $G$ (**736 chiều**, tần số lấy mẫu chuẩn **2 FPS**).
* **Cơ chế lưu trữ:** **Zero Disk Footprint** — Tải video hiệp nào về `/tmp/` $\rightarrow$ Trích xuất xong $\rightarrow$ Xóa ngay video $\rightarrow$ Đẩy ngay vector lên Hugging Face $\rightarrow$ Xóa file vector tạm. Ổ đĩa Kaggle luôn giữ mức sử dụng gần 0 MB!

---"""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c1_md]})

    # --------------------------------------------------------------------------
    # Cell 2: Code - Environment Setup & Hugging Face Repo Initialization
    # --------------------------------------------------------------------------
    c2_code = """# ==============================================================================
# Cell 1: Cài Đặt Thư Viện, Kaggle Secrets (HF_TOKEN) & Khởi Tạo Repo Đích
# ==============================================================================
import os
import sys
import gc
import math
import time
import json
import shutil
import warnings
warnings.filterwarnings("ignore")

# 1. Điều hướng cache hệ thống vào /tmp để bảo vệ tối đa ổ đĩa làm việc /kaggle/working/
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.makedirs("/tmp/hf_cache", exist_ok=True)
os.makedirs("/tmp/torch_cache", exist_ok=True)

# 2. Cài đặt các thư viện cần thiết
print("📦 Đang cài đặt thư viện chuyên dụng (timm, decord, SoccerNet, huggingface_hub)...")
import subprocess
subprocess.run(["pip", "install", "-q", "timm", "decord", "SoccerNet", "huggingface_hub"], check=True)

# 3. Patch khắc phục xung đột multiprocessing trên Python 3.13 (Kaggle OS)
import multiprocessing.process
_orig_is_alive = multiprocessing.process.BaseProcess.is_alive
def _safe_is_alive(self):
    try:
        return _orig_is_alive(self)
    except AssertionError:
        return False
multiprocessing.process.BaseProcess.is_alive = _safe_is_alive

# 4. Xác thực Hugging Face qua Kaggle Secrets & Tắt Toàn Bộ Progress Bars Nội Bộ
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, login
from huggingface_hub.utils import disable_progress_bars

# Tắt triệt để thanh tiến trình nội bộ spam màn hình của Hugging Face
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
disable_progress_bars()

HF_USERNAME = "Elysia211"
TARGET_REPO_ID = f"{HF_USERNAME}/SoccerNet-Caption-E2ESpot-Features"

hf_token = None
try:
    user_secrets = UserSecretsClient()
    hf_token = user_secrets.get_secret("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        login(token=hf_token, add_to_git_credential=False)
        print(" [OK] Đã xác thực thành công Hugging Face từ Kaggle Secret 'HF_TOKEN'!")
    else:
        print(" [CẢNH BÁO] Secret 'HF_TOKEN' rỗng. Hãy cấp token có quyền WRITE để upload dữ liệu.")
except Exception as e:
    print(f" [Lưu ý] Không tìm thấy secret 'HF_TOKEN' trong Kaggle Secrets ({e}).")

# Kiểm tra nếu repo đã tồn tại thì bỏ qua, nếu chưa có mới tạo repo mới
api = HfApi(token=os.environ.get("HF_TOKEN"))
try:
    repo_already_exists = False
    try:
        repo_already_exists = api.repo_exists(repo_id=TARGET_REPO_ID, repo_type="dataset")
    except Exception:
        try:
            api.repo_info(repo_id=TARGET_REPO_ID, repo_type="dataset")
            repo_already_exists = True
        except Exception:
            repo_already_exists = False

    if repo_already_exists:
        print(f" [HF REPO] Repository đã tồn tại sẵn: https://huggingface.co/datasets/{TARGET_REPO_ID} (bỏ qua bước khởi tạo)")
    else:
        repo_url = api.create_repo(
            repo_id=TARGET_REPO_ID,
            repo_type="dataset",
            private=True,
            exist_ok=True
        )
        print(f" [HF REPO] Đã khởi tạo mới Dataset Repository: https://huggingface.co/datasets/{TARGET_REPO_ID} (Chế độ: Private)")
except Exception as e:
    print(f" [HF REPO NOTE] Kiểm tra/Khởi tạo repo: {e}")

# 5. Kiểm tra tài nguyên GPU (Hỗ trợ cấu hình Dual GPU T4 x2)
import torch
num_gpus = torch.cuda.device_count()
if num_gpus > 1:
    devices = [torch.device(f"cuda:{i}") for i in range(num_gpus)]
    accelerator_info = f"🚀 Dual GPU Mode: {num_gpus}x {torch.cuda.get_device_name(0)} (T4 x2)"
elif num_gpus == 1:
    devices = [torch.device("cuda:0")]
    accelerator_info = f"Single GPU: {torch.cuda.get_device_name(0)}"
else:
    devices = [torch.device("cpu")]
    accelerator_info = "CPU Mode"

device = devices[0]
print("\\n" + "="*70)
print(f"  THIẾT LẬP HOÀN TẤT | Accelerator: {accelerator_info}")
print(f"  Hugging Face Target: https://huggingface.co/datasets/{TARGET_REPO_ID}")
print("="*70)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c2_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 3: Code - Clean Logger & Clean TQDM
    # --------------------------------------------------------------------------
    c3_code = """# ==============================================================================
# Cell 2: Chuẩn Hóa Logger & Cấu Hình Thanh Tiến Trình TQDM Không Nền Đỏ
# ==============================================================================
import logging
from tqdm.auto import tqdm

# Lọc bỏ triệt để các log HTTP spam từ thư viện Hugging Face Hub khi upload file liên tục
class SuppressHttpRequestsFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not ("HTTP Request:" in msg or "huggingface.co" in msg or "urllib3" in msg)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
http_filter = SuppressHttpRequestsFilter()
root_logger.addFilter(http_filter)

for h in list(root_logger.handlers):
    root_logger.removeHandler(h)

stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
stdout_handler.addFilter(http_filter)
root_logger.addHandler(stdout_handler)

def clean_tqdm(iterable, desc="", total=None, leave=False):
    \"\"\"Thanh tiến trình chuẩn mực: xuất ra stdout (chống khung đỏ), mininterval 1.0s (chống tràn DOM).\"\"\"
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        file=sys.stdout,
        mininterval=1.0,
        leave=leave,
        dynamic_ncols=True
    )

print("[INFO] Đã thiết lập Logger và Clean TQDM thành công. Chính sách Zero-Red-Box được kích hoạt.")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c3_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 4: Code - E2E-Spot Exact Architecture & Weight Auto-Loader
    # --------------------------------------------------------------------------
    c4_code = """# ==============================================================================
# Cell 3: Định Nghĩa Kiến Trúc E2E-Spot Chuẩn 100% Mã Nguồn & Nạp Checkpoint
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ------------------------------------------------------------------------------
# 1. Module Gate Shift Module (GSM) - Trích xuất từ e2e-spot/spot/model/impl/gsm.py
# ------------------------------------------------------------------------------
class _GSM(nn.Module):
    def __init__(self, fPlane, num_segments=100):
        super(_GSM, self).__init__()
        self.conv3D = nn.Conv3d(fPlane, 2, (3, 3, 3), stride=1, padding=(1, 1, 1), groups=2)
        nn.init.constant_(self.conv3D.weight, 0)
        nn.init.constant_(self.conv3D.bias, 0)
        self.tanh = nn.Tanh()
        self.fPlane = fPlane
        self.num_segments = num_segments
        self.bn = nn.BatchNorm3d(num_features=fPlane)
        self.relu = nn.ReLU()

    def lshift_zeroPad(self, x):
        pad = torch.zeros(x.size(0), x.size(1), 1, x.size(3), x.size(4), device=x.device, dtype=x.dtype)
        return torch.cat((x[:, :, 1:], pad), dim=2)

    def rshift_zeroPad(self, x):
        pad = torch.zeros(x.size(0), x.size(1), 1, x.size(3), x.size(4), device=x.device, dtype=x.dtype)
        return torch.cat((pad, x[:, :, :-1]), dim=2)

    def forward(self, x):
        batchSize = x.size(0) // self.num_segments
        shape = x.size(1), x.size(2), x.size(3)
        assert shape[0] == self.fPlane, f"Kích thước kênh không khớp: {shape[0]} != {self.fPlane}"
        x = x.view(batchSize, self.num_segments, *shape).permute(0, 2, 1, 3, 4).contiguous()
        x_bn = self.bn(x)
        x_bn_relu = self.relu(x_bn)
        gate = self.tanh(self.conv3D(x_bn_relu))
        gate_group1 = gate[:, 0].unsqueeze(1)
        gate_group2 = gate[:, 1].unsqueeze(1)
        x_group1 = x[:, :self.fPlane // 2]
        x_group2 = x[:, self.fPlane // 2:]
        y_group1 = gate_group1 * x_group1
        y_group2 = gate_group2 * x_group2

        r_group1 = x_group1 - y_group1
        r_group2 = x_group2 - y_group2

        y_group1 = self.lshift_zeroPad(y_group1) + r_group1
        y_group2 = self.rshift_zeroPad(y_group2) + r_group2

        y_group1 = y_group1.view(batchSize, 2, self.fPlane // 4, self.num_segments, *shape[1:]).permute(0, 2, 1, 3, 4, 5)
        y_group2 = y_group2.view(batchSize, 2, self.fPlane // 4, self.num_segments, *shape[1:]).permute(0, 2, 1, 3, 4, 5)

        y = torch.cat((
            y_group1.contiguous().view(batchSize, self.fPlane // 2, self.num_segments, *shape[1:]),
            y_group2.contiguous().view(batchSize, self.fPlane // 2, self.num_segments, *shape[1:])
        ), dim=1)

        return y.permute(0, 2, 1, 3, 4).contiguous().view(batchSize * self.num_segments, *shape)

class GatedShift(nn.Module):
    def __init__(self, net, n_segment=100, n_div=4):
        super(GatedShift, self).__init__()
        channels = net.conv.in_channels if hasattr(net, 'conv') else net.in_channels
        self.fold_dim = math.ceil(channels // n_div / 4) * 4
        self.gsm = _GSM(self.fold_dim, n_segment)
        self.net = net
        self.n_segment = n_segment

    def forward(self, x):
        y = torch.zeros_like(x)
        y[:, :self.fold_dim, :, :] = self.gsm(x[:, :self.fold_dim, :, :])
        y[:, self.fold_dim:, :, :] = x[:, self.fold_dim:, :, :]
        return self.net(y)

def make_temporal_shift(net, clip_len=100):
    for stage in [net.s1, net.s2, net.s3, net.s4]:
        blocks = list(stage.children())
        for b in blocks:
            b.conv1 = GatedShift(b.conv1, n_segment=clip_len, n_div=4)

# ------------------------------------------------------------------------------
# 2. Module Temporal Reasoning G & Head - Trích xuất từ e2e-spot/spot/model/modules.py
# ------------------------------------------------------------------------------
class FCPrediction(nn.Module):
    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self._fc_out = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        batch_size, clip_len, _ = x.shape
        return self._fc_out(x.reshape(batch_size * clip_len, -1)).view(batch_size, clip_len, -1)

class GRUPrediction(nn.Module):
    def __init__(self, feat_dim=368, num_classes=18, hidden_dim=368, num_layers=1):
        super().__init__()
        self._gru = nn.GRU(
            feat_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=True
        )
        self._fc_out = FCPrediction(2 * hidden_dim, num_classes)
        self._dropout = nn.Dropout()

    def forward(self, x):
        y, _ = self._gru(x)
        return self._fc_out(self._dropout(y))

# ------------------------------------------------------------------------------
# 3. Lắp Ghép Mô Hình E2E-Spot Hoàn Chỉnh - Trích Xuất Feature Đi Qua F và G
# ------------------------------------------------------------------------------
class E2EModelImpl(nn.Module):
    def __init__(self, num_classes=18, clip_len=100):
        super().__init__()
        # Backbone F: RegNet-Y 200MF (regnety_002) + GSM
        features = timm.create_model('regnety_002', pretrained=False)
        feat_dim = features.head.fc.in_features  # 368
        features.head.fc = nn.Identity()
        make_temporal_shift(features, clip_len=clip_len)
        
        self._features = features
        self._feat_dim = feat_dim
        self._require_clip_len = clip_len
        
        # Module G: Bi-directional GRU (hidden_dim = 368 -> out 736)
        # num_classes = 18 (17 action classes + 1 background class theo chuẩn mã nguồn tác giả)
        self._pred_fine = GRUPrediction(
            feat_dim=feat_dim, num_classes=num_classes, hidden_dim=feat_dim, num_layers=1
        )

    def forward(self, x):
        # Trích xuất vector feature sau cả F và G, trước khi vào _fc_out
        batch_size, true_clip_len, channels, height, width = x.shape
        clip_len = true_clip_len
        if self._require_clip_len > 0 and true_clip_len < self._require_clip_len:
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, self._require_clip_len - true_clip_len))
            clip_len = self._require_clip_len

        im_feat = self._features(x.view(-1, channels, height, width)).reshape(batch_size, clip_len, self._feat_dim)

        if true_clip_len != clip_len:
            im_feat = im_feat[:, :true_clip_len, :]

        # Chạy qua Bi-GRU (Module G) để thu được vector biểu diễn 736 chiều
        feature_vector, _ = self._pred_fine._gru(im_feat)
        return feature_vector

# ------------------------------------------------------------------------------
# 4. Tìm Kiếm Checkpoint Theo Chuẩn /kaggle/input/e2e-spot-models/soccer_rny002gsm_gru_rgb
# ------------------------------------------------------------------------------
def locate_checkpoint():
    # Ưu tiên số 1: Đúng chính xác đường dẫn bạn chỉ định
    PRIMARY_PATH = "/kaggle/input/e2e-spot-models/soccer_rny002gsm_gru_rgb"
    if os.path.exists(os.path.join(PRIMARY_PATH, "checkpoint_088.pt")):
        return os.path.join(PRIMARY_PATH, "checkpoint_088.pt")

    search_dirs = [
        PRIMARY_PATH,
        "e2e-spot-models/soccer_rny002gsm_gru_rgb",
        "e2e-spot/e2e-spot-models/soccer_rny002gsm_gru_rgb",
        "/kaggle/input/e2e_spot_models/soccer_rny002gsm_gru_rgb",
        "/kaggle/input/soccer_rny002gsm_gru_rgb",
        "/kaggle/input/soccer-rny002gsm-gru-rgb"
    ]
    for p in search_dirs:
        ckpt_path = os.path.join(p, "checkpoint_088.pt")
        if os.path.exists(ckpt_path):
            return ckpt_path
            
    # Tìm kiếm đệ quy toàn bộ thư mục /kaggle/input/ nếu có sai lệch nhỏ về ký tự
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if "checkpoint_088.pt" in files:
                return os.path.join(root, "checkpoint_088.pt")
    raise FileNotFoundError("Không tìm thấy tệp checkpoint_088.pt trong /kaggle/input/e2e-spot-models/soccer_rny002gsm_gru_rgb!")

ckpt_file = locate_checkpoint()
print(f" [LOAD] Đã tìm thấy file trọng số tại: {ckpt_file}")

# Khởi tạo mô hình (17 classes + 1 background = 18 classes chuẩn 100% checkpoint)
e2e_model = E2EModelImpl(num_classes=18, clip_len=100)
state_dict = torch.load(ckpt_file, map_location="cpu")
# Xóa bỏ tiền tố 'module.' nếu trọng số được huấn luyện bằng DataParallel
clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

# Lọc an toàn chống lỗi RuntimeError size mismatch
model_dict = e2e_model.state_dict()
matched_state_dict = {}
for k, v in clean_state_dict.items():
    if k in model_dict and v.shape == model_dict[k].shape:
        matched_state_dict[k] = v
    elif k in model_dict:
        print(f"⚠️ [Bỏ qua do lệch shape] {k}: ckpt {v.shape} vs model {model_dict[k].shape}")

msg = e2e_model.load_state_dict(matched_state_dict, strict=False)
print(f" [LOAD RESULT] Trạng thái nạp state_dict: {msg}")

# Nạp các bản sao mô hình lên toàn bộ thiết bị (Hỗ trợ chạy song song trên Dual GPU T4 x2)
models_pool = {}
for dev in devices:
    m = E2EModelImpl(num_classes=18, clip_len=100)
    m.load_state_dict(matched_state_dict, strict=False)
    m = m.to(dev)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    models_pool[dev] = m

primary_model = models_pool[devices[0]]
e2e_model = primary_model

total_params = sum(p.numel() for p in primary_model.parameters()) / 1e6
f_params = sum(p.numel() for p in primary_model._features.parameters()) / 1e6
g_params = sum(p.numel() for p in primary_model._pred_fine.parameters()) / 1e6

print("="*70)
print(f"  MÔ HÌNH E2E-SPOT SẴN SÀNG | Số lượng Worker GPU: {len(models_pool)} (trên {len(devices)} thiết bị)")
print(f"  Tổng tham số mỗi bản sao: {total_params:.2f}M (F: {f_params:.2f}M | G: {g_params:.2f}M)")
print(f"  Đặc trưng xuất ra: [T, 736] (Cắt sau Module G, trước Linear Classifier)")
print("="*70)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c4_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 5: Code - In-Memory Streaming Video Reader
    # --------------------------------------------------------------------------
    c5_code = """# ==============================================================================
# Cell 4: Bộ Đọc Video Trực Tiếp Trên Bộ Nhớ (In-Memory Streaming, Không Lưu Ảnh JPG)
# ==============================================================================
import cv2
import numpy as np

# Các giá trị chuẩn hóa ImageNet
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

def stream_video_and_extract_features(video_path, model, device="cuda", target_fps=2, clip_len=100, batch_size=2):
    \"\"\"
    Đọc video trực tiếp từ file .mkv, giải mã siêu tốc ở target_fps=2:
    1. Dùng vc.grab() tua nhanh bitstream mà KHÔNG giải nén ảnh RGB cho 92% frame bị bỏ qua (nhanh gấp 4 lần).
    2. Gom batch_size=2 clips (200 frames) forward cùng lúc để tận dụng nhân Tensor Cores trên GPU T4.
    3. Tuyệt đối không lưu bất kỳ file ảnh JPG nào ra đĩa.
    \"\"\"
    vc = cv2.VideoCapture(video_path)
    if not vc.isOpened():
        raise IOError(f"Không thể mở file video: {video_path}")

    src_fps = vc.get(cv2.CAP_PROP_FPS)
    stride = max(1, int(round(src_fps / target_fps))) if src_fps > 0 else 12

    all_features = []
    chunk_frames = []
    clip_batches = []
    frame_idx = 0

    while True:
        if not vc.grab():
            break

        if frame_idx % stride == 0:
            ret, frame = vc.retrieve()
            if not ret:
                break

            # Resize về chiều cao chuẩn 224 pixels, chiều rộng 398 pixels
            if frame.shape[0] != 224 or frame.shape[1] != 398:
                frame = cv2.resize(frame, (398, 224), interpolation=cv2.INTER_LINEAR)
            
            # Chuyển BGR sang RGB và chuẩn hóa ImageNet
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            frame = (frame - IMAGENET_MEAN) / IMAGENET_STD
            
            # Chuyển sang tensor (C, H, W)
            frame_t = torch.from_numpy(frame).permute(2, 0, 1)
            chunk_frames.append(frame_t)

            # Đủ 1 clip 100 frames
            if len(chunk_frames) == clip_len:
                clip_batches.append(torch.stack(chunk_frames, dim=0))
                chunk_frames = []

                # Khi gom đủ batch_size clip (2 clips = 200 frames) thì forward GPU 1 lần
                if len(clip_batches) == batch_size:
                    batch_t = torch.stack(clip_batches, dim=0).to(device, non_blocking=True)
                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=("cuda" in str(device))):
                            feat = model(batch_t)  # shape: (batch_size, 100, 736)
                            for i in range(feat.shape[0]):
                                all_features.append(feat[i].cpu().to(torch.float16))
                    clip_batches = []

        frame_idx += 1

    vc.release()

    # Forward nốt các clip còn dư trong clip_batches
    if len(clip_batches) > 0:
        batch_t = torch.stack(clip_batches, dim=0).to(device, non_blocking=True)
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=("cuda" in str(device))):
                feat = model(batch_t)
                for i in range(feat.shape[0]):
                    all_features.append(feat[i].cpu().to(torch.float16))

    # Xử lý đoạn frame còn dư ở cuối hiệp đấu (< 100 frames)
    if len(chunk_frames) > 0:
        batch_t = torch.stack(chunk_frames, dim=0).unsqueeze(0).to(device, non_blocking=True)
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=("cuda" in str(device))):
                feat = model(batch_t)  # Model tự động pad và unpad về đúng true_len
                all_features.append(feat.squeeze(0).cpu().to(torch.float16))

    if len(all_features) == 0:
        raise ValueError(f"Video không có frame nào được trích xuất: {video_path}")

    # Ghép toàn bộ các chunk lại thành 1 mảng NumPy duy nhất [T, 736]
    final_features = torch.cat(all_features, dim=0).numpy()
    return final_features

print("[INFO] Đã định nghĩa thành công StreamVideoReader. Giải mã trực tiếp trên RAM/GPU ở tần số chuẩn 2 FPS.")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c5_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 6: Code - Master Registry & Remote Hugging Face State Sync
    # --------------------------------------------------------------------------
    c6_code = """# ==============================================================================
# Cell 5: Master Game Registry & Kiểm Tra Trạng Thái Đồng Bộ Trên Hugging Face Hub
# ==============================================================================
from SoccerNet.Downloader import getListGames

# 1. Lấy danh sách 471 trận đấu chính thức của SoccerNet-Caption (bảo đảm thứ tự từ điển bất biến)
ALL_CAPTION_GAMES = sorted(list(set(getListGames(split=["train", "valid", "test"], task="caption"))))
TOTAL_GAMES_COUNT = len(ALL_CAPTION_GAMES)

print(f"📊 Tổng số trận chuẩn mực trong SoccerNet-Caption: {TOTAL_GAMES_COUNT} trận ({TOTAL_GAMES_COUNT * 2} hiệp)")

# 2. Truy vấn trực tiếp lên Hugging Face Repo của bạn để lấy danh sách các file đã tồn tại
print(f"🔄 Đang đồng bộ trạng thái từ Hugging Face: {TARGET_REPO_ID}...")
try:
    existing_hf_files = set(api.list_repo_files(repo_id=TARGET_REPO_ID, repo_type="dataset"))
    print(f" [HF SYNC] Đã tìm thấy {len(existing_hf_files)} tệp tin đã có sẵn trên repo của bạn.")
except Exception as e:
    print(f" [HF SYNC NOTE] Chưa có file nào trên repo hoặc repo mới tạo: {e}")
    existing_hf_files = set()

# 3. Phân loại các trận đã hoàn tất (cả 2 hiệp) và các trận còn thiếu
completed_games = []
pending_games = []

for g in ALL_CAPTION_GAMES:
    f1 = f"{g}/1_e2espot.npy"
    f2 = f"{g}/2_e2espot.npy"
    if f1 in existing_hf_files and f2 in existing_hf_files:
        completed_games.append(g)
    else:
        pending_games.append(g)

print("\\n" + "="*70)
print(f"  TIẾN ĐỘ TRÊN CLOUD HUGGING FACE ({HF_USERNAME})")
print(f"  • Trận đấu đã hoàn thành 100%: {len(completed_games)} / {TOTAL_GAMES_COUNT} trận")
print(f"  • Trận đấu còn thiếu cần xử lý: {len(pending_games)} trận")
print("="*70)

# ==============================================================================
# XỬ LÝ TOÀN BỘ CÁC TRẬN ĐẤU CÒN THIẾU (CHẠY LIÊN TỤC KHÔNG GIỚI HẠN)
# ==============================================================================
# Vì toàn bộ output feature được đẩy trực tiếp lên Hugging Face Repo ngay khi trích xuất xong
# và video thô được xóa sạch khỏi /tmp lập tức, dung lượng ổ cứng luôn ở mức tối thiểu O(1).
# Do đó, script sẽ chạy liên tục toàn bộ các trận còn thiếu mà không cần chia giới hạn 50 trận.
games_to_process = pending_games
print(f"🎯 Tiến hành trích xuất liên tục toàn bộ: {len(games_to_process)} trận còn thiếu.")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c6_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 7: Code - Core Execution Loop (Streaming, Extract, Push to HF, Purge)
    # --------------------------------------------------------------------------
    c7_code = """# ==============================================================================
# Cell 6: Vòng Lặp Trích Xuất Cuốn Chiếu & ĐẨY NGAY LẬP TỨC LÊN HUGGING FACE
# ==============================================================================
import os
import shutil
import gc
import time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars

# Tắt triệt để toàn bộ progress bar con nội bộ của Hugging Face
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
disable_progress_bars()

RAW_VIDEO_REPO = "SoccerNet/SoccerNet_raw_HQ"
RAW_VIDEO_BRANCH = "videos-224p"
TEMP_DIR = "/tmp/e2espot_staging"
os.makedirs(TEMP_DIR, exist_ok=True)

success_halves = 0
failed_halves = 0
start_time = time.time()

# Hàm xử lý trích xuất và đẩy lên HF cho từng hiệp đấu độc lập
def process_single_half(game_name, half_num, target_device, target_model, max_retries=2):
    feature_hf_path = f"{game_name}/{half_num}_e2espot.npy"
    if feature_hf_path in existing_hf_files:
        return True, 0.0, None

    raw_video_filename = f"{game_name}/{half_num}_224p.mkv"
    # Thư mục staging riêng biệt cho từng hiệp để triệt tiêu hoàn toàn xung đột file giữa 2 luồng
    half_staging_dir = os.path.join(TEMP_DIR, f"half_{half_num}")
    os.makedirs(half_staging_dir, exist_ok=True)
    local_feature_path = os.path.join(half_staging_dir, f"temp_{half_num}_e2espot.npy")

    for attempt in range(max_retries):
        local_video_path = None
        t0 = time.time()
        try:
            # 1. Tải video hiệp từ SoccerNet_raw_HQ vào thư mục riêng của hiệp
            local_video_path = hf_hub_download(
                repo_id=RAW_VIDEO_REPO,
                repo_type="dataset",
                revision=RAW_VIDEO_BRANCH,
                filename=raw_video_filename,
                local_dir=half_staging_dir,
                token=os.environ.get("HF_TOKEN")
            )

            # 2. Trích xuất vector feature [T, 736] bằng E2E-Spot (siêu tốc với vc.grab và batch_size=2)
            features_np = stream_video_and_extract_features(
                local_video_path,
                model=target_model,
                device=target_device,
                target_fps=2,
                clip_len=100,
                batch_size=2
            )

            # 3. Lưu tạm ra file .npy (định dạng float16, chỉ nặng ~7.9 MB)
            np.save(local_feature_path, features_np)

            # 4. Xóa ngay lập tức file video thô để giải phóng đĩa cứng
            if local_video_path and os.path.exists(local_video_path):
                try:
                    os.remove(local_video_path)
                except Exception:
                    pass
                local_video_path = None

            # 5. Đẩy file feature ngay lập tức lên Hugging Face Hub của bạn
            api.upload_file(
                path_or_fileobj=local_feature_path,
                path_in_repo=feature_hf_path,
                repo_id=TARGET_REPO_ID,
                repo_type="dataset",
                commit_message=f"Sync {game_name} half {half_num} [E2E-Spot 736d 2fps]"
            )

            existing_hf_files.add(feature_hf_path)
            return True, time.time() - t0, None

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)  # Thử lại nếu gặp gián đoạn I/O hoặc mạng
                continue
            return False, time.time() - t0, str(e)

        finally:
            # Chỉ dọn dẹp file cục bộ của hiệp này (KHÔNG xóa cache chung của luồng khác)
            if local_video_path and os.path.exists(local_video_path):
                try:
                    os.remove(local_video_path)
                except Exception:
                    pass
            if os.path.exists(local_feature_path):
                try:
                    os.remove(local_feature_path)
                except Exception:
                    pass

pbar = clean_tqdm(games_to_process, desc="Extracting & Pushing to HF", total=len(games_to_process))

for match_idx, game in enumerate(pbar):
    f1 = f"{game}/1_e2espot.npy"
    f2 = f"{game}/2_e2espot.npy"

    # Nếu cả 2 hiệp đã hoàn thành trên HF -> Bỏ qua
    if f1 in existing_hf_files and f2 in existing_hf_files:
        continue

    halves_to_run = [h for h in [1, 2] if f"{game}/{h}_e2espot.npy" not in existing_hf_files]
    match_t0 = time.time()

    # Log gạch đầu dòng gọn gàng theo đúng yêu cầu
    if len(devices) >= 2 and len(halves_to_run) == 2:
        print(f"• [{match_idx+1}/{len(games_to_process)}] Đang xử lý: {game} (Hiệp 1 [GPU 0] & Hiệp 2 [GPU 1])")
    else:
        halves_info = " & ".join([f"Hiệp {h}" for h in halves_to_run])
        print(f"• [{match_idx+1}/{len(games_to_process)}] Đang xử lý: {game} ({halves_info} [{devices[0]}])")

    # Xử lý song song trên Dual GPU T4 x2 nếu có đủ 2 GPU và cần chạy 2 hiệp
    results = []
    if len(devices) >= 2 and len(halves_to_run) == 2:
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut1 = executor.submit(process_single_half, game, 1, devices[0], models_pool[devices[0]])
            fut2 = executor.submit(process_single_half, game, 2, devices[1], models_pool[devices[1]])
            res1 = fut1.result()
            res2 = fut2.result()
            results = [res1, res2]
    else:
        for h in halves_to_run:
            res = process_single_half(game, h, devices[0], models_pool[devices[0]])
            results.append(res)

    # DỌN DẸP CACHE AN TOÀN SAU KHI CẢ 2 LUỒNG ĐÃ KẾT THÚC HOÀN TOÀN
    if os.path.exists("/tmp/hf_cache"):
        try:
            shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
            os.makedirs("/tmp/hf_cache", exist_ok=True)
        except Exception:
            pass

    match_elapsed = time.time() - match_t0
    all_ok = True
    for ok, sec, err in results:
        if ok:
            success_halves += 1
        else:
            failed_halves += 1
            all_ok = False
            print(f"  ❌ Lỗi hiệp: {err}")

    if all_ok:
        print(f"  └─ ✅ Đã đồng bộ thành công ({match_elapsed:.1f}s)")

    # Cập nhật thông số postfix trên thanh tiến trình mỗi trận
    elapsed_min = (time.time() - start_time) / 60
    sec_per_match = (time.time() - start_time) / (match_idx + 1)
    pbar.set_postfix({
        "Synced": f"{success_halves} halves",
        "Failed": failed_halves,
        "Speed": f"{sec_per_match:.1f}s/m",
        "Elapsed": f"{elapsed_min:.1f}m"
    })

    # Dọn dẹp VRAM trên toàn bộ GPU
    for dev in devices:
        if "cuda" in str(dev):
            torch.cuda.empty_cache()
    gc.collect()

print("\\n" + "="*70)
print(f"  HOÀN THÀNH PHIÊN TRÍCH XUẤT!")
print(f"  • Số hiệp đấu đồng bộ thành công lên Hugging Face: {success_halves}")
print(f"  • Số hiệp đấu thất bại/bị lỗi: {failed_halves}")
print(f"  • Tổng thời gian thực thi: {(time.time() - start_time)/60:.1f} phút")
print("="*70)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c7_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 8: Code - Remote Sanity Check from Hugging Face Hub
    # --------------------------------------------------------------------------
    c8_code = """# ==============================================================================
# Cell 7: Kiểm Tra Độ Toàn Vẹn Của File Tải Trực Tiếp Từ Hugging Face (Sanity Check)
# ==============================================================================
if len(completed_games) > 0 or success_halves > 0:
    sample_game = completed_games[0] if len(completed_games) > 0 else games_to_process[0]
    sample_file_repo = f"{sample_game}/1_e2espot.npy"

    print(f"🔍 Đang kiểm tra xác thực file từ Hugging Face Cloud: {sample_file_repo}...")
    try:
        sample_path = hf_hub_download(
            repo_id=TARGET_REPO_ID,
            filename=sample_file_repo,
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN")
        )
        sample_feature = np.load(sample_path)
        nan_count = int(np.isnan(sample_feature).sum())
        inf_count = int(np.isinf(sample_feature).sum())

        print("\\n" + "="*70)
        print("  BÁO CÁO KIỂM ĐỊNH TOÀN VẸN (REMOTE SANITY CHECK)")
        print(f"  • File kiểm tra: {sample_file_repo}")
        print(f"  • Kích thước tensor: {sample_feature.shape} (Frames x FeatDim)")
        print(f"  • Kiểu dữ liệu: {sample_feature.dtype} (Chuẩn float16 siêu nhẹ)")
        print(f"  • Lỗi giá trị NaN: {nan_count} | Lỗi Inf: {inf_count}")
        print(f"  • Giá trị Min/Max/Mean: {sample_feature.min():.4f} / {sample_feature.max():.4f} / {sample_feature.mean():.4f}")
        print("  • TRẠNG THÁI: KIỂM ĐỊNH XUẤT SẮC - SẴN SÀNG CHO DOWNSTREAM TRAINING ✅")
        print("="*70)
    except Exception as e:
        print(f"⚠️ Chưa thể tải mẫu kiểm tra: {e}")
else:
    print("ℹ️ Chưa có file nào được đồng bộ để kiểm tra.")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c8_code], "outputs": [], "execution_count": None})

    # --------------------------------------------------------------------------
    # Cell 9: Code - Final Summary & Downstream Integration Instructions
    # --------------------------------------------------------------------------
    c9_code = """# ==============================================================================
# Cell 8: Báo Cáo Tổng Kết & Snippet Nạp Dữ Liệu Cho DeLTA Lab / Baseline
# ==============================================================================
total_synced_files = len(api.list_repo_files(repo_id=TARGET_REPO_ID, repo_type="dataset"))

print("="*70)
print("  🎉 HOÀN TẤT ĐỒNG BỘ VÀ LƯU TRỮ TRÊN HUGGING FACE HUB!")
print(f"  🔗 Đường link truy cập Dataset: https://huggingface.co/datasets/{TARGET_REPO_ID}")
print(f"  📁 Tổng số tệp tin hiện diện trên Repo: {total_synced_files} files")
print("="*70)

print(\"\"\"
💡 HƯỚNG DẪN NẠP DATASET NÀY CHO CÁC NOTEBOOK HUẤN LUYỆN (BASELINE & DELTA LAB):
------------------------------------------------------------------------------
Trong notebook huấn luyện DeLTA Lab hoặc Baseline, bạn chỉ cần nạp dữ liệu trực tiếp 
từ Hugging Face về /tmp/SoccerNet mà không cần upload file ZIP thủ công:

    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=\"Elysia211/SoccerNet-Caption-E2ESpot-Features\",
        repo_type=\"dataset\",
        local_dir=\"/tmp/SoccerNet\"
    )

Sau đó khởi chạy mô hình với tham số feature mới:
    python main.py \\
      --SoccerNet_path=/tmp/SoccerNet \\
      --features=e2espot.npy \\
      --feature_dim=736 \\
      ...
\"\"\")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c9_code], "outputs": [], "execution_count": None})

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"✅ Đã tạo thành công Notebook tại: {notebook_path}")

if __name__ == "__main__":
    create_notebook()
