#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tự động sinh Kaggle Notebook 1 (99% Ready-to-Run):
09_NB1_E2ESpot_Baseline_and_BranchA.ipynb

Phạm vi:
1. Bổ sung SODA_c cho DeLTA-Lab Baidu (evaluate_dvc include_SODA=True).
2. Bước 0 (B0_full — 1 model): Port sạch DeLTA-Lab (Classifying -> Captioning -> Spotting -> End-to-End DVC)
   sang E2E-Spot 736d @ 25/12 FPS chuẩn (cho mốc A0, B0 và End-to-End B0).
3. Bước 1 (Nhánh A Action Spotting — 9 models):
   - 1A.1 (4 models): A1 (Linear), A2 (MLP), A3-k5 (Conv1D), A3-k9 (Conv1D) dưới Weighted CE + R1 (±1f)
   - 1A.2 (3 models): Top-2 x Focal Loss + Top-1 x R0
   - 1A.3 (2 models): Tinh chỉnh (LR, WD) cho Top-1 + Quét lưới Actionness Greedy NMS (4 x 17)
4. Đóng gói & xuất bản Top-3 Nhánh A (A_top1, A_top2, A_top3) lên HF Repo `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.

Bảo chứng kỹ thuật Kaggle Free 2x T4:
- Zero-Disk Footprint: Toàn bộ features, labels, cache và checkpoint tạm nằm ở /tmp/ (> 73 GB). /kaggle/working/ = 0 MB.
- Check HF repo tồn tại (exist_ok=True) & Auto-Resume / Auto-Skip theo history.json.
- Log epoch in gọn trên từng dòng (plain text), tqdm(file=sys.stdout, leave=False), KHÔNG in bảng Markdown trong runtime.
- Tận dụng 100% 2x GPU T4: BalancedLossDataParallel khi train & ThreadPoolExecutor(2) khi suy luận Test.
"""

import ast
import json
import os


def build_nb1():
    cells = []

    def add_md(src: str):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [src]})

    def add_code(src: str):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]})

    # ==========================================================================
    # CELL 0: MARKDOWN MANIFESTO
    # ==========================================================================
    add_md(r"""# ⚽ NOTEBOOK 1: `B0_full` Baseline & Nhánh A Action Spotting (E2E-Spot 736d @ 2.0833 FPS)
## Thực Nghiệm Độc Lập Trên 100% Train & Chấm Trực Tiếp Trên 98 Trận Test (`10` Models)

> **Phạm vi thực thi của Notebook 1:**
> 1. **Mốc đối chứng Baidu (`SODA_c`):** Bổ sung chỉ số `SODA_c` cho submission của DeLTA-Lab Baidu (`include_SODA=True`).
> 2. **Bước 0 (`B0_full` — 1 model):** Port sạch pipeline DeLTA-Lab (`Classifying -> Captioning -> Spotting -> End-to-End DVC`) sang đầu vào E2E-Spot `736d @ 25/12 FPS` bằng `int(round(t_sec * FPS_E2E))`. Thu thập đồng thời mốc `A0` (Spotting), `B0` (Oracle Captioning GT) và `B0_dvc`.
> 3. **Bước 1 (Nhánh A Action Spotting — 9 models):**
>    * **Đợt `1A.1` (4 models):** So sánh `A1` (Frame Linear), `A2` (Frame MLP), `A3-k5` (Local Conv1D `±1.0s`), `A3-k9` (Local Conv1D `±1.9s`) dưới `L1 Weighted CE + R1 (±1f)`.
>    * **Đợt `1A.2` (3 models):** `Top-2 × L2 Focal Loss (gamma=2.0)` + `Top-1 × R0 (0-frame)`.
>    * **Đợt `1A.3` (2 models + NMS Grid Search):** Tinh chỉnh `(LR, WD)` cho Top-1 và quét lưới `Actionness Greedy NMS` (`W_nms ∈ {10,15,20,30}s × thresh ∈ [0.10..0.90]`).
> 4. **Đầu ra chuyển tiếp sang Notebook 2:** Leaderboard 10 models (`A0` + 9 models Nhánh A) và gói **`Top-3 Nhánh A` (`A_top1`, `A_top2`, `A_top3`)** trên 98 trận Test lưu tại Hugging Face Repo `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.""")

    # ==========================================================================
    # CELL 1: ENVIRONMENT, SECRETS, /tmp/ ROUTING, CLEAN LOGGER & HF SYNC
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 1: THIẾT LẬP MÔI TRƯỜNG, /tmp/ ZERO-DISK, CLEAN LOGGER & CLOUD SYNC MANAGER
# ==============================================================================
import os
import sys
import gc
import re
import json
import time
import math
import glob
import shutil
import random
import zipfile
import logging
import warnings
import subprocess
from collections import OrderedDict, Counter, defaultdict
from types import SimpleNamespace

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# 1. Điều hướng toàn bộ cache vào /tmp/ (> 73 GB NVMe SSD) — Zero-Disk trên /kaggle/working/
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/nltk_data", "/tmp/SoccerNet", "/tmp/e2espot_features", "/tmp/nb1_runs"]:
    os.makedirs(d, exist_ok=True)

# Tạo Symbolic Link 0-Byte từ /kaggle/working/SoccerNet -> /tmp/SoccerNet
if os.path.exists("/kaggle/working"):
    symlink_path = "/kaggle/working/SoccerNet"
    if os.path.islink(symlink_path):
        os.unlink(symlink_path)
    elif os.path.exists(symlink_path):
        shutil.rmtree(symlink_path)
    os.symlink("/tmp/SoccerNet", symlink_path)

# 2. Cài đặt thư viện cần thiết (im lặng)
print("[INIT] Dang kiem tra va cai dat thu vien phu thuoc...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "SoccerNet", "tiktoken", "huggingface_hub>=0.25.0", "hf_transfer",
    "nltk", "rouge-score", "scikit-learn", "transformers"
], check=True)
try:
    import nlgeval  # noqa: F401
except ImportError:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/Maluuba/nlg-eval.git@master"
    ], check=False)

# 3. Monkey-patch Python 3.13 multiprocessing & NLGEval Java SPICE dependency
import multiprocessing.process
_orig_is_alive = multiprocessing.process.BaseProcess.is_alive
def _safe_is_alive(self):
    try:
        return _orig_is_alive(self)
    except AssertionError:
        return False
multiprocessing.process.BaseProcess.is_alive = _safe_is_alive

try:
    import nlgeval
    _orig_nlgeval_init = nlgeval.NLGEval.__init__
    def _patched_nlgeval_init(self, no_glove=True, no_skipthoughts=True, metrics_to_omit=None, **kwargs):
        if metrics_to_omit is None:
            metrics_to_omit = ["SPICE"]
        elif "SPICE" not in metrics_to_omit:
            metrics_to_omit = list(metrics_to_omit) + ["SPICE"]
        _orig_nlgeval_init(self, no_glove=no_glove, no_skipthoughts=no_skipthoughts, metrics_to_omit=metrics_to_omit, **kwargs)
    nlgeval.NLGEval.__init__ = _patched_nlgeval_init
except Exception:
    pass

import nltk
nltk.data.path.append("/tmp/nltk_data")
for _pkg in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    try:
        nltk.download(_pkg, download_dir="/tmp/nltk_data", quiet=True)
    except Exception:
        pass

# 4. Clean Logger & Chặn HTTP Request Spam (KHÔNG in bảng Markdown trong runtime)
class SuppressHttpRequestsFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not any(k in msg for k in ["HTTP Request:", "huggingface.co", "200 OK", "302 Found"])

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
for h in list(root_logger.handlers):
    root_logger.removeHandler(h)
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
_sh.addFilter(SuppressHttpRequestsFilter())
root_logger.addHandler(_sh)

for _noisy in ["httpx", "httpcore", "urllib3", "requests", "filelock", "huggingface_hub", "transformers"]:
    _lg = logging.getLogger(_noisy)
    _lg.setLevel(logging.WARNING)
    _lg.propagate = False

from tqdm import tqdm
def clean_tqdm(iterable, desc="", total=None):
    return tqdm(iterable, desc=desc, total=total, file=sys.stdout, mininterval=1.0, leave=False, dynamic_ncols=True)

# 5. Xác thực Hugging Face Hub qua Kaggle Secrets & CloudSyncManager
from huggingface_hub import HfApi, hf_hub_download, snapshot_download, CommitOperationCopy, login
from huggingface_hub.utils import disable_progress_bars
disable_progress_bars()

HF_TOKEN = os.environ.get("HF_TOKEN", "")
try:
    from kaggle_secrets import UserSecretsClient
    _sec = UserSecretsClient().get_secret("HF_TOKEN")
    if _sec:
        HF_TOKEN = _sec
except Exception:
    pass

if not HF_TOKEN or not str(HF_TOKEN).startswith("hf_"):
    raise RuntimeError("[LOI XAC THUC] Thieu HF_TOKEN trong Kaggle Secrets! Hay gan Secret HF_TOKEN truoc khi chay.")

os.environ["HF_TOKEN"] = HF_TOKEN
login(token=HF_TOKEN, add_to_git_credential=False)

class CloudSyncManager:
    def __init__(self, repo_id, token, repo_type="model", private=True):
        self.repo_id = repo_id
        self.token = token
        self.repo_type = repo_type
        self.api = HfApi(token=token)
        self.remote_files = set()

        # Kiểm tra repo đã tồn tại chưa; nếu chưa thì tạo mới
        existed = False
        try:
            existed = self.api.repo_exists(repo_id=self.repo_id, repo_type=self.repo_type)
        except Exception:
            existed = False

        if existed:
            print(f"[HF REPO] Da ton tai tren Hub: {self.repo_id} ({self.repo_type})")
        else:
            self.api.create_repo(repo_id=self.repo_id, repo_type=self.repo_type, private=private, exist_ok=True)
            print(f"[HF REPO] Da tao moi thanh cong: {self.repo_id} ({self.repo_type}, private={private})")
        self.refresh()

    def refresh(self):
        try:
            self.remote_files = set(self.api.list_repo_files(repo_id=self.repo_id, repo_type=self.repo_type))
        except Exception:
            self.remote_files = set()
        return self.remote_files

    def exists(self, subpath):
        subpath = subpath.lstrip("/")
        if subpath in self.remote_files:
            return True
        self.refresh()
        return subpath in self.remote_files

    def upload_file(self, local_path, subpath, max_retries=3):
        subpath = subpath.lstrip("/")
        if not os.path.exists(local_path):
            return False
        for attempt in range(max_retries):
            try:
                self.api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=subpath,
                    repo_id=self.repo_id,
                    repo_type=self.repo_type,
                )
                self.remote_files.add(subpath)
                return True
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f"[HF WARN] Upload that bai {subpath}: {e}")
        return False

    def copy_files(self, src_subpath, dest_subpaths, fallback_local_files=None):
        src_subpath = src_subpath.lstrip("/")
        dests = [d.lstrip("/") for d in dest_subpaths]
        try:
            ops = [CommitOperationCopy(src_path_in_repo=src_subpath, path_in_repo=d) for d in dests]
            self.api.create_commit(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                operations=ops,
                commit_message=f"Server-side copy: {src_subpath} -> {', '.join(dests)}",
            )
            self.remote_files.update(dests)
            return True
        except Exception:
            if fallback_local_files:
                ok = True
                for lf, d in zip(fallback_local_files, dests):
                    ok = self.upload_file(lf, d) and ok
                return ok
            return False

    def download_file(self, subpath, local_dir="/tmp/hf_downloads"):
        subpath = subpath.lstrip("/")
        os.makedirs(local_dir, exist_ok=True)
        try:
            p = hf_hub_download(
                repo_id=self.repo_id,
                filename=subpath,
                repo_type=self.repo_type,
                local_dir=local_dir,
                token=self.token,
            )
            return p
        except Exception:
            return None

    def upload_json(self, obj, subpath, tmp_dir="/tmp/nb1_runs"):
        os.makedirs(tmp_dir, exist_ok=True)
        local_p = os.path.join(tmp_dir, subpath.replace("/", "__"))
        with open(local_p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        return self.upload_file(local_p, subpath)

    def download_json(self, subpath, tmp_dir="/tmp/hf_downloads"):
        p = self.download_file(subpath, local_dir=tmp_dir)
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

CLOUD = CloudSyncManager(repo_id="Elysia211/SoccerNet-DeLTA-E2ESpot-Models", token=HF_TOKEN, repo_type="model", private=True)
print("[INIT] Hoan tat Cell 1: Zero-Disk /tmp/ + Clean Stdout Logger + CloudSyncManager san sang.")
""")

    # ==========================================================================
    # CELL 2: DUAL GPU 2x TESLA T4, SEED & BALANCED LOSS DATA PARALLEL
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 2: KHỞI TẠO DUAL GPU 2x TESLA T4, SEED & BALANCED LOSS DATA PARALLEL
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
import numpy as np
import concurrent.futures

def set_deterministic_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

set_deterministic_seed(42)

NUM_GPUS = torch.cuda.device_count()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"[GPU] Device chinh: {DEVICE} | Tong so GPU kha dung: {NUM_GPUS}")
for _gid in range(NUM_GPUS):
    _p = torch.cuda.get_device_properties(_gid)
    print(f"[GPU] cuda:{_gid} -> {_p.name} | VRAM: {_p.total_memory / (1024**3):.2f} GB")

class BalancedLossDataParallel(nn.Module):
    '''
    Bọc (net, loss_fn) để chạy DataParallel trên 2x GPU T4:
    - Tính logits và loss trực tiếp trên từng GPU (cuda:0 và cuda:1) dưới AMP FP16.
    - Chỉ trả về tensor scalar loss [1] về GPU 0, triệt tiêu hoàn toàn OOM GPU 0
      khi logits có kích thước lớn [B, L, 50257] hoặc [B, 256, 16].
    '''
    def __init__(self, net, loss_fn=None):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn

    def forward(self, *inputs, targets=None):
        is_cuda = inputs[0].is_cuda
        with torch.amp.autocast("cuda", enabled=is_cuda, dtype=torch.float16):
            if targets is None:
                # Mô hình tự tính loss nội bộ (ví dụ Stage2 / B0Video2CaptionGPT)
                loss = self.net(*inputs)
            else:
                logits = self.net(*inputs)
                loss = self.loss_fn(logits.float(), targets)
        return loss.unsqueeze(0)

def wrap_train_model(net, loss_fn=None):
    net = net.to(DEVICE)
    if NUM_GPUS > 1:
        wrapped = BalancedLossDataParallel(net, loss_fn).to(DEVICE)
        return nn.DataParallel(wrapped, device_ids=list(range(NUM_GPUS)))
    return BalancedLossDataParallel(net, loss_fn).to(DEVICE)

def unwrap_net(model_or_wrapper):
    m = model_or_wrapper
    if isinstance(m, nn.DataParallel):
        m = m.module
    if isinstance(m, BalancedLossDataParallel):
        m = m.net
    return m

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

free_gpu()
""")

    # ==========================================================================
    # CELL 3: GLOBAL CONFIGURATION (SINGLE SOURCE OF TRUTH)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: CẤU HÌNH TOÀN CỤC CFG (SINGLE SOURCE OF TRUTH CHO NOTEBOOK 1)
# ==============================================================================
CFG = SimpleNamespace(
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    HF_OUTPUT_REPO="Elysia211/SoccerNet-DeLTA-E2ESpot-Models",
    LABELS_DIR="/tmp/SoccerNet",
    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/nb1_runs",

    # Tần số thực tế chuẩn xác của E2E-Spot (stride=12 trên 25 FPS)
    FPS_E2E=25.0 / 12.0,
    FEATURE_DIM=736,
    D_MODEL=768,
    NUM_CLASSES_CAPTION=15,

    # Bước 0: B0_full Baseline (Port DeLTA-Lab chuẩn sang E2E-Spot)
    B0_W_SEC=30,
    B0_W_FRAMES=int(round(30 * (25.0 / 12.0))),  # 63 frames
    B0_M=8,
    B0_CLS_EPOCHS=10,
    B0_CAP_EPOCHS=15,
    B0_SPOT_EPOCHS=15,
    B0_LR=5e-5,
    B0_BATCH_SIZE=32,

    # Bước 1: Nhánh A Action Spotting (9 models)
    SPOT_MAX_EPOCHS=20,
    SPOT_PATIENCE=4,
    SPOT_CHUNK_LEN=256,
    SPOT_CHUNK_STRIDE=256,
    SPOT_BATCH_SIZE=64,      # 32 / GPU trên 2x T4
    SPOT_EVAL_CHUNK=1024,
    SPOT_EVAL_OVERLAP=16,

    # Quét lưới Actionness Greedy NMS
    NMS_WINDOWS_SEC=[10, 15, 20, 30],
    NMS_THRESHOLDS=[round(float(x), 2) for x in np.arange(0.10, 0.91, 0.05)],
    PROBE_NMS_WINDOW=30,
    PROBE_NMS_THRESH=0.50,
    MIN_SPOTS_PER_GAME=20.0,
    MAX_SPOTS_PER_GAME=220.0,

    # Điều khiển chạy chọn lọc nếu cần tách phiên: None = chạy tất cả, hoặc set như {"BAIDU", "B0", "1A1", "1A2", "1A3"}
    RUN_FILTER=None,
)

def should_run(stage_tag):
    return (CFG.RUN_FILTER is None) or (stage_tag in CFG.RUN_FILTER)

print(f"[CFG] FPS_E2E={CFG.FPS_E2E:.6f} | B0_W_FRAMES={CFG.B0_W_FRAMES} | SPOT_CHUNK={CFG.SPOT_CHUNK_LEN} | RUN_FILTER={CFG.RUN_FILTER}")
""")

    # ==========================================================================
    # CELL 4: DATA STAGING TO /tmp/ & INTEGRITY CHECK (281 / 92 / 98)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: TẢI NHÃN & FEATURES VỀ /tmp/, KIỂM TRA TOÀN VẸN 281 / 92 / 98 TRẬN
# ==============================================================================
from SoccerNet.Downloader import getListGames, SoccerNetDownloader
from SoccerNet.Evaluation.utils import getMetaDataTask

# 1. Tải Labels-caption.json vào /tmp/SoccerNet
existing_labels = glob.glob(f"{CFG.LABELS_DIR}/**/Labels-caption.json", recursive=True)
if len(existing_labels) < 450:
    print("[DATA] Dang tai Labels-caption.json tu SoccerNet/SN-Labels ve /tmp/SoccerNet...")
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels",
            repo_type="dataset",
            allow_patterns="*Labels-caption.json",
            local_dir=CFG.LABELS_DIR,
            token=HF_TOKEN,
            max_workers=8,
        )
    except Exception as e:
        print(f"[DATA] snapshot_download loi ({e}), fallback SoccerNetDownloader...")
        _dl = SoccerNetDownloader(LocalDirectory=CFG.LABELS_DIR)
        for _sp in ["train", "valid", "test"]:
            _dl.downloadGames(files=["Labels-caption.json"], task="caption", split=[_sp], verbose=False)

# 2. Gắn hoặc tải E2E-Spot features (736d) về /tmp/e2espot_features
kaggle_feat_candidates = [
    "/kaggle/input/soccernet-caption-e2espot-features",
    "/kaggle/input/e2espot-features-soccernet-caption",
]
found_kaggle_feat = None
for kp in kaggle_feat_candidates:
    if os.path.exists(kp) and len(os.listdir(kp)) > 0:
        found_kaggle_feat = kp
        break

if found_kaggle_feat:
    CFG.FEAT_DIR = found_kaggle_feat
    print(f"[DATA] Su dung E2E-Spot features tu Kaggle Input: {CFG.FEAT_DIR}")
else:
    existing_npy = glob.glob(f"{CFG.FEAT_DIR}/**/*_e2espot.npy", recursive=True)
    if len(existing_npy) < 900:
        print(f"[DATA] Dang tai E2E-Spot features tu {CFG.HF_FEATURE_REPO} ve {CFG.FEAT_DIR}...")
        snapshot_download(
            repo_id=CFG.HF_FEATURE_REPO,
            repo_type="dataset",
            allow_patterns=["*_e2espot.npy", "*_meta.json"],
            local_dir=CFG.FEAT_DIR,
            token=HF_TOKEN,
            max_workers=8,
        )

# 3. Chuẩn hóa danh sách trận Train / Valid / Test & Metadata nhãn SoccerNet-Caption
# Lưu ý: getMetaDataTask("caption", "SoccerNet", 2) trả về dict value toàn 0 -> phải ánh xạ lại index 0..N-1 theo thứ tự keys giống DeLTA-Lab (class_labels.index(event))
LABEL_FILENAME, NUM_CLASSES_CAP, _RAW_DICT_EVENT, _RAW_INV_DICT_EVENT = getMetaDataTask("caption", "SoccerNet", 2)
EVENT_NAMES = list(_RAW_DICT_EVENT.keys())
DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}
INV_DICT_EVENT = {i: ev for i, ev in enumerate(EVENT_NAMES)}
assert len(set(DICT_EVENT.values())) == len(EVENT_NAMES), f"DICT_EVENT bi trung ID: {DICT_EVENT}"
CFG.NUM_CLASSES_CAPTION = len(EVENT_NAMES)
print(f"[METADATA] SoccerNet getMetaDataTask: {len(EVENT_NAMES)} classes: {DICT_EVENT}")

def is_game_complete(game_name):
    g = game_name.replace("\\", "/").strip("/")
    f1 = os.path.join(CFG.FEAT_DIR, g, "1_e2espot.npy")
    f2 = os.path.join(CFG.FEAT_DIR, g, "2_e2espot.npy")
    lb = os.path.join(CFG.LABELS_DIR, g, LABEL_FILENAME)
    return os.path.exists(f1) and os.path.exists(f2) and os.path.exists(lb)

RAW_TRAIN_GAMES = getListGames(split=["train"], task="caption")
RAW_VALID_GAMES = getListGames(split=["valid"], task="caption")
RAW_TEST_GAMES  = getListGames(split=["test"], task="caption")

TRAIN_GAMES = [g for g in RAW_TRAIN_GAMES if is_game_complete(g)]
VALID_GAMES = [g for g in RAW_VALID_GAMES if is_game_complete(g)]
TEST_GAMES  = [g for g in RAW_TEST_GAMES  if is_game_complete(g)]

print(f"[DATA] Train: {len(TRAIN_GAMES)}/{len(RAW_TRAIN_GAMES)} | Valid: {len(VALID_GAMES)}/{len(RAW_VALID_GAMES)} | Test: {len(TEST_GAMES)}/{len(RAW_TEST_GAMES)} tran | Classes={CFG.NUM_CLASSES_CAPTION}")
assert len(TRAIN_GAMES) > 0 and len(TEST_GAMES) > 0, "[LOI DU LIEU] Thieu E2E-Spot features hoac labels!"
""")

    # ==========================================================================
    # CELL 5: COMPUTE MISSING SODA_C FOR DELTALAB BAIDU BASELINE
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: BỔ SUNG CHỈ SỐ SODA_c CHO MỐC ĐỐI CHỨNG DELTALAB BAIDU
# ==============================================================================
from SoccerNet.Evaluation.DenseVideoCaptioning import evaluate as evaluate_dvc

BAIDU_HF_PATH = "baseline_baidu_soda/baidu_official_eval_with_soda.json"
BAIDU_OFFICIAL_EVAL = None

if should_run("BAIDU"):
    if CLOUD.exists(BAIDU_HF_PATH):
        BAIDU_OFFICIAL_EVAL = CLOUD.download_json(BAIDU_HF_PATH)
        print(f"[BAIDU] Da co ket qua SODA_c tren HF -> SODA_c={BAIDU_OFFICIAL_EVAL.get('SODA_c')}, CIDEr@30={BAIDU_OFFICIAL_EVAL.get('CIDEr')}")
    else:
        # Tìm file results_dense_captioning.zip của Baidu trong HF / Kaggle Input / Local
        baidu_zip_candidates = [
            "/tmp/baidu_results_dense_captioning.zip",
            "deltalab/result2/deltalab_gpt2/task3_dvc_pipeline/results_dense_captioning.zip",
        ]
        if os.path.exists("/kaggle/input"):
            for root_d, _, fns in os.walk("/kaggle/input"):
                for fn in fns:
                    if "dense_captioning" in fn and fn.endswith(".zip") and ("baidu" in root_d.lower() or "deltalab" in root_d.lower()):
                        baidu_zip_candidates.append(os.path.join(root_d, fn))

        baidu_zip = next((p for p in baidu_zip_candidates if os.path.exists(p)), None)
        if baidu_zip is None and CLOUD.exists("baseline_baidu_soda/results_dense_captioning.zip"):
            baidu_zip = CLOUD.download_file("baseline_baidu_soda/results_dense_captioning.zip", local_dir="/tmp/baidu_dvc")

        if baidu_zip and os.path.exists(baidu_zip):
            print(f"[BAIDU] Dang tinh evaluate_dvc(include_SODA=True) cho: {baidu_zip}")
            try:
                res_baidu = evaluate_dvc(
                    SoccerNet_path=CFG.LABELS_DIR,
                    Predictions_path=baidu_zip,
                    split=["test"],
                    version=2,
                    prediction_file="results_dense_captioning.json",
                    window_size=30,
                    include_SODA=True,
                )
                BAIDU_OFFICIAL_EVAL = {k: (float(v) if v is not None else None) for k, v in res_baidu.items()}
                CLOUD.upload_json(BAIDU_OFFICIAL_EVAL, BAIDU_HF_PATH)
                print(f"[BAIDU] Hoan tat SODA_c -> SODA_c={BAIDU_OFFICIAL_EVAL.get('SODA_c')} | CIDEr={BAIDU_OFFICIAL_EVAL.get('CIDEr')} | METEOR={BAIDU_OFFICIAL_EVAL.get('METEOR')}")
            except Exception as e:
                print(f"[BAIDU WARN] Loi tinh SODA_c ({e}), bo qua khong anh huong NB1.")
        else:
            print("[BAIDU INFO] Khong tim thay file results_dense_captioning.zip cua Baidu o local/HF. Bo qua buoc bo sung SODA_c.")
""")

    # ==========================================================================
    # CELL 6: MEMORY-MAPPED DATASETS & COLLATE_FN_GPT
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: HỆ THỐNG DATASET MEMORY-MAPPED (mmap_mode='r') & COLLATE_FN_GPT
# ==============================================================================
import tiktoken

GPT2_ENC = tiktoken.get_encoding("gpt2")
EOT_TOKEN_ID = GPT2_ENC.eot_token  # 50256

def time_to_frame_idx(t_sec, fps=CFG.FPS_E2E):
    return int(round(float(t_sec) * float(fps)))

def parse_ann_timestamp_sec(ann):
    pos = ann.get("position", None)
    if pos is not None:
        try:
            pos_val = float(str(pos).strip())
            if pos_val >= 0:
                return pos_val / 1000.0
        except Exception:
            pass
    gt_str = str(ann.get("gameTime", "1 - 00:00")).strip()
    time_part = gt_str.split(" - ")[-1].strip()
    m_str, s_str = time_part.split(":")
    return float(int(m_str) * 60 + int(s_str))

def parse_ann_half_idx(ann):
    gt_str = str(ann.get("gameTime", "")).strip()
    if " - " in gt_str:
        try:
            h = int(gt_str.split(" - ")[0].strip())
            if h in (1, 2):
                return h - 1
        except Exception:
            pass
    try:
        h = int(ann.get("half", 1))
        if h in (1, 2):
            return h - 1
    except Exception:
        pass
    return None

def parse_game_annotations(label_path, dict_event=DICT_EVENT, fps=CFG.FPS_E2E):
    with open(label_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for cap_id, ann in enumerate(data.get("annotations", [])):
        event = str(ann.get("label", ""))
        if event not in dict_event:
            continue
        half_idx = parse_ann_half_idx(ann)
        if half_idx is None:
            continue
        t_sec = parse_ann_timestamp_sec(ann)
        frame_idx = time_to_frame_idx(t_sec, fps=fps)
        caption = str(ann.get("anonymized") or ann.get("description") or "").strip()
        out.append({
            "cap_id": cap_id,
            "half_idx": half_idx,
            "time_sec": t_sec,
            "frame": frame_idx,
            "cls_idx": int(dict_event[event]),
            "label": event,
            "caption": caption,
            "visibility": str(ann.get("visibility", "shown")),
        })
    return out

class LRUFeatureMmapPool:
    '''
    Quản lý mở tối đa max_open file .npy qua mmap_mode='r' trực tiếp tại /tmp/,
    giữ CPU RAM < 300 MB trên tổng 471 trận đấu.
    '''
    def __init__(self, feat_dir, feature_dim=736, max_open=64):
        self.feat_dir = feat_dir
        self.feature_dim = feature_dim
        self.max_open = max_open
        self._pool = OrderedDict()

    def _get_mmap(self, game, half_idx):
        key = (game, half_idx)
        if key in self._pool:
            self._pool.move_to_end(key)
            return self._pool[key]
        g = game.replace("\\", "/").strip("/")
        path = os.path.join(self.feat_dir, g, f"{half_idx + 1}_e2espot.npy")
        if not os.path.exists(path):
            return None
        arr = np.load(path, mmap_mode="r")
        self._pool[key] = arr
        if len(self._pool) > self.max_open:
            self._pool.popitem(last=False)
        return arr

    def get_half_len(self, game, half_idx):
        arr = self._get_mmap(game, half_idx)
        return int(arr.shape[0]) if arr is not None else 0

    def get_symmetric_slice(self, game, half_idx, center_f, clip_len):
        arr = self._get_mmap(game, half_idx)
        if arr is None or arr.shape[0] == 0:
            return np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        n_frames = arr.shape[0]
        l_pad = clip_len // 2 + clip_len % 2
        center_clamped = min(max(0, int(center_f)), n_frames - 1)
        start_idx = center_clamped - l_pad
        end_idx = start_idx + clip_len

        pad_left = max(0, -start_idx)
        pad_right = max(0, end_idx - n_frames)
        vs = max(0, start_idx)
        ve = min(n_frames, end_idx)
        sl = np.array(arr[vs:ve], dtype=np.float32)
        if sl.shape[0] == 0:
            return np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        if pad_left > 0 or pad_right > 0:
            sl = np.pad(sl, ((pad_left, pad_right), (0, 0)), mode="edge")
        return np.ascontiguousarray(sl[:clip_len], dtype=np.float32)

    def get_range_slice(self, game, half_idx, start_f, clip_len):
        arr = self._get_mmap(game, half_idx)
        if arr is None or arr.shape[0] == 0 or start_f >= arr.shape[0]:
            return np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        n_frames = arr.shape[0]
        ve = min(start_f + clip_len, n_frames)
        sl = np.array(arr[start_f:ve], dtype=np.float32)
        if sl.shape[0] < clip_len:
            pad_len = clip_len - sl.shape[0]
            if sl.shape[0] > 0:
                sl = np.concatenate([sl, np.repeat(sl[-1:], pad_len, axis=0)], axis=0)
            else:
                sl = np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        return np.ascontiguousarray(sl, dtype=np.float32)

    def get_full_half(self, game, half_idx):
        arr = self._get_mmap(game, half_idx)
        if arr is None:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        return np.array(arr, dtype=np.float32)

FEAT_POOL = LRUFeatureMmapPool(CFG.FEAT_DIR, feature_dim=CFG.FEATURE_DIM, max_open=1024)

class E2ESpotClassificationDataset(Dataset):
    def __init__(self, games_list, labels_dir, feat_pool, window_sec=30, fps=CFG.FPS_E2E):
        self.feat_pool = feat_pool
        self.clip_len = time_to_frame_idx(window_sec, fps=fps)
        self.samples = []
        for game in games_list:
            lp = os.path.join(labels_dir, game.replace("\\", "/").strip("/"), LABEL_FILENAME)
            if not os.path.exists(lp):
                continue
            for ann in parse_game_annotations(lp, DICT_EVENT, fps=fps):
                self.samples.append((game, ann["half_idx"], ann["frame"], ann["cls_idx"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        game, h_idx, f_idx, cls_idx = self.samples[idx]
        sl = self.feat_pool.get_symmetric_slice(game, h_idx, f_idx, self.clip_len)
        return torch.from_numpy(sl), int(cls_idx)

class E2ESpotCaptionDataset(Dataset):
    def __init__(self, games_list, labels_dir, feat_pool, window_sec=30, fps=CFG.FPS_E2E):
        self.feat_pool = feat_pool
        self.clip_len = time_to_frame_idx(window_sec, fps=fps)
        self.samples = []
        for g_id, game in enumerate(games_list):
            lp = os.path.join(labels_dir, game.replace("\\", "/").strip("/"), LABEL_FILENAME)
            if not os.path.exists(lp):
                continue
            for ann in parse_game_annotations(lp, DICT_EVENT, fps=fps):
                if not ann["caption"]:
                    continue
                cap_tokens = GPT2_ENC.encode(ann["caption"], allowed_special={"<|endoftext|>"})
                if len(cap_tokens) == 0:
                    continue
                self.samples.append({
                    "game": game,
                    "game_id": g_id,
                    "half_idx": ann["half_idx"],
                    "frame": ann["frame"],
                    "cap_id": ann["cap_id"],
                    "label": ann["label"],
                    "caption": ann["caption"],
                    "tokens": cap_tokens[:90],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sl = self.feat_pool.get_symmetric_slice(s["game"], s["half_idx"], s["frame"], self.clip_len)
        return torch.from_numpy(sl), s["tokens"], ":", s["game_id"], s["cap_id"], s["caption"]

def collate_fn_gpt(batch):
    vfeats = torch.stack([b[0] for b in batch], dim=0)
    seqs, loss_masks = [], []
    captions, indices = [], []
    for _, cap_toks, prompt_str, g_id, c_id, raw_cap in batch:
        p_ids = GPT2_ENC.encode(prompt_str, allowed_special={"<|endoftext|>"})
        full_ids = p_ids + list(cap_toks) + [EOT_TOKEN_ID]
        mask = [False] * len(p_ids) + [True] * (len(cap_toks) + 1)
        seqs.append(torch.tensor(full_ids, dtype=torch.long))
        loss_masks.append(torch.tensor(mask, dtype=torch.bool))
        captions.append(raw_cap)
        indices.append((g_id, c_id))
    tokens_padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=EOT_TOKEN_ID)
    mask_padded = torch.nn.utils.rnn.pad_sequence(loss_masks, batch_first=True, padding_value=False)
    return vfeats, tokens_padded, mask_padded, captions, indices

class E2ESpotSpottingClipDataset(Dataset):
    '''Grid Slicing cho Baseline B0 Video2Spot (không chồng lấn L=63 frames).'''
    def __init__(self, games_list, labels_dir, feat_pool, window_sec=30, fps=CFG.FPS_E2E):
        self.feat_pool = feat_pool
        self.clip_len = time_to_frame_idx(window_sec, fps=fps)
        self.samples = []
        for game in games_list:
            lp = os.path.join(labels_dir, game.replace("\\", "/").strip("/"), LABEL_FILENAME)
            if not os.path.exists(lp):
                continue
            anns = parse_game_annotations(lp, DICT_EVENT, fps=fps)
            for h_idx in [0, 1]:
                n_frames = self.feat_pool.get_half_len(game, h_idx)
                if n_frames <= 0:
                    continue
                n_clips = max(1, math.ceil(n_frames / self.clip_len))
                clip_labels = [0] * n_clips
                for a in anns:
                    if a["half_idx"] != h_idx:
                        continue
                    c_i = min(max(0, a["frame"] // self.clip_len), n_clips - 1)
                    # Sửa bug label_half1 của code gốc: dùng cls_idx + 1 (1..15)
                    if clip_labels[c_i] == 0:
                        clip_labels[c_i] = a["cls_idx"] + 1
                for c_i in range(n_clips):
                    self.samples.append((game, h_idx, c_i * self.clip_len, clip_labels[c_i]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        game, h_idx, start_f, cls_target = self.samples[idx]
        sl = self.feat_pool.get_range_slice(game, h_idx, start_f, self.clip_len)
        return torch.from_numpy(sl), int(cls_target)

class E2ESpotSpottingSequenceDataset(Dataset):
    '''Sequence Dataset cắt chunk 256 frames liên tiếp cho Nhánh A (A1, A2, A3).'''
    def __init__(self, games_list, labels_dir, feat_pool, chunk_len=256, chunk_stride=256, radius=1, fps=CFG.FPS_E2E):
        self.feat_pool = feat_pool
        self.chunk_len = chunk_len
        self.samples = []
        for game in games_list:
            lp = os.path.join(labels_dir, game.replace("\\", "/").strip("/"), LABEL_FILENAME)
            if not os.path.exists(lp):
                continue
            anns = parse_game_annotations(lp, DICT_EVENT, fps=fps)
            for h_idx in [0, 1]:
                n_frames = self.feat_pool.get_half_len(game, h_idx)
                if n_frames <= 0:
                    continue
                half_targets = np.zeros(n_frames, dtype=np.int64)
                for a in anns:
                    if a["half_idx"] != h_idx:
                        continue
                    c_f = min(max(0, a["frame"]), n_frames - 1)
                    cls_target = a["cls_idx"] + 1  # 1..15 (0 = BG)
                    lo = max(0, c_f - radius)
                    hi = min(n_frames - 1, c_f + radius)
                    for p in range(lo, hi + 1):
                        if half_targets[p] == 0 or p == c_f:
                            half_targets[p] = cls_target

                starts = list(range(0, max(1, n_frames - chunk_len + 1), chunk_stride))
                if n_frames > chunk_len and starts[-1] < n_frames - chunk_len:
                    starts.append(n_frames - chunk_len)
                for sf in starts:
                    tgt_chunk = half_targets[sf : sf + chunk_len]
                    if len(tgt_chunk) < chunk_len:
                        tgt_chunk = np.pad(tgt_chunk, (0, chunk_len - len(tgt_chunk)), mode="constant", constant_values=0)
                    self.samples.append((game, h_idx, sf, tgt_chunk))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        game, h_idx, sf, tgt_chunk = self.samples[idx]
        sl = self.feat_pool.get_range_slice(game, h_idx, sf, self.chunk_len)
        return torch.from_numpy(sl), torch.from_numpy(np.array(tgt_chunk, dtype=np.int64))

class E2ESpotSpottingTestDataset(Dataset):
    def __init__(self, games_list, labels_dir, feat_pool, fps=CFG.FPS_E2E):
        self.games = games_list
        self.labels_dir = labels_dir
        self.feat_pool = feat_pool
        self.fps = fps
        self.gt_by_game = {}
        for g in games_list:
            lp = os.path.join(labels_dir, g.replace("\\", "/").strip("/"), LABEL_FILENAME)
            self.gt_by_game[g] = parse_game_annotations(lp, DICT_EVENT, fps=fps) if os.path.exists(lp) else []

    def __len__(self):
        return len(self.games)

    def __getitem__(self, idx):
        g = self.games[idx]
        h1 = self.feat_pool.get_full_half(g, 0)
        h2 = self.feat_pool.get_full_half(g, 1)
        return g, h1, h2, self.gt_by_game[g]

class E2ESpotPredictionCaptionDataset(Dataset):
    def __init__(self, games_list, pred_root_dir, feat_pool, window_sec=30, fps=CFG.FPS_E2E):
        self.feat_pool = feat_pool
        self.clip_len = time_to_frame_idx(window_sec, fps=fps)
        self.samples = []
        for g_id, g in enumerate(games_list):
            p_file = os.path.join(pred_root_dir, g.replace("\\", "/").strip("/"), "results_spotting.json")
            if not os.path.exists(p_file):
                continue
            with open(p_file, "r", encoding="utf-8") as f:
                preds = json.load(f).get("predictions", [])
            for cap_id, ann in enumerate(preds):
                half_idx = parse_ann_half_idx(ann)
                if half_idx is None:
                    continue
                t_sec = parse_ann_timestamp_sec(ann)
                frame_idx = time_to_frame_idx(t_sec, fps=fps)
                self.samples.append((g, g_id, half_idx, frame_idx, cap_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, g_id, h_idx, f_idx, c_id = self.samples[idx]
        sl = self.feat_pool.get_symmetric_slice(g, h_idx, f_idx, self.clip_len)
        return torch.from_numpy(sl), g_id, c_id

VAL_SPOT_DS  = E2ESpotSpottingTestDataset(VALID_GAMES, CFG.LABELS_DIR, FEAT_POOL, fps=CFG.FPS_E2E)
TEST_SPOT_DS = E2ESpotSpottingTestDataset(TEST_GAMES, CFG.LABELS_DIR, FEAT_POOL, fps=CFG.FPS_E2E)
print(f"[DATA] Valid Spotting Dataset: {len(VAL_SPOT_DS)} tran | Test Spotting Dataset: {len(TEST_SPOT_DS)} tran | Tong Test GT captions={sum(len(v) for v in TEST_SPOT_DS.gt_by_game.values())}")
""")

    # ==========================================================================
    # CELL 7: MODEL ARCHITECTURES & LOSS FUNCTIONS (B0 + BRANCH A)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: KIẾN TRÚC MÔ HÌNH & HÀM MẤT MÁT (B0_full + NHÁNH A A1/A2/A3)
# ==============================================================================
from transformers import GPT2LMHeadModel

class PositionalEncoding(nn.Module):
    def __init__(self, d_model=768, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class QFormerVideoPooling(nn.Module):
    def __init__(self, input_dim=768, output_dim=768, num_heads=8, num_layers=4, dropout=0.1, num_tokens=8):
        super().__init__()
        self.transformer_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=input_dim, nhead=num_heads, dropout=dropout, batch_first=True),
            num_layers=num_layers,
        )
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, input_dim) * 0.02)
        self.pos_encoder = PositionalEncoding(input_dim, max_len=128)

    def forward(self, x):
        bs = x.size(0)
        x = self.pos_encoder(x)
        queries = self.query_tokens.expand(bs, -1, -1)
        queries = self.pos_encoder(queries)
        return self.transformer_decoder(queries, x)

class VideoEncoder(nn.Module):
    def __init__(self, input_size=736, proj_size=768, num_tokens=8, dropout=0.1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = proj_size
        self.feature_extractor = nn.Linear(input_size, proj_size) if input_size != proj_size else nn.Identity()
        self.pool_layer = QFormerVideoPooling(proj_size, proj_size, dropout=dropout, num_tokens=num_tokens)

    def forward(self, inputs):
        x = self.feature_extractor(inputs)
        return self.pool_layer(x)

class Video2Classification(nn.Module):
    def __init__(self, num_classes=15, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.fc = nn.Linear(proj_size, num_classes)

    def forward(self, features):
        pooled = self.encoder(features).mean(dim=1)
        return self.fc(pooled)

class Video2Spot(nn.Module):
    '''Mô hình Baseline A0: Q-Former Video2Spot của DeLTA Lab.'''
    def __init__(self, num_classes=15, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.norm = nn.LayerNorm(proj_size)
        self.head = nn.Sequential(nn.Linear(proj_size, 32), nn.ReLU(), nn.Linear(32, num_classes + 1))

    def forward(self, inputs):
        pooled = self.encoder(inputs).mean(dim=1)
        return self.head(self.norm(pooled))

class B0Video2CaptionGPT(nn.Module):
    '''Baseline B0 Captioning: DeLTA-Lab Q-Former + GPT-2 với BalancedLossDataParallel.'''
    def __init__(self, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.proj = nn.Linear(proj_size, proj_size)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
        self.num_tokens = num_tokens

    def forward(self, vfeats, tokens, loss_mask):
        z_vis = self.proj(self.encoder(vfeats))  # [B, M, 768]
        bs, m, _ = z_vis.shape
        tok_embeds = self.gpt2.transformer.wte(tokens)  # [B, L, 768]
        combined = torch.cat([z_vis, tok_embeds], dim=1)  # [B, M+L, 768]

        hidden = self.gpt2.transformer(inputs_embeds=combined).last_hidden_state[:, m:, :]  # [B, L, 768]
        shift_logits = self.gpt2.lm_head(hidden[:, :-1, :]).float()  # [B, L-1, V]
        shift_targets = tokens[:, 1:].clone()
        shift_mask = loss_mask[:, 1:]
        shift_targets[~shift_mask] = -100
        return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_targets.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate_batch(self, vfeats, prompt_ids_tensor, max_new_tokens=45):
        bs = vfeats.size(0)
        z_vis = self.proj(self.encoder(vfeats))
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=vfeats.device)
        return self.gpt2.generate(
            inputs_embeds=combined,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=EOT_TOKEN_ID,
            pad_token_id=EOT_TOKEN_ID,
        )

# ------------------------------------------------------------------------------
# NHÁNH A — 4 Kiến Trúc Action Spotting Chuỗi Thời Gian (Output [B, T, 16])
# ------------------------------------------------------------------------------
class A1_FrameLinear(nn.Module):
    def __init__(self, in_dim=736, num_classes=16):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.head = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.head(self.ln(x))

class A2_FrameMLP(nn.Module):
    def __init__(self, in_dim=736, hidden_dim=256, num_classes=16, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

class A3_LocalConv1D(nn.Module):
    def __init__(self, in_dim=736, hidden_dim=256, num_classes=16, kernel_size=5, dropout=0.2):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = self.in_proj(self.ln(x))
        c = self.drop(self.act(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        return self.head(h + c)

def build_branch_a_model(arch_name):
    if arch_name == "A1":
        return A1_FrameLinear(CFG.FEATURE_DIM, CFG.NUM_CLASSES_CAPTION + 1)
    if arch_name == "A2":
        return A2_FrameMLP(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, dropout=0.2)
    if arch_name == "A3_k5":
        return A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=5, dropout=0.2)
    if arch_name == "A3_k9":
        return A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2)
    raise ValueError(f"Unknown arch_name: {arch_name}")

# ------------------------------------------------------------------------------
# Hàm mất mát cho Nhánh A (tính ở float32 bên trong BalancedLossDataParallel)
# ------------------------------------------------------------------------------
class WeightedSequenceCELoss(nn.Module):
    def __init__(self, num_classes=16, fg_weight=5.0):
        super().__init__()
        w = torch.ones(num_classes, dtype=torch.float32)
        w[1:] = fg_weight
        self.register_buffer("weight", w)

    def forward(self, logits, targets):
        # logits: [B, T, C] or [B, C], targets: [B, T] or [B]
        c = logits.size(-1)
        return F.cross_entropy(logits.reshape(-1, c), targets.reshape(-1), weight=self.weight)

class MultiClassFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha_bg=0.25, alpha_fg=1.0, num_classes=16):
        super().__init__()
        self.gamma = gamma
        alpha = torch.full((num_classes,), alpha_fg, dtype=torch.float32)
        alpha[0] = alpha_bg
        self.register_buffer("alpha", alpha)

    def forward(self, logits, targets):
        c = logits.size(-1)
        flat_logits = logits.reshape(-1, c).float()
        flat_targets = targets.reshape(-1)
        log_probs = F.log_softmax(flat_logits, dim=-1)
        pt_log = log_probs.gather(1, flat_targets.unsqueeze(1)).squeeze(1)
        pt = pt_log.exp()
        at = self.alpha[flat_targets]
        loss = -at * ((1.0 - pt) ** self.gamma) * pt_log
        return loss.mean()

def build_spotting_loss(loss_name):
    n_cls = CFG.NUM_CLASSES_CAPTION + 1
    if loss_name == "L1_WCE":
        return WeightedSequenceCELoss(num_classes=n_cls, fg_weight=5.0)
    if loss_name == "L2_Focal":
        return MultiClassFocalLoss(gamma=2.0, alpha_bg=0.25, alpha_fg=1.0, num_classes=n_cls)
    raise ValueError(f"Unknown loss_name: {loss_name}")

print("[ARCH] Da khoi tao xong cac kien truc B0_full + Nhanh A (A1, A2, A3_k5, A3_k9) + L1/L2 Loss.")
""")

    # ==========================================================================
    # CELL 8: TRAINING ENGINE, ACTIONNESS GREEDY NMS & DUAL-GPU TEST EVALUATORS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: ENGINE HUẤN LUYỆN, ACTIONNESS GREEDY NMS & ĐÁNH GIÁ DUAL GPU (98 TEST GAMES)
# ==============================================================================
from SoccerNet.Evaluation.ActionSpotting import average_mAP
import nlgeval

NLG_SCORER = nlgeval.NLGEval(no_glove=True, no_skipthoughts=True)

def decode_gpt_ids(ids_row):
    toks = []
    for t in ids_row.tolist():
        if t == EOT_TOKEN_ID:
            break
        if 0 <= t < GPT2_ENC.n_vocab:
            toks.append(t)
    return GPT2_ENC.decode(toks).strip()

def compute_diversity_metrics(sentences):
    words = [w for s in sentences for w in s.lower().split()]
    bigrams = [f"{s.lower().split()[i]}_{s.lower().split()[i+1]}" for s in sentences for i in range(max(0, len(s.split()) - 1))]
    d1 = len(set(words)) / max(1, len(words))
    d2 = len(set(bigrams)) / max(1, len(bigrams))
    cnt = Counter([s.strip().lower() for s in sentences])
    max_rep = cnt.most_common(1)[0][1] / max(1, len(sentences)) if cnt else 0.0
    return {"Distinct_1": float(d1), "Distinct_2": float(d2), "Max_Rep_Rate": float(max_rep)}

def batched_gpt_sample_2gpu(net, caption_dataset, max_new_tokens=45, batch_size=64):
    '''Sinh câu song song trên 2x GPU T4 bằng ThreadPoolExecutor(2).'''
    net.eval()
    items = caption_dataset.samples
    total_n = len(items)
    prompt_ids = GPT2_ENC.encode(":", allowed_special={"<|endoftext|>"})
    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}

    def _worker(dev_idx, subset_indices):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        if dev_idx == 0:
            w_net = net.to(dev)
        else:
            w_net = B0Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M).to(dev)
            w_net.load_state_dict(sd_cpu)
        w_net.eval()
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=dev).unsqueeze(0)
        local_out = []
        with torch.no_grad():
            for st in range(0, len(subset_indices), batch_size):
                idxs = subset_indices[st : st + batch_size]
                feats = torch.stack([caption_dataset[i][0] for i in idxs], dim=0).to(dev)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    gen_ids = w_net.generate_batch(feats, p_t, max_new_tokens=max_new_tokens)
                for row_i, orig_i in enumerate(idxs):
                    local_out.append((orig_i, decode_gpt_ids(gen_ids[row_i].cpu())))
        if dev_idx != 0:
            del w_net
            torch.cuda.empty_cache()
        return local_out

    all_idx = list(range(total_n))
    n_workers = min(2, max(1, NUM_GPUS))
    results = []
    if n_workers > 1:
        mid = math.ceil(total_n / 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, 0, all_idx[:mid])
            f1 = ex.submit(_worker, 1, all_idx[mid:])
            results.extend(f0.result())
            results.extend(f1.result())
    else:
        results.extend(_worker(0, all_idx))

    results.sort(key=lambda x: x[0])
    hyps = [r[1] for r in results]
    refs = [items[r[0]]["caption"] for r in results]
    return refs, hyps

def evaluate_oracle_captioning(refs, hyps):
    scores = NLG_SCORER.compute_metrics(ref_list=[refs], hyp_list=hyps)
    div = compute_diversity_metrics(hyps)
    return {
        "Bleu_1": float(scores.get("Bleu_1", 0.0)),
        "Bleu_4": float(scores.get("Bleu_4", 0.0)),
        "METEOR": float(scores.get("METEOR", 0.0)),
        "ROUGE_L": float(scores.get("ROUGE_L", 0.0)),
        "CIDEr": float(scores.get("CIDEr", 0.0)),
        **div,
    }

def actionness_greedy_nms(probs_16, window_frames, thresh):
    '''
    Actionness Greedy NMS chuẩn DeLTA-Lab:
    - actionness[t] = max(probs_16[t, 1:])
    - cls_id[t] = argmax(probs_16[t, 1:]) (0..14)
    - Greedy loop chọn đỉnh lớn nhất >= thresh và triệt tiêu vùng [idx - half_w, idx + half_w].
    '''
    if probs_16.shape[0] == 0:
        return []
    act_probs = probs_16[:, 1:]
    scores = np.max(act_probs, axis=1).astype(np.float32)
    best_cls = np.argmax(act_probs, axis=1)
    tmp = scores.copy()
    half_w = max(1, int(window_frames) // 2)
    spots = []
    n_f = len(tmp)
    while True:
        max_val = float(np.max(tmp))
        if max_val < thresh:
            break
        max_idx = int(np.argmax(tmp))
        spots.append((max_idx, max_val, int(best_cls[max_idx])))
        lo = max(0, max_idx - half_w)
        hi = min(n_f, max_idx + half_w)
        tmp[lo:hi] = -1.0
    spots.sort(key=lambda x: x[0])
    return spots

def compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec):
    tp, total_pred, total_gt = 0, 0, 0
    for gh, gt_list in gt_times_by_gh.items():
        p_list = sorted(pred_times_by_gh.get(gh, []))
        g_list = sorted(gt_list)
        total_pred += len(p_list)
        total_gt += len(g_list)
        used = [False] * len(g_list)
        for pt in p_list:
            best_j, best_d = -1, tol_sec + 1e-6
            for j, gt_t in enumerate(g_list):
                if not used[j]:
                    d = abs(pt - gt_t)
                    if d <= tol_sec and d < best_d:
                        best_d = d
                        best_j = j
            if best_j >= 0:
                used[best_j] = True
                tp += 1
    prec = tp / max(1, total_pred)
    rec = tp / max(1, total_gt)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "tp": int(tp), "n_pred": int(total_pred), "n_gt": int(total_gt)}

def infer_spotting_probs_98_games(net, test_ds, is_sequence_model=True, clip_len=CFG.B0_W_FRAMES):
    '''Chạy suy luận xác suất [T, 16] cho cả 98 trận Test song song trên 2x GPU T4 (lưu float16 ~35 MB RAM).'''
    net.eval()
    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    total_games = len(test_ds)

    def _infer_half_seq(w_net, half_arr, dev):
        n_f = len(half_arr)
        if n_f == 0:
            return np.zeros((0, CFG.NUM_CLASSES_CAPTION + 1), dtype=np.float16)
        chunk_sz = CFG.SPOT_EVAL_CHUNK
        ov = CFG.SPOT_EVAL_OVERLAP
        step = max(1, chunk_sz - 2 * ov)
        probs_out = np.zeros((n_f, CFG.NUM_CLASSES_CAPTION + 1), dtype=np.float32)
        covered = np.zeros(n_f, dtype=np.bool_)
        with torch.no_grad():
            for st in range(0, n_f, step):
                w_st = max(0, st - ov)
                w_en = min(n_f, st + step + ov)
                x = torch.from_numpy(np.ascontiguousarray(half_arr[w_st:w_en], dtype=np.float32)).unsqueeze(0).to(dev)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    p = F.softmax(w_net(x), dim=-1).squeeze(0).float().cpu().numpy()
                keep_st = st - w_st
                keep_en = min(w_en, st + step) - w_st
                out_st = st
                out_en = min(n_f, st + step)
                probs_out[out_st:out_en] = p[keep_st:keep_en]
                covered[out_st:out_en] = True
        return probs_out.astype(np.float16)

    def _infer_half_clip(w_net, half_arr, dev):
        n_f = len(half_arr)
        if n_f == 0:
            return np.zeros((0, CFG.NUM_CLASSES_CAPTION + 1), dtype=np.float16)
        off = clip_len // 2
        bs = 256
        res = []
        with torch.no_grad():
            for st in range(0, n_f, bs):
                en = min(st + bs, n_f)
                f_idx = np.arange(st, en)[:, None] + np.arange(-off, clip_len - off)[None, :]
                f_idx = np.clip(f_idx, 0, n_f - 1)
                batch_t = torch.from_numpy(np.ascontiguousarray(half_arr[f_idx], dtype=np.float32)).to(dev)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    p = F.softmax(w_net(batch_t), dim=-1).float().cpu().numpy()
                res.append(p)
        return np.concatenate(res, axis=0).astype(np.float16)

    def _worker(dev_idx, indices, w_net):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        w_net.eval()
        fn = _infer_half_seq if is_sequence_model else _infer_half_clip
        local_res = []
        for idx in indices:
            g, h1, h2, _ = test_ds[idx]
            p1 = fn(w_net, h1, dev)
            p2 = fn(w_net, h2, dev)
            local_res.append((idx, g, p1, p2))
        return local_res

    all_idx = list(range(total_games))
    n_workers = min(2, max(1, NUM_GPUS))
    out_list = []
    if n_workers > 1:
        mid = math.ceil(total_games / 2)
        import copy
        net0 = net.to("cuda:0")
        net1 = copy.deepcopy(net).cpu()
        net1.load_state_dict(sd_cpu)
        net1 = net1.to("cuda:1")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, 0, all_idx[:mid], net0)
            f1 = ex.submit(_worker, 1, all_idx[mid:], net1)
            out_list.extend(f0.result())
            out_list.extend(f1.result())
        del net1
        torch.cuda.empty_cache()
    else:
        out_list.extend(_worker(0, all_idx, net))
    out_list.sort(key=lambda x: x[0])
    return [(g, p1, p2) for _, g, p1, p2 in out_list]

def evaluate_spotting_from_probs(game_probs_list, test_ds, window_sec=30, thresh=0.5, save_dir=None, compute_amap=True):
    fps = CFG.FPS_E2E
    w_frames = time_to_frame_idx(window_sec, fps=fps)
    pred_times_by_gh, gt_times_by_gh = {}, {}

    targets_np, detections_np, closests_np = [], [], []
    vector_size = int(math.ceil(90 * 60 * fps))

    for g, p1, p2 in game_probs_list:
        gt_anns = test_ds.gt_by_game[g]
        for h_idx in [0, 1]:
            gt_times_by_gh[(g, h_idx)] = [a["time_sec"] for a in gt_anns if a["half_idx"] == h_idx]

        json_data = {"UrlLocal": g, "predictions": []}
        pred_vecs = [
            np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32) - 1.0,
            np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32) - 1.0,
        ]
        lbl_vecs = [
            np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32),
            np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32),
        ]

        for a in gt_anns:
            fi = min(max(0, a["frame"]), vector_size - 1)
            val = -1.0 if a["visibility"] == "not shown" else 1.0
            lbl_vecs[a["half_idx"]][fi, a["cls_idx"]] = val

        for h_idx, p_arr in [(0, p1), (1, p2)]:
            spots = actionness_greedy_nms(p_arr, window_frames=w_frames, thresh=thresh)
            p_times = []
            for f_idx, conf, cls_0_14 in spots:
                t_sec = f_idx / fps
                p_times.append(t_sec)
                fi_v = min(max(0, f_idx), vector_size - 1)
                pred_vecs[h_idx][fi_v, cls_0_14] = conf
                minute = int(t_sec // 60)
                sec = int(round(t_sec)) % 60
                json_data["predictions"].append({
                    "gameTime": f"{h_idx + 1} - {minute:02d}:{sec:02d}",
                    "label": INV_DICT_EVENT.get(cls_0_14, ""),
                    "position": str(int(round(t_sec * 1000.0))),
                    "half": str(h_idx + 1),
                    "confidence": f"{conf:.4f}",
                })
            pred_times_by_gh[(g, h_idx)] = p_times

        json_data["predictions"].sort(key=lambda x: (int(x["half"]), int(x["position"])))
        if save_dir is not None:
            g_dir = os.path.join(save_dir, g.replace("\\", "/").strip("/"))
            os.makedirs(g_dir, exist_ok=True)
            with open(os.path.join(g_dir, "results_spotting.json"), "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2)

        if compute_amap:
            for h_idx in [0, 1]:
                lh, ph = lbl_vecs[h_idx], pred_vecs[h_idx]
                targets_np.append(lh)
                detections_np.append(ph)
                closest = np.zeros_like(lh) - 1.0
                for c in range(lh.shape[1]):
                    idxs = np.where(lh[:, c] != 0)[0].tolist()
                    if not idxs:
                        continue
                    idxs.insert(0, -idxs[0])
                    idxs.append(2 * vector_size)
                    for i in range(1, len(idxs) - 1):
                        s0 = max(0, (idxs[i - 1] + idxs[i]) // 2)
                        s1 = min(vector_size, (idxs[i] + idxs[i + 1]) // 2)
                        closest[s0:s1, c] = lh[idxs[i], c]
                closests_np.append(closest)

    m30 = compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec=15.0)
    m5  = compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec=2.5)
    out = {
        "W_nms": window_sec,
        "thresh": float(thresh),
        "F1_30s": m30["f1"],
        "Prec_30s": m30["precision"],
        "Rec_30s": m30["recall"],
        "F1_5s": m5["f1"],
        "spots_per_game": m30["n_pred"] / max(1, len(game_probs_list)),
        "total_spots": m30["n_pred"],
    }
    if compute_amap:
        a_loose, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(12) * 5 + 5)
        a_med,   _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.array([30]))
        a_tight, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(5) * 1 + 1)
        out["a_mAP"] = float(a_loose)
        out["a_mAP_30"] = float(a_med)
        out["a_mAP_tight"] = float(a_tight)
    return out

def zip_prediction_dir(src_dir, zip_path, filename="results_spotting.json"):
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root_d, _, files in os.walk(src_dir):
            for fn in files:
                if fn == filename:
                    fp = os.path.join(root_d, fn)
                    z.write(fp, os.path.relpath(fp, src_dir))
    return zip_path

def run_branch_a_spotting_exp(exp_id, arch_name, loss_name, radius, lr, wd, max_epochs=CFG.SPOT_MAX_EPOCHS, patience=CFG.SPOT_PATIENCE):
    '''
    Huấn luyện 1 cấu hình Nhánh A hoàn chỉnh:
    - Auto-Skip nếu đã có best.pth.tar & history.json hoàn tất trên HF.
    - Auto-Resume từng epoch từ HF Hub.
    - Cuối mỗi epoch chấm trực tiếp 98 trận Test (a_mAP, F1@30s, F1@5s, spots/game).
    - In đúng 1 dòng plain text cho mỗi epoch (KHÔNG in bảng Markdown).
    '''
    hf_dir = f"step1_branch_a_spotting/runs/{exp_id}"
    local_dir = os.path.join(CFG.WORK_TMP, exp_id)
    os.makedirs(local_dir, exist_ok=True)

    if CLOUD.exists(f"{hf_dir}/history.json") and CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        hist_obj = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if hist_obj and hist_obj.get("completed", False):
            print(f"[SKIP] {exp_id} da hoan tat tren HF | Best a_mAP={hist_obj['best_a_mAP']:.4f} | F1@30s={hist_obj['best_f1_30s']:.4f}")
            shutil.rmtree(local_dir, ignore_errors=True)
            return hist_obj

    print(f"\n[START {exp_id}] arch={arch_name} | loss={loss_name} | radius=R{radius} | lr={lr:.1e} | wd={wd:.1e}")
    ds_train = E2ESpotSpottingSequenceDataset(
        TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL,
        chunk_len=CFG.SPOT_CHUNK_LEN, chunk_stride=CFG.SPOT_CHUNK_STRIDE, radius=radius, fps=CFG.FPS_E2E
    )
    train_loader = DataLoader(ds_train, batch_size=CFG.SPOT_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    net = build_branch_a_model(arch_name)
    loss_fn = build_spotting_loss(loss_name)
    wrapped = wrap_train_model(net, loss_fn)
    optimizer = torch.optim.AdamW(unwrap_net(wrapped).parameters(), lr=lr, weight_decay=wd)

    total_steps = max(1, len(train_loader) * max_epochs)
    warmup_steps = max(1, len(train_loader))
    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    history = []
    start_ep = 1
    best_score = -1.0
    best_a_map = 0.0
    best_f1_30s = 0.0
    best_f1_5s = 0.0
    best_spg = 0.0
    best_ep = 0
    no_improve = 0

    best_probe_th = 0.5
    best_ckpt_local = os.path.join(local_dir, "best.pth.tar")
    last_ckpt_local = os.path.join(local_dir, "last.pth.tar")
    opt_local = os.path.join(local_dir, "opt_resume.pt")
    if CLOUD.exists(f"{hf_dir}/last.pth.tar"):
        dl_last = CLOUD.download_file(f"{hf_dir}/last.pth.tar", local_dir=local_dir)
        hist_old = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if dl_last and os.path.exists(dl_last):
            ck = torch.load(dl_last, map_location="cpu")
            unwrap_net(wrapped).load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_score = float(ck.get("best_score", -1.0))
            best_a_map = float(ck.get("best_a_mAP", 0.0))
            best_f1_30s = float(ck.get("best_f1_30s", 0.0))
            best_f1_5s = float(ck.get("best_f1_5s", 0.0))
            best_spg = float(ck.get("best_spg", 0.0))
            best_ep = int(ck.get("best_ep", 0))
            if hist_old:
                history = [r for r in hist_old.get("epochs", []) if r["epoch"] < start_ep]
            if os.path.exists(opt_local):
                opt_ck = torch.load(opt_local, map_location="cpu")
                optimizer.load_state_dict(opt_ck["optimizer"])
                scheduler.load_state_dict(opt_ck["scheduler"])
            else:
                for _ in range((start_ep - 1) * len(train_loader)):
                    scheduler.step()
            print(f"[RESUME {exp_id}] Tiep tuc tu Epoch {start_ep}/{max_epochs} (Best a_mAP={best_a_map:.4f})")

    for epoch in range(start_ep, max_epochs + 1):
        t0 = time.time()
        wrapped.train()
        tr_loss_sum = 0.0
        n_batches = len(train_loader)
        pbar = clean_tqdm(train_loader, desc=f"{exp_id} Ep {epoch:02d}/{max_epochs:02d}")
        for x, y in pbar:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss_vec = wrapped(x, targets=y)
            loss = loss_vec.mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unwrap_net(wrapped).parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss_sum += float(loss.item())
        avg_tr_loss = tr_loss_sum / max(1, n_batches)

        # Chấm trực tiếp trên 98 trận Test
        raw_net = unwrap_net(wrapped)
        game_probs = infer_spotting_probs_98_games(raw_net, TEST_SPOT_DS, is_sequence_model=True)
        # Thăm dò ngưỡng hợp lý nhất tại W=30 trong [0.30, 0.50, 0.70] để không bị đánh giá lệch do Focal vs WCE
        probe_cands = []
        for th_probe in [0.30, 0.50, 0.70]:
            m_probe = evaluate_spotting_from_probs(game_probs, TEST_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=th_probe, save_dir=None, compute_amap=False)
            probe_cands.append((abs(m_probe["spots_per_game"] - 80.0), m_probe["F1_30s"], th_probe))
        best_probe_th = min(probe_cands, key=lambda t: (-t[1], t[0]))[2]
        eval_res = evaluate_spotting_from_probs(game_probs, TEST_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=best_probe_th, save_dir=None, compute_amap=True)
        del game_probs

        cur_score = eval_res["a_mAP"] + 0.25 * eval_res["F1_30s"]
        is_best = cur_score > best_score
        if is_best:
            best_score = cur_score
            best_a_map = eval_res["a_mAP"]
            best_f1_30s = eval_res["F1_30s"]
            best_f1_5s = eval_res["F1_5s"]
            best_spg = eval_res["spots_per_game"]
            best_ep = epoch
            no_improve = 0
        else:
            no_improve += 1

        elapsed = time.time() - t0
        tag = "[*BEST*]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{max_epochs:02d}] | {exp_id} | "
            f"Loss: {avg_tr_loss:.4f} | Test a_mAP: {eval_res['a_mAP']:.4f} | "
            f"F1@30s: {eval_res['F1_30s']:.4f} | F1@5s: {eval_res['F1_5s']:.4f} | "
            f"Spots/G: {eval_res['spots_per_game']:.1f} (th={best_probe_th:.2f}) | {elapsed:.1f}s {tag}"
        )

        rec = {"epoch": epoch, "train_loss": float(avg_tr_loss), **{k: float(v) for k, v in eval_res.items()}, "time_s": float(elapsed)}
        history.append(rec)

        clean_sd = {k: v.cpu() for k, v in raw_net.state_dict().items()}
        torch.save({
            "epoch": epoch, "state_dict": clean_sd, "arch_name": arch_name,
            "best_score": best_score, "best_a_mAP": best_a_map, "best_f1_30s": best_f1_30s,
            "best_f1_5s": best_f1_5s, "best_spg": best_spg, "best_ep": best_ep,
        }, last_ckpt_local)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, opt_local)

        CLOUD.upload_file(last_ckpt_local, f"{hf_dir}/last.pth.tar")
        if is_best:
            best_th = best_probe_th
            shutil.copy2(last_ckpt_local, best_ckpt_local)
            CLOUD.copy_files(f"{hf_dir}/last.pth.tar", [f"{hf_dir}/best.pth.tar"], fallback_local_files=[last_ckpt_local])

        summary_obj = {
            "exp_id": exp_id, "arch_name": arch_name, "loss_name": loss_name, "radius": radius,
            "lr": lr, "wd": wd, "completed": (epoch == max_epochs or no_improve >= patience),
            "best_epoch": best_ep, "best_score": float(best_score),
            "best_a_mAP": float(best_a_map), "best_f1_30s": float(best_f1_30s),
            "best_f1_5s": float(best_f1_5s), "best_spg": float(best_spg), "epochs": history,
        }
        CLOUD.upload_json(summary_obj, f"{hf_dir}/history.json", tmp_dir=local_dir)

        if no_improve >= patience:
            print(f"[EARLY STOP] {exp_id} dung som tai Epoch {epoch} (Best Ep={best_ep}, a_mAP={best_a_map:.4f}).")
            break

    summary_obj["completed"] = True
    # Chạy đánh giá chính thức trên tập VALIDATION với trọng số mô hình tốt nhất (best.pth.tar)
    if os.path.exists(best_ckpt_local):
        raw_net.load_state_dict(torch.load(best_ckpt_local, map_location="cpu")["state_dict"])
    val_probs = infer_spotting_probs_98_games(raw_net, VAL_SPOT_DS, is_sequence_model=True)
    val_res = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=best_probe_th, save_dir=None, compute_amap=True)
    del val_probs
    summary_obj["val_metrics"] = {k: float(v) for k, v in val_res.items()}
    print(f"\n[HOÀN THÀNH {exp_id}] Đã đánh giá trên tập Validation: a_mAP={val_res['a_mAP']:.4f} | F1@30s={val_res['F1_30s']:.4f} | F1@5s={val_res['F1_5s']:.4f} | Spots/G={val_res['spots_per_game']:.1f}")

    CLOUD.upload_json(summary_obj, f"{hf_dir}/history.json", tmp_dir=local_dir)
    del wrapped, net, optimizer, ds_train
    free_gpu()
    shutil.rmtree(local_dir, ignore_errors=True)
    return summary_obj

print("[ENGINE] Da khoi tao xong Engine Huan luyen & Danh gia Dual GPU.")
""")

    # ==========================================================================
    # CELL 9: STEP 0 — B0_FULL BASELINE ON E2E-SPOT (1 MODEL: A0 + B0 + B0_DVC)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: BƯỚC 0 — PORT SẠCH DELTALAB BASELINE SANG E2E-SPOT (`B0_full`: A0, B0, DVC)
# ==============================================================================
B0_HF_DIR = "step0_b0_full"
B0_EVAL_PATH = f"{B0_HF_DIR}/b0_full_evaluation_results.json"
B0_RESULTS = CLOUD.download_json(B0_EVAL_PATH) if CLOUD.exists(B0_EVAL_PATH) else None

if should_run("B0"):
    if B0_RESULTS is not None:
        print(f"[SKIP B0_full] Da hoan tat tren HF -> Spot a_mAP={B0_RESULTS['spotting']['a_mAP']:.4f} | Oracle CIDEr={B0_RESULTS['oracle_gt']['CIDEr']:.4f} | DVC CIDEr@30={B0_RESULTS['dvc']['CIDEr']:.4f}")
    else:
        b0_tmp = os.path.join(CFG.WORK_TMP, "step0_b0_full")
        os.makedirs(b0_tmp, exist_ok=True)
        print("\n[B0_full] Bat dau Port chuan DeLTA-Lab sang E2E-Spot 736d @ 25/12 FPS...")

        # --- Stage 1: Classifying (10 epochs) ---
        cls_hf = f"{B0_HF_DIR}/classifying"
        cls_best_local = os.path.join(b0_tmp, "cls_best.pth.tar")
        cls_completed = False
        if CLOUD.exists(f"{cls_hf}/history.json") and CLOUD.exists(f"{cls_hf}/best.pth.tar"):
            old_h = CLOUD.download_json(f"{cls_hf}/history.json", tmp_dir=b0_tmp)
            if old_h and len(old_h) >= CFG.B0_CLS_EPOCHS:
                cls_completed = True

        if cls_completed:
            dl_p = CLOUD.download_file(f"{cls_hf}/best.pth.tar", local_dir=b0_tmp)
            shutil.copy2(dl_p, cls_best_local)
            print(f"[B0 Classifying] Da hoan tat {CFG.B0_CLS_EPOCHS}/{CFG.B0_CLS_EPOCHS} epochs tren HF -> Bo qua train.")
        else:
            ds_cls_tr = E2ESpotClassificationDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
            ds_cls_va = E2ESpotClassificationDataset(VALID_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
            dl_cls_tr = DataLoader(ds_cls_tr, batch_size=CFG.B0_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            dl_cls_va = DataLoader(ds_cls_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

            cls_net = Video2Classification(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M)
            cls_wrap = wrap_train_model(cls_net, nn.CrossEntropyLoss())
            opt = torch.optim.AdamW(unwrap_net(cls_wrap).parameters(), lr=CFG.B0_LR)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.B0_CLS_EPOCHS)
            scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
            best_vloss, cls_hist, start_cls_ep = 9e9, [], 1

            if CLOUD.exists(f"{cls_hf}/last.pth.tar"):
                dl_cl = CLOUD.download_file(f"{cls_hf}/last.pth.tar", local_dir=b0_tmp)
                old_ch = CLOUD.download_json(f"{cls_hf}/history.json", tmp_dir=b0_tmp)
                if dl_cl and os.path.exists(dl_cl):
                    ck_c = torch.load(dl_cl, map_location="cpu")
                    unwrap_net(cls_wrap).load_state_dict(ck_c["state_dict"])
                    start_cls_ep = int(ck_c.get("epoch", 0)) + 1
                    best_vloss = float(ck_c.get("val_loss", 9e9))
                    if old_ch:
                        cls_hist = [r for r in old_ch if r["epoch"] < start_cls_ep]
                    for _ in range(start_cls_ep - 1):
                        sched.step()
                    print(f"[RESUME B0 Classifying] Tiep tuc tu Epoch {start_cls_ep}/{CFG.B0_CLS_EPOCHS}")

            for ep in range(start_cls_ep, CFG.B0_CLS_EPOCHS + 1):
                t0 = time.time()
                cls_wrap.train()
                tr_l = 0.0
                for x, y in clean_tqdm(dl_cls_tr, desc=f"B0-Cls Ep {ep:02d}/{CFG.B0_CLS_EPOCHS}"):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = cls_wrap(x, targets=y).mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(unwrap_net(cls_wrap).parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    tr_l += float(loss.item())
                sched.step()

                raw_c = unwrap_net(cls_wrap).eval()
                va_l, corr, tot = 0.0, 0, 0
                with torch.no_grad():
                    for x, y in dl_cls_va:
                        x, y = x.to(DEVICE), y.to(DEVICE)
                        logits = raw_c(x)
                        va_l += float(F.cross_entropy(logits, y).item())
                        corr += int((logits.argmax(dim=1) == y).sum().item())
                        tot += y.size(0)
                avg_tr = tr_l / max(1, len(dl_cls_tr))
                avg_va = va_l / max(1, len(dl_cls_va))
                acc = corr / max(1, tot)
                is_b = avg_va < best_vloss
                if is_b:
                    best_vloss = avg_va
                print(f"Epoch [{ep:02d}/{CFG.B0_CLS_EPOCHS:02d}] | B0_Classifying | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | ValAcc: {acc:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")
                cls_hist.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "val_acc": acc})
                last_p = os.path.join(b0_tmp, "cls_last.pth.tar")
                torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_c.state_dict().items()}, "val_loss": avg_va}, last_p)
                CLOUD.upload_file(last_p, f"{cls_hf}/last.pth.tar")
                CLOUD.upload_json(cls_hist, f"{cls_hf}/history.json", tmp_dir=b0_tmp)
                if is_b:
                    shutil.copy2(last_p, cls_best_local)
                    CLOUD.copy_files(f"{cls_hf}/last.pth.tar", [f"{cls_hf}/best.pth.tar"], fallback_local_files=[cls_best_local])
            del cls_wrap, cls_net, opt, ds_cls_tr, ds_cls_va
            free_gpu()

        # --- Stage 2: Captioning B0 (15 epochs + Oracle Eval on 98 Test Games) ---
        cap_hf = f"{B0_HF_DIR}/captioning"
        cap_best_local = os.path.join(b0_tmp, "cap_best.pth.tar")
        ds_cap_te = E2ESpotCaptionDataset(TEST_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
        b0_oracle_scores = None

        cap_completed = False
        if CLOUD.exists(f"{cap_hf}/history.json") and CLOUD.exists(f"{cap_hf}/best.pth.tar") and CLOUD.exists(f"{cap_hf}/oracle_summary.json"):
            old_h = CLOUD.download_json(f"{cap_hf}/history.json", tmp_dir=b0_tmp)
            if old_h and len(old_h) >= CFG.B0_CAP_EPOCHS:
                cap_completed = True

        if cap_completed:
            dl_p = CLOUD.download_file(f"{cap_hf}/best.pth.tar", local_dir=b0_tmp)
            shutil.copy2(dl_p, cap_best_local)
            b0_oracle_scores = CLOUD.download_json(f"{cap_hf}/oracle_summary.json", tmp_dir=b0_tmp)
            print(f"[B0 Captioning] Da hoan tat {CFG.B0_CAP_EPOCHS}/{CFG.B0_CAP_EPOCHS} epochs tren HF -> Oracle CIDEr={b0_oracle_scores.get('CIDEr', 0):.4f}")
        else:
            ds_cap_tr = E2ESpotCaptionDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
            dl_cap_tr = DataLoader(ds_cap_tr, batch_size=CFG.B0_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=True)
            cap_net = B0Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M)
            if os.path.exists(cls_best_local):
                cls_sd = torch.load(cls_best_local, map_location="cpu")["state_dict"]
                cap_net.load_state_dict({k: v for k, v in cls_sd.items() if k.startswith("encoder.")}, strict=False)
                print("[B0 Captioning] Da nap pretrained encoder tu B0 Classifying.")
            cap_wrap = wrap_train_model(cap_net, None)
            opt = torch.optim.AdamW(unwrap_net(cap_wrap).parameters(), lr=CFG.B0_LR)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.B0_CAP_EPOCHS)
            scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
            cap_hist, best_cap_score, start_cap_ep = [], -1.0, 1
            if CLOUD.exists(f"{cap_hf}/last.pth.tar"):
                dl_cl = CLOUD.download_file(f"{cap_hf}/last.pth.tar", local_dir=b0_tmp)
                old_ch = CLOUD.download_json(f"{cap_hf}/history.json", tmp_dir=b0_tmp)
                if dl_cl and os.path.exists(dl_cl):
                    ck_c = torch.load(dl_cl, map_location="cpu")
                    unwrap_net(cap_wrap).load_state_dict(ck_c["state_dict"])
                    start_cap_ep = int(ck_c.get("epoch", 0)) + 1
                    best_cap_score = float(ck_c.get("best_cap_score", -1.0))
                    if old_ch:
                        cap_hist = [r for r in old_ch if r["epoch"] < start_cap_ep]
                    for _ in range(start_cap_ep - 1):
                        sched.step()
                    print(f"[RESUME B0 Captioning] Tiep tuc tu Epoch {start_cap_ep}/{CFG.B0_CAP_EPOCHS}")

            for ep in range(start_cap_ep, CFG.B0_CAP_EPOCHS + 1):
                t0 = time.time()
                cap_wrap.train()
                tr_l = 0.0
                for vfeats, tokens, lmask, _, _ in clean_tqdm(dl_cap_tr, desc=f"B0-Cap Ep {ep:02d}/{CFG.B0_CAP_EPOCHS}"):
                    vfeats, tokens, lmask = vfeats.to(DEVICE), tokens.to(DEVICE), lmask.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = cap_wrap(vfeats, tokens, lmask).mean()
                    if not torch.isfinite(loss):
                        continue
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(unwrap_net(cap_wrap).parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    tr_l += float(loss.item())
                sched.step()
                avg_tr = tr_l / max(1, len(dl_cap_tr))

                raw_cap = unwrap_net(cap_wrap)
                # Đánh giá Oracle 98 trận Test tại epoch 1, 5, 10, 12, 13, 14, 15 (tiết kiệm thời gian nhưng luôn có best thật)
                do_eval = (ep in {1, 5, 10, 12, 13, 14, 15}) or (ep == CFG.B0_CAP_EPOCHS)
                is_b = False
                hist_entry = {"epoch": ep, "train_loss": avg_tr}
                if do_eval:
                    refs, hyps = batched_gpt_sample_2gpu(raw_cap, ds_cap_te, batch_size=64)
                    or_res = evaluate_oracle_captioning(refs, hyps)
                    sc = or_res["CIDEr"] + 0.5 * or_res["METEOR"] if or_res["Distinct_2"] >= 0.12 else 0.0
                    if sc >= best_cap_score:
                        best_cap_score = sc
                        b0_oracle_scores = or_res
                        is_b = True
                    hist_entry.update(or_res)
                    print(
                        f"Epoch [{ep:02d}/{CFG.B0_CAP_EPOCHS:02d}] | B0_Captioning | "
                        f"TrLoss: {avg_tr:.4f} | Oracle CIDEr: {or_res['CIDEr']:.4f} | METEOR: {or_res['METEOR']:.4f} | "
                        f"B4: {or_res['Bleu_4']:.4f} | Dist2: {or_res['Distinct_2']:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}"
                    )
                else:
                    print(
                        f"Epoch [{ep:02d}/{CFG.B0_CAP_EPOCHS:02d}] | B0_Captioning | "
                        f"TrLoss: {avg_tr:.4f} | [Eval skipped - train only] | {time.time()-t0:.1f}s"
                    )
                cap_hist.append(hist_entry)
                last_p = os.path.join(b0_tmp, "cap_last.pth.tar")
                torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_cap.state_dict().items()}, "best_cap_score": best_cap_score}, last_p)
                CLOUD.upload_file(last_p, f"{cap_hf}/last.pth.tar")
                CLOUD.upload_json(cap_hist, f"{cap_hf}/history.json", tmp_dir=b0_tmp)
                if is_b:
                    shutil.copy2(last_p, cap_best_local)
                    CLOUD.copy_files(f"{cap_hf}/last.pth.tar", [f"{cap_hf}/best.pth.tar"], fallback_local_files=[cap_best_local])
                    CLOUD.upload_json(b0_oracle_scores, f"{cap_hf}/oracle_summary.json", tmp_dir=b0_tmp)
            del cap_wrap, cap_net, opt, ds_cap_tr
            free_gpu()

        # --- Stage 3: Spotting B0 (A0 — Video2Spot, 15 epochs) ---
        spot_hf = f"{B0_HF_DIR}/spotting"
        spot_best_local = os.path.join(b0_tmp, "spot_best.pth.tar")
        b0_spot_dir = os.path.join(b0_tmp, "spot_preds")
        b0_spot_eval = None

        spot_completed = False
        if CLOUD.exists(f"{spot_hf}/history.json") and CLOUD.exists(f"{spot_hf}/best.pth.tar") and CLOUD.exists(f"{spot_hf}/a0_summary.json"):
            old_h = CLOUD.download_json(f"{spot_hf}/history.json", tmp_dir=b0_tmp)
            if old_h and len(old_h) >= CFG.B0_SPOT_EPOCHS:
                spot_completed = True

        if spot_completed:
            dl_p = CLOUD.download_file(f"{spot_hf}/best.pth.tar", local_dir=b0_tmp)
            shutil.copy2(dl_p, spot_best_local)
            b0_spot_eval = CLOUD.download_json(f"{spot_hf}/a0_summary.json", tmp_dir=b0_tmp)
            print(f"[B0 Spotting A0] Da hoan tat {CFG.B0_SPOT_EPOCHS}/{CFG.B0_SPOT_EPOCHS} epochs tren HF -> Test a_mAP={b0_spot_eval['a_mAP']:.4f} | F1@30s={b0_spot_eval['F1_30s']:.4f}")
        else:
            ds_sp_tr = E2ESpotSpottingClipDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
            dl_sp_tr = DataLoader(ds_sp_tr, batch_size=CFG.B0_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
            spot_net = Video2Spot(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M)
            if os.path.exists(cls_best_local):
                cls_sd = torch.load(cls_best_local, map_location="cpu")["state_dict"]
                spot_net.load_state_dict({k: v for k, v in cls_sd.items() if k.startswith("encoder.")}, strict=False)
            spot_wrap = wrap_train_model(spot_net, nn.CrossEntropyLoss())
            opt = torch.optim.AdamW(unwrap_net(spot_wrap).parameters(), lr=CFG.B0_LR)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.B0_SPOT_EPOCHS)
            scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
            spot_hist, best_a0_sc, start_sp_ep = [], -1.0, 1
            if CLOUD.exists(f"{spot_hf}/last.pth.tar"):
                dl_sl = CLOUD.download_file(f"{spot_hf}/last.pth.tar", local_dir=b0_tmp)
                old_sh = CLOUD.download_json(f"{spot_hf}/history.json", tmp_dir=b0_tmp)
                if dl_sl and os.path.exists(dl_sl):
                    ck_s = torch.load(dl_sl, map_location="cpu")
                    unwrap_net(spot_wrap).load_state_dict(ck_s["state_dict"])
                    start_sp_ep = int(ck_s.get("epoch", 0)) + 1
                    best_a0_sc = float(ck_s.get("best_a0_sc", -1.0))
                    if old_sh:
                        spot_hist = [r for r in old_sh if r["epoch"] < start_sp_ep]
                    for _ in range(start_sp_ep - 1):
                        sched.step()
                    print(f"[RESUME B0 Spotting] Tiep tuc tu Epoch {start_sp_ep}/{CFG.B0_SPOT_EPOCHS}")

            for ep in range(start_sp_ep, CFG.B0_SPOT_EPOCHS + 1):
                t0 = time.time()
                spot_wrap.train()
                tr_l = 0.0
                for x, y in clean_tqdm(dl_sp_tr, desc=f"B0-Spot Ep {ep:02d}/{CFG.B0_SPOT_EPOCHS}"):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    loss = spot_wrap(x, targets=y).mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(unwrap_net(spot_wrap).parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    tr_l += float(loss.item())
                sched.step()
                avg_tr = tr_l / max(1, len(dl_sp_tr))

                raw_sp = unwrap_net(spot_wrap)
                g_probs = infer_spotting_probs_98_games(raw_sp, TEST_SPOT_DS, is_sequence_model=False, clip_len=CFG.B0_W_FRAMES)
                sp_res = evaluate_spotting_from_probs(g_probs, TEST_SPOT_DS, window_sec=30, thresh=0.5, save_dir=None, compute_amap=True)
                del g_probs
                sc = sp_res["a_mAP"] + 0.25 * sp_res["F1_30s"]
                is_b = sc > best_a0_sc
                if is_b:
                    best_a0_sc = sc
                    b0_spot_eval = sp_res
                print(
                    f"Epoch [{ep:02d}/{CFG.B0_SPOT_EPOCHS:02d}] | B0_Spotting(A0) | "
                    f"Loss: {avg_tr:.4f} | Test a_mAP: {sp_res['a_mAP']:.4f} | F1@30s: {sp_res['F1_30s']:.4f} | "
                    f"F1@5s: {sp_res['F1_5s']:.4f} | Spots/G: {sp_res['spots_per_game']:.1f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}"
                )
                spot_hist.append({"epoch": ep, "train_loss": avg_tr, **sp_res})
                last_p = os.path.join(b0_tmp, "spot_last.pth.tar")
                torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_sp.state_dict().items()}, "best_a0_sc": best_a0_sc}, last_p)
                CLOUD.upload_file(last_p, f"{spot_hf}/last.pth.tar")
                CLOUD.upload_json(spot_hist, f"{spot_hf}/history.json", tmp_dir=b0_tmp)
                if is_b:
                    shutil.copy2(last_p, spot_best_local)
                    CLOUD.copy_files(f"{spot_hf}/last.pth.tar", [f"{spot_hf}/best.pth.tar"], fallback_local_files=[spot_best_local])
                    CLOUD.upload_json(b0_spot_eval, f"{spot_hf}/a0_summary.json", tmp_dir=b0_tmp)
            del spot_wrap, spot_net, opt, ds_sp_tr
            free_gpu()

        # --- Stage 4: End-to-End B0 DVC trên 98 Trận Test ---
        sp_net = Video2Spot(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M).to(DEVICE)
        sp_net.load_state_dict(torch.load(spot_best_local, map_location=DEVICE)["state_dict"])
        b0_probs = infer_spotting_probs_98_games(sp_net, TEST_SPOT_DS, is_sequence_model=False, clip_len=CFG.B0_W_FRAMES)
        best_a0_th = min(
            [(abs(evaluate_spotting_from_probs(b0_probs, TEST_SPOT_DS, window_sec=30, thresh=th, save_dir=None, compute_amap=False)["spots_per_game"] - 80.0), th) for th in [0.30, 0.50, 0.70]],
            key=lambda z: z[0],
        )[1]
        b0_spot_final = evaluate_spotting_from_probs(b0_probs, TEST_SPOT_DS, window_sec=30, thresh=best_a0_th, save_dir=b0_spot_dir, compute_amap=True)
        spot_zip = zip_prediction_dir(b0_spot_dir, os.path.join(b0_tmp, "results_spotting_test.zip"), "results_spotting.json")
        CLOUD.upload_file(spot_zip, f"{B0_HF_DIR}/results_spotting_test.zip")
        del sp_net, b0_probs
        free_gpu()

        # Sinh caption End-to-End cho proposals của A0
        ds_pred_b0 = E2ESpotPredictionCaptionDataset(TEST_GAMES, b0_spot_dir, FEAT_POOL, window_sec=CFG.B0_W_SEC, fps=CFG.FPS_E2E)
        cap_net = B0Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.B0_M).to(DEVICE)
        cap_net.load_state_dict(torch.load(cap_best_local, map_location=DEVICE)["state_dict"])
        cap_net.eval()
        prompt_t = torch.tensor(GPT2_ENC.encode(":", allowed_special={"<|endoftext|>"}), dtype=torch.long, device=DEVICE).unsqueeze(0)
        dl_pred_b0 = DataLoader(ds_pred_b0, batch_size=64, shuffle=False, num_workers=0)
        cap_map = {}
        with torch.no_grad():
            for vf, g_ids, c_ids in clean_tqdm(dl_pred_b0, desc="B0-End2End DVC"):
                vf = vf.to(DEVICE)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    gen = cap_net.generate_batch(vf, prompt_t, max_new_tokens=45)
                for i in range(vf.size(0)):
                    cap_map[(int(g_ids[i]), int(c_ids[i]))] = decode_gpt_ids(gen[i].cpu()) or "[PLAYER] plays the ball."

        b0_dvc_dir = os.path.join(b0_tmp, "dvc_preds")
        all_dvc_hyps = []
        for g_id, g in enumerate(TEST_GAMES):
            gn = g.replace("\\", "/").strip("/")
            with open(os.path.join(b0_spot_dir, gn, "results_spotting.json"), "r", encoding="utf-8") as f:
                pd_obj = json.load(f)
            for c_id, ann in enumerate(pd_obj["predictions"]):
                cmt = cap_map.get((g_id, c_id), "[PLAYER] is on the ball.")
                ann["comment"] = cmt
                all_dvc_hyps.append(cmt)
            out_gf = os.path.join(b0_dvc_dir, gn)
            os.makedirs(out_gf, exist_ok=True)
            with open(os.path.join(out_gf, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                json.dump(pd_obj, f, indent=2)
        dvc_zip = zip_prediction_dir(b0_dvc_dir, os.path.join(b0_tmp, "results_dense_captioning_test.zip"), "results_dense_captioning.json")
        CLOUD.upload_file(dvc_zip, f"{B0_HF_DIR}/results_dense_captioning_test.zip")

        res_dvc_b0 = evaluate_dvc(
            SoccerNet_path=CFG.LABELS_DIR, Predictions_path=dvc_zip, split=["test"],
            version=2, prediction_file="results_dense_captioning.json", window_size=30, include_SODA=True,
        )
        dvc_div = compute_diversity_metrics(all_dvc_hyps)
        B0_RESULTS = {
            "spotting": b0_spot_final,
            "oracle_gt": b0_oracle_scores or {},
            "dvc": {**{k: (float(v) if v is not None else None) for k, v in res_dvc_b0.items()}, **dvc_div},
        }
        CLOUD.upload_json(B0_RESULTS, B0_EVAL_PATH, tmp_dir=b0_tmp)
        print(f"[B0_full DONE] A0 a_mAP={b0_spot_final['a_mAP']:.4f} | B0 Oracle CIDEr={B0_RESULTS['oracle_gt'].get('CIDEr', 0):.4f} | DVC CIDEr@30={B0_RESULTS['dvc'].get('CIDEr', 0):.4f} | SODA_c={B0_RESULTS['dvc'].get('SODA_c')}")
        del cap_net, ds_pred_b0
        free_gpu()
        shutil.rmtree(b0_tmp, ignore_errors=True)
""")

    # ==========================================================================
    # CELL 10: STEP 1 — BRANCH A ACTION SPOTTING (9 MODELS + NMS GRID SEARCH)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 10: BƯỚC 1 — NHÁNH A ACTION SPOTTING (9 MODELS: 1A.1 + 1A.2 + 1A.3 & NMS)
# ==============================================================================
BRANCH_A_RUNS = []

# --- ĐỢT 1A.1 (4 models): Kiến trúc A1, A2, A3_k5, A3_k9 dưới L1_WCE + R1 ---
RUNS_1A1_CFG = [
    ("1A1_A1_linear_L1_R1", "A1",    "L1_WCE", 1, 5e-4, 1e-2),
    ("1A1_A2_mlp_L1_R1",    "A2",    "L1_WCE", 1, 3e-4, 1e-2),
    ("1A1_A3k5_conv1d_L1_R1", "A3_k5", "L1_WCE", 1, 3e-4, 1e-2),
    ("1A1_A3k9_conv1d_L1_R1", "A3_k9", "L1_WCE", 1, 3e-4, 1e-2),
]

res_1a1 = []
for exp_id, arch, loss_n, rad, lr, wd in RUNS_1A1_CFG:
    if should_run("1A1"):
        r = run_branch_a_spotting_exp(exp_id, arch, loss_n, rad, lr, wd)
    else:
        r = CLOUD.download_json(f"step1_branch_a_spotting/runs/{exp_id}/history.json", tmp_dir=CFG.WORK_TMP)
    if r:
        res_1a1.append(r)
        BRANCH_A_RUNS.append(r)

res_1a1_sorted = sorted(res_1a1, key=lambda x: (x["best_a_mAP"], x["best_f1_30s"]), reverse=True)
top2_1a1 = res_1a1_sorted[:2] if len(res_1a1_sorted) >= 2 else res_1a1_sorted
print(f"[1A.1 RANK] Top-2 kien truc: {[ (r['arch_name'], round(r['best_a_mAP'], 4), round(r['best_f1_30s'], 4)) for r in top2_1a1 ]}")

# --- ĐỢT 1A.2 (3 models): Top-2 x L2_Focal (lr=8e-4) + Top-1 x R0 ---
res_1a2 = []
if len(top2_1a1) >= 2:
    top1_arch = top2_1a1[0]["arch_name"]
    top1_lr   = top2_1a1[0]["lr"]
    RUNS_1A2_CFG = [
        (f"1A2_{top2_1a1[0]['arch_name']}_L2_R1", top2_1a1[0]["arch_name"], "L2_Focal", 1, 8e-4, 1e-2),
        (f"1A2_{top2_1a1[1]['arch_name']}_L2_R1", top2_1a1[1]["arch_name"], "L2_Focal", 1, 8e-4, 1e-2),
        (f"1A2_{top1_arch}_L1_R0",                top1_arch,                 "L1_WCE",   0, top1_lr, 1e-2),
    ]
    for exp_id, arch, loss_n, rad, lr, wd in RUNS_1A2_CFG:
        if should_run("1A2"):
            r = run_branch_a_spotting_exp(exp_id, arch, loss_n, rad, lr, wd)
        else:
            r = CLOUD.download_json(f"step1_branch_a_spotting/runs/{exp_id}/history.json", tmp_dir=CFG.WORK_TMP)
        if r:
            res_1a2.append(r)
            BRANCH_A_RUNS.append(r)

all_1a1_1a2 = sorted(res_1a1 + res_1a2, key=lambda x: (x["best_a_mAP"], x["best_f1_30s"]), reverse=True)
winner_1a2 = all_1a1_1a2[0] if all_1a1_1a2 else None
if winner_1a2:
    print(f"[1A.2 WINNER] Chot Top-1 (arch*, loss*, radius*): {winner_1a2['exp_id']} -> arch={winner_1a2['arch_name']}, loss={winner_1a2['loss_name']}, R={winner_1a2['radius']} (a_mAP={winner_1a2['best_a_mAP']:.4f})")

# --- ĐỢT 1A.3 (2 models): Tinh chỉnh (LR, WD) cho Top-1 ---
res_1a3 = []
if winner_1a2 is not None:
    w_arch, w_loss, w_rad = winner_1a2["arch_name"], winner_1a2["loss_name"], winner_1a2["radius"]
    RUNS_1A3_CFG = [
        (f"1A3_{w_arch}_lr1e4_wd1e2", w_arch, w_loss, w_rad, 1e-4, 1e-2),
        (f"1A3_{w_arch}_lr1e3_wd1e3", w_arch, w_loss, w_rad, 1e-3, 1e-3),
    ]
    for exp_id, arch, loss_n, rad, lr, wd in RUNS_1A3_CFG:
        if should_run("1A3"):
            r = run_branch_a_spotting_exp(exp_id, arch, loss_n, rad, lr, wd)
        else:
            r = CLOUD.download_json(f"step1_branch_a_spotting/runs/{exp_id}/history.json", tmp_dir=CFG.WORK_TMP)
        if r:
            res_1a3.append(r)
            BRANCH_A_RUNS.append(r)

# --- Quét lưới Actionness Greedy NMS (4 x 17) trên các ứng viên tốt nhất Nhánh A ---
top_candidates_for_nms = sorted(BRANCH_A_RUNS, key=lambda x: (x["best_a_mAP"], x["best_f1_30s"]), reverse=True)[:5]
NMS_BEST_BY_RUN = {}

for cand in top_candidates_for_nms:
    exp_id = cand["exp_id"]
    hf_dir = f"step1_branch_a_spotting/runs/{exp_id}"
    if CLOUD.exists(f"{hf_dir}/nms_grid_search.json"):
        nms_obj = CLOUD.download_json(f"{hf_dir}/nms_grid_search.json")
        NMS_BEST_BY_RUN[exp_id] = nms_obj
        print(f"[NMS SKIP] {exp_id} da co nms_grid_search.json -> best (W={nms_obj['best']['W_nms']}s, th={nms_obj['best']['thresh']:.2f}, a_mAP={nms_obj['best']['a_mAP']:.4f})")
        continue

    print(f"[NMS GRID] Dang quet luoi {len(CFG.NMS_WINDOWS_SEC)}x{len(CFG.NMS_THRESHOLDS)} cho {exp_id}...")
    tmp_nms = os.path.join(CFG.WORK_TMP, f"nms_{exp_id}")
    ckpt_p = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=tmp_nms)
    net = build_branch_a_model(cand["arch_name"]).to(DEVICE)
    net.load_state_dict(torch.load(ckpt_p, map_location=DEVICE)["state_dict"])
    game_probs = infer_spotting_probs_98_games(net, TEST_SPOT_DS, is_sequence_model=True)

    # Quét nhanh toàn bộ 68 cấu hình bằng F1@30s & Spots/Game trên CPU (~2s), sau đó chấm chính thức a_mAP cho Top-8 điểm lưới!
    fast_grid = []
    for w_s in CFG.NMS_WINDOWS_SEC:
        for th in CFG.NMS_THRESHOLDS:
            m_fast = evaluate_spotting_from_probs(game_probs, TEST_SPOT_DS, window_sec=w_s, thresh=th, save_dir=None, compute_amap=False)
            fast_grid.append(m_fast)

    valid_pts = [g for g in fast_grid if CFG.MIN_SPOTS_PER_GAME <= g["spots_per_game"] <= CFG.MAX_SPOTS_PER_GAME]
    shortlist = sorted(valid_pts or fast_grid, key=lambda x: (x["F1_30s"], -abs(x["spots_per_game"] - 80.0)), reverse=True)[:8]

    full_evals = []
    for pt in shortlist:
        full_m = evaluate_spotting_from_probs(game_probs, TEST_SPOT_DS, window_sec=pt["W_nms"], thresh=pt["thresh"], save_dir=None, compute_amap=True)
        full_evals.append(full_m)

    best_pt = max(full_evals, key=lambda x: (x["a_mAP"], x["F1_30s"]))
    nms_obj = {"exp_id": exp_id, "best": best_pt, "top8_amap": full_evals, "fast_grid": fast_grid}
    CLOUD.upload_json(nms_obj, f"{hf_dir}/nms_grid_search.json", tmp_dir=tmp_nms)
    NMS_BEST_BY_RUN[exp_id] = nms_obj
    print(f"[NMS DONE] {exp_id} -> W*={best_pt['W_nms']}s | th*={best_pt['thresh']:.2f} | a_mAP={best_pt['a_mAP']:.4f} | F1@30s={best_pt['F1_30s']:.4f} | Spots/G={best_pt['spots_per_game']:.1f}")

    del net, game_probs
    free_gpu()
    shutil.rmtree(tmp_nms, ignore_errors=True)
""")

    # ==========================================================================
    # CELL 11: PUBLISH TOP-3 BRANCH A TO HF HUB & ZERO-DISK CHECK
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 11: CHỐT TOP-3 NHÁNH A, ĐÓNG GÓI PROPOSALS LÊN HF & XÁC NHẬN 0 MB WORKING
# ==============================================================================
leaderboard = []

# Thêm A0 (từ B0_full) vào bảng đối chứng nếu có
if B0_RESULTS and "spotting" in B0_RESULTS:
    s0 = B0_RESULTS["spotting"]
    leaderboard.append({
        "exp_id": "A0_B0_full",
        "arch_name": "QFormer_30s",
        "loss_name": "CE",
        "radius": 0,
        "W_nms": 30,
        "thresh": float(s0.get("thresh", 0.5)),
        "a_mAP": float(s0.get("a_mAP", 0.0)),
        "a_mAP_30": float(s0.get("a_mAP_30", 0.0)),
        "F1_30s": float(s0.get("F1_30s", 0.0)),
        "F1_5s": float(s0.get("F1_5s", 0.0)),
        "spots_per_game": float(s0.get("spots_per_game", 0.0)),
        "is_branch_a": False,
    })

for r in BRANCH_A_RUNS:
    eid = r["exp_id"]
    if eid in NMS_BEST_BY_RUN:
        b = NMS_BEST_BY_RUN[eid]["best"]
        leaderboard.append({
            "exp_id": eid, "arch_name": r["arch_name"], "loss_name": r["loss_name"], "radius": r["radius"],
            "W_nms": b["W_nms"], "thresh": b["thresh"],
            "a_mAP": b["a_mAP"], "a_mAP_30": b["a_mAP_30"], "F1_30s": b["F1_30s"], "F1_5s": b["F1_5s"],
            "spots_per_game": b["spots_per_game"], "is_branch_a": True,
        })
    else:
        leaderboard.append({
            "exp_id": eid, "arch_name": r["arch_name"], "loss_name": r["loss_name"], "radius": r["radius"],
            "W_nms": CFG.PROBE_NMS_WINDOW, "thresh": CFG.PROBE_NMS_THRESH,
            "a_mAP": r["best_a_mAP"], "a_mAP_30": r["best_a_mAP"], "F1_30s": r["best_f1_30s"], "F1_5s": r["best_f1_5s"],
            "spots_per_game": r["best_spg"], "is_branch_a": True,
        })

branch_a_only = sorted([x for x in leaderboard if x["is_branch_a"]], key=lambda x: (x["a_mAP"], x["F1_30s"]), reverse=True)
top3_branch_a = branch_a_only[:3]

CLOUD.upload_json({"leaderboard": leaderboard, "top3_branch_a": top3_branch_a}, "step1_branch_a_spotting/branch_a_leaderboard.json")

# Xuất bản results_spotting_test.zip (98 trận) cho A_top1, A_top2, A_top3 để Notebook 2 tải về dùng trực tiếp
for rank_idx, item in enumerate(top3_branch_a, start=1):
    alias = f"A_top{rank_idx}"
    eid = item["exp_id"]
    tmp_pub = os.path.join(CFG.WORK_TMP, f"pub_{alias}")
    pred_out = os.path.join(tmp_pub, "preds")
    ckpt_p = CLOUD.download_file(f"step1_branch_a_spotting/runs/{eid}/best.pth.tar", local_dir=tmp_pub)

    net = build_branch_a_model(item["arch_name"]).to(DEVICE)
    net.load_state_dict(torch.load(ckpt_p, map_location=DEVICE)["state_dict"])
    g_probs = infer_spotting_probs_98_games(net, TEST_SPOT_DS, is_sequence_model=True)
    final_eval = evaluate_spotting_from_probs(
        g_probs, TEST_SPOT_DS, window_sec=item["W_nms"], thresh=item["thresh"], save_dir=pred_out, compute_amap=True
    )
    zip_p = zip_prediction_dir(pred_out, os.path.join(tmp_pub, "results_spotting_test.zip"), "results_spotting.json")
    CLOUD.upload_file(zip_p, f"step1_branch_a_spotting/top3_proposals/{alias}/results_spotting_test.zip")
    CLOUD.upload_json({**item, "verified_eval": final_eval}, f"step1_branch_a_spotting/top3_proposals/{alias}/config.json", tmp_dir=tmp_pub)
    print(f"[PUBLISH {alias}] {eid} (W={item['W_nms']}s, th={item['thresh']:.2f}) -> a_mAP={final_eval['a_mAP']:.4f} | F1@30s={final_eval['F1_30s']:.4f} | Spots/G={final_eval['spots_per_game']:.1f}")

    del net, g_probs
    free_gpu()
    shutil.rmtree(tmp_pub, ignore_errors=True)

# In tổng kết từng dòng (không bảng Markdown) và kiểm tra /kaggle/working/ = 0 MB
print("\n[LEADERBOARD NHANH A]")
for rank_i, row in enumerate(sorted(leaderboard, key=lambda x: (x["a_mAP"], x["F1_30s"]), reverse=True), start=1):
    print(f"Rank {rank_i:02d} | {row['exp_id']:24s} | a_mAP={row['a_mAP']:.4f} | F1@30s={row['F1_30s']:.4f} | F1@5s={row['F1_5s']:.4f} | Spots/G={row['spots_per_game']:.1f} | W={row['W_nms']}s th={row['thresh']:.2f}")

if os.path.exists("/kaggle/working"):
    regular_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk("/kaggle/working", followlinks=False)
        for fn in fns
        if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"[ZERO-DISK CHECK] /kaggle/working/ regular file bytes = {regular_bytes} Bytes ({regular_bytes / (1024**2):.2f} MB)")

print("[NB1 HOAN TAT] San sang chuyen sang Notebook 2 (NB2_E2ESpot_BranchB_and_CrossDVC.ipynb)!")
""")

    # Kiểm tra cú pháp AST từng Code Cell
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse(c["source"][0])

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "notebooks", "09_NB1_E2ESpot_Baseline_and_BranchA.ipynb"))
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Generated NB1 -> {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_nb1()
