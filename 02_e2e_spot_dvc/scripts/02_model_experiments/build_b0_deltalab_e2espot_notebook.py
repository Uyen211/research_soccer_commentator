#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tự động sinh Kaggle Notebook Độc Lập cho DeLTA-Lab + E2E-Spot Chuẩn Gốc:
00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb

Phạm vi:
- Tái lập 100% kiến trúc & pipeline DeLTA-Lab (Classifying -> Captioning -> Spotting -> End-to-End DVC)
  trên đầu vào E2E-Spot 736d @ 25/12 FPS (window_size = 30s = 63 frames).
- Huấn luyện nhiều epoch + Early Stopping trên tập Valid (92 trận):
  + Stage 1 (Classifying): max 30 epochs, patience=5 theo Val Loss.
  + Stage 2 (Captioning):  max 40 epochs, patience=6 theo Val Oracle Composite (CIDEr + 0.5*METEOR, Distinct_2 >= 0.12).
  + Stage 3 (Spotting):    max 40 epochs, patience=6 theo Val a_mAP.
- Quét 4 ngưỡng NMS quanh 0.5 trên tập Valid [0.40, 0.45, 0.50, 0.55] -> chốt thresh* -> đánh giá 1 lần trên Test (98 trận).
- Đồng bộ lên HF Repo `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` (thư mục `step0_b0_full/`) với Zero-Disk `/kaggle/working/` = 0 MB.
"""

import ast
import json
import os


def build_b0_notebook():
    cells = []

    def add_md(src: str):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [src]})

    def add_code(src: str):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]})

    # ==========================================================================
    # CELL 0: MARKDOWN MANIFESTO
    # ==========================================================================
    add_md(r"""# ⚽ NOTEBOOK ĐỘC LẬP: DeLTA-Lab + E2E-Spot Chuẩn Gốc (`B0_full`)
## Tái Lập 100% Kiến Trúc DeLTA-Lab Trên E2E-Spot (`736d @ 25/12 FPS`) — Early Stopping & NMS trên Valid

> **Thiết kế chuẩn hóa theo `KAGGLE_PIPELINE_REPORT.md` & mã nguồn gốc `soccernet-caption-deltalab/`:**
> 1. **Kiến trúc gốc 100%:** `Linear(736, 768)` $\to$ `QFormerVideoPooling` (4 tầng, 8 heads, `M=8`, Absolute `PositionalEncoding`, `window=30s=63f`) $\to$ `GPT-2 (124M)` unfrozen (`":"`, `top_k=1`) & `Video2Spot`.
> 2. **Huấn luyện nhiều Epoch + Early Stopping trên `Valid` (92 trận):**
>    * **Stage 1 (`Classifying`):** tối đa `30` epochs, `patience=5` theo `Val Loss`.
>    * **Stage 2 (`Captioning`):** tối đa `40` epochs, `patience=6` theo `Val Oracle (CIDEr + 0.5*METEOR, Distinct-2 >= 0.12)` — sau khi dừng mới chấm **1 lần** trên `Test` (98 trận).
>    * **Stage 3 (`Spotting`):** tối đa `40` epochs, `patience=6` theo `Val a_mAP`.
> 3. **Chọn ngưỡng NMS trên `Valid`:** Quét 4 ngưỡng quanh `0.5` (`[0.40, 0.45, 0.50, 0.55]`) tại `W_nms=30s` trên 92 trận `Valid`, khóa `thresh*` để chấm `Test` và End-to-End DVC (`SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2`).
> 4. **Zero-Disk & Auto-Resume:** Lưu toàn bộ trên `/tmp/` và đồng bộ về `Elysia211/SoccerNet-DeLTA-E2ESpot-Models/step0_b0_full/`.""")

    # ==========================================================================
    # CELL 1: ENVIRONMENT, /tmp/ ROUTING, MONKEY-PATCH & CLOUD SYNC MANAGER
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 1: THIẾT LẬP MÔI TRƯỜNG, /tmp/ ZERO-DISK, MONKEY-PATCH & CLOUD SYNC MANAGER
# ==============================================================================
import os
import sys
import gc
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
from collections import OrderedDict, Counter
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

for d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/nltk_data", "/tmp/SoccerNet", "/tmp/e2espot_features", "/tmp/b0_runs"]:
    os.makedirs(d, exist_ok=True)

if os.path.exists("/kaggle/working"):
    symlink_path = "/kaggle/working/SoccerNet"
    if os.path.islink(symlink_path):
        os.unlink(symlink_path)
    elif os.path.exists(symlink_path):
        shutil.rmtree(symlink_path)
    os.symlink("/tmp/SoccerNet", symlink_path)

# 2. Cài đặt thư viện cần thiết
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
    if not getattr(nlgeval.NLGEval.__init__, "_is_patched", False):
        _orig_nlgeval_init = nlgeval.NLGEval.__init__
        def _patched_nlgeval_init(self, no_glove=True, no_skipthoughts=True, metrics_to_omit=None, **kwargs):
            if metrics_to_omit is None:
                metrics_to_omit = ["SPICE"]
            elif "SPICE" not in metrics_to_omit:
                metrics_to_omit = list(metrics_to_omit) + ["SPICE"]
            _orig_nlgeval_init(self, no_glove=no_glove, no_skipthoughts=no_skipthoughts, metrics_to_omit=metrics_to_omit, **kwargs)
        _patched_nlgeval_init._is_patched = True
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

# 4. Clean Logger & tqdm ra sys.stdout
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

# 5. Xác thực HF_TOKEN qua Kaggle Secrets & CloudSyncManager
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
                self.api.upload_file(path_or_fileobj=local_path, path_in_repo=subpath, repo_id=self.repo_id, repo_type=self.repo_type)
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
            self.api.create_commit(repo_id=self.repo_id, repo_type=self.repo_type, operations=ops, commit_message=f"Server-side copy: {src_subpath}")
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
            return hf_hub_download(repo_id=self.repo_id, filename=subpath, repo_type=self.repo_type, local_dir=local_dir, token=self.token)
        except Exception:
            return None

    def upload_json(self, obj, subpath, tmp_dir="/tmp/b0_runs"):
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
print("[INIT] Hoan tat Cell 1: Zero-Disk /tmp/ + CloudSyncManager san sang.")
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
    def __init__(self, net, loss_fn=None):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn

    def forward(self, *inputs, targets=None):
        is_cuda = inputs[0].is_cuda
        with torch.amp.autocast("cuda", enabled=is_cuda, dtype=torch.float16):
            if targets is None:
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
    # CELL 3: GLOBAL CONFIGURATION CFG
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: CẤU HÌNH TOÀN CỤC CFG (CHUẨN DELTALAB GỐC + EARLY STOPPING + NMS VALID)
# ==============================================================================
CFG = SimpleNamespace(
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    HF_OUTPUT_REPO="Elysia211/SoccerNet-DeLTA-E2ESpot-Models",
    HF_ROOT="step0_b0_full",
    LABELS_DIR="/tmp/SoccerNet",
    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/b0_runs",

    # Tần số chuẩn E2E-Spot (25/12 FPS) & Cửa sổ 30s chuẩn DeLTA Lab
    FPS_E2E=25.0 / 12.0,
    FEATURE_DIM=736,
    D_MODEL=768,
    NUM_CLASSES_CAPTION=15,
    W_SEC=30,
    W_FRAMES=int(round(30 * (25.0 / 12.0))),  # 63 frames
    M=8,

    # Siêu tham số chuẩn DeLTA Lab gốc + Nhiều Epoch & Early Stopping
    LR=5e-5,
    BATCH_SIZE=32,
    CLS_MAX_EPOCHS=30,
    CLS_PATIENCE=5,
    CAP_MAX_EPOCHS=40,
    CAP_PATIENCE=6,
    CAP_MIN_EVAL_EPOCHS=10,
    SPOT_MAX_EPOCHS=40,
    SPOT_PATIENCE=6,

    # Quét 4 ngưỡng NMS quanh 0.5 trên tập Valid (92 trận)
    NMS_WINDOW_SEC=30,
    NMS_VAL_THRESHOLDS=[0.40, 0.45, 0.50, 0.55],

    # Bộ lọc stage nếu cần chạy tách phiên: None = chạy toàn bộ, hoặc {"CLS", "CAP", "SPOT", "DVC"}
    RUN_FILTER=None,
)

def should_run(stage_tag):
    return (CFG.RUN_FILTER is None) or (stage_tag in CFG.RUN_FILTER)

print(
    f"[CFG] FPS_E2E={CFG.FPS_E2E:.6f} | W_FRAMES={CFG.W_FRAMES} | M={CFG.M} | "
    f"CLS({CFG.CLS_MAX_EPOCHS}, p={CFG.CLS_PATIENCE}) | CAP({CFG.CAP_MAX_EPOCHS}, p={CFG.CAP_PATIENCE}) | "
    f"SPOT({CFG.SPOT_MAX_EPOCHS}, p={CFG.SPOT_PATIENCE}) | NMS_VAL={CFG.NMS_VAL_THRESHOLDS}"
)
""")

    # ==========================================================================
    # CELL 4: DATA STAGING TO /tmp/ & INTEGRITY CHECK (281 / 92 / 98)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: TẢI NHÃN & FEATURES VỀ /tmp/, KIỂM TRA TOÀN VẸN 281 / 92 / 98 TRẬN
# ==============================================================================
from SoccerNet.Downloader import getListGames, SoccerNetDownloader
from SoccerNet.Evaluation.utils import getMetaDataTask

existing_labels = glob.glob(f"{CFG.LABELS_DIR}/**/Labels-caption.json", recursive=True)
if len(existing_labels) < 450:
    print("[DATA] Dang tai Labels-caption.json tu SoccerNet/SN-Labels ve /tmp/SoccerNet...")
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels", repo_type="dataset",
            allow_patterns="*Labels-caption.json", local_dir=CFG.LABELS_DIR, token=HF_TOKEN, max_workers=8,
        )
    except Exception as e:
        print(f"[DATA] snapshot_download loi ({e}), fallback SoccerNetDownloader...")
        _dl = SoccerNetDownloader(LocalDirectory=CFG.LABELS_DIR)
        for _sp in ["train", "valid", "test"]:
            _dl.downloadGames(files=["Labels-caption.json"], task="caption", split=[_sp], verbose=False)

kaggle_feat_candidates = [
    "/kaggle/input/soccernet-caption-e2espot-features",
    "/kaggle/input/e2espot-features-soccernet-caption",
]
found_kaggle_feat = next((kp for kp in kaggle_feat_candidates if os.path.exists(kp) and len(os.listdir(kp)) > 0), None)
if found_kaggle_feat:
    CFG.FEAT_DIR = found_kaggle_feat
    print(f"[DATA] Su dung E2E-Spot features tu Kaggle Input: {CFG.FEAT_DIR}")
else:
    existing_npy = glob.glob(f"{CFG.FEAT_DIR}/**/*_e2espot.npy", recursive=True)
    if len(existing_npy) < 900:
        print(f"[DATA] Dang tai E2E-Spot features tu {CFG.HF_FEATURE_REPO} ve {CFG.FEAT_DIR}...")
        snapshot_download(
            repo_id=CFG.HF_FEATURE_REPO, repo_type="dataset",
            allow_patterns=["*_e2espot.npy", "*_meta.json"], local_dir=CFG.FEAT_DIR, token=HF_TOKEN, max_workers=8,
        )

LABEL_FILENAME, NUM_CLASSES_CAP, _RAW_DICT_EVENT, _RAW_INV_DICT_EVENT = getMetaDataTask("caption", "SoccerNet", 2)
EVENT_NAMES = list(_RAW_DICT_EVENT.keys())
DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}
INV_DICT_EVENT = {i: ev for i, ev in enumerate(EVENT_NAMES)}
assert len(set(DICT_EVENT.values())) == len(EVENT_NAMES), f"DICT_EVENT bi trung ID: {DICT_EVENT}"
CFG.NUM_CLASSES_CAPTION = len(EVENT_NAMES)
print(f"[METADATA] SoccerNet getMetaDataTask: {len(EVENT_NAMES)} classes: {DICT_EVENT}")

def is_game_complete(game_name):
    g = game_name.replace("\\", "/").strip("/")
    return (
        os.path.exists(os.path.join(CFG.FEAT_DIR, g, "1_e2espot.npy"))
        and os.path.exists(os.path.join(CFG.FEAT_DIR, g, "2_e2espot.npy"))
        and os.path.exists(os.path.join(CFG.LABELS_DIR, g, LABEL_FILENAME))
    )

RAW_TRAIN_GAMES = getListGames(split=["train"], task="caption")
RAW_VALID_GAMES = getListGames(split=["valid"], task="caption")
RAW_TEST_GAMES  = getListGames(split=["test"], task="caption")

TRAIN_GAMES = [g for g in RAW_TRAIN_GAMES if is_game_complete(g)]
VALID_GAMES = [g for g in RAW_VALID_GAMES if is_game_complete(g)]
TEST_GAMES  = [g for g in RAW_TEST_GAMES  if is_game_complete(g)]

print(f"[DATA] Train: {len(TRAIN_GAMES)}/{len(RAW_TRAIN_GAMES)} | Valid: {len(VALID_GAMES)}/{len(RAW_VALID_GAMES)} | Test: {len(TEST_GAMES)}/{len(RAW_TEST_GAMES)} | Classes={CFG.NUM_CLASSES_CAPTION}")
assert len(TRAIN_GAMES) > 0 and len(VALID_GAMES) > 0 and len(TEST_GAMES) > 0, "[LOI DU LIEU] Thieu E2E-Spot features hoac labels!"
""")

    # ==========================================================================
    # CELL 5: LRU MMAP POOL & DATASETS CHUẨN DELTALAB
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: LRU FEATURE MMAP POOL (1024) & CÁC LỚP DATASET CHUẨN DELTALAB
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
            "cap_id": cap_id, "half_idx": half_idx, "time_sec": t_sec, "frame": frame_idx,
            "cls_idx": int(dict_event[event]), "label": event, "caption": caption,
            "visibility": str(ann.get("visibility", "shown")),
        })
    return out

class LRUFeatureMmapPool:
    def __init__(self, feat_dir, feature_dim=736, max_open=1024):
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
        vs, ve = max(0, start_idx), min(n_frames, end_idx)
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
        return np.array(arr, dtype=np.float32) if arr is not None else np.zeros((0, self.feature_dim), dtype=np.float32)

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
                    "game": game, "game_id": g_id, "half_idx": ann["half_idx"],
                    "frame": ann["frame"], "cap_id": ann["cap_id"], "label": ann["label"],
                    "caption": ann["caption"], "tokens": cap_tokens[:90],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sl = self.feat_pool.get_symmetric_slice(s["game"], s["half_idx"], s["frame"], self.clip_len)
        return torch.from_numpy(sl), s["tokens"], ":", s["game_id"], s["cap_id"], s["caption"]

def collate_fn_gpt(batch):
    vfeats = torch.stack([b[0] for b in batch], dim=0)
    seqs, loss_masks, captions, indices = [], [], [], []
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

class E2ESpotSpottingGamesDataset(Dataset):
    def __init__(self, games_list, labels_dir, feat_pool, fps=CFG.FPS_E2E):
        self.games = games_list
        self.feat_pool = feat_pool
        self.gt_by_game = {}
        for g in games_list:
            lp = os.path.join(labels_dir, g.replace("\\", "/").strip("/"), LABEL_FILENAME)
            self.gt_by_game[g] = parse_game_annotations(lp, DICT_EVENT, fps=fps) if os.path.exists(lp) else []

    def __len__(self):
        return len(self.games)

    def __getitem__(self, idx):
        g = self.games[idx]
        return g, self.feat_pool.get_full_half(g, 0), self.feat_pool.get_full_half(g, 1), self.gt_by_game[g]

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
                h_idx = parse_ann_half_idx(ann)
                if h_idx is None:
                    continue
                t_sec = parse_ann_timestamp_sec(ann)
                self.samples.append((g, g_id, half_idx := h_idx, time_to_frame_idx(t_sec, fps=fps), cap_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, g_id, h_idx, f_idx, c_id = self.samples[idx]
        sl = self.feat_pool.get_symmetric_slice(g, h_idx, f_idx, self.clip_len)
        return torch.from_numpy(sl), g_id, c_id

VAL_SPOT_DS  = E2ESpotSpottingGamesDataset(VALID_GAMES, CFG.LABELS_DIR, FEAT_POOL, fps=CFG.FPS_E2E)
TEST_SPOT_DS = E2ESpotSpottingGamesDataset(TEST_GAMES,  CFG.LABELS_DIR, FEAT_POOL, fps=CFG.FPS_E2E)
print(f"[DATA] Valid Games={len(VAL_SPOT_DS)} | Test Games={len(TEST_SPOT_DS)} | Test GT captions={sum(len(v) for v in TEST_SPOT_DS.gt_by_game.values())}")
""")

    # ==========================================================================
    # CELL 6: KIẾN TRÚC CHUẨN DELTALAB GỐC
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: KIẾN TRÚC CHUẨN DELTALAB GỐC (Q-FORMER + GPT-2 + VIDEO2SPOT)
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
        self.feature_extractor = nn.Linear(input_size, proj_size) if input_size != proj_size else nn.Identity()
        self.pool_layer = QFormerVideoPooling(proj_size, proj_size, dropout=dropout, num_tokens=num_tokens)

    def forward(self, inputs):
        return self.pool_layer(self.feature_extractor(inputs))

class Video2Classification(nn.Module):
    def __init__(self, num_classes=15, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.fc = nn.Linear(proj_size, num_classes)

    def forward(self, features):
        return self.fc(self.encoder(features).mean(dim=1))

class Video2Spot(nn.Module):
    def __init__(self, num_classes=15, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.norm = nn.LayerNorm(proj_size)
        self.head = nn.Sequential(nn.Linear(proj_size, 32), nn.ReLU(), nn.Linear(32, num_classes + 1))

    def forward(self, inputs):
        return self.head(self.norm(self.encoder(inputs).mean(dim=1)))

class Video2CaptionGPT(nn.Module):
    def __init__(self, input_size=736, proj_size=768, num_tokens=8):
        super().__init__()
        self.encoder = VideoEncoder(input_size=input_size, proj_size=proj_size, num_tokens=num_tokens)
        self.proj = nn.Linear(proj_size, proj_size)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")
        self.num_tokens = num_tokens

    def forward(self, vfeats, tokens, loss_mask):
        z_vis = self.proj(self.encoder(vfeats))
        m = z_vis.size(1)
        tok_embeds = self.gpt2.transformer.wte(tokens)
        combined = torch.cat([z_vis, tok_embeds], dim=1)
        hidden = self.gpt2.transformer(inputs_embeds=combined).last_hidden_state[:, m:, :]
        shift_logits = self.gpt2.lm_head(hidden[:, :-1, :]).float()
        shift_targets = tokens[:, 1:].clone()
        shift_targets[~loss_mask[:, 1:]] = -100
        return F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_targets.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate_batch(self, vfeats, prompt_ids_tensor, max_new_tokens=45):
        bs = vfeats.size(0)
        z_vis = self.proj(self.encoder(vfeats))
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=vfeats.device)
        return self.gpt2.generate(
            inputs_embeds=combined, attention_mask=attn_mask, max_new_tokens=max_new_tokens,
            do_sample=False, num_beams=1, use_cache=True, eos_token_id=EOT_TOKEN_ID, pad_token_id=EOT_TOKEN_ID,
        )

print("[ARCH] Da khoi tao kien truc DeLTA-Lab chuan goc (Video2Classification, Video2CaptionGPT, Video2Spot).")
""")

    # ==========================================================================
    # CELL 7: EVALUATORS (NMS, a_mAP, NLGEVAL, 2-GPU INFERENCE)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: EVALUATORS (ACTIONNESS GREEDY NMS, a_mAP, NLGEVAL, DUAL-GPU INFER)
# ==============================================================================
from SoccerNet.Evaluation.ActionSpotting import average_mAP
from SoccerNet.Evaluation.DenseVideoCaptioning import evaluate as evaluate_dvc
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

def batched_gpt_sample_2gpu(net, caption_dataset, max_new_tokens=45, batch_size=64):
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
            w_net = Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M).to(dev)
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

def actionness_greedy_nms(probs_16, window_frames, thresh):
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
        tmp[max(0, max_idx - half_w) : min(n_f, max_idx + half_w)] = -1.0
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

def infer_spotting_probs_games(net, games_ds, clip_len=CFG.W_FRAMES):
    net.eval()
    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    total_games = len(games_ds)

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
        local_res = []
        for idx in indices:
            g, h1, h2, _ = games_ds[idx]
            local_res.append((idx, g, _infer_half_clip(w_net, h1, dev), _infer_half_clip(w_net, h2, dev)))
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

def evaluate_spotting_from_probs(game_probs_list, games_ds, window_sec=30, thresh=0.5, save_dir=None, compute_amap=True):
    fps = CFG.FPS_E2E
    w_frames = time_to_frame_idx(window_sec, fps=fps)
    pred_times_by_gh, gt_times_by_gh = {}, {}
    targets_np, detections_np, closests_np = [], [], []
    vector_size = int(math.ceil(90 * 60 * fps))

    for g, p1, p2 in game_probs_list:
        gt_anns = games_ds.gt_by_game[g]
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
            lbl_vecs[a["half_idx"]][fi, a["cls_idx"]] = -1.0 if a["visibility"] == "not shown" else 1.0

        for h_idx, p_arr in [(0, p1), (1, p2)]:
            spots = actionness_greedy_nms(p_arr, window_frames=w_frames, thresh=thresh)
            p_times = []
            for f_idx, conf, cls_0_14 in spots:
                t_sec = f_idx / fps
                p_times.append(t_sec)
                fi_v = min(max(0, f_idx), vector_size - 1)
                pred_vecs[h_idx][fi_v, cls_0_14] = conf
                sec_total = int(round(t_sec))
                minute, sec = sec_total // 60, sec_total % 60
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
        "W_nms": window_sec, "thresh": float(thresh),
        "F1_30s": m30["f1"], "Prec_30s": m30["precision"], "Rec_30s": m30["recall"], "F1_5s": m5["f1"],
        "spots_per_game": m30["n_pred"] / max(1, len(game_probs_list)), "total_spots": m30["n_pred"],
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

print("[EVAL] San sang Evaluators (NMS, a_mAP, NLGEval, Dual-GPU Inference).")
""")

    # ==========================================================================
    # CELL 8: STAGE 1 (CLASSIFYING) & STAGE 2 (CAPTIONING) + EARLY STOPPING
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: STAGE 1 (CLASSIFYING) & STAGE 2 (CAPTIONING) + EARLY STOPPING TRÊN VALID
# ==============================================================================
b0_tmp = CFG.WORK_TMP
os.makedirs(b0_tmp, exist_ok=True)

# --- STAGE 1: CLASSIFYING (max 30 epochs, patience=5 theo Val Loss) ---
cls_hf = f"{CFG.HF_ROOT}/classifying"
cls_best_local = os.path.join(b0_tmp, "cls_best.pth.tar")
cls_completed = False
if CLOUD.exists(f"{cls_hf}/history.json") and CLOUD.exists(f"{cls_hf}/best.pth.tar"):
    old_h = CLOUD.download_json(f"{cls_hf}/history.json", tmp_dir=b0_tmp)
    if isinstance(old_h, dict) and old_h.get("completed", False):
        cls_completed = True

if should_run("CLS"):
    if cls_completed:
        dl_p = CLOUD.download_file(f"{cls_hf}/best.pth.tar", local_dir=b0_tmp)
        shutil.copy2(dl_p, cls_best_local)
        print(f"[STAGE 1 SKIP] Classifying da hoan tat tren HF -> {cls_best_local}")
    else:
        ds_cls_tr = E2ESpotClassificationDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        ds_cls_va = E2ESpotClassificationDataset(VALID_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        dl_cls_tr = DataLoader(ds_cls_tr, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        dl_cls_va = DataLoader(ds_cls_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

        cls_net = Video2Classification(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M)
        cls_wrap = wrap_train_model(cls_net, nn.CrossEntropyLoss())
        opt = torch.optim.AdamW(unwrap_net(cls_wrap).parameters(), lr=CFG.LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.CLS_MAX_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        best_vloss, no_imp, cls_hist, start_ep = 9e9, 0, [], 1

        if CLOUD.exists(f"{cls_hf}/last.pth.tar"):
            dl_cl = CLOUD.download_file(f"{cls_hf}/last.pth.tar", local_dir=b0_tmp)
            old_ch = CLOUD.download_json(f"{cls_hf}/history.json", tmp_dir=b0_tmp)
            if dl_cl and os.path.exists(dl_cl):
                ck_c = torch.load(dl_cl, map_location="cpu")
                unwrap_net(cls_wrap).load_state_dict(ck_c["state_dict"])
                start_ep = int(ck_c.get("epoch", 0)) + 1
                best_vloss = float(ck_c.get("best_vloss", 9e9))
                no_imp = int(ck_c.get("no_imp", 0))
                if isinstance(old_ch, dict):
                    cls_hist = [r for r in old_ch.get("epochs", []) if r["epoch"] < start_ep]
                for _ in range(start_ep - 1):
                    sched.step()
                print(f"[RESUME Classifying] Ep {start_ep}/{CFG.CLS_MAX_EPOCHS} (best_vloss={best_vloss:.4f}, no_imp={no_imp})")

        for ep in range(start_ep, CFG.CLS_MAX_EPOCHS + 1):
            t0 = time.time()
            cls_wrap.train()
            tr_l = 0.0
            for x, y in clean_tqdm(dl_cls_tr, desc=f"B0-Cls Ep {ep:02d}/{CFG.CLS_MAX_EPOCHS}"):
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
                no_imp = 0
            else:
                no_imp += 1
            done = (ep == CFG.CLS_MAX_EPOCHS) or (no_imp >= CFG.CLS_PATIENCE)
            print(f"Epoch [{ep:02d}/{CFG.CLS_MAX_EPOCHS:02d}] | B0_Classifying | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | ValAcc: {acc:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")
            cls_hist.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "val_acc": acc})
            last_p = os.path.join(b0_tmp, "cls_last.pth.tar")
            torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_c.state_dict().items()}, "best_vloss": best_vloss, "no_imp": no_imp}, last_p)
            CLOUD.upload_file(last_p, f"{cls_hf}/last.pth.tar")
            CLOUD.upload_json({"completed": done, "best_val_loss": best_vloss, "epochs": cls_hist}, f"{cls_hf}/history.json", tmp_dir=b0_tmp)
            if is_b:
                shutil.copy2(last_p, cls_best_local)
                CLOUD.copy_files(f"{cls_hf}/last.pth.tar", [f"{cls_hf}/best.pth.tar"], fallback_local_files=[cls_best_local])
            if no_imp >= CFG.CLS_PATIENCE:
                print(f"[EARLY STOP Classifying] Dung tai Ep {ep} (best_vloss={best_vloss:.4f})")
                break
        del cls_wrap, cls_net, opt, ds_cls_tr, ds_cls_va
        free_gpu()

# --- STAGE 2: CAPTIONING (max 40 epochs, patience=6 theo Val Oracle, cham Test 1 lan) ---
cap_hf = f"{CFG.HF_ROOT}/captioning"
cap_best_local = os.path.join(b0_tmp, "cap_best.pth.tar")
b0_oracle_scores = None
cap_completed = False
if CLOUD.exists(f"{cap_hf}/history.json") and CLOUD.exists(f"{cap_hf}/best.pth.tar") and CLOUD.exists(f"{cap_hf}/oracle_summary.json"):
    old_h = CLOUD.download_json(f"{cap_hf}/history.json", tmp_dir=b0_tmp)
    if isinstance(old_h, dict) and old_h.get("completed", False):
        cap_completed = True

if should_run("CAP"):
    if cap_completed:
        dl_p = CLOUD.download_file(f"{cap_hf}/best.pth.tar", local_dir=b0_tmp)
        shutil.copy2(dl_p, cap_best_local)
        b0_oracle_scores = CLOUD.download_json(f"{cap_hf}/oracle_summary.json", tmp_dir=b0_tmp)
        print(f"[STAGE 2 SKIP] Captioning da hoan tat tren HF -> Test Oracle CIDEr={b0_oracle_scores.get('CIDEr', 0):.4f}")
    else:
        ds_cap_tr = E2ESpotCaptionDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        ds_cap_va = E2ESpotCaptionDataset(VALID_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        ds_cap_te = E2ESpotCaptionDataset(TEST_GAMES,  CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        dl_cap_tr = DataLoader(ds_cap_tr, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=True)
        dl_cap_va = DataLoader(ds_cap_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt)

        cap_net = Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M)
        if os.path.exists(cls_best_local):
            cls_sd = torch.load(cls_best_local, map_location="cpu")["state_dict"]
            cap_net.load_state_dict({k: v for k, v in cls_sd.items() if k.startswith("encoder.")}, strict=False)
            print("[B0 Captioning] Da nap pretrained encoder tu Stage 1 Classifying.")
        cap_wrap = wrap_train_model(cap_net, None)
        opt = torch.optim.AdamW(unwrap_net(cap_wrap).parameters(), lr=CFG.LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.CAP_MAX_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        cap_hist, best_val_loss, no_imp, start_ep = [], 9e9, 0, 1
        raw_cap = unwrap_net(cap_wrap)

        if CLOUD.exists(f"{cap_hf}/last.pth.tar"):
            dl_cl = CLOUD.download_file(f"{cap_hf}/last.pth.tar", local_dir=b0_tmp)
            old_ch = CLOUD.download_json(f"{cap_hf}/history.json", tmp_dir=b0_tmp)
            if dl_cl and os.path.exists(dl_cl):
                ck_c = torch.load(dl_cl, map_location="cpu")
                unwrap_net(cap_wrap).load_state_dict(ck_c["state_dict"])
                start_ep = int(ck_c.get("epoch", 0)) + 1
                best_val_loss = float(ck_c.get("best_val_loss", 9e9))
                no_imp = int(ck_c.get("no_imp", 0))
                if isinstance(old_ch, dict):
                    cap_hist = [r for r in old_ch.get("epochs", []) if r["epoch"] < start_ep]
                for _ in range(start_ep - 1):
                    sched.step()
                print(f"[RESUME Captioning] Ep {start_ep}/{CFG.CAP_MAX_EPOCHS} (best_val_loss={best_val_loss:.4f}, no_imp={no_imp})")

        for ep in range(start_ep, CFG.CAP_MAX_EPOCHS + 1):
            t0 = time.time()
            cap_wrap.train()
            tr_l = 0.0
            for vfeats, tokens, lmask, _, _ in clean_tqdm(dl_cap_tr, desc=f"B0-Cap Ep {ep:02d}/{CFG.CAP_MAX_EPOCHS}"):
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

            cap_wrap.eval()
            va_l = 0.0
            with torch.no_grad():
                for vfeats, tokens, lmask, _, _ in dl_cap_va:
                    vfeats, tokens, lmask = vfeats.to(DEVICE), tokens.to(DEVICE), lmask.to(DEVICE)
                    va_l += float(cap_wrap(vfeats, tokens, lmask).mean().item())
            avg_va = va_l / max(1, len(dl_cap_va))

            raw_cap = unwrap_net(cap_wrap)
            is_b = avg_va < best_val_loss
            if is_b:
                best_val_loss = avg_va
                no_imp = 0
            else:
                no_imp += 1
            done = (ep == CFG.CAP_MAX_EPOCHS) or (no_imp >= CFG.CAP_PATIENCE)
            print(f"Epoch [{ep:02d}/{CFG.CAP_MAX_EPOCHS:02d}] | B0_Captioning | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")

            cap_hist.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va})
            last_p = os.path.join(b0_tmp, "cap_last.pth.tar")
            torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_cap.state_dict().items()}, "best_val_loss": best_val_loss, "no_imp": no_imp}, last_p)
            CLOUD.upload_file(last_p, f"{cap_hf}/last.pth.tar")
            CLOUD.upload_json({"completed": done, "best_val_loss": best_val_loss, "epochs": cap_hist}, f"{cap_hf}/history.json", tmp_dir=b0_tmp)
            if is_b:
                shutil.copy2(last_p, cap_best_local)
                CLOUD.copy_files(f"{cap_hf}/last.pth.tar", [f"{cap_hf}/best.pth.tar"], fallback_local_files=[cap_best_local])
            if done and ep < CFG.CAP_MAX_EPOCHS:
                print(f"[EARLY STOP Captioning] Dung tai Ep {ep} (best_val_loss={best_val_loss:.4f})")
                break

        # Chấm 1 lần trên tập Test (98 trận) với best checkpoint
        if os.path.exists(cap_best_local):
            raw_cap.load_state_dict(torch.load(cap_best_local, map_location="cpu")["state_dict"])
        refs_te, hyps_te = batched_gpt_sample_2gpu(raw_cap, ds_cap_te, batch_size=64)
        b0_oracle_scores = evaluate_oracle_captioning(refs_te, hyps_te)
        CLOUD.upload_json(b0_oracle_scores, f"{cap_hf}/oracle_summary.json", tmp_dir=b0_tmp)
        print(f"[B0 Test Oracle GT] CIDEr={b0_oracle_scores['CIDEr']:.4f} | METEOR={b0_oracle_scores['METEOR']:.4f} | B4={b0_oracle_scores['Bleu_4']:.4f} | Dist2={b0_oracle_scores['Distinct_2']:.4f}")
        del cap_wrap, cap_net, opt, ds_cap_tr, ds_cap_va, ds_cap_te
        free_gpu()
""")

    # ==========================================================================
    # CELL 9: STAGE 3 (SPOTTING) + EARLY STOPPING + NMS THRESHOLD SWEEP ON VALID
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: STAGE 3 (SPOTTING) + EARLY STOPPING & QUÉT NGƯỠNG NMS TRÊN VALID
# ==============================================================================
spot_hf = f"{CFG.HF_ROOT}/spotting"
spot_best_local = os.path.join(b0_tmp, "spot_best.pth.tar")
b0_spot_dir = os.path.join(b0_tmp, "spot_preds_test")
b0_spot_eval = None
nms_sweep_res = None

spot_completed = False
if CLOUD.exists(f"{spot_hf}/history.json") and CLOUD.exists(f"{spot_hf}/best.pth.tar") and CLOUD.exists(f"{spot_hf}/a0_summary.json"):
    old_h = CLOUD.download_json(f"{spot_hf}/history.json", tmp_dir=b0_tmp)
    if isinstance(old_h, dict) and old_h.get("completed", False):
        spot_completed = True

if should_run("SPOT"):
    if spot_completed:
        dl_p = CLOUD.download_file(f"{spot_hf}/best.pth.tar", local_dir=b0_tmp)
        shutil.copy2(dl_p, spot_best_local)
        b0_spot_eval = CLOUD.download_json(f"{spot_hf}/a0_summary.json", tmp_dir=b0_tmp)
        nms_sweep_res = CLOUD.download_json(f"{spot_hf}/nms_val_sweep.json", tmp_dir=b0_tmp)
        print(f"[STAGE 3 SKIP] Spotting da hoan tat tren HF -> Test a_mAP={b0_spot_eval['a_mAP']:.4f} | th*={b0_spot_eval['thresh']:.2f}")
    else:
        ds_sp_tr = E2ESpotSpottingClipDataset(TRAIN_GAMES, CFG.LABELS_DIR, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
        dl_sp_tr = DataLoader(ds_sp_tr, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        spot_net = Video2Spot(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M)
        if os.path.exists(cls_best_local):
            cls_sd = torch.load(cls_best_local, map_location="cpu")["state_dict"]
            spot_net.load_state_dict({k: v for k, v in cls_sd.items() if k.startswith("encoder.")}, strict=False)
            print("[B0 Spotting] Da nap pretrained encoder tu Stage 1 Classifying.")

        spot_wrap = wrap_train_model(spot_net, nn.CrossEntropyLoss())
        opt = torch.optim.AdamW(unwrap_net(spot_wrap).parameters(), lr=CFG.LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.SPOT_MAX_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        spot_hist, best_val_amap, no_imp, start_ep = [], -1.0, 0, 1

        if CLOUD.exists(f"{spot_hf}/last.pth.tar"):
            dl_sl = CLOUD.download_file(f"{spot_hf}/last.pth.tar", local_dir=b0_tmp)
            old_sh = CLOUD.download_json(f"{spot_hf}/history.json", tmp_dir=b0_tmp)
            if dl_sl and os.path.exists(dl_sl):
                ck_s = torch.load(dl_sl, map_location="cpu")
                unwrap_net(spot_wrap).load_state_dict(ck_s["state_dict"])
                start_ep = int(ck_s.get("epoch", 0)) + 1
                best_val_amap = float(ck_s.get("best_val_amap", -1.0))
                no_imp = int(ck_s.get("no_imp", 0))
                if isinstance(old_sh, dict):
                    spot_hist = [r for r in old_sh.get("epochs", []) if r["epoch"] < start_ep]
                for _ in range(start_ep - 1):
                    sched.step()
                print(f"[RESUME Spotting] Ep {start_ep}/{CFG.SPOT_MAX_EPOCHS} (best_val_amap={best_val_amap:.4f}, no_imp={no_imp})")

        for ep in range(start_ep, CFG.SPOT_MAX_EPOCHS + 1):
            t0 = time.time()
            spot_wrap.train()
            tr_l = 0.0
            for x, y in clean_tqdm(dl_sp_tr, desc=f"B0-Spot Ep {ep:02d}/{CFG.SPOT_MAX_EPOCHS}"):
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
            val_probs = infer_spotting_probs_games(raw_sp, VAL_SPOT_DS, clip_len=CFG.W_FRAMES)
            val_res = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.NMS_WINDOW_SEC, thresh=0.50, save_dir=None, compute_amap=True)
            del val_probs

            is_b = val_res["a_mAP"] > best_val_amap
            if is_b:
                best_val_amap = val_res["a_mAP"]
                no_imp = 0
            else:
                no_imp += 1
            done = (ep == CFG.SPOT_MAX_EPOCHS) or (no_imp >= CFG.SPOT_PATIENCE)
            print(
                f"Epoch [{ep:02d}/{CFG.SPOT_MAX_EPOCHS:02d}] | B0_Spotting | Loss: {avg_tr:.4f} | "
                f"Val a_mAP: {val_res['a_mAP']:.4f} | Val F1@30s: {val_res['F1_30s']:.4f} | "
                f"Spots/G: {val_res['spots_per_game']:.1f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}"
            )
            spot_hist.append({"epoch": ep, "train_loss": avg_tr, **{f"val_{k}": v for k, v in val_res.items()}})
            last_p = os.path.join(b0_tmp, "spot_last.pth.tar")
            torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_sp.state_dict().items()}, "best_val_amap": best_val_amap, "no_imp": no_imp}, last_p)
            CLOUD.upload_file(last_p, f"{spot_hf}/last.pth.tar")
            CLOUD.upload_json({"completed": done, "best_val_amap": best_val_amap, "epochs": spot_hist}, f"{spot_hf}/history.json", tmp_dir=b0_tmp)
            if is_b:
                shutil.copy2(last_p, spot_best_local)
                CLOUD.copy_files(f"{spot_hf}/last.pth.tar", [f"{spot_hf}/best.pth.tar"], fallback_local_files=[spot_best_local])
            if done and ep < CFG.SPOT_MAX_EPOCHS:
                print(f"[EARLY STOP Spotting] Dung tai Ep {ep} (best_val_amap={best_val_amap:.4f})")
                break

        del spot_wrap, spot_net, opt, ds_sp_tr
        free_gpu()

        # Quét 4 ngưỡng NMS quanh 0.5 trên tập Valid (92 trận) để chọn thresh*
        sp_net = Video2Spot(CFG.NUM_CLASSES_CAPTION, CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M).to(DEVICE)
        sp_net.load_state_dict(torch.load(spot_best_local, map_location=DEVICE)["state_dict"])
        val_probs = infer_spotting_probs_games(sp_net, VAL_SPOT_DS, clip_len=CFG.W_FRAMES)
        val_sweep = []
        for th in CFG.NMS_VAL_THRESHOLDS:
            r_v = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.NMS_WINDOW_SEC, thresh=th, save_dir=None, compute_amap=False)
            val_sweep.append(r_v)
            print(f"[NMS VALID] th={th:.2f} | F1@30s={r_v['F1_30s']:.4f} | Prec={r_v['Prec_30s']:.4f} | Rec={r_v['Rec_30s']:.4f} | Spots/G={r_v['spots_per_game']:.1f}")
        del val_probs

        best_nms_row = max(val_sweep, key=lambda r: (round(r["F1_30s"], 6), -abs(r["spots_per_game"] - 80.0)))
        best_th = float(best_nms_row["thresh"])
        nms_sweep_res = {"candidates": val_sweep, "best_thresh": best_th, "best_val": best_nms_row}
        CLOUD.upload_json(nms_sweep_res, f"{spot_hf}/nms_val_sweep.json", tmp_dir=b0_tmp)
        print(f"[NMS CHOSEN ON VALID] th*={best_th:.2f} (Val F1@30s={best_nms_row['F1_30s']:.4f}, Spots/G={best_nms_row['spots_per_game']:.1f})")

        # Chấm 1 lần trên Test (98 trận) tại th* và xuất results_spotting_test.zip
        test_probs = infer_spotting_probs_games(sp_net, TEST_SPOT_DS, clip_len=CFG.W_FRAMES)
        b0_spot_eval = evaluate_spotting_from_probs(test_probs, TEST_SPOT_DS, window_sec=CFG.NMS_WINDOW_SEC, thresh=best_th, save_dir=b0_spot_dir, compute_amap=True)
        spot_zip = zip_prediction_dir(b0_spot_dir, os.path.join(b0_tmp, "results_spotting_test.zip"), "results_spotting.json")
        CLOUD.upload_file(spot_zip, f"{CFG.HF_ROOT}/results_spotting_test.zip")
        CLOUD.upload_json(b0_spot_eval, f"{spot_hf}/a0_summary.json", tmp_dir=b0_tmp)
        print(f"[B0 Test Spotting] th*={best_th:.2f} | a_mAP={b0_spot_eval['a_mAP']:.4f} | F1@30s={b0_spot_eval['F1_30s']:.4f} | Spots/G={b0_spot_eval['spots_per_game']:.1f}")
        del sp_net, test_probs
        free_gpu()
""")

    # ==========================================================================
    # CELL 10: END-TO-END DVC EVALUATION ON TEST (98 GAMES) & ZERO-DISK CHECK
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 10: END-TO-END DVC TRÊN 98 TRẬN TEST (SODA_c) & KIỂM TRA ZERO-DISK
# ==============================================================================
if should_run("DVC"):
    if not os.path.exists(b0_spot_dir) and CLOUD.exists(f"{CFG.HF_ROOT}/results_spotting_test.zip"):
        sp_zip_dl = CLOUD.download_file(f"{CFG.HF_ROOT}/results_spotting_test.zip", local_dir=b0_tmp)
        with zipfile.ZipFile(sp_zip_dl, "r") as zf:
            zf.extractall(b0_spot_dir)
    if not os.path.exists(cap_best_local) and CLOUD.exists(f"{CFG.HF_ROOT}/captioning/best.pth.tar"):
        dl_c = CLOUD.download_file(f"{CFG.HF_ROOT}/captioning/best.pth.tar", local_dir=b0_tmp)
        shutil.copy2(dl_c, cap_best_local)

    if b0_spot_eval is None and CLOUD.exists(f"{CFG.HF_ROOT}/spotting/a0_summary.json"):
        b0_spot_eval = CLOUD.download_json(f"{CFG.HF_ROOT}/spotting/a0_summary.json", tmp_dir=b0_tmp)
    if nms_sweep_res is None and CLOUD.exists(f"{CFG.HF_ROOT}/spotting/nms_val_sweep.json"):
        nms_sweep_res = CLOUD.download_json(f"{CFG.HF_ROOT}/spotting/nms_val_sweep.json", tmp_dir=b0_tmp)
    if b0_oracle_scores is None and CLOUD.exists(f"{CFG.HF_ROOT}/captioning/oracle_summary.json"):
        b0_oracle_scores = CLOUD.download_json(f"{CFG.HF_ROOT}/captioning/oracle_summary.json", tmp_dir=b0_tmp)

    ds_pred_b0 = E2ESpotPredictionCaptionDataset(TEST_GAMES, b0_spot_dir, FEAT_POOL, window_sec=CFG.W_SEC, fps=CFG.FPS_E2E)
    cap_net = Video2CaptionGPT(CFG.FEATURE_DIM, CFG.D_MODEL, CFG.M).to(DEVICE)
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
    CLOUD.upload_file(dvc_zip, f"{CFG.HF_ROOT}/results_dense_captioning_test.zip")

    res_dvc_b0 = evaluate_dvc(
        SoccerNet_path=CFG.LABELS_DIR, Predictions_path=dvc_zip, split=["test"],
        version=2, prediction_file="results_dense_captioning.json", window_size=30, include_SODA=True,
    )
    dvc_div = compute_diversity_metrics(all_dvc_hyps)
    B0_RESULTS = {
        "spotting": b0_spot_eval or {},
        "nms_val_sweep": nms_sweep_res or {},
        "oracle_gt": b0_oracle_scores or {},
        "dvc": {**{k: (float(v) if v is not None else None) for k, v in res_dvc_b0.items()}, **dvc_div},
    }
    CLOUD.upload_json(B0_RESULTS, f"{CFG.HF_ROOT}/b0_full_evaluation_results.json", tmp_dir=b0_tmp)
    print(
        f"[B0_full DONE] A0 a_mAP={B0_RESULTS['spotting'].get('a_mAP', 0):.4f} (th*={B0_RESULTS['spotting'].get('thresh', 0):.2f}) | "
        f"Oracle CIDEr={B0_RESULTS['oracle_gt'].get('CIDEr', 0):.4f} | "
        f"DVC SODA_c={B0_RESULTS['dvc'].get('SODA_c')} | CIDEr@30={B0_RESULTS['dvc'].get('CIDEr', 0):.4f} | "
        f"METEOR@30={B0_RESULTS['dvc'].get('METEOR', 0):.4f} | Dist2={B0_RESULTS['dvc'].get('Distinct_2', 0):.4f}"
    )
    del cap_net, ds_pred_b0
    free_gpu()

shutil.rmtree(b0_tmp, ignore_errors=True)
if os.path.exists("/kaggle/working"):
    regular_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk("/kaggle/working", followlinks=False)
        for fn in fns
        if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"[ZERO-DISK CHECK] /kaggle/working/ regular file bytes = {regular_bytes} Bytes ({regular_bytes / (1024**2):.2f} MB)")
    print("[SHUTDOWN] Da hoan tat toan bo pipeline. Dang ngat kernel Kaggle de tiet kiem GPU quota...")
    sys.stdout.flush()
    time.sleep(2)
    try:
        import IPython
        app = IPython.Application.instance()
        if hasattr(app, "kernel") and app.kernel is not None:
            app.kernel.do_shutdown(restart=False)
        else:
            os._exit(0)
    except Exception:
        os._exit(0)
""")

    for c in cells:
        if c["cell_type"] == "code":
            ast.parse(c["source"][0])

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "notebooks", "02_model_experiments", "00_baseline_b0_deltalab_on_e2espot.ipynb"))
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
    print(f"Generated B0 Standalone NB -> {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_b0_notebook()
