import ast
import json
import os


def make_cell(cell_type, source):
    lines = source.strip("\n").splitlines(keepends=True)
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook():
    cells = []
    ast_errors = []

    def add_md(src):
        cells.append(make_cell("markdown", src))

    def add_code(src):
        code_str = src.strip("\n")
        try:
            ast.parse(code_str)
        except SyntaxError as e:
            ast_errors.append((len(cells), str(e)))
        cells.append(make_cell("code", code_str))

    # ==========================================================================
    # CELL 0: MANIFESTO
    # ==========================================================================
    add_md(r"""# 🚀 FINAL FULL TRAINING (50 EPOCHS) & END-TO-END DVC + LATENCY BENCHMARK
## E2E-Spot (`736d @ 25/12 FPS`) — `A3_k9` Spotting + `V2 + Q-Former (M=16, P3) + GPT-2` Captioning

> **Phạm vi thực thi chính thức (sau khi chốt kiến trúc từ NB09 & NB10):**
> 1. **Nhánh A (`Final_A_A3k9`):** `LocalConv1D(k=9)` + `WeightedSequenceCELoss(fg=10.0)` + `R1 (±0.48s)`, train tối đa **`50` epochs**, **Early Stopping `patience = 15`** theo `Val a_mAP`, Warmup `2` epochs + **`ReduceLROnPlateau(mode="max", factor=0.5, patience=4)`**. Sau khi dừng mới quét lưới NMS trên `Valid` (`92` trận) và chấm **1 lần** trên `Test` (`98` trận).
> 2. **Nhánh B Stage 1 (`Final_B_Stage1_P3`):** `VisualAdapterV2 + QFormer(T=30s, M=16)` tiền huấn luyện bằng `15-class CE + Contrastive ITC (all-MiniLM-L6-v2)`, tối đa **`20` epochs**, `patience = 6`, Warmup `1` epoch + **`ReduceLROnPlateau(mode="min", factor=0.5, patience=3)`**.
> 3. **Nhánh B Stage 2 (`Final_B_C1` & `Final_B_C2`):** Train tối đa **`50` epochs**, **Early Stopping `patience = 10`** theo `Val Loss`, Differential LR (`lr_vis = 5e-5`, `lr_gpt = 2.5e-5`, `label_smoothing = 0.0`), Warmup `1` epoch + **`ReduceLROnPlateau(mode="min", factor=0.5, patience=4)`**. Huấn luyện cả **Prompt `C1` (`":"`)** và **Event Prompt `C2` (`"[<label>]:"` + `prompt_dropout=0.2`)**.
> 4. **End-to-End DVC & Đo độ trễ chi tiết (`98` trận Test):** Chạy tuần tự trên `cuda:0` với `torch.cuda.synchronize()` (bỏ `2` trận warmup đầu khỏi thống kê), báo cáo **`min`, `max`, `mean`, `median`, `p95`** cho từng tiểu chặng (`T_A`, `T_B`, `T_DVC_total`, `ms/caption`) và chấm `evaluate_dvc(..., include_SODA=True)` + `Distinct-1/2`.
> 5. **Chuẩn Kaggle Zero-Disk & GitHub Sync:** Toàn bộ dữ liệu/cache/ckpt đặt trong `/tmp/`, `/kaggle/working/ = 0.00 MB`, đồng bộ lên `Uyen211/SoccerNet-DeLTA-E2ESpot-Models` (Git `main` + GitHub Release `final-full-50ep`).""")

    # ==========================================================================
    # CELL 1: ENVIRONMENT, SECRETS, /tmp/ ROUTING, CLEAN LOGGER & GITHUB SYNC
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 1: MÔI TRƯỜNG, /tmp/ ZERO-DISK, MONKEY-PATCH & GITHUB SYNC MANAGER
# ==============================================================================
import os
import io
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
import threading
import contextlib
import subprocess
from collections import OrderedDict, Counter, defaultdict
from types import SimpleNamespace

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# 1. Điều hướng cache vào /tmp/ (> 73 GB) — Giữ /kaggle/working/ = 0 MB
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/nltk_data", "/tmp/SoccerNet", "/tmp/e2espot_features", "/tmp/final_full_runs"]:
    os.makedirs(d, exist_ok=True)

if os.path.exists("/kaggle/working"):
    symlink_path = "/kaggle/working/SoccerNet"
    if os.path.islink(symlink_path):
        os.unlink(symlink_path)
    elif os.path.exists(symlink_path):
        shutil.rmtree(symlink_path)
    os.symlink("/tmp/SoccerNet", symlink_path)

# 2. Cài đặt thư viện phụ thuộc còn thiếu
print("[INIT] Dang kiem tra va cai dat thu vien phu thuoc...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "SoccerNet", "tiktoken", "huggingface_hub>=0.25.0", "hf_transfer",
    "nltk", "rouge-score", "scikit-learn", "transformers", "sentence-transformers"
], check=True)
try:
    import nlgeval  # noqa: F401
except ImportError:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--no-deps",
        "git+https://github.com/Maluuba/nlg-eval.git@master"
    ], check=False)

# 3. Monkey-patch Python 3.13 & NLGEval Java SPICE (idempotent)
import multiprocessing.process
if not getattr(multiprocessing.process.BaseProcess.is_alive, "_safe_is_alive_patched", False):
    _orig_is_alive = multiprocessing.process.BaseProcess.is_alive
    def _safe_is_alive(self):
        try:
            return _orig_is_alive(self)
        except AssertionError:
            return False
    _safe_is_alive._safe_is_alive_patched = True
    multiprocessing.process.BaseProcess.is_alive = _safe_is_alive

try:
    import nlgeval
    if not getattr(nlgeval.NLGEval.__init__, "_spice_patched", False):
        _orig_nlgeval_init = nlgeval.NLGEval.__init__
        def _patched_nlgeval_init(self, no_glove=True, no_skipthoughts=True, metrics_to_omit=None, **kwargs):
            if metrics_to_omit is None:
                metrics_to_omit = ["SPICE"]
            elif "SPICE" not in metrics_to_omit:
                metrics_to_omit = list(metrics_to_omit) + ["SPICE"]
            _orig_nlgeval_init(self, no_glove=no_glove, no_skipthoughts=no_skipthoughts, metrics_to_omit=metrics_to_omit, **kwargs)
        _patched_nlgeval_init._spice_patched = True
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

# 4. Clean Logger & TQDM ra sys.stdout (tránh đỏ log & tràn DOM)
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

for _noisy in ["httpx", "httpcore", "urllib3", "requests", "filelock", "huggingface_hub", "transformers", "sentence_transformers"]:
    _lg = logging.getLogger(_noisy)
    _lg.setLevel(logging.WARNING)
    _lg.propagate = False

from tqdm import tqdm
def clean_tqdm(iterable, desc="", total=None):
    return tqdm(iterable, desc=desc, total=total, file=sys.stdout, mininterval=1.0, leave=False, dynamic_ncols=True)

# 5. Secrets & CloudSyncManager (GitHub Repo + Releases)
import requests
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
disable_progress_bars()

def _read_secret(name):
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        _sec = UserSecretsClient().get_secret(name)
        if _sec:
            return str(_sec).strip()
    except Exception:
        pass
    try:
        from google.colab import userdata
        _sec = userdata.get(name)
        if _sec:
            return str(_sec).strip()
    except Exception:
        pass
    return ""

HF_TOKEN = _read_secret("HF_TOKEN") or None
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

GITHUB_TOKEN = _read_secret("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    raise RuntimeError("[LOI XAC THUC] Thieu GITHUB_TOKEN trong Kaggle/Colab Secrets hoac Env!")
os.environ["GITHUB_TOKEN"] = GITHUB_TOKEN

class CloudSyncManager:
    HEAVY_EXTS = (".pth.tar", ".pt", ".pth", ".ckpt", ".zip", ".tar.gz", ".bin", ".safetensors", ".onnx")
    MAX_GIT_BYTES = 45 * 1024 * 1024
    RELEASE_GROUPS = [
        ("final_full_50ep/", "final-full-50ep", "Final Full 50-Epoch Models & DVC"),
        ("step0_b0_full/", "step0-b0-full", "Step 0: B0_full Baseline"),
        ("step1_branch_a_spotting/", "step1-branch-a", "Step 1: Branch A Spotting"),
        ("step2_branch_b_captioning/stage1_cache/", "step2-branch-b-stage1", "Step 2: Branch B Stage 1"),
        ("step2_branch_b_captioning/", "step2-branch-b", "Step 2: Branch B Captioning"),
        ("step3_cross_dvc_3x3/", "step3-cross-dvc", "Step 3: Cross DVC 3x3"),
    ]

    def __init__(self, repo_id="Uyen211/SoccerNet-DeLTA-E2ESpot-Models", token="", local_repo_dir="/tmp/gh_repo_sync"):
        self.repo_id = repo_id
        self.token = token
        self.local_repo_dir = local_repo_dir
        self.remote_url = f"https://x-access-token:{token}@github.com/{repo_id}.git"
        self.api_headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        self.repo_files = set()
        self.releases_by_tag = {}
        self.release_assets_by_tag = {}
        self._init_git_repo()
        self.refresh()
        total_assets = sum(len(v) for v in self.release_assets_by_tag.values())
        print(f"[GH REPO] Ket noi thanh cong: {self.repo_id} (Git files={len(self.repo_files)} | Releases={len(self.releases_by_tag)} | Assets={total_assets})")

    def _run_git(self, cmd, check=True):
        res = subprocess.run(cmd, cwd=self.local_repo_dir, text=True, capture_output=True)
        if check and res.returncode != 0:
            raise RuntimeError(f"Git error ({' '.join(cmd)}): {res.stderr.strip() or res.stdout.strip()}")
        return res

    def _init_git_repo(self):
        if os.path.exists(os.path.join(self.local_repo_dir, ".git")):
            self._run_git(["git", "remote", "set-url", "origin", self.remote_url], check=False)
        else:
            if os.path.exists(self.local_repo_dir):
                shutil.rmtree(self.local_repo_dir, ignore_errors=True)
            res = subprocess.run(["git", "clone", "--depth", "1", self.remote_url, self.local_repo_dir], text=True, capture_output=True)
            if res.returncode != 0:
                os.makedirs(self.local_repo_dir, exist_ok=True)
                self._run_git(["git", "init", "-b", "main"])
                self._run_git(["git", "remote", "add", "origin", self.remote_url])
        self._run_git(["git", "config", "user.name", "SoccerCommentator-Trainer"], check=False)
        self._run_git(["git", "config", "user.email", "trainer@soccercommentator.local"], check=False)
        self._run_git(["git", "checkout", "-B", "main"], check=False)

    @classmethod
    def resolve_release(cls, subpath):
        subpath = subpath.lstrip("/")
        for prefix, tag, title in cls.RELEASE_GROUPS:
            if subpath.startswith(prefix):
                return tag, title, subpath[len(prefix):].replace("/", "__")
        return "misc-checkpoints", "Misc Checkpoints", subpath.replace("/", "__")

    def _ensure_release(self, tag, title):
        if tag in self.releases_by_tag:
            return self.releases_by_tag[tag]
        r = requests.get(f"https://api.github.com/repos/{self.repo_id}/releases/tags/{tag}", headers=self.api_headers, timeout=30)
        if r.status_code == 200:
            rel = r.json()
        elif r.status_code == 404:
            r2 = requests.post(
                f"https://api.github.com/repos/{self.repo_id}/releases",
                headers=self.api_headers,
                json={"tag_name": tag, "name": title, "body": f"Automated checkpoints for {title}.", "draft": False, "prerelease": False},
                timeout=30,
            )
            r2.raise_for_status()
            rel = r2.json()
        else:
            r.raise_for_status()
        self.releases_by_tag[tag] = rel
        self.release_assets_by_tag.setdefault(tag, {})
        return rel

    def _is_release_asset(self, subpath, local_path=None):
        low = subpath.lower()
        if any(low.endswith(ext) for ext in self.HEAVY_EXTS):
            return True
        if local_path and os.path.exists(local_path) and os.path.getsize(local_path) >= self.MAX_GIT_BYTES:
            return True
        return False

    def refresh(self):
        self._run_git(["git", "pull", "--rebase", "origin", "main"], check=False)
        repo_files = set()
        for root, dirs, files in os.walk(self.local_repo_dir):
            dirs[:] = [d for d in dirs if d != ".git"]
            for fn in files:
                repo_files.add(os.path.relpath(os.path.join(root, fn), self.local_repo_dir).replace("\\", "/"))
        self.repo_files = repo_files

        releases_by_tag, assets_by_tag, page = {}, {}, 1
        while True:
            r = requests.get(f"https://api.github.com/repos/{self.repo_id}/releases?per_page=100&page={page}", headers=self.api_headers, timeout=30)
            if r.status_code != 200:
                break
            batch = r.json()
            if not batch:
                break
            for rel in batch:
                tag = rel["tag_name"]
                releases_by_tag[tag] = rel
                assets_by_tag[tag] = {a["name"]: a for a in rel.get("assets", [])}
            if len(batch) < 100:
                break
            page += 1
        self.releases_by_tag = releases_by_tag
        self.release_assets_by_tag = assets_by_tag
        return self.repo_files

    def exists(self, subpath):
        subpath = subpath.lstrip("/")
        tag, _, aname = self.resolve_release(subpath)
        if subpath in self.repo_files or aname in self.release_assets_by_tag.get(tag, {}):
            return True
        self.refresh()
        return (subpath in self.repo_files) or (aname in self.release_assets_by_tag.get(tag, {}))

    def upload_file(self, local_path, subpath, max_retries=3):
        subpath = subpath.lstrip("/")
        if not os.path.exists(local_path):
            return False
        for attempt in range(max_retries):
            try:
                if self._is_release_asset(subpath, local_path):
                    tag, title, aname = self.resolve_release(subpath)
                    rel = self._ensure_release(tag, title)
                    tag_assets = self.release_assets_by_tag.setdefault(tag, {})
                    if aname in tag_assets:
                        old_id = tag_assets[aname]["id"]
                        requests.delete(f"https://api.github.com/repos/{self.repo_id}/releases/assets/{old_id}", headers=self.api_headers, timeout=30)
                    upload_url = rel["upload_url"].split("{")[0]
                    up_headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream", "Accept": "application/vnd.github+json"}
                    with open(local_path, "rb") as f:
                        r = requests.post(f"{upload_url}?name={aname}", headers=up_headers, data=f, timeout=600)
                    r.raise_for_status()
                    tag_assets[aname] = r.json()
                    return True
                else:
                    dst_p = os.path.join(self.local_repo_dir, subpath)
                    os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                    shutil.copy2(local_path, dst_p)
                    self._run_git(["git", "add", subpath])
                    if self._run_git(["git", "status", "--porcelain"]).stdout.strip():
                        self._run_git(["git", "commit", "-m", f"Update {subpath}"])
                        if self._run_git(["git", "push", "-u", "origin", "main"], check=False).returncode != 0:
                            self._run_git(["git", "pull", "--rebase", "origin", "main"], check=False)
                            self._run_git(["git", "push", "-u", "origin", "main"])
                    self.repo_files.add(subpath)
                    return True
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f"[GH WARN] Upload that bai {subpath}: {e}")
        return False

    def download_file(self, subpath, local_dir="/tmp/gh_downloads"):
        subpath = subpath.lstrip("/")
        os.makedirs(local_dir, exist_ok=True)
        out_p = os.path.join(local_dir, subpath)
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tag, _, aname = self.resolve_release(subpath)
        if aname not in self.release_assets_by_tag.get(tag, {}) and subpath not in self.repo_files:
            self.refresh()
        try:
            tag_assets = self.release_assets_by_tag.get(tag, {})
            if aname in tag_assets:
                url = tag_assets[aname]["url"]
                dl_headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/octet-stream"}
                with requests.get(url, headers=dl_headers, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(out_p, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                return out_p
            repo_p = os.path.join(self.local_repo_dir, subpath)
            if os.path.exists(repo_p):
                shutil.copy2(repo_p, out_p)
                return out_p
        except Exception as e:
            print(f"[GH WARN] Download that bai {subpath}: {e}")
        return None

    def upload_json(self, obj, subpath, tmp_dir="/tmp/final_full_runs"):
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_p = os.path.join(tmp_dir, os.path.basename(subpath))
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        return self.upload_file(tmp_p, subpath)

    def download_json(self, subpath, tmp_dir="/tmp/gh_downloads"):
        p = self.download_file(subpath, local_dir=tmp_dir)
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

CLOUD = CloudSyncManager(repo_id="Uyen211/SoccerNet-DeLTA-E2ESpot-Models", token=GITHUB_TOKEN)
""")

    # ==========================================================================
    # CELL 2: DUAL GPU 2x TESLA T4, SEED & UNIFIED BALANCED LOSS DATA PARALLEL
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
    '''
    Tính loss ngay trên từng GPU (cuda:0, cuda:1) dưới AMP FP16, chỉ trả scalar [1] về GPU 0.
    - Nếu loss_fn != None: net(*inputs) -> logits -> loss_fn(logits, targets).
    - Nếu loss_fn == None: net(*inputs) trực tiếp trả scalar loss.
    '''
    def __init__(self, net, loss_fn=None):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn

    def forward(self, *inputs, targets=None):
        is_cuda = inputs[0].is_cuda
        with torch.amp.autocast("cuda", enabled=is_cuda, dtype=torch.float16):
            out = self.net(*inputs)
            if self.loss_fn is not None and targets is not None:
                loss = self.loss_fn(out, targets)
            else:
                loss = out
        return loss.unsqueeze(0)

def wrap_train_model(net, loss_fn=None):
    net = net.to(DEVICE)
    if loss_fn is not None:
        loss_fn = loss_fn.to(DEVICE)
    wrapped = BalancedLossDataParallel(net, loss_fn=loss_fn).to(DEVICE)
    if NUM_GPUS > 1:
        return nn.DataParallel(wrapped, device_ids=list(range(NUM_GPUS)))
    return wrapped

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
    # CELL 3: SINGLE SOURCE OF TRUTH CFG
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: CẤU HÌNH TOÀN CỤC CFG (50 EPOCHS, EARLY STOPPING=10, REDUCELRONPLATEAU)
# ==============================================================================
CFG = SimpleNamespace(
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    GH_OUTPUT_REPO="Uyen211/SoccerNet-DeLTA-E2ESpot-Models",
    GH_ROOT="final_full_50ep",

    LABELS_DIR="/tmp/SoccerNet",
    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/final_full_runs",

    # Đặc trưng E2E-Spot chuẩn
    FPS_E2E=25.0 / 12.0,   # 2.0833333333333335
    FEATURE_DIM=736,
    D_MODEL=768,
    TEXT_EMBED_DIM=384,    # all-MiniLM-L6-v2
    NUM_CLASSES_CAPTION=15,

    # Nhánh A: A3_k9 + L1_WCE(fg=10.0) + R1
    SPOT_MAX_EPOCHS=50,
    SPOT_PATIENCE=15,
    SPOT_LR=3e-4,
    SPOT_WD=1e-2,
    SPOT_WARMUP_EPOCHS=2,
    SPOT_LR_PATIENCE=4,
    SPOT_FG_WEIGHT=10.0,
    SPOT_RADIUS=1,
    SPOT_CHUNK_LEN=256,
    SPOT_CHUNK_STRIDE=192,
    SPOT_BATCH_SIZE=64,
    SPOT_EVAL_CHUNK=1024,
    SPOT_EVAL_OVERLAP=16,
    AMAP_NMS_THRESH=0.01,
    PROBE_NMS_WINDOW=30,
    NMS_WINDOWS_SEC=[15, 20, 30],
    NMS_THRESHOLDS=[round(0.05 + 0.05 * i, 2) for i in range(18)],  # 0.05 .. 0.90
    NMS_MODES=["actionness", "fg_actionness", "classwise"],

    # Nhánh B Stage 1: P3 (15-cls CE + ITC) trên V2 + Q-Former(T=30s, M=16)
    S1_EPOCHS=20,
    S1_PATIENCE=6,
    S1_BATCH_SIZE=64,
    S1_LR=1e-4,
    S1_WD=1e-2,
    S1_WARMUP_EPOCHS=1,
    S1_LR_PATIENCE=3,

    # Nhánh B Stage 2: G1 trên C1 & C2 (Differential LR + ReduceLROnPlateau)
    CAP_WINDOW_SEC=30,
    CAP_NUM_QUERIES=16,
    CAP_MAX_EPOCHS=50,
    CAP_PATIENCE=10,
    CAP_BATCH_SIZE=32,
    LR_VIS=5e-5,
    LR_GPT=2.5e-5,
    CAP_WD=0.01,
    CAP_LABEL_SMOOTHING=0.0,
    CAP_WARMUP_EPOCHS=1,
    CAP_LR_PATIENCE=4,
    C2_PROMPT_DROPOUT=0.2,

    # Chung cho ReduceLROnPlateau
    LR_FACTOR=0.5,
    MIN_LR=1e-6,

    # Suy luận & Đo độ trễ DVC
    SAMPLE_BATCH_PER_GPU=64,
    BEAM_BATCH_PER_GPU=24,
    MAX_NEW_TOKENS=100,
    LATENCY_WARMUP_GAMES=2,
    FALLBACK_CAPTION="[PLAYER] controls the ball.",

    # Tùy chọn lọc chạy từng phần ("A", "S1", "B_C1", "B_C2", "DVC") hoặc None = chạy hết
    RUN_FILTER=None,
)

def should_run(tag):
    return (CFG.RUN_FILTER is None) or (tag in CFG.RUN_FILTER)

print(f"[CFG] FPS={CFG.FPS_E2E:.6f} | SPOT={CFG.SPOT_MAX_EPOCHS}ep(pat={CFG.SPOT_PATIENCE}, lr={CFG.SPOT_LR}) | CAP={CFG.CAP_MAX_EPOCHS}ep(pat={CFG.CAP_PATIENCE}, lr_v={CFG.LR_VIS}, lr_g={CFG.LR_GPT})")
""")

    # ==========================================================================
    # CELL 4: DATA STAGING, DICT_EVENT (SINGLE SOURCE) & P3 TEXT EMBEDDINGS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: TẢI NHÃN & FEATURES VỀ /tmp/, CHUẨN HÓA 15 LỚP & PRE-COMPUTE MINILM (P3)
# ==============================================================================
from SoccerNet.Downloader import getListGames, SoccerNetDownloader
from SoccerNet.Evaluation.utils import getMetaDataTask
from sentence_transformers import SentenceTransformer

if len(glob.glob(f"{CFG.LABELS_DIR}/**/Labels-caption.json", recursive=True)) < 450:
    print("[DATA] Dang tai Labels-caption.json ve /tmp/SoccerNet...")
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels", repo_type="dataset",
            allow_patterns="*Labels-caption.json", local_dir=CFG.LABELS_DIR,
            token=HF_TOKEN, max_workers=8,
        )
    except Exception:
        _dl = SoccerNetDownloader(LocalDirectory=CFG.LABELS_DIR)
        for _sp in ["train", "valid", "test"]:
            _dl.downloadGames(files=["Labels-caption.json"], task="caption", split=[_sp], verbose=False)

for kp in ["/kaggle/input/soccernet-caption-e2espot-features", "/kaggle/input/e2espot-features-soccernet-caption"]:
    if os.path.exists(kp) and len(os.listdir(kp)) > 0:
        CFG.FEAT_DIR = kp
        print(f"[DATA] Su dung E2E-Spot features tu Kaggle Input: {CFG.FEAT_DIR}")
        break
else:
    if len(glob.glob(f"{CFG.FEAT_DIR}/**/*_e2espot.npy", recursive=True)) < 900:
        print(f"[DATA] Dang tai E2E-Spot features tu {CFG.HF_FEATURE_REPO} ve {CFG.FEAT_DIR}...")
        snapshot_download(
            repo_id=CFG.HF_FEATURE_REPO, repo_type="dataset",
            allow_patterns=["*_e2espot.npy", "*_meta.json"], local_dir=CFG.FEAT_DIR,
            token=HF_TOKEN, max_workers=8,
        )

# DICT_EVENT chuẩn duy nhất cho cả Nhánh A và Nhánh B (tránh bug getMetaDataTask value toàn 0)
LABEL_FILENAME, _, _RAW_DICT_EVENT, _ = getMetaDataTask("caption", "SoccerNet", 2)
EVENT_NAMES = list(_RAW_DICT_EVENT.keys())
DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}
INV_DICT_EVENT = {i: ev for i, ev in enumerate(EVENT_NAMES)}
assert len(set(DICT_EVENT.values())) == len(EVENT_NAMES) and "" in DICT_EVENT, f"DICT_EVENT loi: {DICT_EVENT}"
CFG.NUM_CLASSES_CAPTION = len(EVENT_NAMES)
print(f"[METADATA] {CFG.NUM_CLASSES_CAPTION} classes dung chung A & B: {DICT_EVENT}")

def is_game_complete(game_name):
    g = game_name.replace("\\", "/").strip("/")
    return (
        os.path.exists(os.path.join(CFG.FEAT_DIR, g, "1_e2espot.npy"))
        and os.path.exists(os.path.join(CFG.FEAT_DIR, g, "2_e2espot.npy"))
        and os.path.exists(os.path.join(CFG.LABELS_DIR, g, LABEL_FILENAME))
    )

TRAIN_GAMES = [g for g in getListGames(split=["train"], task="caption") if is_game_complete(g)]
VALID_GAMES = [g for g in getListGames(split=["valid"], task="caption") if is_game_complete(g)]
TEST_GAMES  = [g for g in getListGames(split=["test"], task="caption")  if is_game_complete(g)]
print(f"[DATA] Train={len(TRAIN_GAMES)} | Valid={len(VALID_GAMES)} | Test={len(TEST_GAMES)} tran")
assert len(TRAIN_GAMES) > 0 and len(VALID_GAMES) > 0 and len(TEST_GAMES) > 0

def time_to_frame_idx(t_sec, fps=CFG.FPS_E2E):
    return int(round(float(t_sec) * float(fps)))

def parse_ann_timestamp_sec(ann):
    pos = ann.get("position", None)
    if pos is not None:
        try:
            v = float(str(pos).strip())
            if v >= 0:
                return v / 1000.0
        except Exception:
            pass
    gt_str = str(ann.get("gameTime", "1 - 00:00")).strip()
    m_str, s_str = gt_str.split(" - ")[-1].split(":")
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

PARSED_ANNS_CACHE = {}
for g in TRAIN_GAMES + VALID_GAMES + TEST_GAMES:
    lp = os.path.join(CFG.LABELS_DIR, g.replace("\\", "/").strip("/"), LABEL_FILENAME)
    with open(lp, "r", encoding="utf-8") as f:
        raw_anns = json.load(f).get("annotations", [])
    items = []
    for cap_id, ann in enumerate(raw_anns):
        ev = str(ann.get("label", ""))
        if ev not in DICT_EVENT:
            continue
        h_idx = parse_ann_half_idx(ann)
        if h_idx is None:
            continue
        t_sec = parse_ann_timestamp_sec(ann)
        cap = str(ann.get("anonymized") or ann.get("description") or "").strip()
        items.append({
            "cap_id": cap_id, "half_idx": h_idx, "time_sec": t_sec,
            "frame": time_to_frame_idx(t_sec), "cls_idx": int(DICT_EVENT[ev]),
            "label": ev, "caption": cap, "visibility": str(ann.get("visibility", "shown")),
        })
    PARSED_ANNS_CACHE[g] = items

ALL_CAPTION_TEXTS = sorted({a["caption"] for g in (TRAIN_GAMES + VALID_GAMES) for a in PARSED_ANNS_CACHE[g] if a["caption"]})
MINILM_CACHE_FILE = os.path.join(CFG.WORK_TMP, "train_val_caption_minilm_fp16.pt")
if os.path.exists(MINILM_CACHE_FILE):
    TEXT_EMBED_MAP = torch.load(MINILM_CACHE_FILE, map_location="cpu")
else:
    print(f"[P3 CACHE] Pre-computing all-MiniLM-L6-v2 embeddings cho {len(ALL_CAPTION_TEXTS)} cau Train+Valid...")
    _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEVICE))
    _vecs = _st_model.encode(ALL_CAPTION_TEXTS, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    TEXT_EMBED_MAP = {txt: torch.tensor(_vecs[i], dtype=torch.float16) for i, txt in enumerate(ALL_CAPTION_TEXTS)}
    torch.save(TEXT_EMBED_MAP, MINILM_CACHE_FILE)
    del _st_model, _vecs
    free_gpu()
print(f"[P3 CACHE] San sang {len(TEXT_EMBED_MAP)} text embeddings (384d fp16).")
""")

    # ==========================================================================
    # CELL 5: MEMORY-MAPPED DATASETS & PROMPT C1/C2
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: DATASETS (mmap_mode='r', max_open=1024), FORMAT_EVENT_PROMPT & COLLATE
# ==============================================================================
import tiktoken

GPT2_ENC = tiktoken.get_encoding("gpt2")
EOT_TOKEN_ID = GPT2_ENC.eot_token  # 50256

class LRUFeatureMmapPool:
    def __init__(self, feat_dir, feature_dim=736, max_open=1024):
        self.feat_dir = feat_dir
        self.feature_dim = feature_dim
        self.max_open = max_open
        self._pool = OrderedDict()
        self._lock = threading.Lock()

    def _get_mmap(self, game, half_idx):
        key = (game, half_idx)
        with self._lock:
            if key in self._pool:
                self._pool.move_to_end(key)
                return self._pool[key]
            path = os.path.join(self.feat_dir, game.replace("\\", "/").strip("/"), f"{half_idx + 1}_e2espot.npy")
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
        n_f = arr.shape[0]
        l_pad = clip_len // 2 + clip_len % 2
        c_clamp = min(max(0, int(center_f)), n_f - 1)
        st = c_clamp - l_pad
        en = st + clip_len
        pl, pr = max(0, -st), max(0, en - n_f)
        sl = np.array(arr[max(0, st):min(n_f, en)], dtype=np.float32)
        if sl.shape[0] == 0:
            return np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        if pl > 0 or pr > 0:
            sl = np.pad(sl, ((pl, pr), (0, 0)), mode="edge")
        return np.ascontiguousarray(sl[:clip_len], dtype=np.float32)

    def get_range_slice(self, game, half_idx, start_f, clip_len):
        arr = self._get_mmap(game, half_idx)
        if arr is None or arr.shape[0] == 0 or start_f >= arr.shape[0]:
            return np.zeros((clip_len, self.feature_dim), dtype=np.float32)
        n_f = arr.shape[0]
        ve = min(start_f + clip_len, n_f)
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

def format_event_prompt(event_label, prompt_mode="C1", prompt_dropout=0.0):
    if prompt_mode == "C1":
        return ":"
    if prompt_dropout > 0.0 and random.random() < prompt_dropout:
        return ":"
    clean_lbl = str(event_label).strip() if str(event_label).strip() else "open-play"
    return f"[{clean_lbl}]:"

class E2ESpotSpottingSequenceDataset(Dataset):
    def __init__(self, games_list, chunk_len=256, chunk_stride=192, radius=1):
        self.chunk_len = chunk_len
        self.samples = []
        for g in games_list:
            anns = PARSED_ANNS_CACHE.get(g, [])
            for h_idx in [0, 1]:
                n_f = FEAT_POOL.get_half_len(g, h_idx)
                if n_f <= 0:
                    continue
                half_targets = np.zeros(n_f, dtype=np.int64)
                for a in anns:
                    if a["half_idx"] != h_idx:
                        continue
                    c_f = min(max(0, a["frame"]), n_f - 1)
                    cls_target = a["cls_idx"] + 1  # 1..15 (0 = BG)
                    lo, hi = max(0, c_f - radius), min(n_f - 1, c_f + radius)
                    for p in range(lo, hi + 1):
                        if half_targets[p] == 0 or p == c_f:
                            half_targets[p] = cls_target
                starts = list(range(0, max(1, n_f - chunk_len + 1), chunk_stride))
                if n_f > chunk_len and starts[-1] < n_f - chunk_len:
                    starts.append(n_f - chunk_len)
                for sf in starts:
                    tgt = half_targets[sf : sf + chunk_len]
                    if len(tgt) < chunk_len:
                        tgt = np.pad(tgt, (0, chunk_len - len(tgt)), mode="constant", constant_values=0)
                    self.samples.append((g, h_idx, sf, tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, h_idx, sf, tgt = self.samples[idx]
        sl = FEAT_POOL.get_range_slice(g, h_idx, sf, self.chunk_len)
        return torch.from_numpy(sl), torch.from_numpy(np.array(tgt, dtype=np.int64))

class E2ESpotSpottingTestDataset(Dataset):
    def __init__(self, games_list):
        self.games = games_list
        self.gt_by_game = {g: PARSED_ANNS_CACHE.get(g, []) for g in games_list}

    def __len__(self):
        return len(self.games)

    def __getitem__(self, idx):
        g = self.games[idx]
        return g, FEAT_POOL.get_full_half(g, 0), FEAT_POOL.get_full_half(g, 1), self.gt_by_game[g]

class E2ESpotStage1Dataset(Dataset):
    def __init__(self, games_list, window_sec=30, text_embed_map=None):
        self.clip_len = time_to_frame_idx(window_sec)
        self.text_embed_map = text_embed_map
        self.samples = [
            (g, a["half_idx"], a["frame"], a["cls_idx"], a["caption"])
            for g in games_list for a in PARSED_ANNS_CACHE.get(g, []) if a["caption"]
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, h_idx, f_idx, cls_idx, cap = self.samples[idx]
        sl = FEAT_POOL.get_symmetric_slice(g, h_idx, f_idx, self.clip_len)
        t_vec = self.text_embed_map[cap].float() if (self.text_embed_map and cap in self.text_embed_map) else torch.zeros(CFG.TEXT_EMBED_DIM, dtype=torch.float32)
        return torch.from_numpy(sl), int(cls_idx), t_vec

class E2ESpotCaptionDataset(Dataset):
    def __init__(self, games_list, window_sec=30, prompt_mode="C1", prompt_dropout=0.0):
        self.clip_len = time_to_frame_idx(window_sec)
        self.prompt_mode = prompt_mode
        self.prompt_dropout = prompt_dropout
        self.samples = []
        for g_id, g in enumerate(games_list):
            for ann in PARSED_ANNS_CACHE.get(g, []):
                if not ann["caption"]:
                    continue
                toks = GPT2_ENC.encode(ann["caption"], allowed_special={"<|endoftext|>"})
                if len(toks) == 0:
                    continue
                self.samples.append({
                    "game": g, "game_id": g_id, "half_idx": ann["half_idx"],
                    "frame": ann["frame"], "cap_id": ann["cap_id"],
                    "label": ann["label"], "caption": ann["caption"], "tokens": toks[:90],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sl = FEAT_POOL.get_symmetric_slice(s["game"], s["half_idx"], s["frame"], self.clip_len)
        p_str = format_event_prompt(s["label"], self.prompt_mode, self.prompt_dropout)
        return torch.from_numpy(sl), s["tokens"], p_str, s["game_id"], s["cap_id"], s["caption"]

def collate_fn_gpt(batch):
    vfeats = torch.stack([b[0] for b in batch], dim=0)
    seqs, loss_masks, captions, indices = [], [], [], []
    for _, cap_toks, p_str, g_id, c_id, raw_cap in batch:
        p_ids = GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"})
        full_ids = p_ids + list(cap_toks) + [EOT_TOKEN_ID]
        mask = [False] * len(p_ids) + [True] * (len(cap_toks) + 1)
        seqs.append(torch.tensor(full_ids, dtype=torch.long))
        loss_masks.append(torch.tensor(mask, dtype=torch.bool))
        captions.append(raw_cap)
        indices.append((g_id, c_id))
    return (
        vfeats,
        torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=EOT_TOKEN_ID),
        torch.nn.utils.rnn.pad_sequence(loss_masks, batch_first=True, padding_value=False),
        captions,
        indices,
    )

VAL_SPOT_DS  = E2ESpotSpottingTestDataset(VALID_GAMES)
TEST_SPOT_DS = E2ESpotSpottingTestDataset(TEST_GAMES)
print(f"[DATASETS] Valid Spot={len(VAL_SPOT_DS)} | Test Spot={len(TEST_SPOT_DS)} | ClipLen(30s)={time_to_frame_idx(30)} frames")
""")

    # ==========================================================================
    # CELL 6: ARCHITECTURES, SCHEDULER HELPERS & EVALUATORS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: KIẾN TRÚC A3_k9, V2+QFormer(M=16)+P3+GPT2, WARMUP+PLATEAU & EVALUATORS
# ==============================================================================
import nlgeval
from transformers import GPT2LMHeadModel
from SoccerNet.Evaluation.ActionSpotting import average_mAP
from SoccerNet.Evaluation.DenseVideoCaptioning import evaluate as evaluate_dvc

NLG_SCORER = nlgeval.NLGEval(no_glove=True, no_skipthoughts=True)

def quiet_call(fn, *args, **kwargs):
    '''Chặn log thừa như PTBTokenizer tokenized ... tokens at ... tokens/sec.'''
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return fn(*args, **kwargs)

# --- Nhánh A: A3_k9 + WeightedSequenceCELoss ---
class A3_LocalConv1D(nn.Module):
    def __init__(self, in_dim=736, hidden_dim=256, num_classes=16, kernel_size=9, dropout=0.2):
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

class WeightedSequenceCELoss(nn.Module):
    def __init__(self, num_classes=16, fg_weight=10.0):
        super().__init__()
        w = torch.ones(num_classes, dtype=torch.float32)
        w[1:] = fg_weight
        self.register_buffer("weight", w)

    def forward(self, logits, targets):
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), weight=self.weight)

# --- Nhánh B: VisualAdapterV2 + RelativeTimePE Q-Former + Stage1 P3 + Stage2 GPT2 ---
class VisualAdapterV2(nn.Module):
    def __init__(self, in_dim=736, out_dim=768, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.skip = nn.Linear(in_dim, out_dim)
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        x_ln = self.ln(x)
        return self.skip(x_ln) + self.fc2(self.drop(self.act(self.fc1(x_ln))))

class RelativeTimePositionalEncoding(nn.Module):
    '''Chỉ cộng lên chuỗi video X, TUYỆT ĐỐI KHÔNG cộng lên query_tokens.'''
    def __init__(self, d_model=768, window_sec=30.0):
        super().__init__()
        self.d_model = d_model
        self.window_sec = float(window_sec)
        self.register_buffer("div_term", torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)))

    def forward(self, x):
        t_len = x.size(1)
        t_rel = torch.linspace(-self.window_sec / 2.0, self.window_sec / 2.0, steps=t_len, device=x.device, dtype=torch.float32).unsqueeze(1)
        pe = torch.zeros(1, t_len, self.d_model, device=x.device, dtype=x.dtype)
        angles = t_rel * self.div_term.to(x.device).unsqueeze(0)
        pe[0, :, 0::2] = torch.sin(angles).to(x.dtype)
        pe[0, :, 1::2] = torch.cos(angles).to(x.dtype)
        return x + pe

class QFormerVideoPooling(nn.Module):
    def __init__(self, d_model=768, num_heads=8, num_layers=4, dropout=0.1, num_tokens=16, window_sec=30.0):
        super().__init__()
        self.rel_pe = RelativeTimePositionalEncoding(d_model=d_model, window_sec=window_sec)
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.transformer_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True),
            num_layers=num_layers,
        )

    def forward(self, x):
        x_pe = self.rel_pe(x)
        queries = self.query_tokens.expand(x.size(0), -1, -1)
        return self.transformer_decoder(queries, x_pe)

class Stage1PretrainModel(nn.Module):
    def __init__(self, window_sec=30.0, num_queries=16):
        super().__init__()
        self.adapter = VisualAdapterV2(CFG.FEATURE_DIM, CFG.D_MODEL, dropout=0.1)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.cls_head = nn.Linear(CFG.D_MODEL, CFG.NUM_CLASSES_CAPTION)
        self.vis_proj = nn.Linear(CFG.D_MODEL, CFG.TEXT_EMBED_DIM)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / 0.07))

    def forward(self, vfeats, cls_targets, txt_embeds):
        z_vis = self.qformer(self.adapter(vfeats))
        logits_cls = self.cls_head(z_vis.mean(dim=1)).float()
        loss_cls = F.cross_entropy(logits_cls, cls_targets)
        v_proj = F.normalize(self.vis_proj(z_vis).float(), p=2, dim=-1)
        t_norm = F.normalize(txt_embeds.float(), p=2, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=100.0)
        sim_matrix = torch.einsum("bmd,nd->bmn", v_proj, t_norm).max(dim=1).values * scale
        with torch.no_grad():
            pos_mask = (torch.matmul(t_norm, t_norm.T) > 0.999).float()
            pos_targets = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        loss_v2t = -(pos_targets * F.log_softmax(sim_matrix, dim=1)).sum(dim=1).mean()
        loss_t2v = -(pos_targets * F.log_softmax(sim_matrix.T, dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_v2t + loss_t2v) + 0.5 * loss_cls

class Stage2CaptionGPT2(nn.Module):
    def __init__(self, window_sec=30.0, num_queries=16, label_smoothing=0.0):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.adapter = VisualAdapterV2(CFG.FEATURE_DIM, CFG.D_MODEL, dropout=0.1)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.proj = nn.Linear(CFG.D_MODEL, CFG.D_MODEL)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")

    def forward(self, vfeats, tokens, loss_mask):
        z_vis = self.proj(self.qformer(self.adapter(vfeats)))
        m = z_vis.size(1)
        combined = torch.cat([z_vis, self.gpt2.transformer.wte(tokens)], dim=1)
        hidden = self.gpt2.transformer(inputs_embeds=combined).last_hidden_state[:, m:, :]
        shift_logits = self.gpt2.lm_head(hidden[:, :-1, :]).float()
        shift_targets = tokens[:, 1:].clone()
        shift_targets[~loss_mask[:, 1:]] = -100
        return F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_targets.reshape(-1),
            ignore_index=-100,
            label_smoothing=self.label_smoothing,
        )

    @torch.no_grad()
    def encode_visual_prefix(self, vfeats):
        return self.proj(self.qformer(self.adapter(vfeats)))

    @torch.no_grad()
    def generate_from_prefix(self, z_vis, prompt_ids_tensor, decode_mode="D1", max_new_tokens=100):
        bs = z_vis.size(0)
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=z_vis.device)
        if decode_mode == "D1":
            return self.gpt2.generate(
                inputs_embeds=combined, attention_mask=attn_mask, max_new_tokens=max_new_tokens,
                do_sample=False, num_beams=1, use_cache=True, eos_token_id=EOT_TOKEN_ID, pad_token_id=EOT_TOKEN_ID,
            )
        if decode_mode == "D2":
            return self.gpt2.generate(
                inputs_embeds=combined, attention_mask=attn_mask, max_new_tokens=max_new_tokens,
                do_sample=False, num_beams=3, repetition_penalty=1.2, early_stopping=True,
                use_cache=True, eos_token_id=EOT_TOKEN_ID, pad_token_id=EOT_TOKEN_ID,
            )
        raise ValueError(f"Unknown decode_mode: {decode_mode}")

    @torch.no_grad()
    def generate_batch(self, vfeats, prompt_ids_tensor, decode_mode="D1", max_new_tokens=100):
        z_vis = self.encode_visual_prefix(vfeats)
        return self.generate_from_prefix(z_vis, prompt_ids_tensor, decode_mode=decode_mode, max_new_tokens=max_new_tokens)

# --- Warmup + ReduceLROnPlateau Helpers (hỗ trợ Differential LR & Auto-Resume sạch) ---
def apply_warmup_lr(optimizer, base_lrs, cur_step, total_warmup_steps):
    if total_warmup_steps <= 0:
        return
    scale = min(1.0, float(cur_step + 1) / float(total_warmup_steps))
    scale = max(0.1, scale)
    for pg, blr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = blr * scale

def set_base_lrs(optimizer, base_lrs):
    for pg, blr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = blr

# --- NMS & Evaluators ---
def _greedy_nms_1d(scores, best_cls, window_frames, thresh):
    tmp = scores.astype(np.float32).copy()
    half_w = max(1, int(window_frames) // 2)
    n_f = len(tmp)
    spots = []
    while True:
        max_val = float(np.max(tmp))
        if max_val < thresh:
            break
        max_idx = int(np.argmax(tmp))
        spots.append((max_idx, max_val, int(best_cls[max_idx])))
        tmp[max(0, max_idx - half_w) : min(n_f, max_idx + half_w)] = -1.0
    spots.sort(key=lambda x: x[0])
    return spots

def run_nms_by_mode(probs_16, window_frames, thresh, nms_mode="actionness"):
    if probs_16.shape[0] == 0:
        return []
    act_probs = probs_16[:, 1:]
    if nms_mode == "classwise":
        half_w = max(1, int(window_frames) // 2)
        n_f, n_cls = act_probs.shape
        spots = []
        for c_idx in range(n_cls):
            tmp = act_probs[:, c_idx].astype(np.float32).copy()
            while True:
                mv = float(np.max(tmp))
                if mv < thresh:
                    break
                mi = int(np.argmax(tmp))
                spots.append((mi, mv, c_idx))
                tmp[max(0, mi - half_w) : min(n_f, mi + half_w)] = -1.0
        spots.sort(key=lambda x: x[0])
        return spots
    if nms_mode == "fg_actionness":
        return _greedy_nms_1d(1.0 - probs_16[:, 0], np.argmax(act_probs, axis=1), window_frames, thresh)
    return _greedy_nms_1d(np.max(act_probs, axis=1), np.argmax(act_probs, axis=1), window_frames, thresh)

def compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec):
    tp, total_pred, total_gt = 0, 0, 0
    for gh, gt_list in gt_times_by_gh.items():
        p_list, g_list = sorted(pred_times_by_gh.get(gh, [])), sorted(gt_list)
        total_pred += len(p_list)
        total_gt += len(g_list)
        used = [False] * len(g_list)
        for pt in p_list:
            best_j, best_d = -1, tol_sec + 1e-6
            for j, gt_t in enumerate(g_list):
                if not used[j]:
                    d = abs(pt - gt_t)
                    if d <= tol_sec and d < best_d:
                        best_d, best_j = d, j
            if best_j >= 0:
                used[best_j] = True
                tp += 1
    prec = tp / max(1, total_pred)
    rec = tp / max(1, total_gt)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "n_pred": int(total_pred), "n_gt": int(total_gt)}

def infer_seq_half_probs(w_net, half_arr, dev):
    n_f = len(half_arr)
    if n_f == 0:
        return np.zeros((0, CFG.NUM_CLASSES_CAPTION + 1), dtype=np.float16)
    ov = CFG.SPOT_EVAL_OVERLAP
    step = max(1, CFG.SPOT_EVAL_CHUNK - 2 * ov)
    probs_out = np.zeros((n_f, CFG.NUM_CLASSES_CAPTION + 1), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n_f, step):
            w_st, w_en = max(0, st - ov), min(n_f, st + step + ov)
            x = torch.from_numpy(np.ascontiguousarray(half_arr[w_st:w_en], dtype=np.float32)).unsqueeze(0).to(dev)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                p = F.softmax(w_net(x), dim=-1).squeeze(0).float().cpu().numpy()
            probs_out[st:min(n_f, st + step)] = p[st - w_st : min(w_en, st + step) - w_st]
    return probs_out.astype(np.float16)

def infer_spotting_probs_games(net, spot_ds):
    net.eval()
    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    total_games = len(spot_ds)

    def _worker(dev_idx, indices, w_net):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        w_net.eval()
        local_res = []
        for idx in indices:
            g, h1, h2, _ = spot_ds[idx]
            local_res.append((idx, g, infer_seq_half_probs(w_net, h1, dev), infer_seq_half_probs(w_net, h2, dev)))
        return local_res

    all_idx = list(range(total_games))
    out_list = []
    if min(2, max(1, NUM_GPUS)) > 1:
        import copy
        mid = math.ceil(total_games / 2)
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
        out_list.extend(_worker(0, all_idx, net.to(DEVICE)))
    out_list.sort(key=lambda x: x[0])
    return [(g, p1, p2) for _, g, p1, p2 in out_list]

def spots_to_predictions(spots_h1, spots_h2, fps=CFG.FPS_E2E):
    preds = []
    for h_idx, spots in [(0, spots_h1), (1, spots_h2)]:
        for f_idx, conf, cls_0_14 in spots:
            t_sec = f_idx / fps
            sec_total = int(round(t_sec))
            preds.append({
                "gameTime": f"{h_idx + 1} - {sec_total // 60:02d}:{sec_total % 60:02d}",
                "label": INV_DICT_EVENT.get(cls_0_14, ""),
                "position": str(int(round(t_sec * 1000.0))),
                "half": str(h_idx + 1),
                "confidence": f"{conf:.4f}",
            })
    preds.sort(key=lambda x: (int(x["half"]), int(x["position"])))
    return preds

def evaluate_spotting_from_probs(game_probs_list, spot_ds, window_sec=30, thresh=0.2, save_dir=None, compute_amap=True, nms_mode="actionness"):
    fps = CFG.FPS_E2E
    w_frames = time_to_frame_idx(window_sec, fps=fps)
    pred_times_by_gh, gt_times_by_gh = {}, {}
    targets_np, detections_np, closests_np = [], [], []
    vector_size = int(math.ceil(90 * 60 * fps))

    for g, p1, p2 in game_probs_list:
        gt_anns = spot_ds.gt_by_game[g]
        for h_idx in [0, 1]:
            gt_times_by_gh[(g, h_idx)] = [a["time_sec"] for a in gt_anns if a["half_idx"] == h_idx]

        s1 = run_nms_by_mode(p1, w_frames, thresh, nms_mode=nms_mode)
        s2 = run_nms_by_mode(p2, w_frames, thresh, nms_mode=nms_mode)
        pred_times_by_gh[(g, 0)] = [f_idx / fps for f_idx, _, _ in s1]
        pred_times_by_gh[(g, 1)] = [f_idx / fps for f_idx, _, _ in s2]

        if save_dir is not None:
            g_dir = os.path.join(save_dir, g.replace("\\", "/").strip("/"))
            os.makedirs(g_dir, exist_ok=True)
            with open(os.path.join(g_dir, "results_spotting.json"), "w", encoding="utf-8") as f:
                json.dump({"UrlLocal": g, "predictions": spots_to_predictions(s1, s2, fps=fps)}, f, indent=2)

        if compute_amap:
            pred_vecs = [np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32) - 1.0 for _ in range(2)]
            lbl_vecs = [np.zeros((vector_size, CFG.NUM_CLASSES_CAPTION), dtype=np.float32) for _ in range(2)]
            for a in gt_anns:
                fi = min(max(0, a["frame"]), vector_size - 1)
                lbl_vecs[a["half_idx"]][fi, a["cls_idx"]] = (-1.0 if a["visibility"] == "not shown" else 1.0)
            eff_th = min(float(thresh), float(CFG.AMAP_NMS_THRESH))
            for h_idx, p_arr, cur_spots in [(0, p1, s1), (1, p2, s2)]:
                amap_spots = cur_spots if float(thresh) <= eff_th else run_nms_by_mode(p_arr, w_frames, eff_th, nms_mode=nms_mode)
                for f_idx, conf, cls_0_14 in amap_spots:
                    fi_v = min(max(0, f_idx), vector_size - 1)
                    if conf > pred_vecs[h_idx][fi_v, cls_0_14]:
                        pred_vecs[h_idx][fi_v, cls_0_14] = conf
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
                        closest[max(0, (idxs[i - 1] + idxs[i]) // 2) : min(vector_size, (idxs[i] + idxs[i + 1]) // 2), c] = lh[idxs[i], c]
                closests_np.append(closest)

    m30 = compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec=15.0)
    m5  = compute_temporal_f1(pred_times_by_gh, gt_times_by_gh, tol_sec=2.5)
    out = {
        "W_nms": window_sec, "nms_mode": nms_mode, "thresh": float(thresh),
        "F1_30s": m30["f1"], "Prec_30s": m30["precision"], "Rec_30s": m30["recall"],
        "F1_5s": m5["f1"], "spots_per_game": m30["n_pred"] / max(1, len(game_probs_list)), "total_spots": m30["n_pred"],
    }
    if compute_amap:
        a_loose, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(12) * 5 + 5)
        a_med,   _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.array([30]))
        a_tight, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(5) * 1 + 1)
        out["a_mAP"] = float(a_loose)
        out["a_mAP_30"] = float(a_med)
        out["a_mAP_tight"] = float(a_tight)
    return out

def zip_prediction_dir(src_dir, zip_path, target_filename):
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for dp, _, fns in os.walk(src_dir):
            for fn in fns:
                if fn == target_filename:
                    fp = os.path.join(dp, fn)
                    zf.write(fp, os.path.relpath(fp, src_dir))
    return zip_path

def decode_gpt_ids(ids_row):
    toks = []
    for t in ids_row.tolist():
        if t == EOT_TOKEN_ID:
            break
        if 0 <= t < GPT2_ENC.n_vocab:
            toks.append(t)
    return GPT2_ENC.decode(toks).strip()

def compute_diversity_metrics(sentences, game_ids=None):
    words = [w for s in sentences for w in s.lower().split()]
    bigrams = [f"{s.lower().split()[i]}_{s.lower().split()[i+1]}" for s in sentences for i in range(max(0, len(s.split()) - 1))]
    norm_sents = [s.strip().lower() for s in sentences]
    cnt = Counter(norm_sents)
    out = {
        "Distinct_1": float(len(set(words)) / max(1, len(words))),
        "Distinct_2": float(len(set(bigrams)) / max(1, len(bigrams))),
        "Max_Rep_Rate": float(cnt.most_common(1)[0][1] / max(1, len(sentences))) if cnt else 0.0,
        "Unique_Captions": int(len(cnt)),
        "Trunc_Rate": float(sum(1 for s in sentences if not s.strip().endswith((".", "!", "?"))) / max(1, len(sentences))),
    }
    if game_ids is not None and len(game_ids) == len(sentences):
        by_g = defaultdict(list)
        for gid, s in zip(game_ids, sentences):
            by_g[gid].append(s)
        per_g_d2 = []
        for gs in by_g.values():
            gb = [f"{s.lower().split()[i]}_{s.lower().split()[i+1]}" for s in gs for i in range(max(0, len(s.split()) - 1))]
            if gb:
                per_g_d2.append(len(set(gb)) / len(gb))
        out["Distinct_2_per_match"] = float(sum(per_g_d2) / max(1, len(per_g_d2)))
    return out

def evaluate_oracle_captioning(refs, hyps, game_ids=None):
    scores = quiet_call(NLG_SCORER.compute_metrics, ref_list=[refs], hyp_list=hyps)
    div = compute_diversity_metrics(hyps, game_ids=game_ids)
    return {
        "Bleu_1": float(scores.get("Bleu_1", 0.0)), "Bleu_4": float(scores.get("Bleu_4", 0.0)),
        "METEOR": float(scores.get("METEOR", 0.0)), "ROUGE_L": float(scores.get("ROUGE_L", 0.0)),
        "CIDEr": float(scores.get("CIDEr", 0.0)), **div,
    }

def batched_caption_infer_2gpu(net, ds, prompt_mode="C1", decode_mode="D1"):
    net.eval()
    bs = CFG.SAMPLE_BATCH_PER_GPU if decode_mode == "D1" else CFG.BEAM_BATCH_PER_GPU
    groups = defaultdict(list)
    for i, s in enumerate(ds.samples):
        groups[format_event_prompt(s.get("label", ""), prompt_mode, 0.0)].append(i)
    work_batches = [(p_str, idxs[st : st + bs]) for p_str, idxs in groups.items() for st in range(0, len(idxs), bs)]

    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
    import copy
    net0 = net.to("cuda:0" if torch.cuda.is_available() else "cpu")
    net1 = None
    if min(2, max(1, NUM_GPUS)) > 1 and len(work_batches) > 1:
        net1 = copy.deepcopy(net).cpu()
        net1.load_state_dict(sd_cpu)
        net1 = net1.to("cuda:1")

    def _worker(dev_idx, sub_batches, w_net):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        w_net.eval()
        out = []
        with torch.no_grad():
            for p_str, idxs in sub_batches:
                p_t = torch.tensor(GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"}), dtype=torch.long, device=dev).unsqueeze(0)
                vfeats = torch.stack([ds[i][0] for i in idxs], dim=0).to(dev)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    gen_ids = w_net.generate_batch(vfeats, p_t, decode_mode=decode_mode, max_new_tokens=CFG.MAX_NEW_TOKENS)
                for r_i, orig_i in enumerate(idxs):
                    txt = decode_gpt_ids(gen_ids[r_i].cpu()) or CFG.FALLBACK_CAPTION
                    out.append((orig_i, txt))
        return out

    all_out = []
    if net1 is not None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, 0, [b for k, b in enumerate(work_batches) if k % 2 == 0], net0)
            f1 = ex.submit(_worker, 1, [b for k, b in enumerate(work_batches) if k % 2 == 1], net1)
            all_out.extend(f0.result())
            all_out.extend(f1.result())
        del net1
    else:
        all_out.extend(_worker(0, work_batches, net0))
    net.cpu()
    torch.cuda.empty_cache()
    all_out.sort(key=lambda x: x[0])
    return [ds.samples[i]["caption"] for i, _ in all_out], [txt for _, txt in all_out]

print("[ARCH & EVAL] San sang kien truc + scheduler Warmup/Plateau + Evaluators.")
""")

    # ==========================================================================
    # CELL 7: TRAIN BRANCH A FULL (50 EPOCHS, PATIENCE=10, REDUCELRONPLATEAU)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: HUẤN LUYỆN NHÁNH A FULL (A3_k9 | 50 EP | EARLY STOP=10 | PLATEAU LR)
# ==============================================================================
GH_A_DIR = f"{CFG.GH_ROOT}/branch_a"
A_SUMMARY_PATH = f"{GH_A_DIR}/branch_a_final_summary.json"
A_ZIP_PATH = f"{GH_A_DIR}/results_spotting_test.zip"
A_LOCAL_DIR = os.path.join(CFG.WORK_TMP, "branch_a")
os.makedirs(A_LOCAL_DIR, exist_ok=True)

FINAL_A_SUMMARY = None
if should_run("A"):
    if CLOUD.exists(A_SUMMARY_PATH) and CLOUD.exists(f"{GH_A_DIR}/best.pth.tar") and CLOUD.exists(A_ZIP_PATH):
        FINAL_A_SUMMARY = CLOUD.download_json(A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
        print(f"[SKIP A] Da co ket qua Nhanh A tren GitHub | Test a_mAP={FINAL_A_SUMMARY['test_metrics']['a_mAP']:.4f} | F1@30s={FINAL_A_SUMMARY['test_metrics']['F1_30s']:.4f}")
    else:
        ds_tr_a = E2ESpotSpottingSequenceDataset(TRAIN_GAMES, chunk_len=CFG.SPOT_CHUNK_LEN, chunk_stride=CFG.SPOT_CHUNK_STRIDE, radius=CFG.SPOT_RADIUS)
        dl_tr_a = DataLoader(ds_tr_a, batch_size=CFG.SPOT_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

        net_a = A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2)
        loss_a = WeightedSequenceCELoss(CFG.NUM_CLASSES_CAPTION + 1, fg_weight=CFG.SPOT_FG_WEIGHT)
        wrap_a = wrap_train_model(net_a, loss_a)
        base_lrs_a = [CFG.SPOT_LR]
        opt_a = torch.optim.AdamW(unwrap_net(wrap_a).parameters(), lr=CFG.SPOT_LR, weight_decay=CFG.SPOT_WD)
        sched_a = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_a, mode="max", factor=CFG.LR_FACTOR, patience=CFG.SPOT_LR_PATIENCE, min_lr=CFG.MIN_LR)
        scaler_a = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        history_a, start_ep_a = [], 1
        best_val_amap, best_ep_a, no_imp_a, best_probe_th = -1.0, 0, 0, 0.20
        last_p = os.path.join(A_LOCAL_DIR, "last.pth.tar")
        best_p = os.path.join(A_LOCAL_DIR, "best.pth.tar")
        opt_p  = os.path.join(A_LOCAL_DIR, "opt_resume.pt")

        if CLOUD.exists(f"{GH_A_DIR}/last.pth.tar"):
            dl_l = CLOUD.download_file(f"{GH_A_DIR}/last.pth.tar", local_dir=A_LOCAL_DIR)
            old_h = CLOUD.download_json(f"{GH_A_DIR}/history.json", tmp_dir=A_LOCAL_DIR)
            if dl_l and os.path.exists(dl_l):
                ck = torch.load(dl_l, map_location="cpu")
                unwrap_net(wrap_a).load_state_dict(ck["state_dict"])
                start_ep_a = int(ck.get("epoch", 0)) + 1
                best_val_amap = float(ck.get("best_val_a_mAP", -1.0))
                best_ep_a = int(ck.get("best_ep", 0))
                no_imp_a = int(ck.get("no_improve", 0))
                best_probe_th = float(ck.get("best_probe_th", 0.20))
                if old_h:
                    history_a = [r for r in old_h.get("epochs", []) if r["epoch"] < start_ep_a]
                dl_opt = CLOUD.download_file(f"{GH_A_DIR}/opt_resume.pt", local_dir=A_LOCAL_DIR) if CLOUD.exists(f"{GH_A_DIR}/opt_resume.pt") else None
                if dl_opt and os.path.exists(dl_opt):
                    opk = torch.load(dl_opt, map_location="cpu")
                    opt_a.load_state_dict(opk["optimizer"])
                    sched_a.load_state_dict(opk["scheduler"])
                    if "scaler" in opk:
                        scaler_a.load_state_dict(opk["scaler"])
                print(f"[RESUME A] Tiep tuc tu Epoch {start_ep_a}/{CFG.SPOT_MAX_EPOCHS} (Best Val a_mAP={best_val_amap:.4f}, no_imp={no_imp_a}, lr={opt_a.param_groups[0]['lr']:.2e})")

        warmup_steps_a = CFG.SPOT_WARMUP_EPOCHS * len(dl_tr_a)
        best_dirty_a = False
        for ep in range(start_ep_a, CFG.SPOT_MAX_EPOCHS + 1):
            t0 = time.time()
            wrap_a.train()
            tr_l = 0.0
            for b_i, (x, y) in enumerate(clean_tqdm(dl_tr_a, desc=f"Final_A Ep {ep:02d}/{CFG.SPOT_MAX_EPOCHS}")):
                if ep <= CFG.SPOT_WARMUP_EPOCHS:
                    apply_warmup_lr(opt_a, base_lrs_a, (ep - 1) * len(dl_tr_a) + b_i, warmup_steps_a)
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt_a.zero_grad(set_to_none=True)
                loss = wrap_a(x, targets=y).mean()
                if not torch.isfinite(loss):
                    continue
                scaler_a.scale(loss).backward()
                scaler_a.unscale_(opt_a)
                torch.nn.utils.clip_grad_norm_(unwrap_net(wrap_a).parameters(), 1.0)
                scaler_a.step(opt_a)
                scaler_a.update()
                tr_l += float(loss.item())

            if ep == CFG.SPOT_WARMUP_EPOCHS:
                set_base_lrs(opt_a, base_lrs_a)

            avg_tr = tr_l / max(1, len(dl_tr_a))
            raw_a = unwrap_net(wrap_a)
            val_probs = infer_spotting_probs_games(raw_a, VAL_SPOT_DS)
            probe_cands = []
            for th_p in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
                mp = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=th_p, compute_amap=False)
                probe_cands.append((abs(mp["spots_per_game"] - 80.0), mp["F1_30s"], th_p))
            probe_th = min(probe_cands, key=lambda t: (-t[1], t[0]))[2]
            val_res = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=probe_th, compute_amap=True)
            del val_probs

            cur_amap = val_res["a_mAP"]
            if ep > CFG.SPOT_WARMUP_EPOCHS:
                sched_a.step(cur_amap)
            cur_lr = opt_a.param_groups[0]["lr"]

            is_best = cur_amap > best_val_amap
            if is_best:
                best_val_amap, best_ep_a, no_imp_a, best_probe_th = cur_amap, ep, 0, probe_th
            else:
                no_imp_a += 1

            elapsed = time.time() - t0
            print(f"Epoch [{ep:02d}/{CFG.SPOT_MAX_EPOCHS:02d}] | Final_A | Loss: {avg_tr:.4f} | Val a_mAP: {cur_amap:.4f} | Val F1@30s: {val_res['F1_30s']:.4f} | SPG: {val_res['spots_per_game']:.1f} | lr: {cur_lr:.2e} | {elapsed:.1f}s {'[*BEST*]' if is_best else ''}")
            history_a.append({"epoch": ep, "train_loss": avg_tr, "lr": cur_lr, **{f"val_{k}": v for k, v in val_res.items()}, "time_s": elapsed})

            torch.save({
                "epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_a.state_dict().items()},
                "best_val_a_mAP": best_val_amap, "best_ep": best_ep_a, "no_improve": no_imp_a, "best_probe_th": best_probe_th,
            }, last_p)
            torch.save({"optimizer": opt_a.state_dict(), "scheduler": sched_a.state_dict(), "scaler": scaler_a.state_dict()}, opt_p)
            if is_best:
                shutil.copy2(last_p, best_p)
                best_dirty_a = True

            early_stop = (no_imp_a >= CFG.SPOT_PATIENCE)
            if (ep % 5 == 0) or (ep == CFG.SPOT_MAX_EPOCHS) or early_stop:
                CLOUD.upload_file(last_p, f"{GH_A_DIR}/last.pth.tar")
                CLOUD.upload_file(opt_p, f"{GH_A_DIR}/opt_resume.pt")
                if best_dirty_a and os.path.exists(best_p):
                    CLOUD.upload_file(best_p, f"{GH_A_DIR}/best.pth.tar")
                    best_dirty_a = False
            CLOUD.upload_json({"completed": False, "best_ep": best_ep_a, "best_val_a_mAP": best_val_amap, "epochs": history_a}, f"{GH_A_DIR}/history.json", tmp_dir=A_LOCAL_DIR)
            if early_stop:
                print(f"[EARLY STOP A] Dung tai Epoch {ep} (Best Ep={best_ep_a}, Val a_mAP={best_val_amap:.4f}).")
                break

        # Tải best.pth.tar -> Quét NMS toàn diện trên VALID -> Khóa (W*, th*, mode*) chấm TEST 1 lần
        if not os.path.exists(best_p):
            CLOUD.download_file(f"{GH_A_DIR}/best.pth.tar", local_dir=A_LOCAL_DIR)
        raw_a = unwrap_net(wrap_a)
        raw_a.load_state_dict(torch.load(best_p, map_location="cpu")["state_dict"])

        val_probs = infer_spotting_probs_games(raw_a, VAL_SPOT_DS)
        nms_grid = []
        for mode_n in CFG.NMS_MODES:
            for w_s in CFG.NMS_WINDOWS_SEC:
                for th_v in CFG.NMS_THRESHOLDS:
                    mv = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=w_s, thresh=th_v, compute_amap=False, nms_mode=mode_n)
                    nms_grid.append(mv)
        del val_probs

        in_range = [x for x in nms_grid if 40.0 <= x["spots_per_game"] <= 160.0]
        best_nms_val = max(in_range or nms_grid, key=lambda x: (x["F1_30s"], -abs(x["spots_per_game"] - 80.0)))
        W_STAR, TH_STAR, MODE_STAR = best_nms_val["W_nms"], best_nms_val["thresh"], best_nms_val["nms_mode"]

        val_probs_final = infer_spotting_probs_games(raw_a, VAL_SPOT_DS)
        val_final = evaluate_spotting_from_probs(val_probs_final, VAL_SPOT_DS, window_sec=W_STAR, thresh=TH_STAR, compute_amap=True, nms_mode=MODE_STAR)
        del val_probs_final

        pred_test_dir = os.path.join(A_LOCAL_DIR, "test_preds")
        test_probs = infer_spotting_probs_games(raw_a, TEST_SPOT_DS)
        test_final = evaluate_spotting_from_probs(test_probs, TEST_SPOT_DS, window_sec=W_STAR, thresh=TH_STAR, save_dir=pred_test_dir, compute_amap=True, nms_mode=MODE_STAR)
        del test_probs

        zip_local = zip_prediction_dir(pred_test_dir, os.path.join(A_LOCAL_DIR, "results_spotting_test.zip"), "results_spotting.json")
        CLOUD.upload_file(zip_local, A_ZIP_PATH)
        CLOUD.upload_json({"grid": nms_grid, "selected_valid": best_nms_val}, f"{GH_A_DIR}/nms_valid_grid.json", tmp_dir=A_LOCAL_DIR)

        FINAL_A_SUMMARY = {
            "completed": True, "arch": "A3_k9", "max_epochs": CFG.SPOT_MAX_EPOCHS, "patience": CFG.SPOT_PATIENCE,
            "best_epoch": best_ep_a, "W_nms": W_STAR, "thresh": TH_STAR, "nms_mode": MODE_STAR,
            "val_metrics": val_final, "test_metrics": test_final,
        }
        CLOUD.upload_json(FINAL_A_SUMMARY, A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
        print(f"[NHANH A HOAN TAT] Valid=(W={W_STAR}s, th={TH_STAR}, {MODE_STAR}) -> Test a_mAP={test_final['a_mAP']:.4f} | a_mAP_30={test_final['a_mAP_30']:.4f} | a_mAP_tight={test_final['a_mAP_tight']:.4f} | F1@30s={test_final['F1_30s']:.4f} | SPG={test_final['spots_per_game']:.1f}")
        del wrap_a, net_a, opt_a, ds_tr_a
        free_gpu()
else:
    FINAL_A_SUMMARY = CLOUD.download_json(A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
""")

    # ==========================================================================
    # CELL 8: TRAIN BRANCH B STAGE 1 (P3, 20 EP) & STAGE 2 C1 (50 EP, PATIENCE=10)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: HUẤN LUYỆN NHÁNH B — STAGE 1 (P3, 20 EP) & STAGE 2 FINAL_B_C1 (50 EP)
# ==============================================================================
def ensure_stage1_p3_weights():
    gh_s1 = f"{CFG.GH_ROOT}/branch_b_stage1"
    loc_s1 = os.path.join(CFG.WORK_TMP, "stage1_p3")
    os.makedirs(loc_s1, exist_ok=True)
    best_s1 = os.path.join(loc_s1, "best.pth.tar")
    last_s1 = os.path.join(loc_s1, "last.pth.tar")
    opt_s1_p = os.path.join(loc_s1, "opt_resume.pt")

    if CLOUD.exists(f"{gh_s1}/best.pth.tar") and CLOUD.exists(f"{gh_s1}/history.json"):
        h = CLOUD.download_json(f"{gh_s1}/history.json", tmp_dir=loc_s1)
        if h and h.get("completed", False):
            CLOUD.download_file(f"{gh_s1}/best.pth.tar", local_dir=loc_s1)
            print(f"[SKIP STAGE 1] Da co P3 tren GitHub (Best Ep={h.get('best_ep')}, ValLoss={h.get('best_val_loss', 0):.4f})")
            return best_s1

    ds_tr = E2ESpotStage1Dataset(TRAIN_GAMES, window_sec=CFG.CAP_WINDOW_SEC, text_embed_map=TEXT_EMBED_MAP)
    ds_va = E2ESpotStage1Dataset(VALID_GAMES, window_sec=CFG.CAP_WINDOW_SEC, text_embed_map=TEXT_EMBED_MAP)
    dl_tr = DataLoader(ds_tr, batch_size=CFG.S1_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, drop_last=False)

    net = Stage1PretrainModel(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES)
    wrap = wrap_train_model(net)
    base_lrs = [CFG.S1_LR]
    opt = torch.optim.AdamW(unwrap_net(wrap).parameters(), lr=CFG.S1_LR, weight_decay=CFG.S1_WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=CFG.LR_FACTOR, patience=CFG.S1_LR_PATIENCE, min_lr=CFG.MIN_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    hist_rows, start_ep, best_vl, best_ep, no_imp = [], 1, 9e9, 0, 0
    if CLOUD.exists(f"{gh_s1}/last.pth.tar"):
        dl_l = CLOUD.download_file(f"{gh_s1}/last.pth.tar", local_dir=loc_s1)
        old_h = CLOUD.download_json(f"{gh_s1}/history.json", tmp_dir=loc_s1)
        if dl_l and os.path.exists(dl_l):
            ck = torch.load(dl_l, map_location="cpu")
            unwrap_net(wrap).load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_vl = float(ck.get("best_val_loss", 9e9))
            best_ep = int(ck.get("best_ep", 0))
            no_imp = int(ck.get("no_imp", 0))
            if old_h:
                hist_rows = [r for r in old_h.get("epochs", []) if r["epoch"] < start_ep]
            dl_opt = CLOUD.download_file(f"{gh_s1}/opt_resume.pt", local_dir=loc_s1) if CLOUD.exists(f"{gh_s1}/opt_resume.pt") else None
            if dl_opt and os.path.exists(dl_opt):
                opk = torch.load(dl_opt, map_location="cpu")
                opt.load_state_dict(opk["optimizer"])
                sched.load_state_dict(opk["scheduler"])
                if "scaler" in opk:
                    scaler.load_state_dict(opk["scaler"])
            print(f"[RESUME STAGE 1] Tiep tuc tu Epoch {start_ep}/{CFG.S1_EPOCHS}")

    warmup_steps = CFG.S1_WARMUP_EPOCHS * len(dl_tr)
    best_dirty = False
    for ep in range(start_ep, CFG.S1_EPOCHS + 1):
        t0 = time.time()
        wrap.train()
        tr_l = 0.0
        for b_i, (vf, cy, tv) in enumerate(clean_tqdm(dl_tr, desc=f"Stage1_P3 Ep {ep:02d}/{CFG.S1_EPOCHS}")):
            if ep <= CFG.S1_WARMUP_EPOCHS:
                apply_warmup_lr(opt, base_lrs, (ep - 1) * len(dl_tr) + b_i, warmup_steps)
            vf, cy, tv = vf.to(DEVICE, non_blocking=True), cy.to(DEVICE, non_blocking=True), tv.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = wrap(vf, cy, tv).mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unwrap_net(wrap).parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_l += float(loss.item())

        if ep == CFG.S1_WARMUP_EPOCHS:
            set_base_lrs(opt, base_lrs)

        raw = unwrap_net(wrap).eval()
        va_l = 0.0
        with torch.no_grad():
            for vf, cy, tv in dl_va:
                vf, cy, tv = vf.to(DEVICE, non_blocking=True), cy.to(DEVICE, non_blocking=True), tv.to(DEVICE, non_blocking=True)
                va_l += float(wrap(vf, cy, tv).mean().item())
        avg_tr, avg_va = tr_l / max(1, len(dl_tr)), va_l / max(1, len(dl_va))
        if ep > CFG.S1_WARMUP_EPOCHS:
            sched.step(avg_va)
        cur_lr = opt.param_groups[0]["lr"]

        is_b = avg_va < best_vl
        if is_b:
            best_vl, best_ep, no_imp = avg_va, ep, 0
        else:
            no_imp += 1
        print(f"Epoch [{ep:02d}/{CFG.S1_EPOCHS:02d}] | Stage1_P3 | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | lr: {cur_lr:.2e} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")
        hist_rows.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "lr": cur_lr})

        torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "best_val_loss": best_vl, "best_ep": best_ep, "no_imp": no_imp}, last_s1)
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict()}, opt_s1_p)
        if is_b:
            shutil.copy2(last_s1, best_s1)
            best_dirty = True

        es = (no_imp >= CFG.S1_PATIENCE)
        done_flag = es or (ep == CFG.S1_EPOCHS)
        if (ep % 5 == 0) or done_flag:
            CLOUD.upload_file(last_s1, f"{gh_s1}/last.pth.tar")
            CLOUD.upload_file(opt_s1_p, f"{gh_s1}/opt_resume.pt")
            if best_dirty and os.path.exists(best_s1):
                CLOUD.upload_file(best_s1, f"{gh_s1}/best.pth.tar")
                best_dirty = False
        CLOUD.upload_json({"completed": done_flag, "best_ep": best_ep, "best_val_loss": best_vl, "epochs": hist_rows}, f"{gh_s1}/history.json", tmp_dir=loc_s1)
        if es:
            print(f"[EARLY STOP STAGE 1] Dung tai Ep {ep} (Best Ep={best_ep}, ValLoss={best_vl:.4f}).")
            break

    if not os.path.exists(best_s1):
        CLOUD.download_file(f"{gh_s1}/best.pth.tar", local_dir=loc_s1)
    del wrap, net, opt, ds_tr, ds_va
    free_gpu()
    return best_s1

def run_stage2_caption_full(exp_tag, prompt_mode, prompt_dropout):
    gh_dir = f"{CFG.GH_ROOT}/{exp_tag}"
    loc_dir = os.path.join(CFG.WORK_TMP, exp_tag)
    os.makedirs(loc_dir, exist_ok=True)
    sum_sub = f"{gh_dir}/oracle_eval_summary.json"

    if CLOUD.exists(sum_sub) and CLOUD.exists(f"{gh_dir}/best.pth.tar"):
        summ = CLOUD.download_json(sum_sub, tmp_dir=loc_dir)
        if summ and summ.get("completed", False):
            bm = summ["test_metrics"]
            print(f"[SKIP {exp_tag}] Da hoan tat | Oracle Test CIDEr={bm['CIDEr']:.4f} | METEOR={bm['METEOR']:.4f} | Dist2={bm['Distinct_2']:.4f}")
            return summ

    s1_best_p = ensure_stage1_p3_weights()
    ds_tr = E2ESpotCaptionDataset(TRAIN_GAMES, window_sec=CFG.CAP_WINDOW_SEC, prompt_mode=prompt_mode, prompt_dropout=prompt_dropout)
    ds_va = E2ESpotCaptionDataset(VALID_GAMES, window_sec=CFG.CAP_WINDOW_SEC, prompt_mode=prompt_mode, prompt_dropout=0.0)
    ds_te = E2ESpotCaptionDataset(TEST_GAMES,  window_sec=CFG.CAP_WINDOW_SEC, prompt_mode=prompt_mode, prompt_dropout=0.0)
    dl_tr = DataLoader(ds_tr, batch_size=CFG.CAP_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=False)

    net = Stage2CaptionGPT2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES, label_smoothing=CFG.CAP_LABEL_SMOOTHING)
    if s1_best_p and os.path.exists(s1_best_p):
        s1_sd = torch.load(s1_best_p, map_location="cpu")["state_dict"]
        net.load_state_dict({k: v for k, v in s1_sd.items() if k.startswith(("adapter.", "qformer."))}, strict=False)
        print(f"[{exp_tag}] Da nap Adapter+QFormer tu Stage 1 P3.")

    wrap = wrap_train_model(net)
    raw = unwrap_net(wrap)
    vis_params = list(raw.adapter.parameters()) + list(raw.qformer.parameters()) + list(raw.proj.parameters())
    gpt_params = list(raw.gpt2.parameters())
    base_lrs = [CFG.LR_VIS, CFG.LR_GPT]
    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": CFG.LR_VIS, "weight_decay": CFG.CAP_WD},
        {"params": gpt_params, "lr": CFG.LR_GPT, "weight_decay": CFG.CAP_WD},
    ])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=CFG.LR_FACTOR, patience=CFG.CAP_LR_PATIENCE, min_lr=CFG.MIN_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    hist, start_ep, best_vl, best_ep, no_imp = [], 1, 9e9, 0, 0
    last_p = os.path.join(loc_dir, "last.pth.tar")
    best_p = os.path.join(loc_dir, "best.pth.tar")
    opt_p  = os.path.join(loc_dir, "opt_resume.pt")

    if CLOUD.exists(f"{gh_dir}/last.pth.tar"):
        dl_l = CLOUD.download_file(f"{gh_dir}/last.pth.tar", local_dir=loc_dir)
        old_h = CLOUD.download_json(f"{gh_dir}/history.json", tmp_dir=loc_dir)
        if dl_l and os.path.exists(dl_l):
            ck = torch.load(dl_l, map_location="cpu")
            raw.load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_vl = float(ck.get("best_val_loss", 9e9))
            best_ep = int(ck.get("best_ep", 0))
            no_imp = int(ck.get("no_imp", 0))
            if old_h:
                hist = [r for r in old_h if r["epoch"] < start_ep]
            dl_opt = CLOUD.download_file(f"{gh_dir}/opt_resume.pt", local_dir=loc_dir) if CLOUD.exists(f"{gh_dir}/opt_resume.pt") else None
            if dl_opt and os.path.exists(dl_opt):
                opk = torch.load(dl_opt, map_location="cpu")
                opt.load_state_dict(opk["optimizer"])
                sched.load_state_dict(opk["scheduler"])
                if "scaler" in opk:
                    scaler.load_state_dict(opk["scaler"])
            print(f"[RESUME {exp_tag}] Tiep tuc tu Ep {start_ep}/{CFG.CAP_MAX_EPOCHS} (Best ValLoss={best_vl:.4f}, lr_vis={opt.param_groups[0]['lr']:.2e}, lr_gpt={opt.param_groups[1]['lr']:.2e})")

    warmup_steps = CFG.CAP_WARMUP_EPOCHS * len(dl_tr)
    best_dirty = False
    for ep in range(start_ep, CFG.CAP_MAX_EPOCHS + 1):
        t0 = time.time()
        wrap.train()
        tr_l = 0.0
        for b_i, (vf, toks, lmask, _, _) in enumerate(clean_tqdm(dl_tr, desc=f"{exp_tag} Ep {ep:02d}/{CFG.CAP_MAX_EPOCHS}")):
            if ep <= CFG.CAP_WARMUP_EPOCHS:
                apply_warmup_lr(opt, base_lrs, (ep - 1) * len(dl_tr) + b_i, warmup_steps)
            vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = wrap(vf, toks, lmask).mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_l += float(loss.item())

        if ep == CFG.CAP_WARMUP_EPOCHS:
            set_base_lrs(opt, base_lrs)

        wrap.eval()
        va_l = 0.0
        with torch.no_grad():
            for vf, toks, lmask, _, _ in dl_va:
                vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
                va_l += float(wrap(vf, toks, lmask).mean().item())
        avg_tr, avg_va = tr_l / max(1, len(dl_tr)), va_l / max(1, len(dl_va))
        if ep > CFG.CAP_WARMUP_EPOCHS:
            sched.step(avg_va)
        lr_v, lr_g = opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]

        is_b = (avg_va < best_vl) or (best_ep == 0)
        if is_b:
            best_vl, best_ep, no_imp = avg_va, ep, 0
        else:
            no_imp += 1

        elapsed = time.time() - t0
        print(f"Epoch [{ep:02d}/{CFG.CAP_MAX_EPOCHS:02d}] | {exp_tag} | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | lr_v: {lr_v:.2e} lr_g: {lr_g:.2e} | {elapsed:.1f}s {'[*BEST*]' if is_b else ''}")
        hist.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "lr_vis": lr_v, "lr_gpt": lr_g, "time_s": elapsed})

        torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "best_val_loss": best_vl, "best_ep": best_ep, "no_imp": no_imp}, last_p)
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict()}, opt_p)
        if is_b:
            shutil.copy2(last_p, best_p)
            best_dirty = True

        es = (no_imp >= CFG.CAP_PATIENCE)
        if (ep % 5 == 0) or (ep == CFG.CAP_MAX_EPOCHS) or es:
            CLOUD.upload_file(last_p, f"{gh_dir}/last.pth.tar")
            CLOUD.upload_file(opt_p, f"{gh_dir}/opt_resume.pt")
            if best_dirty and os.path.exists(best_p):
                CLOUD.upload_file(best_p, f"{gh_dir}/best.pth.tar")
                best_dirty = False
        CLOUD.upload_json(hist, f"{gh_dir}/history.json", tmp_dir=loc_dir)
        if es:
            print(f"[EARLY STOP {exp_tag}] Dung tai Ep {ep} (Best Ep={best_ep}, ValLoss={best_vl:.4f}).")
            break

    if not os.path.exists(best_p):
        CLOUD.download_file(f"{gh_dir}/best.pth.tar", local_dir=loc_dir)
    raw.load_state_dict(torch.load(best_p, map_location="cpu")["state_dict"])

    refs_va, hyps_va = batched_caption_infer_2gpu(raw, ds_va, prompt_mode=prompt_mode, decode_mode="D1")
    val_m = evaluate_oracle_captioning(refs_va, hyps_va, game_ids=[s["game_id"] for s in ds_va.samples])
    refs_te, hyps_te = batched_caption_infer_2gpu(raw, ds_te, prompt_mode=prompt_mode, decode_mode="D1")
    test_m = evaluate_oracle_captioning(refs_te, hyps_te, game_ids=[s["game_id"] for s in ds_te.samples])

    summary = {
        "exp_id": exp_tag, "prompt_mode": prompt_mode, "prompt_dropout": prompt_dropout,
        "completed": True, "best_epoch": best_ep, "best_val_loss": float(best_vl),
        "val_metrics": val_m, "test_metrics": test_m,
    }
    CLOUD.upload_json(summary, sum_sub, tmp_dir=loc_dir)
    print(f"[{exp_tag} DONE] Val CIDEr={val_m['CIDEr']:.4f} | Test Oracle CIDEr={test_m['CIDEr']:.4f} | METEOR={test_m['METEOR']:.4f} | B4={test_m['Bleu_4']:.4f} | Dist2={test_m['Distinct_2']:.4f}")
    del wrap, net, opt, ds_tr, ds_va, ds_te
    free_gpu()
    return summary

if should_run("S1"):
    ensure_stage1_p3_weights()

FINAL_B_C1_SUMMARY = run_stage2_caption_full("branch_b_c1", "C1", 0.0) if should_run("B_C1") else CLOUD.download_json(f"{CFG.GH_ROOT}/branch_b_c1/oracle_eval_summary.json")
""")

    # ==========================================================================
    # CELL 9: TRAIN BRANCH B STAGE 2 C2 (50 EPOCHS, PATIENCE=10)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: HUẤN LUYỆN NHÁNH B — STAGE 2 EVENT PROMPT C2 (50 EP, PATIENCE=10)
# ==============================================================================
FINAL_B_C2_SUMMARY = run_stage2_caption_full("branch_b_c2", "C2", CFG.C2_PROMPT_DROPOUT) if should_run("B_C2") else CLOUD.download_json(f"{CFG.GH_ROOT}/branch_b_c2/oracle_eval_summary.json")
""")

    # ==========================================================================
    # CELL 10: END-TO-END DVC TEST (98 GAMES) + PER-MATCH LATENCY PROFILING
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 10: END-TO-END DVC (98 TRẬN, 2x T4 SONG SONG) + ĐO ĐỘ TRỄ CHI TIẾT + 0 MB CHECK
# ==============================================================================
import copy

def _sync_cuda(dev):
    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.synchronize(dev)

def summarize_latency(vals_ms):
    arr = np.array(vals_ms, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "min_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "std_ms": 0.0}
    return {
        "n": int(len(arr)),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "std_ms": round(float(np.std(arr)), 2),
    }

def extract_dvc_metrics(res_dvc, div_metrics, n_captions):
    soda_c = res_dvc.get("SODA_c")
    if soda_c is None:
        soda_c = res_dvc.get("SODA_METEOR_f1")
    return {
        "n_captions": int(n_captions),
        "SODA_c": float(soda_c) if soda_c is not None else None,
        "SODA_METEOR_f1": float(res_dvc["SODA_METEOR_f1"]) if res_dvc.get("SODA_METEOR_f1") is not None else None,
        "SODA_Bleu_4_f1": float(res_dvc["SODA_Bleu_4_f1"]) if res_dvc.get("SODA_Bleu_4_f1") is not None else None,
        "SODA_ROUGE_L_f1": float(res_dvc["SODA_ROUGE_L_f1"]) if res_dvc.get("SODA_ROUGE_L_f1") is not None else None,
        "CIDEr": float(res_dvc.get("CIDEr", 0.0)),
        "METEOR": float(res_dvc.get("METEOR", 0.0)),
        "Bleu_4": float(res_dvc.get("Bleu_4", 0.0)),
        "ROUGE_L": float(res_dvc.get("ROUGE_L", 0.0)),
        "Precision": float(res_dvc.get("Precision", 0.0)),
        "Recall": float(res_dvc.get("Recall", 0.0)),
        **div_metrics,
    }

if should_run("DVC"):
    dvc_tmp = os.path.join(CFG.WORK_TMP, "final_dvc_eval")
    os.makedirs(dvc_tmp, exist_ok=True)
    gh_dvc_dir = f"{CFG.GH_ROOT}/dvc_eval"

    # 1. Tải cấu hình & trọng số tốt nhất của Nhánh A
    a_sum = FINAL_A_SUMMARY or CLOUD.download_json(f"{CFG.GH_ROOT}/branch_a/branch_a_final_summary.json", tmp_dir=dvc_tmp)
    a_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/branch_a/best.pth.tar", local_dir=dvc_tmp)
    assert a_sum is not None and a_ckpt_p is not None, "[LOI] Thieu ket qua/checkpoint Nhanh A!"

    W_STAR, TH_STAR, MODE_STAR = a_sum["W_nms"], a_sum["thresh"], a_sum["nms_mode"]
    w_frames = time_to_frame_idx(W_STAR)
    a_sd = torch.load(a_ckpt_p, map_location="cpu")["state_dict"]

    net_a0 = A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2)
    net_a0.load_state_dict(a_sd)
    net_a0.eval()

    n_workers = min(2, max(1, NUM_GPUS))
    warmup_per_gpu = max(1, CFG.LATENCY_WARMUP_GAMES // n_workers)

    def _run_branch_a_worker(dev_idx, indexed_games, w_net):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        w_net = w_net.to(dev).eval()
        recs, lats = [], []
        with torch.no_grad():
            for local_i, (g_id, g) in enumerate(indexed_games):
                _sync_cuda(dev)
                t0 = time.perf_counter()
                h1 = FEAT_POOL.get_full_half(g, 0)
                h2 = FEAT_POOL.get_full_half(g, 1)
                _sync_cuda(dev)
                t1 = time.perf_counter()

                p1 = infer_seq_half_probs(w_net, h1, dev)
                p2 = infer_seq_half_probs(w_net, h2, dev)
                _sync_cuda(dev)
                t2 = time.perf_counter()

                s1 = run_nms_by_mode(p1, w_frames, TH_STAR, nms_mode=MODE_STAR)
                s2 = run_nms_by_mode(p2, w_frames, TH_STAR, nms_mode=MODE_STAR)
                preds = spots_to_predictions(s1, s2, fps=CFG.FPS_E2E)
                _sync_cuda(dev)
                t3 = time.perf_counter()

                recs.append((g_id, g, preds))
                if local_i >= warmup_per_gpu:
                    lats.append({
                        "game": g, "n_spots": len(preds),
                        "T_A_io_ms": (t1 - t0) * 1000.0,
                        "T_A_forward_ms": (t2 - t1) * 1000.0,
                        "T_A_nms_ms": (t3 - t2) * 1000.0,
                        "T_A_total_ms": (t3 - t0) * 1000.0,
                    })
        return recs, lats

    print(f"[LATENCY A] Chay Nhanh A song song {n_workers}x GPU tren 98 tran Test (warmup={warmup_per_gpu}/GPU)...")
    indexed_test = list(enumerate(TEST_GAMES))
    a_game_records, a_lat_rows = [], []
    if n_workers > 1:
        net_a1 = copy.deepcopy(net_a0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_run_branch_a_worker, 0, indexed_test[0::2], net_a0)
            f1 = ex.submit(_run_branch_a_worker, 1, indexed_test[1::2], net_a1)
            r0, l0 = f0.result()
            r1, l1 = f1.result()
        a_game_records.extend(r0 + r1)
        a_lat_rows.extend(l0 + l1)
        del net_a1
    else:
        r0, l0 = _run_branch_a_worker(0, indexed_test, net_a0)
        a_game_records.extend(r0)
        a_lat_rows.extend(l0)

    a_game_records.sort(key=lambda x: x[0])
    a_lat_by_game = {r["game"]: r for r in a_lat_rows}
    del net_a0
    free_gpu()

    latency_report = {
        "device": f"{n_workers}x {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU",
        "warmup_games_excluded": warmup_per_gpu * n_workers,
        "measured_games": len(a_lat_rows),
        "branch_a": {
            "T_A_io_ms": summarize_latency([r["T_A_io_ms"] for r in a_lat_rows]),
            "T_A_forward_ms": summarize_latency([r["T_A_forward_ms"] for r in a_lat_rows]),
            "T_A_nms_ms": summarize_latency([r["T_A_nms_ms"] for r in a_lat_rows]),
            "T_A_total_ms": summarize_latency([r["T_A_total_ms"] for r in a_lat_rows]),
        },
        "dvc_configs": {},
    }

    # 3. Chạy Nhánh B + DVC tổng song song 2x GPU cho 4 cấu hình: {branch_b_c1, branch_b_c2} x {D1, D2}
    final_dvc_results = []
    clip_len_b = time_to_frame_idx(CFG.CAP_WINDOW_SEC)
    for b_tag, p_mode in [("branch_b_c1", "C1"), ("branch_b_c2", "C2")]:
        b_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/{b_tag}/best.pth.tar", local_dir=os.path.join(dvc_tmp, b_tag))
        if not b_ckpt_p:
            print(f"[WARN] Khong tim thay checkpoint {b_tag}, bo qua.")
            continue
        b_sd = torch.load(b_ckpt_p, map_location="cpu")["state_dict"]
        net_b0 = Stage2CaptionGPT2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES, label_smoothing=0.0)
        net_b0.load_state_dict(b_sd)
        net_b0.eval()
        net_b1 = copy.deepcopy(net_b0) if n_workers > 1 else None

        for d_mode in ["D1", "D2"]:
            combo_id = f"Final_A__{b_tag}__{d_mode}"
            combo_out = os.path.join(dvc_tmp, combo_id)
            os.makedirs(combo_out, exist_ok=True)
            bs_gen = CFG.SAMPLE_BATCH_PER_GPU if d_mode == "D1" else CFG.BEAM_BATCH_PER_GPU

            def _run_branch_b_worker(dev_idx, sub_records, w_net):
                dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
                w_net = w_net.to(dev).eval()
                local_lats, local_hyps, local_gids = [], [], []
                with torch.no_grad():
                    for local_i, (g_id, g, preds) in enumerate(sub_records):
                        _sync_cuda(dev)
                        tb0 = time.perf_counter()

                        slices, p_groups = [], defaultdict(list)
                        for c_i, ann in enumerate(preds):
                            h_idx = parse_ann_half_idx(ann)
                            t_sec = parse_ann_timestamp_sec(ann)
                            c_f = time_to_frame_idx(t_sec)
                            slices.append(FEAT_POOL.get_symmetric_slice(g, 0 if h_idx is None else h_idx, c_f, clip_len_b))
                            p_groups[format_event_prompt(ann.get("label", ""), p_mode, 0.0)].append(c_i)

                        _sync_cuda(dev)
                        tb1 = time.perf_counter()

                        t_vis_acc, t_gen_acc = 0.0, 0.0
                        cap_by_idx = {}
                        if len(slices) > 0:
                            for p_str, idxs in p_groups.items():
                                p_t = torch.tensor(GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"}), dtype=torch.long, device=dev).unsqueeze(0)
                                for st in range(0, len(idxs), bs_gen):
                                    sub_i = idxs[st : st + bs_gen]
                                    vf = torch.from_numpy(np.stack([slices[k] for k in sub_i], axis=0)).to(dev)

                                    _sync_cuda(dev)
                                    tv0 = time.perf_counter()
                                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                                        z_vis = w_net.encode_visual_prefix(vf)
                                    _sync_cuda(dev)
                                    tv1 = time.perf_counter()

                                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                                        gen_ids = w_net.generate_from_prefix(z_vis, p_t, decode_mode=d_mode, max_new_tokens=CFG.MAX_NEW_TOKENS)
                                    _sync_cuda(dev)
                                    tv2 = time.perf_counter()

                                    t_vis_acc += (tv1 - tv0) * 1000.0
                                    t_gen_acc += (tv2 - tv1) * 1000.0
                                    for r_i, c_i in enumerate(sub_i):
                                        cap_by_idx[c_i] = decode_gpt_ids(gen_ids[r_i].cpu()) or CFG.FALLBACK_CAPTION

                        tp0 = time.perf_counter()
                        out_preds = []
                        for c_i, ann in enumerate(preds):
                            item = dict(ann)
                            cmt = cap_by_idx.get(c_i, CFG.FALLBACK_CAPTION)
                            item["comment"] = cmt
                            out_preds.append(item)
                            local_hyps.append((g_id, c_i, cmt))
                        gf = os.path.join(combo_out, g.replace("\\", "/").strip("/"))
                        os.makedirs(gf, exist_ok=True)
                        with open(os.path.join(gf, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                            json.dump({"UrlLocal": g, "predictions": out_preds}, f, indent=2)
                        tp1 = time.perf_counter()

                        if local_i >= warmup_per_gpu and g in a_lat_by_game:
                            a_row = a_lat_by_game[g]
                            t_slice_ms = (tb1 - tb0) * 1000.0
                            t_b_total = t_slice_ms + t_vis_acc + t_gen_acc
                            t_pack_ms = (tp1 - tp0) * 1000.0
                            t_dvc_total = a_row["T_A_total_ms"] + t_b_total + t_pack_ms
                            local_lats.append({
                                "n_captions": len(preds),
                                "T_B_slice_ms": t_slice_ms,
                                "T_B_visual_ms": t_vis_acc,
                                "T_B_gpt_gen_ms": t_gen_acc,
                                "T_B_total_ms": t_b_total,
                                "T_pack_ms": t_pack_ms,
                                "T_DVC_total_ms": t_dvc_total,
                                "ms_per_caption": (t_b_total / max(1, len(preds))),
                            })
                return local_lats, local_hyps

            b_lat_rows, raw_hyps = [], []
            if net_b1 is not None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(_run_branch_b_worker, 0, a_game_records[0::2], net_b0)
                    f1 = ex.submit(_run_branch_b_worker, 1, a_game_records[1::2], net_b1)
                    bl0, bh0 = f0.result()
                    bl1, bh1 = f1.result()
                b_lat_rows.extend(bl0 + bl1)
                raw_hyps.extend(bh0 + bh1)
            else:
                bl0, bh0 = _run_branch_b_worker(0, a_game_records, net_b0)
                b_lat_rows.extend(bl0)
                raw_hyps.extend(bh0)

            raw_hyps.sort(key=lambda x: (x[0], x[1]))
            all_gids = [x[0] for x in raw_hyps]
            all_hyps = [x[2] for x in raw_hyps]

            latency_report["dvc_configs"][combo_id] = {
                "T_B_slice_ms": summarize_latency([r["T_B_slice_ms"] for r in b_lat_rows]),
                "T_B_visual_ms": summarize_latency([r["T_B_visual_ms"] for r in b_lat_rows]),
                "T_B_gpt_gen_ms": summarize_latency([r["T_B_gpt_gen_ms"] for r in b_lat_rows]),
                "T_B_total_ms": summarize_latency([r["T_B_total_ms"] for r in b_lat_rows]),
                "T_pack_ms": summarize_latency([r["T_pack_ms"] for r in b_lat_rows]),
                "T_DVC_total_ms": summarize_latency([r["T_DVC_total_ms"] for r in b_lat_rows]),
                "ms_per_caption": summarize_latency([r["ms_per_caption"] for r in b_lat_rows]),
            }

            dvc_zip = zip_prediction_dir(combo_out, os.path.join(dvc_tmp, f"{combo_id}_results_dense_captioning_test.zip"), "results_dense_captioning.json")
            res_dvc = quiet_call(
                evaluate_dvc,
                SoccerNet_path=CFG.LABELS_DIR, Predictions_path=dvc_zip, split=["test"],
                version=2, prediction_file="results_dense_captioning.json", window_size=30, include_SODA=True,
            )
            div = compute_diversity_metrics(all_hyps, game_ids=all_gids)
            metrics_row = {"combo_id": combo_id, "prompt_mode": p_mode, "decode_mode": d_mode, **extract_dvc_metrics(res_dvc, div, len(all_hyps))}
            final_dvc_results.append(metrics_row)

            CLOUD.upload_file(dvc_zip, f"{gh_dvc_dir}/{combo_id}_results_dense_captioning_test.zip")
            CLOUD.upload_json(metrics_row, f"{gh_dvc_dir}/{combo_id}_metrics.json", tmp_dir=dvc_tmp)

            lt = latency_report["dvc_configs"][combo_id]["T_DVC_total_ms"]
            lb = latency_report["dvc_configs"][combo_id]["T_B_total_ms"]
            la = latency_report["branch_a"]["T_A_total_ms"]
            print(
                f"[DVC {combo_id}] SODA_c={metrics_row['SODA_c']} | CIDEr@30={metrics_row['CIDEr']:.4f} | "
                f"METEOR@30={metrics_row['METEOR']:.4f} | B4@30={metrics_row['Bleu_4']:.4f} | Dist2={metrics_row['Distinct_2']:.4f} | "
                f"Latency(mean/min/max): A={la['mean_ms']:.0f}/{la['min_ms']:.0f}/{la['max_ms']:.0f}ms | "
                f"B={lb['mean_ms']:.0f}/{lb['min_ms']:.0f}/{lb['max_ms']:.0f}ms | "
                f"Total={lt['mean_ms']:.0f}/{lt['min_ms']:.0f}/{lt['max_ms']:.0f}ms"
            )
            shutil.rmtree(combo_out, ignore_errors=True)
            if os.path.exists(dvc_zip):
                os.remove(dvc_zip)

        del net_b0
        if net_b1 is not None:
            del net_b1
        free_gpu()

    CLOUD.upload_json(latency_report, f"{gh_dvc_dir}/latency_benchmark_98_games.json", tmp_dir=dvc_tmp)
    CLOUD.upload_json({"branch_a": a_sum, "branch_b_c1": FINAL_B_C1_SUMMARY, "branch_b_c2": FINAL_B_C2_SUMMARY, "dvc_results": final_dvc_results}, f"{gh_dvc_dir}/final_dvc_summary.json", tmp_dir=dvc_tmp)

if os.path.exists("/kaggle/working"):
    reg_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk("/kaggle/working", followlinks=False)
        for fn in fns if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"[ZERO-DISK CHECK] /kaggle/working/ = {reg_bytes} Bytes ({reg_bytes / (1024**2):.2f} MB)")
print("[HOAN TAT] Da chay xong toan bo pipeline Full 50 Epochs + End-to-End DVC + Latency Benchmark!")
""")

    if ast_errors:
        for idx, err in ast_errors:
            print(f"[AST ERROR] Cell {idx}: {err}")
        raise SystemExit(1)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "notebooks",
        "03_production_50ep",
        "01_final_full_50ep_dvc.ipynb",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)

    print(f"[BUILD OK] Da tao thanh cong {out_path} ({len(cells)} cells, AST 100% PASS)")


if __name__ == "__main__":
    build_notebook()
