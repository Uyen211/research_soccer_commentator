#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tự động sinh Kaggle Notebook 1 (99% Ready-to-Run):
09_NB1_E2ESpot_Baseline_and_BranchA.ipynb

Phạm vi:
1. Bổ sung SODA_c cho DeLTA-Lab Baidu (evaluate_dvc include_SODA=True).
2. Bước 1 (Nhánh A Action Spotting — 9 models):
   - 1A.1 (4 models): A1 (Linear), A2 (MLP), A3-k5 (Conv1D), A3-k9 (Conv1D) dưới Weighted CE + R1 (±1f)
   - 1A.2 (3 models): Top-2 x Focal Loss + Top-1 x R0
   - 1A.3 (2 models): Tinh chỉnh (LR, WD) cho Top-1 + Quét lưới Actionness Greedy NMS (4 x 17)
3. Đóng gói & xuất bản Top-3 Nhánh A (A_top1, A_top2, A_top3) lên HF Repo `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.
(Lưu ý: `B0_full` chuẩn DeLTA-Lab gốc đã được tách riêng sang `00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`.)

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
    add_md(r"""# ⚽ NOTEBOOK 1: Nhánh A Action Spotting (E2E-Spot 736d @ 2.0833 FPS)
## Thực Nghiệm Độc Lập Trên 100% Train, Early Stopping & Chọn NMS Trên Valid (92 Trận), Chấm 1 Lần Trên Test (98 Trận)

> **Phạm vi thực thi của Notebook 1:**
> 1. **Mốc đối chứng Baidu (`SODA_c`):** Bổ sung chỉ số `SODA_c` cho submission của DeLTA-Lab Baidu (`include_SODA=True`).
> 2. **Bước 1 (Nhánh A Action Spotting — 9 models):** *(Lưu ý: `B0_full` DeLTA-Lab chuẩn gốc đã được tách riêng sang `00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`)*
>    * **Đợt `1A.1` (4 models):** So sánh `A1` (Frame Linear), `A2` (Frame MLP), `A3-k5` (Local Conv1D `±1.0s`), `A3-k9` (Local Conv1D `±1.9s`) dưới `L1 Weighted CE + R1 (±1f)`.
>    * **Đợt `1A.2` (3 models):** `Top-2 × L2 Focal Loss (gamma=2.0)` + `Top-1 × R0 (0-frame)`.
>    * **Đợt `1A.3` (2 models + NMS Grid Search trên Valid):** Tinh chỉnh `(LR, WD)` cho Top-1; quét lưới `Actionness Greedy NMS` (`W_nms ∈ {10,15,20,30}s × thresh ∈ [0.10..0.90]`) & đối chứng `Class-wise NMS` trên **`92` trận `Valid`**, rồi khóa ngưỡng chấm **`98` trận `Test`**.
> 3. **Đầu ra chuyển tiếp sang Notebook 2:** Leaderboard Nhánh A + `factor_ablation_summary.json` + gói **`Top-3 Nhánh A` (`A_top1`, `A_top2`, `A_top3`)** trên 98 trận Test lưu tại `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.""")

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

# 3. Monkey-patch Python 3.13 multiprocessing & NLGEval Java SPICE dependency (idempotent)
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

# 5. Xác thực GitHub Repo & Releases qua Kaggle/Colab Secrets (GITHUB_TOKEN) & CloudSyncManager
import subprocess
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
    raise RuntimeError("[LOI XAC THUC] Thieu GITHUB_TOKEN trong Secrets/Env! Hay gan Secret GITHUB_TOKEN truoc khi chay.")
os.environ["GITHUB_TOKEN"] = GITHUB_TOKEN

class CloudSyncManager:
    HEAVY_EXTS = (".pth.tar", ".pt", ".pth", ".ckpt", ".zip", ".tar.gz", ".bin", ".safetensors", ".onnx")
    MAX_GIT_BYTES = 45 * 1024 * 1024  # 45 MB (< 100 MB limit cua GitHub)
    RELEASE_GROUPS = [
        ("step0_b0_full/", "step0-b0-full", "Step 0: B0_full Baseline"),
        ("step1_branch_a_spotting/runs/", "step1-branch-a", "Step 1: Branch A Spotting"),
        ("step1_branch_a_spotting/", "step1-branch-a", "Step 1: Branch A Spotting"),
        ("step2_branch_b_captioning/stage1_cache/", "step2-branch-b-stage1", "Step 2: Branch B Stage 1"),
        ("step2_branch_b_captioning/runs/", "step2-branch-b", "Step 2: Branch B Captioning"),
        ("step2_branch_b_captioning/", "step2-branch-b", "Step 2: Branch B Captioning"),
        ("step3_cross_dvc_3x3/", "step3-cross-dvc", "Step 3: Cross DVC 3x3"),
    ]

    def __init__(self, repo_id="Uyen211/SoccerNet-DeLTA-E2ESpot-Models", token="", local_repo_dir="/tmp/gh_repo_sync"):
        self.repo_id = repo_id
        self.token = token
        self.local_repo_dir = local_repo_dir
        self.remote_url = f"https://x-access-token:{token}@github.com/{repo_id}.git"
        self.api_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }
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
                rel_name = subpath[len(prefix):].replace("/", "__")
                return tag, title, rel_name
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
                json={
                    "tag_name": tag,
                    "name": title,
                    "body": f"Automated checkpoints for {title}.",
                    "draft": False,
                    "prerelease": False,
                },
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
                rel = os.path.relpath(os.path.join(root, fn), self.local_repo_dir).replace("\\", "/")
                repo_files.add(rel)
        self.repo_files = repo_files

        releases_by_tag = {}
        assets_by_tag = {}
        page = 1
        while True:
            r = requests.get(
                f"https://api.github.com/repos/{self.repo_id}/releases?per_page=100&page={page}",
                headers=self.api_headers,
                timeout=30,
            )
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
                        requests.delete(
                            f"https://api.github.com/repos/{self.repo_id}/releases/assets/{old_id}",
                            headers=self.api_headers,
                            timeout=30,
                        )
                    upload_url = rel["upload_url"].split("{")[0]
                    up_headers = {
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/octet-stream",
                        "Accept": "application/vnd.github+json",
                    }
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
                    st = self._run_git(["git", "status", "--porcelain"])
                    if st.stdout.strip():
                        self._run_git(["git", "commit", "-m", f"Update {subpath}"])
                        push_res = self._run_git(["git", "push", "-u", "origin", "main"], check=False)
                        if push_res.returncode != 0:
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

    def copy_files(self, src_subpath, dest_subpaths, fallback_local_files=None):
        src_subpath = src_subpath.lstrip("/")
        dests = [d.lstrip("/") for d in dest_subpaths]
        if fallback_local_files and all(os.path.exists(lf) for lf in fallback_local_files):
            ok = True
            for lf, d in zip(fallback_local_files, dests):
                ok = self.upload_file(lf, d) and ok
            return ok
        src_local = self.download_file(src_subpath, local_dir="/tmp/gh_copy_tmp")
        if src_local and os.path.exists(src_local):
            ok = True
            for d in dests:
                ok = self.upload_file(src_local, d) and ok
            return ok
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
                asset_url = tag_assets[aname]["url"]
                dl_headers = {
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/octet-stream",
                }
                with requests.get(asset_url, headers=dl_headers, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(out_p, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                return out_p
            if subpath in self.repo_files:
                repo_p = os.path.join(self.local_repo_dir, subpath)
                if os.path.exists(repo_p):
                    shutil.copy2(repo_p, out_p)
                    return out_p
        except Exception as e:
            print(f"[GH WARN] Download that bai {subpath}: {e}")
        return None

    def upload_json(self, obj, subpath, tmp_dir="/tmp/nb1_runs"):
        os.makedirs(tmp_dir, exist_ok=True)
        local_p = os.path.join(tmp_dir, subpath.replace("/", "__"))
        with open(local_p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        return self.upload_file(local_p, subpath)

    def download_json(self, subpath, tmp_dir="/tmp/gh_downloads"):
        p = self.download_file(subpath, local_dir=tmp_dir)
        if p and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

CLOUD = CloudSyncManager(repo_id="Uyen211/SoccerNet-DeLTA-E2ESpot-Models", token=GITHUB_TOKEN)
print("[INIT] Hoan tat Cell 1: Zero-Disk /tmp/ + Clean Stdout Logger + GitHub CloudSyncManager san sang.")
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
    GH_OUTPUT_REPO="Uyen211/SoccerNet-DeLTA-E2ESpot-Models",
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

    # Bước 1: Nhánh A Action Spotting (9 models) — Early Stopping trên Valid (92 trận)
    SPOT_MAX_EPOCHS=25,
    SPOT_PATIENCE=5,
    SPOT_CHUNK_LEN=256,
    SPOT_CHUNK_STRIDE=192,   # Gối đầu 64 frames (~30.7s) tránh cắt biên Conv1D
    SPOT_BATCH_SIZE=64,      # 32 / GPU trên 2x T4
    SPOT_EVAL_CHUNK=1024,
    SPOT_EVAL_OVERLAP=16,

    # Quét lưới Actionness Greedy NMS & a_mAP
    AMAP_NMS_THRESH=0.01,    # Ngưỡng gần 0 để giữ trọn PR curve khi tính average_mAP chuẩn SoccerNet
    NMS_WINDOWS_SEC=[10, 15, 20, 30],
    NMS_THRESHOLDS=[0.05, 0.08] + [round(float(x), 2) for x in np.arange(0.10, 0.91, 0.05)],
    PROBE_NMS_WINDOW=30,
    PROBE_NMS_THRESH=0.50,
    MIN_SPOTS_PER_GAME=20.0,
    MAX_SPOTS_PER_GAME=220.0,

    # Điều khiển chạy chọn lọc nếu cần tách phiên: None = chạy tất cả, hoặc set như {"BAIDU", "1A1", "1A2", "1A3"}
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
        return WeightedSequenceCELoss(num_classes=n_cls, fg_weight=10.0)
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
    Actionness Greedy NMS chuẩn DeLTA-Lab Kaggle:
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

def classwise_greedy_nms(probs_16, window_frames, thresh):
    '''
    Class-wise Greedy NMS chuẩn mã nguồn gốc soccernet-caption-deltalab/train.py:
    Quét Greedy NMS độc lập trên từng kênh lớp (0..14) để pha bóng sống và sự kiện kế cận không triệt tiêu nhau.
    '''
    if probs_16.shape[0] == 0:
        return []
    act_probs = probs_16[:, 1:]
    half_w = max(1, int(window_frames) // 2)
    n_f, n_cls = act_probs.shape
    spots = []
    for c_idx in range(n_cls):
        tmp = act_probs[:, c_idx].astype(np.float32).copy()
        while True:
            max_val = float(np.max(tmp))
            if max_val < thresh:
                break
            max_idx = int(np.argmax(tmp))
            spots.append((max_idx, max_val, c_idx))
            tmp[max(0, max_idx - half_w) : min(n_f, max_idx + half_w)] = -1.0
    spots.sort(key=lambda x: x[0])
    return spots

def fg_actionness_greedy_nms(probs_16, window_frames, thresh):
    '''
    Foreground Actionness Greedy NMS:
    - actionness[t] = 1.0 - probs_16[t, 0] (tong xac suat co su kien, tranh bi chia nho qua 15 lop)
    - cls_id[t] = argmax(probs_16[t, 1:]) (0..14)
    '''
    if probs_16.shape[0] == 0:
        return []
    act_probs = probs_16[:, 1:]
    scores = (1.0 - probs_16[:, 0]).astype(np.float32)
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

def run_nms_by_mode(probs_16, window_frames, thresh, nms_mode="actionness"):
    if nms_mode == "classwise":
        return classwise_greedy_nms(probs_16, window_frames, thresh)
    if nms_mode == "fg_actionness":
        return fg_actionness_greedy_nms(probs_16, window_frames, thresh)
    return actionness_greedy_nms(probs_16, window_frames, thresh)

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

def evaluate_spotting_from_probs(
    game_probs_list, test_ds, window_sec=30, thresh=0.5, save_dir=None,
    compute_amap=True, nms_mode="actionness", amap_thresh=CFG.AMAP_NMS_THRESH
):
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
            spots = run_nms_by_mode(p_arr, window_frames=w_frames, thresh=thresh, nms_mode=nms_mode)
            p_times = []
            for f_idx, conf, cls_0_14 in spots:
                t_sec = f_idx / fps
                p_times.append(t_sec)
                sec_total = int(round(t_sec))
                minute = sec_total // 60
                sec = sec_total % 60
                json_data["predictions"].append({
                    "gameTime": f"{h_idx + 1} - {minute:02d}:{sec:02d}",
                    "label": INV_DICT_EVENT.get(cls_0_14, ""),
                    "position": str(int(round(t_sec * 1000.0))),
                    "half": str(h_idx + 1),
                    "confidence": f"{conf:.4f}",
                })
            pred_times_by_gh[(g, h_idx)] = p_times

            # Tính a_mAP trên phổ đầy đủ (thresh=amap_thresh ~ 0.01) để không cắt cụt đường cong PR
            if compute_amap:
                eff_amap_th = min(float(thresh), float(amap_thresh))
                amap_spots = spots if float(thresh) <= float(amap_thresh) else run_nms_by_mode(
                    p_arr, window_frames=w_frames, thresh=eff_amap_th, nms_mode=nms_mode
                )
                for f_idx, conf, cls_0_14 in amap_spots:
                    fi_v = min(max(0, f_idx), vector_size - 1)
                    if conf > pred_vecs[h_idx][fi_v, cls_0_14]:
                        pred_vecs[h_idx][fi_v, cls_0_14] = conf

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
        "nms_mode": nms_mode,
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
    - Auto-Resume đầy đủ (kể cả no_improve & opt_resume.pt trên HF).
    - Early Stopping & chọn best.pth.tar HOÀN TOÀN trên 92 trận VALID (Val a_mAP + 0.25*Val F1@30s), KHÔNG rò rỉ Test.
    - Sau khi dừng mới tải best.pth.tar chấm ĐÚNG 1 LẦN trên 98 trận Test.
    '''
    hf_dir = f"step1_branch_a_spotting/runs/{exp_id}"
    local_dir = os.path.join(CFG.WORK_TMP, exp_id)
    os.makedirs(local_dir, exist_ok=True)

    if CLOUD.exists(f"{hf_dir}/history.json") and CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        hist_obj = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if hist_obj and hist_obj.get("completed", False):
            print(f"[SKIP] {exp_id} da hoan tat tren HF | Val a_mAP={hist_obj.get('best_val_a_mAP', 0):.4f} | Test a_mAP={hist_obj['best_a_mAP']:.4f} | F1@30s={hist_obj['best_f1_30s']:.4f}")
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
    best_val_score = -1.0
    best_val_a_map = 0.0
    best_val_f1_30s = 0.0
    best_val_spg = 0.0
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
            best_val_score = float(ck.get("best_val_score", -1.0))
            best_val_a_map = float(ck.get("best_val_a_mAP", 0.0))
            best_val_f1_30s = float(ck.get("best_val_f1_30s", 0.0))
            best_val_spg = float(ck.get("best_val_spg", 0.0))
            best_ep = int(ck.get("best_ep", 0))
            no_improve = int(ck.get("no_improve", 0))
            best_probe_th = float(ck.get("best_probe_th", 0.5))
            if hist_old:
                history = [r for r in hist_old.get("epochs", []) if r["epoch"] < start_ep]
            dl_opt = CLOUD.download_file(f"{hf_dir}/opt_resume.pt", local_dir=local_dir) if CLOUD.exists(f"{hf_dir}/opt_resume.pt") else opt_local
            if dl_opt and os.path.exists(dl_opt):
                opt_ck = torch.load(dl_opt, map_location="cpu")
                optimizer.load_state_dict(opt_ck["optimizer"])
                scheduler.load_state_dict(opt_ck["scheduler"])
            else:
                for _ in range((start_ep - 1) * len(train_loader)):
                    scheduler.step()
            print(f"[RESUME {exp_id}] Tiep tuc tu Epoch {start_ep}/{max_epochs} (Best Val a_mAP={best_val_a_map:.4f}, no_imp={no_improve})")

    summary_obj = {}
    best_dirty = False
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

        # Chấm Early Stopping trên 92 trận VALID (KHÔNG dùng Test!)
        raw_net = unwrap_net(wrapped)
        val_probs = infer_spotting_probs_98_games(raw_net, VAL_SPOT_DS, is_sequence_model=True)
        probe_cands = []
        for th_probe in [0.08, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
            m_probe = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=th_probe, save_dir=None, compute_amap=False)
            probe_cands.append((abs(m_probe["spots_per_game"] - 80.0), m_probe["F1_30s"], th_probe))
        probe_th = min(probe_cands, key=lambda t: (-t[1], t[0]))[2]
        val_ep_res = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=probe_th, save_dir=None, compute_amap=True)
        del val_probs

        # Early Stopping & chọn best.pth.tar thuần theo Val a_mAP (chuẩn B0_full, không bị nhiễu bởi F1 ở ngưỡng thô)
        cur_score = val_ep_res["a_mAP"]
        is_best = cur_score > best_val_score
        if is_best:
            best_val_score = cur_score
            best_val_a_map = val_ep_res["a_mAP"]
            best_val_f1_30s = val_ep_res["F1_30s"]
            best_val_spg = val_ep_res["spots_per_game"]
            best_probe_th = probe_th
            best_ep = epoch
            no_improve = 0
        else:
            no_improve += 1

        elapsed = time.time() - t0
        tag = "[*BEST*]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{max_epochs:02d}] | {exp_id} | "
            f"Loss: {avg_tr_loss:.4f} | Val a_mAP: {val_ep_res['a_mAP']:.4f} | "
            f"Val F1@30s: {val_ep_res['F1_30s']:.4f} | Spots/G: {val_ep_res['spots_per_game']:.1f} (th={probe_th:.2f}) | {elapsed:.1f}s {tag}"
        )

        rec = {"epoch": epoch, "train_loss": float(avg_tr_loss), **{f"val_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in val_ep_res.items()}, "time_s": float(elapsed)}
        history.append(rec)

        clean_sd = {k: v.cpu() for k, v in raw_net.state_dict().items()}
        torch.save({
            "epoch": epoch, "state_dict": clean_sd, "arch_name": arch_name,
            "best_val_score": best_val_score, "best_val_a_mAP": best_val_a_map,
            "best_val_f1_30s": best_val_f1_30s, "best_val_spg": best_val_spg,
            "best_ep": best_ep, "no_improve": no_improve, "best_probe_th": best_probe_th,
        }, last_ckpt_local)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, opt_local)

        if is_best:
            shutil.copy2(last_ckpt_local, best_ckpt_local)
            best_dirty = True

        early_stopped = (no_improve >= patience)
        should_sync_ckpt = (epoch % 5 == 0) or (epoch == max_epochs) or early_stopped
        if should_sync_ckpt:
            CLOUD.upload_file(last_ckpt_local, f"{hf_dir}/last.pth.tar")
            CLOUD.upload_file(opt_local, f"{hf_dir}/opt_resume.pt")
            if best_dirty and os.path.exists(best_ckpt_local):
                CLOUD.upload_file(best_ckpt_local, f"{hf_dir}/best.pth.tar")
                best_dirty = False

        summary_obj = {
            "exp_id": exp_id, "arch_name": arch_name, "loss_name": loss_name, "radius": radius,
            "lr": lr, "wd": wd, "completed": False,
            "best_epoch": best_ep, "best_val_score": float(best_val_score),
            "best_val_a_mAP": float(best_val_a_map), "best_val_f1_30s": float(best_val_f1_30s),
            "best_val_spg": float(best_val_spg), "best_probe_th": float(best_probe_th), "epochs": history,
        }
        CLOUD.upload_json(summary_obj, f"{hf_dir}/history.json", tmp_dir=local_dir)

        if early_stopped:
            print(f"[EARLY STOP] {exp_id} dung som tai Epoch {epoch} (Best Ep={best_ep}, Val a_mAP={best_val_a_map:.4f}).")
            break

    # Chấm ĐÚNG 1 LẦN trên VALID & TEST bằng best.pth.tar
    if os.path.exists(best_ckpt_local):
        raw_net.load_state_dict(torch.load(best_ckpt_local, map_location="cpu")["state_dict"])
    elif CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        bp = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=local_dir)
        if bp and os.path.exists(bp):
            raw_net.load_state_dict(torch.load(bp, map_location="cpu")["state_dict"])

    val_probs = infer_spotting_probs_98_games(raw_net, VAL_SPOT_DS, is_sequence_model=True)
    val_res = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=best_probe_th, save_dir=None, compute_amap=True)
    del val_probs

    test_probs = infer_spotting_probs_98_games(raw_net, TEST_SPOT_DS, is_sequence_model=True)
    test_res = evaluate_spotting_from_probs(test_probs, TEST_SPOT_DS, window_sec=CFG.PROBE_NMS_WINDOW, thresh=best_probe_th, save_dir=None, compute_amap=True)
    del test_probs

    summary_obj.update({
        "completed": True,
        "val_metrics": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in val_res.items()},
        "test_metrics": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in test_res.items()},
        "best_a_mAP": float(test_res["a_mAP"]),
        "best_f1_30s": float(test_res["F1_30s"]),
        "best_f1_5s": float(test_res["F1_5s"]),
        "best_spg": float(test_res["spots_per_game"]),
    })
    print(f"\n[HOAN THANH {exp_id}] Val a_mAP={val_res['a_mAP']:.4f} | Test (th={best_probe_th:.2f}): a_mAP={test_res['a_mAP']:.4f}, F1@30s={test_res['F1_30s']:.4f}, Spots/G={test_res['spots_per_game']:.1f}")

    CLOUD.upload_json(summary_obj, f"{hf_dir}/history.json", tmp_dir=local_dir)
    del wrapped, net, optimizer, ds_train
    free_gpu()
    shutil.rmtree(local_dir, ignore_errors=True)
    return summary_obj

print("[ENGINE] Da khoi tao xong Engine Huan luyen & Danh gia Dual GPU.")
""")

    # ==========================================================================
    # CELL 9: LOAD B0_FULL REFERENCE FROM HF HUB (TRAINED IN STANDALONE NB 00)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: NẠP MỐC ĐỐI CHỨNG B0_FULL TỪ HF HUB (ĐÃ TÁCH SANG NOTEBOOK 00 ĐỘC LẬP)
# ==============================================================================
B0_HF_DIR = "step0_b0_full"
B0_EVAL_PATH = f"{B0_HF_DIR}/b0_full_evaluation_results.json"
B0_RESULTS = CLOUD.download_json(B0_EVAL_PATH) if CLOUD.exists(B0_EVAL_PATH) else None

if B0_RESULTS is not None:
    print(f"[B0_REF] Da nap ket qua B0_full tu HF -> Spot a_mAP={B0_RESULTS['spotting'].get('a_mAP', 0):.4f} | Oracle CIDEr={B0_RESULTS['oracle_gt'].get('CIDEr', 0):.4f} | DVC CIDEr@30={B0_RESULTS['dvc'].get('CIDEr', 0):.4f}")
else:
    print("[B0_REF] Chua co ket qua B0_full tren HF (co the chay 00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb doc lap sau). Tiep tuc chay Nhanh A...")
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

res_1a1_sorted = sorted(res_1a1, key=lambda x: (x.get("best_val_a_mAP", 0.0), x.get("best_val_f1_30s", 0.0)), reverse=True)
top2_1a1 = res_1a1_sorted[:2] if len(res_1a1_sorted) >= 2 else res_1a1_sorted
print(f"[1A.1 RANK (on Valid)] Top-2 kien truc: {[ (r['arch_name'], round(r.get('best_val_a_mAP', 0), 4), round(r.get('best_val_f1_30s', 0), 4)) for r in top2_1a1 ]}")

# --- ĐỢT 1A.2 (3 models): Top-2 x L2_Focal + Top-1 x R0 ---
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

all_1a1_1a2 = sorted(res_1a1 + res_1a2, key=lambda x: (x.get("best_val_a_mAP", 0.0), x.get("best_val_f1_30s", 0.0)), reverse=True)
winner_1a2 = all_1a1_1a2[0] if all_1a1_1a2 else None
if winner_1a2:
    print(f"[1A.2 WINNER (on Valid)] Chot Top-1 (arch*, loss*, radius*): {winner_1a2['exp_id']} -> arch={winner_1a2['arch_name']}, loss={winner_1a2['loss_name']}, R={winner_1a2['radius']} (Val a_mAP={winner_1a2.get('best_val_a_mAP', 0):.4f})")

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

# --- Quét lưới Actionness Greedy NMS (4 x 17) & đối chứng Class-wise NMS trên 92 trận VALID ---
top_candidates_for_nms = sorted(BRANCH_A_RUNS, key=lambda x: (x.get("best_val_a_mAP", 0.0), x.get("best_val_f1_30s", 0.0)), reverse=True)[:5]
NMS_BEST_BY_RUN = {}

for rank_cand, cand in enumerate(top_candidates_for_nms):
    exp_id = cand["exp_id"]
    hf_dir = f"step1_branch_a_spotting/runs/{exp_id}"
    if CLOUD.exists(f"{hf_dir}/nms_grid_search.json"):
        nms_obj = CLOUD.download_json(f"{hf_dir}/nms_grid_search.json")
        if nms_obj and "best" in nms_obj and "best_val" in nms_obj:
            NMS_BEST_BY_RUN[exp_id] = nms_obj
            print(f"[NMS SKIP] {exp_id} da co nms_grid_search.json -> best Test (W={nms_obj['best']['W_nms']}s, th={nms_obj['best']['thresh']:.2f}, mode={nms_obj['best'].get('nms_mode','actionness')}, a_mAP={nms_obj['best']['a_mAP']:.4f})")
            continue

    print(f"[NMS GRID (Valid)] Dang quet luoi {len(CFG.NMS_WINDOWS_SEC)}x{len(CFG.NMS_THRESHOLDS)} tren 92 tran Valid cho {exp_id}...")
    tmp_nms = os.path.join(CFG.WORK_TMP, f"nms_{exp_id}")
    ckpt_p = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=tmp_nms)
    net = build_branch_a_model(cand["arch_name"]).to(DEVICE)
    net.load_state_dict(torch.load(ckpt_p, map_location=DEVICE)["state_dict"])

    val_probs = infer_spotting_probs_98_games(net, VAL_SPOT_DS, is_sequence_model=True)
    fast_grid = []
    for w_s in CFG.NMS_WINDOWS_SEC:
        for th in CFG.NMS_THRESHOLDS:
            m_fast = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=w_s, thresh=th, save_dir=None, compute_amap=False, nms_mode="actionness")
            fast_grid.append(m_fast)

    # Đối chứng thêm fg_actionness (1 - P(BG)) & Class-wise NMS trên Valid
    fg_grid = []
    for w_s in [15, 20, 30]:
        for th in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]:
            m_fg = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=w_s, thresh=th, save_dir=None, compute_amap=False, nms_mode="fg_actionness")
            fg_grid.append(m_fg)

    classwise_grid = []
    if rank_cand < 2:
        for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            m_cw = evaluate_spotting_from_probs(val_probs, VAL_SPOT_DS, window_sec=30, thresh=th, save_dir=None, compute_amap=False, nms_mode="classwise")
            classwise_grid.append(m_cw)

    all_grid = fast_grid + fg_grid + classwise_grid
    valid_pts = [g for g in all_grid if CFG.MIN_SPOTS_PER_GAME <= g["spots_per_game"] <= CFG.MAX_SPOTS_PER_GAME]
    shortlist = sorted(valid_pts or all_grid, key=lambda x: (x["F1_30s"], -abs(x["spots_per_game"] - 80.0)), reverse=True)[:8]

    full_val_evals = []
    for pt in shortlist:
        full_m = evaluate_spotting_from_probs(
            val_probs, VAL_SPOT_DS, window_sec=pt["W_nms"], thresh=pt["thresh"],
            save_dir=None, compute_amap=True, nms_mode=pt.get("nms_mode", "actionness")
        )
        full_val_evals.append(full_m)
    del val_probs

    best_val_pt = max(full_val_evals, key=lambda x: (x["F1_30s"], x["a_mAP"]))
    # Khóa (W*, th*, nms_mode*) từ Valid để chấm ĐÚNG 1 LẦN trên 98 trận Test
    test_probs = infer_spotting_probs_98_games(net, TEST_SPOT_DS, is_sequence_model=True)
    best_test_pt = evaluate_spotting_from_probs(
        test_probs, TEST_SPOT_DS, window_sec=best_val_pt["W_nms"], thresh=best_val_pt["thresh"],
        save_dir=None, compute_amap=True, nms_mode=best_val_pt.get("nms_mode", "actionness")
    )
    del test_probs

    nms_obj = {
        "exp_id": exp_id, "best": best_test_pt, "best_val": best_val_pt,
        "top8_val_amap": full_val_evals, "fast_grid_val": fast_grid,
        "fg_grid_val": fg_grid, "classwise_grid_val": classwise_grid,
    }
    CLOUD.upload_json(nms_obj, f"{hf_dir}/nms_grid_search.json", tmp_dir=tmp_nms)
    NMS_BEST_BY_RUN[exp_id] = nms_obj
    print(f"[NMS DONE] {exp_id} -> Valid* (W={best_val_pt['W_nms']}s, th={best_val_pt['thresh']:.2f}, mode={best_val_pt.get('nms_mode')}) | Test: a_mAP={best_test_pt['a_mAP']:.4f}, F1@30s={best_test_pt['F1_30s']:.4f}, Spots/G={best_test_pt['spots_per_game']:.1f}")

    del net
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
        bv = NMS_BEST_BY_RUN[eid].get("best_val", b)
        leaderboard.append({
            "exp_id": eid, "arch_name": r["arch_name"], "loss_name": r["loss_name"], "radius": r["radius"],
            "W_nms": b["W_nms"], "nms_mode": b.get("nms_mode", "actionness"), "thresh": b["thresh"],
            "val_a_mAP": float(bv.get("a_mAP", r.get("best_val_a_mAP", 0.0))),
            "val_F1_30s": float(bv.get("F1_30s", r.get("best_val_f1_30s", 0.0))),
            "a_mAP": b["a_mAP"], "a_mAP_30": b["a_mAP_30"], "F1_30s": b["F1_30s"], "F1_5s": b["F1_5s"],
            "spots_per_game": b["spots_per_game"], "is_branch_a": True,
        })
    else:
        leaderboard.append({
            "exp_id": eid, "arch_name": r["arch_name"], "loss_name": r["loss_name"], "radius": r["radius"],
            "W_nms": CFG.PROBE_NMS_WINDOW, "nms_mode": "actionness", "thresh": float(r.get("best_probe_th", CFG.PROBE_NMS_THRESH)),
            "val_a_mAP": float(r.get("best_val_a_mAP", 0.0)), "val_F1_30s": float(r.get("best_val_f1_30s", 0.0)),
            "a_mAP": r["best_a_mAP"], "a_mAP_30": r.get("test_metrics", {}).get("a_mAP_30", r["best_a_mAP"]),
            "F1_30s": r["best_f1_30s"], "F1_5s": r["best_f1_5s"],
            "spots_per_game": r["best_spg"], "is_branch_a": True,
        })

# Chọn Top-3 theo hiệu năng trên VALID (không nhìn Test để tránh rò rỉ), sau đó báo cáo Test chính thức
branch_a_only = sorted([x for x in leaderboard if x["is_branch_a"]], key=lambda x: (x["val_a_mAP"], x["val_F1_30s"]), reverse=True)
top3_branch_a = branch_a_only[:3]

# Tổng hợp bảng đối chứng độc lập từng yếu tố (Factor Ablation Summary)
factor_ablation_a = {
    "arch_1A1_L1_R1": [
        {"exp_id": r["exp_id"], "arch": r["arch_name"], "val_a_mAP": r.get("best_val_a_mAP", 0), "test_a_mAP": r["best_a_mAP"], "test_F1_30s": r["best_f1_30s"]}
        for r in BRANCH_A_RUNS if r["exp_id"].startswith("1A1_")
    ],
    "loss_and_radius_1A2": [
        {"exp_id": r["exp_id"], "arch": r["arch_name"], "loss": r["loss_name"], "radius": r["radius"], "lr": r["lr"], "val_a_mAP": r.get("best_val_a_mAP", 0), "test_a_mAP": r["best_a_mAP"], "test_F1_30s": r["best_f1_30s"]}
        for r in BRANCH_A_RUNS if r["exp_id"].startswith("1A2_")
    ],
    "lr_wd_1A3": [
        {"exp_id": r["exp_id"], "lr": r["lr"], "wd": r["wd"], "val_a_mAP": r.get("best_val_a_mAP", 0), "test_a_mAP": r["best_a_mAP"], "test_F1_30s": r["best_f1_30s"]}
        for r in BRANCH_A_RUNS if r["exp_id"].startswith("1A3_")
    ],
}
CLOUD.upload_json({"leaderboard": leaderboard, "top3_branch_a": top3_branch_a}, "step1_branch_a_spotting/branch_a_leaderboard.json")
CLOUD.upload_json(factor_ablation_a, "step1_branch_a_spotting/factor_ablation_summary.json")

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
        g_probs, TEST_SPOT_DS, window_sec=item["W_nms"], thresh=item["thresh"],
        save_dir=pred_out, compute_amap=True, nms_mode=item.get("nms_mode", "actionness")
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

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "notebooks", "02_model_experiments", "01_branch_a_spotting.ipynb"))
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
