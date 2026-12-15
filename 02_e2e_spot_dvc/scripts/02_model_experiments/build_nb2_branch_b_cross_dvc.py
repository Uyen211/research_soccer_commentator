#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tự động sinh Kaggle Notebook 2 (99% Ready-to-Run):
10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb

Phạm vi:
1. Bước 2 (Nhánh B Oracle Captioning GT — 15 models):
   - 2B.1 (6 models trên T=30s, M=8): V1 vs V2 | P1 vs P2 vs P3 | G1 vs G2 -> chốt (V*, P*, G*)
   - 2B.2 (5 models): quét T_sec in {16, 20, 24}s và M in {4, 16} -> chốt Top-2 (T_sec, M)
   - 2B.3 (4 models): tinh chỉnh 2 bộ siêu tham số trên Top-2 -> chốt Top-3 Nhánh B (B_top1, B_top2, B_top3)
2. Bước 3 (1 model B_top1_C2 + Ghép chéo 3 x 3 trên D1/D2):
   - Train Stage 2 của B_top1 với Event Prompt C2 + Prompt Dropout 0.2
   - Ghép chéo {A_top1, A_top2, A_top3} x {B_top1, B_top2, B_top3, B_top1_C2} dưới D1 (Greedy) & D2 (Beam k=3)
   - Chấm chính thức evaluate_dvc(window_size=30, include_SODA=True) + Distinct-1/2 trên 98 trận Test
   - Xuất bản toàn bộ lên HF Repo `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`

Bảo chứng kỹ thuật Kaggle Free 2x T4:
- Zero-Disk Footprint: Toàn bộ data/cache/checkpoints tạm lưu tại /tmp/, giữ /kaggle/working/ = 0 MB.
- Check HF Repo exist_ok=True + Cache Stage 1 + Auto-Resume từng epoch + Auto-Skip run hoàn tất.
- In log epoch 1 dòng plain text gọn sạch, tqdm(file=sys.stdout, leave=False), KHÔNG kẻ bảng Markdown khi chạy.
- Dual GPU 2x T4: BalancedLossDataParallel khi train + ThreadPoolExecutor(2) khi sinh câu Test (98 trận).
"""

import ast
import json
import os


def build_nb2():
    cells = []

    def add_md(src: str):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [src]})

    def add_code(src: str):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]})

    # ==========================================================================
    # CELL 0: MARKDOWN MANIFESTO
    # ==========================================================================
    add_md(r"""# ⚽ NOTEBOOK 2: Nhánh B Oracle Captioning (`15` Models) + `B_top1_C2` + Ghép Chéo `3 × 3` End-to-End DVC
## E2E-Spot `736d @ 2.0833 FPS` + Q-Former (`Relative Time PE`) + GPT-2 Trên Kaggle Dual GPU `2× T4`

> **Phạm vi thực thi của Notebook 2 (Early Stopping theo `Val Loss` chuẩn DeLTA gốc — không rò rỉ Test):**
> 1. **Bước 2 (Nhánh B — Oracle Captioning trên mốc GT $t^*$, `15` models):**
>    * Huấn luyện trên `100% Train` (`281` trận), **Early Stopping theo `Val Loss` (`92` trận `Valid`)**, chọn checkpoint & xếp hạng vòng trên `Valid`, sau đó chấm **1 lần trên `Test` (`98` trận)**.
>    * **Đợt `2B.1` (`6` models trên `T=30s, M=8`):** So sánh `Adapter` (`V1` vs `V2`) $\times$ `Stage 1` (`P1` None, `P2` 15-cls CE, `P3` 15-cls + ITC `all-MiniLM-L6-v2` có mask câu trùng) $\times$ `GPT-2` (`G1` 1-pha vs `G2` 2-pha Warmup $\to$ Joint) $\to$ chốt `(V*, P*, G*)`.
>    * **Đợt `2B.2` (`5` models):** Quét cửa sổ đối xứng `T_sec ∈ {16s, 20s, 24s}` tại `M=8` $\to$ chọn `T_sec*`; quét `M ∈ {4, 16}` tại `T_sec*` $\to$ chốt Top-2 `(T_sec, M)`.
>    * **Đợt `2B.3` (`4` models):** Tinh chỉnh 2 bộ siêu tham số trên Top-2 $\to$ chốt **`Top-3 Nhánh B` (`B_top1`, `B_top2`, `B_top3`)** theo `Valid Oracle` + cổng lọc `Distinct-2 >= 0.015`.
> 2. **Bước 3 (`1` model `B_top1_C2` + Ghép chéo `3 × 3` End-to-End DVC):**
>    * Tải **`Top-3 Nhánh A`** (`A_top1..3`) từ Notebook 1 trên Hugging Face Hub.
>    * Train riêng `B_top1_C2` với **Event Prompt `C2` (`[event_label]:` + Prompt Dropout `0.2`)**.
>    * Chạy suy luận End-to-End DVC trên `98` trận Test cho `9` tổ hợp `C1` + `3` tổ hợp `C2` dưới cả **`D1` (Greedy)** & **`D2` (Beam `k=3, rep_penalty=1.2`)**, chấm **`SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2`, `Distinct-2/match`, `Trunc_Rate`**.
>    * Xuất kèm **`factor_ablation_summary.json`** và Auto-Resume từng epoch trên `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.""")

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
import copy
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

# 1. Điều hướng toàn bộ cache sang /tmp/ (> 73 GB NVMe SSD) — Zero-Disk trên /kaggle/working/
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/nltk_data", "/tmp/SoccerNet", "/tmp/e2espot_features", "/tmp/nb2_runs", "/tmp/nb2_inputs"]:
    os.makedirs(d, exist_ok=True)

if os.path.exists("/kaggle/working"):
    symlink_path = "/kaggle/working/SoccerNet"
    if os.path.islink(symlink_path):
        os.unlink(symlink_path)
    elif os.path.exists(symlink_path):
        shutil.rmtree(symlink_path)
    os.symlink("/tmp/SoccerNet", symlink_path)

# 2. Cài đặt thư viện phụ thuộc (gồm sentence-transformers cho Stage 1 P3)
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

# 3. Monkey-patch Python 3.13 multiprocessing & NLGEval bỏ SPICE Java (idempotent)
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

# 4. Clean Logger & TQDM stdout (KHÔNG in bảng Markdown khi chạy)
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

# 5. GitHub Repo & Releases Secrets (GITHUB_TOKEN) & CloudSyncManager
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

    def upload_json(self, obj, subpath, tmp_dir="/tmp/nb2_runs"):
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
print("[INIT] Hoan tat Cell 1 NB2 (GitHub CloudSyncManager san sang).")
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
    '''
    Chạy forward + tính loss ngay trên từng GPU (cuda:0, cuda:1) dưới AMP FP16,
    chỉ trả scalar loss [1] về GPU 0 — triệt tiêu OOM GPU 0 với từ điển 50,257 của GPT-2.
    '''
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *inputs):
        is_cuda = inputs[0].is_cuda
        with torch.amp.autocast("cuda", enabled=is_cuda, dtype=torch.float16):
            loss = self.net(*inputs)
        return loss.unsqueeze(0)

def wrap_train_model(net):
    net = net.to(DEVICE)
    wrapped = BalancedLossDataParallel(net).to(DEVICE)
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
    # CELL 3: GLOBAL CFG FOR NOTEBOOK 2
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: CẤU HÌNH TOÀN CỤC CFG (SINGLE SOURCE OF TRUTH CHO NOTEBOOK 2)
# ==============================================================================
CFG = SimpleNamespace(
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    GH_OUTPUT_REPO="Uyen211/SoccerNet-DeLTA-E2ESpot-Models",
    LABELS_DIR="/tmp/SoccerNet",
    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/nb2_runs",
    INPUTS_TMP="/tmp/nb2_inputs",

    FPS_E2E=25.0 / 12.0,  # 2.0833333333333335
    FEATURE_DIM=736,
    D_MODEL=768,
    TEXT_EMBED_DIM=384,   # all-MiniLM-L6-v2
    NUM_CLASSES_CAPTION=15,

    # Stage 1 Pretraining (P2 / P3)
    S1_BATCH_SIZE=64,     # 32 / GPU trên 2x T4
    S1_EPOCHS=12,
    S1_LR=1e-4,

    # Stage 2 Captioning (G1 / G2) — Early Stopping theo Val Loss trên 92 trận Valid
    CAP_BATCH_SIZE=32,    # 16 / GPU trên 2x T4
    P2A_EPOCHS=4,
    P2B_MAX_EPOCHS=25,
    G1_MAX_EPOCHS=25,
    CAP_PATIENCE=5,
    MIN_DISTINCT_2=0.015, # Cổng lọc chống Mode Collapse khi xếp hạng cuối (GT Test 98 trận ~ 0.0729; B0_full ~ 0.0074)

    # Suy luận Test
    SAMPLE_BATCH_PER_GPU=64,
    MAX_NEW_TOKENS=100,   # Tăng từ 45 -> 100 (chuẩn DeLTA gốc) để tránh cắt cụt câu 11.1% như B0_full

    # Cho phép lọc từng đợt để chia nhiều phiên Kaggle 12h liên tục:
    # None = chạy tất cả, hoặc set {"2B1", "2B2", "2B3", "C2", "DVC"}
    RUN_FILTER=None,
)

def should_run(tag):
    return (CFG.RUN_FILTER is None) or (tag in CFG.RUN_FILTER)

print(f"[CFG] FPS_E2E={CFG.FPS_E2E:.6f} | CAP_BS={CFG.CAP_BATCH_SIZE} | S1_BS={CFG.S1_BATCH_SIZE} | RUN_FILTER={CFG.RUN_FILTER}")
""")

    # ==========================================================================
    # CELL 4: DATA STAGING, PRE-COMPUTE MINILM EMBEDDINGS & DOWNLOAD NB1 PROPOSALS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: TẢI DỮ LIỆU VỀ /tmp/, PRE-COMPUTE TEXT EMBEDDINGS (P3) & PROPOSALS NB1
# ==============================================================================
from SoccerNet.Downloader import getListGames, SoccerNetDownloader
from SoccerNet.Evaluation.utils import getMetaDataTask
from sentence_transformers import SentenceTransformer

# 1. Tải Labels-caption.json về /tmp/SoccerNet
if len(glob.glob(f"{CFG.LABELS_DIR}/**/Labels-caption.json", recursive=True)) < 450:
    print("[DATA] Dang tai Labels-caption.json ve /tmp/SoccerNet...")
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels",
            repo_type="dataset",
            allow_patterns="*Labels-caption.json",
            local_dir=CFG.LABELS_DIR,
            token=HF_TOKEN,
            max_workers=8,
        )
    except Exception:
        _dl = SoccerNetDownloader(LocalDirectory=CFG.LABELS_DIR)
        for _sp in ["train", "valid", "test"]:
            _dl.downloadGames(files=["Labels-caption.json"], task="caption", split=[_sp], verbose=False)

# 2. Gắn hoặc tải E2E-Spot features (736d)
for kp in ["/kaggle/input/soccernet-caption-e2espot-features", "/kaggle/input/e2espot-features-soccernet-caption"]:
    if os.path.exists(kp) and len(os.listdir(kp)) > 0:
        CFG.FEAT_DIR = kp
        print(f"[DATA] Su dung E2E-Spot features tu Kaggle Input: {CFG.FEAT_DIR}")
        break
else:
    if len(glob.glob(f"{CFG.FEAT_DIR}/**/*_e2espot.npy", recursive=True)) < 900:
        print(f"[DATA] Dang tai E2E-Spot features tu {CFG.HF_FEATURE_REPO} ve {CFG.FEAT_DIR}...")
        snapshot_download(
            repo_id=CFG.HF_FEATURE_REPO,
            repo_type="dataset",
            allow_patterns=["*_e2espot.npy", "*_meta.json"],
            local_dir=CFG.FEAT_DIR,
            token=HF_TOKEN,
            max_workers=8,
        )

# Lưu ý: getMetaDataTask("caption", "SoccerNet", 2) trả về dict value toàn 0 -> phải ánh xạ lại index 0..N-1 theo thứ tự keys giống DeLTA-Lab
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

TRAIN_GAMES = [g for g in getListGames(split=["train"], task="caption") if is_game_complete(g)]
VALID_GAMES = [g for g in getListGames(split=["valid"], task="caption") if is_game_complete(g)]
TEST_GAMES  = [g for g in getListGames(split=["test"], task="caption")  if is_game_complete(g)]
print(f"[DATA] Train={len(TRAIN_GAMES)} | Valid={len(VALID_GAMES)} | Test={len(TEST_GAMES)} tran | Classes={CFG.NUM_CLASSES_CAPTION}")

# 3. Pre-compute Text Embeddings với all-MiniLM-L6-v2 cho P3 (1 lần duy nhất < 5s -> ~17 MB RAM)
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

def time_to_frame_idx(t_sec, fps=CFG.FPS_E2E):
    return int(round(float(t_sec) * float(fps)))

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
            "label": ev, "caption": cap,
        })
    PARSED_ANNS_CACHE[g] = items

ALL_CAPTION_TEXTS = sorted({a["caption"] for g in (TRAIN_GAMES + VALID_GAMES) for a in PARSED_ANNS_CACHE[g] if a["caption"]})
MINILM_CACHE_FILE = os.path.join(CFG.INPUTS_TMP, "train_val_caption_minilm_fp16.pt")
if os.path.exists(MINILM_CACHE_FILE):
    TEXT_EMBED_MAP = torch.load(MINILM_CACHE_FILE, map_location="cpu")
else:
    print(f"[P3 CACHE] Dang pre-compute embedding all-MiniLM-L6-v2 cho {len(ALL_CAPTION_TEXTS)} cau Train+Valid...")
    _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEVICE))
    _vecs = _st_model.encode(ALL_CAPTION_TEXTS, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    TEXT_EMBED_MAP = {txt: torch.tensor(_vecs[i], dtype=torch.float16) for i, txt in enumerate(ALL_CAPTION_TEXTS)}
    torch.save(TEXT_EMBED_MAP, MINILM_CACHE_FILE)
    del _st_model, _vecs
    free_gpu()
print(f"[P3 CACHE] San sang {len(TEXT_EMBED_MAP)} text vectors (384d fp16).")

# 4. Tải kết quả Baseline (B0_full, Baidu SODA_c) & Top-3 Proposals Nhánh A từ NB1 trên HF Hub
B0_REF = CLOUD.download_json("step0_b0_full/b0_full_evaluation_results.json", tmp_dir=CFG.INPUTS_TMP) or {}
BAIDU_REF = CLOUD.download_json("baseline_baidu_soda/baidu_official_eval_with_soda.json", tmp_dir=CFG.INPUTS_TMP) or {}
BRANCH_A_LB = CLOUD.download_json("step1_branch_a_spotting/branch_a_leaderboard.json", tmp_dir=CFG.INPUTS_TMP) or {}

TOP3_A_PROPOSALS = {}
for alias in ["A_top1", "A_top2", "A_top3"]:
    zip_sub = f"step1_branch_a_spotting/top3_proposals/{alias}/results_spotting_test.zip"
    cfg_sub = f"step1_branch_a_spotting/top3_proposals/{alias}/config.json"
    if CLOUD.exists(zip_sub):
        z_local = CLOUD.download_file(zip_sub, local_dir=os.path.join(CFG.INPUTS_TMP, alias))
        a_cfg = CLOUD.download_json(cfg_sub, tmp_dir=os.path.join(CFG.INPUTS_TMP, alias)) or {}
        unzip_dir = os.path.join(CFG.INPUTS_TMP, "proposals", alias)
        os.makedirs(unzip_dir, exist_ok=True)
        with zipfile.ZipFile(z_local, "r") as zf:
            zf.extractall(unzip_dir)
        TOP3_A_PROPOSALS[alias] = {"dir": unzip_dir, "config": a_cfg}
print(f"[NB1 INPUTS] B0_ref={'OK' if B0_REF else 'MISSING'} | Top3 Nhanh A san sang: {list(TOP3_A_PROPOSALS.keys())}")
""")

    # ==========================================================================
    # CELL 5: DATASETS (MULTI-WINDOW, STAGE 1, CAPTION C1/C2, PREDICTION DVC)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: DATASETS ĐA CỬA SỔ T_sec, STAGE 1 (P2/P3), PROMPT C1/C2 & DVC PREDICTION
# ==============================================================================
import tiktoken

GPT2_ENC = tiktoken.get_encoding("gpt2")
EOT_TOKEN_ID = GPT2_ENC.eot_token  # 50256

class LRUFeatureMmapPool:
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
        path = os.path.join(self.feat_dir, game.replace("\\", "/").strip("/"), f"{half_idx + 1}_e2espot.npy")
        if not os.path.exists(path):
            return None
        arr = np.load(path, mmap_mode="r")
        self._pool[key] = arr
        if len(self._pool) > self.max_open:
            self._pool.popitem(last=False)
        return arr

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

FEAT_POOL = LRUFeatureMmapPool(CFG.FEAT_DIR, feature_dim=CFG.FEATURE_DIM, max_open=1024)

class E2ESpotStage1Dataset(Dataset):
    def __init__(self, games_list, window_sec=30, text_embed_map=None):
        self.clip_len = time_to_frame_idx(window_sec, fps=CFG.FPS_E2E)
        self.text_embed_map = text_embed_map
        self.samples = []
        for g in games_list:
            for ann in PARSED_ANNS_CACHE.get(g, []):
                if not ann["caption"]:
                    continue
                self.samples.append((g, ann["half_idx"], ann["frame"], ann["cls_idx"], ann["caption"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        g, h_idx, f_idx, cls_idx, cap = self.samples[idx]
        sl = FEAT_POOL.get_symmetric_slice(g, h_idx, f_idx, self.clip_len)
        if self.text_embed_map is not None and cap in self.text_embed_map:
            t_vec = self.text_embed_map[cap].float()
        else:
            t_vec = torch.zeros(CFG.TEXT_EMBED_DIM, dtype=torch.float32)
        return torch.from_numpy(sl), int(cls_idx), t_vec

def format_event_prompt(event_label, prompt_mode="C1", prompt_dropout=0.0):
    if prompt_mode == "C1":
        return ":"
    if prompt_dropout > 0.0 and random.random() < prompt_dropout:
        return ":"
    clean_lbl = str(event_label).strip() if str(event_label).strip() else "open-play"
    return f"[{clean_lbl}]:"

class E2ESpotCaptionDataset(Dataset):
    def __init__(self, games_list, window_sec=30, prompt_mode="C1", prompt_dropout=0.0):
        self.clip_len = time_to_frame_idx(window_sec, fps=CFG.FPS_E2E)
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
                    "label": ann["label"], "caption": ann["caption"],
                    "tokens": toks[:90],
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
    tokens_padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=EOT_TOKEN_ID)
    mask_padded = torch.nn.utils.rnn.pad_sequence(loss_masks, batch_first=True, padding_value=False)
    return vfeats, tokens_padded, mask_padded, captions, indices

class E2ESpotPredictionCaptionDataset(Dataset):
    def __init__(self, games_list, pred_root_dir, window_sec=30, prompt_mode="C1"):
        self.clip_len = time_to_frame_idx(window_sec, fps=CFG.FPS_E2E)
        self.prompt_mode = prompt_mode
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
                self.samples.append({
                    "game": g, "game_id": g_id, "half_idx": h_idx,
                    "frame": time_to_frame_idx(t_sec), "cap_id": cap_id,
                    "label": str(ann.get("label", "")),
                    "prompt": format_event_prompt(ann.get("label", ""), prompt_mode, 0.0),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sl = FEAT_POOL.get_symmetric_slice(s["game"], s["half_idx"], s["frame"], self.clip_len)
        return torch.from_numpy(sl), s["prompt"], s["game_id"], s["cap_id"]

VAL_CAP_BASE_SAMPLES  = E2ESpotCaptionDataset(VALID_GAMES, window_sec=30, prompt_mode="C1")
TEST_CAP_BASE_SAMPLES = E2ESpotCaptionDataset(TEST_GAMES, window_sec=30, prompt_mode="C1")
print(f"[DATASETS] Valid Oracle Captioning = {len(VAL_CAP_BASE_SAMPLES)} mau | Test Oracle Captioning = {len(TEST_CAP_BASE_SAMPLES)} mau GT tren {len(TEST_GAMES)} tran.")
""")

    # ==========================================================================
    # CELL 6: BRANCH B ARCHITECTURES (V1/V2, RELATIVE PE Q-FORMER, P2/P3, GPT2 D1/D2)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: KIẾN TRÚC NHÁNH B (`V1/V2`, `RelativeTimePE Q-Former`, `P2/P3`, `GPT-2 D1/D2`)
# ==============================================================================
from transformers import GPT2LMHeadModel

class VisualAdapterV1(nn.Module):
    '''V1: LayerNorm(736) + Linear(736, 768)'''
    def __init__(self, in_dim=736, out_dim=768):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(self.ln(x))

class VisualAdapterV2(nn.Module):
    '''V2: Non-linear Residual Adapter gỡ rối Bi-GRU trước Q-Former'''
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

def build_adapter(adapter_type):
    if adapter_type == "V1":
        return VisualAdapterV1(CFG.FEATURE_DIM, CFG.D_MODEL)
    if adapter_type == "V2":
        return VisualAdapterV2(CFG.FEATURE_DIM, CFG.D_MODEL, dropout=0.1)
    raise ValueError(f"Unknown adapter_type: {adapter_type}")

class RelativeTimePositionalEncoding(nn.Module):
    '''
    Mã hóa vị trí theo thời gian vật lý thực [-T_sec/2 .. +T_sec/2] giây.
    CHỈ cộng lên chuỗi video X, TUYỆT ĐỐI KHÔNG cộng lên query_tokens!
    '''
    def __init__(self, d_model=768, window_sec=30.0):
        super().__init__()
        self.d_model = d_model
        self.window_sec = float(window_sec)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        self.register_buffer("div_term", div_term)

    def forward(self, x):
        t_len = x.size(1)
        t_rel = torch.linspace(-self.window_sec / 2.0, self.window_sec / 2.0, steps=t_len, device=x.device, dtype=torch.float32).unsqueeze(1)
        pe = torch.zeros(1, t_len, self.d_model, device=x.device, dtype=x.dtype)
        angles = t_rel * self.div_term.to(x.device).unsqueeze(0)
        pe[0, :, 0::2] = torch.sin(angles).to(x.dtype)
        pe[0, :, 1::2] = torch.cos(angles).to(x.dtype)
        return x + pe

class QFormerVideoPooling(nn.Module):
    def __init__(self, d_model=768, num_heads=8, num_layers=4, dropout=0.1, num_tokens=8, window_sec=30.0):
        super().__init__()
        self.rel_pe = RelativeTimePositionalEncoding(d_model=d_model, window_sec=window_sec)
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.transformer_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True),
            num_layers=num_layers,
        )

    def forward(self, x):
        bs = x.size(0)
        x_pe = self.rel_pe(x)
        queries = self.query_tokens.expand(bs, -1, -1)
        return self.transformer_decoder(queries, x_pe)

class Stage1PretrainModel(nn.Module):
    '''Stage 1: P2 (15-cls CE) hoặc P3 (15-cls CE + max-over-queries Video-Text ITC).'''
    def __init__(self, adapter_type="V1", mode="P2", window_sec=30.0, num_queries=8):
        super().__init__()
        self.mode = mode
        self.adapter = build_adapter(adapter_type)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.cls_head = nn.Linear(CFG.D_MODEL, CFG.NUM_CLASSES_CAPTION)
        if mode == "P3":
            self.vis_proj = nn.Linear(CFG.D_MODEL, CFG.TEXT_EMBED_DIM)
            self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / 0.07))

    def forward(self, vfeats, cls_targets, txt_embeds):
        z_vis = self.qformer(self.adapter(vfeats))  # [B, M, 768]
        logits_cls = self.cls_head(z_vis.mean(dim=1)).float()
        loss_cls = F.cross_entropy(logits_cls, cls_targets)
        if self.mode == "P2":
            return loss_cls

        # P3: Video-Text Contrastive max-over-queries (mask multi-positive cho các câu trùng lặp trong batch)
        v_proj = F.normalize(self.vis_proj(z_vis).float(), p=2, dim=-1)     # [B, M, 384]
        t_norm = F.normalize(txt_embeds.float(), p=2, dim=-1)               # [B, 384]
        scale = torch.clamp(self.logit_scale.exp(), max=100.0)
        sim_all = torch.einsum("bmd,nd->bmn", v_proj, t_norm)               # [B, M, B]
        sim_matrix = sim_all.max(dim=1).values * scale                      # [B, B]
        with torch.no_grad():
            txt_sim = torch.matmul(t_norm, t_norm.T)
            pos_mask = (txt_sim > 0.999).float()
            pos_targets = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        loss_v2t = -(pos_targets * F.log_softmax(sim_matrix, dim=1)).sum(dim=1).mean()
        loss_t2v = -(pos_targets * F.log_softmax(sim_matrix.T, dim=1)).sum(dim=1).mean()
        loss_itc = 0.5 * (loss_v2t + loss_t2v)
        return loss_itc + 0.5 * loss_cls

class Stage2CaptionGPT2(nn.Module):
    def __init__(self, adapter_type="V1", window_sec=30.0, num_queries=8, label_smoothing=0.0):
        super().__init__()
        self.adapter_type = adapter_type
        self.window_sec = float(window_sec)
        self.num_queries = int(num_queries)
        self.label_smoothing = float(label_smoothing)
        self.adapter = build_adapter(adapter_type)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.proj = nn.Linear(CFG.D_MODEL, CFG.D_MODEL)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")

    def forward(self, vfeats, tokens, loss_mask):
        z_vis = self.proj(self.qformer(self.adapter(vfeats)))  # [B, M, 768]
        m = z_vis.size(1)
        tok_embeds = self.gpt2.transformer.wte(tokens)
        combined = torch.cat([z_vis, tok_embeds], dim=1)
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
    def generate_batch(self, vfeats, prompt_ids_tensor, decode_mode="D1", max_new_tokens=100):
        bs = vfeats.size(0)
        z_vis = self.proj(self.qformer(self.adapter(vfeats)))
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=vfeats.device)
        if decode_mode == "D1":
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
        elif decode_mode == "D2":
            return self.gpt2.generate(
                inputs_embeds=combined,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=3,
                repetition_penalty=1.2,
                early_stopping=True,
                use_cache=True,
                eos_token_id=EOT_TOKEN_ID,
                pad_token_id=EOT_TOKEN_ID,
            )
        raise ValueError(f"Unknown decode_mode: {decode_mode}")

print("[ARCH] Da khoi tao xong kien truc Nhanh B (V1/V2, RelativePE Q-Former, P2/P3, Stage2 D1/D2).")
""")

    # ==========================================================================
    # CELL 7: STAGE 1 & STAGE 2 ENGINE + DUAL-GPU ORACLE EVAL + HF SYNC
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: ENGINE HUẤN LUYỆN STAGE 1 (P2/P3), STAGE 2 (G1/G2) & ORACLE TEST 2x GPU
# ==============================================================================
import nlgeval
from SoccerNet.Evaluation.DenseVideoCaptioning import evaluate as evaluate_dvc

NLG_SCORER = nlgeval.NLGEval(no_glove=True, no_skipthoughts=True)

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
    d1 = len(set(words)) / max(1, len(words))
    d2 = len(set(bigrams)) / max(1, len(bigrams))
    norm_sents = [s.strip().lower() for s in sentences]
    cnt = Counter(norm_sents)
    max_rep = cnt.most_common(1)[0][1] / max(1, len(sentences)) if cnt else 0.0
    trunc_rate = sum(1 for s in sentences if not s.strip().endswith((".", "!", "?"))) / max(1, len(sentences))
    out = {
        "Distinct_1": float(d1),
        "Distinct_2": float(d2),
        "Max_Rep_Rate": float(max_rep),
        "Unique_Captions": int(len(cnt)),
        "Trunc_Rate": float(trunc_rate),
    }
    if game_ids is not None and len(game_ids) == len(sentences):
        by_g = defaultdict(list)
        for gid, s in zip(game_ids, sentences):
            by_g[gid].append(s)
        per_g_d2 = []
        for g_sents in by_g.values():
            g_bgs = [f"{s.lower().split()[i]}_{s.lower().split()[i+1]}" for s in g_sents for i in range(max(0, len(s.split()) - 1))]
            if g_bgs:
                per_g_d2.append(len(set(g_bgs)) / len(g_bgs))
        out["Distinct_2_per_match"] = float(sum(per_g_d2) / max(1, len(per_g_d2)))
    return out

def evaluate_oracle_captioning(refs, hyps, game_ids=None):
    scores = NLG_SCORER.compute_metrics(ref_list=[refs], hyp_list=hyps)
    div = compute_diversity_metrics(hyps, game_ids=game_ids)
    return {
        "Bleu_1": float(scores.get("Bleu_1", 0.0)),
        "Bleu_4": float(scores.get("Bleu_4", 0.0)),
        "METEOR": float(scores.get("METEOR", 0.0)),
        "ROUGE_L": float(scores.get("ROUGE_L", 0.0)),
        "CIDEr": float(scores.get("CIDEr", 0.0)),
        **div,
    }

def oracle_composite_score(metrics):
    # Chỉ phạt khi sụp đổ nặng hơn cả B0_full (Distinct_2 < 0.005 hoặc lặp 1 câu > 35%) để Early Stopping bám chuẩn NLG
    if metrics.get("Distinct_2", 0.0) < 0.005 or metrics.get("Max_Rep_Rate", 0.0) > 0.35:
        return -1.0 + metrics.get("Distinct_2", 0.0)
    return float(metrics.get("CIDEr", 0.0) + 0.5 * metrics.get("METEOR", 0.0) + 0.5 * metrics.get("Bleu_4", 0.0))

def batched_caption_infer_2gpu(net, ds, prompt_mode="C1", decode_mode="D1", is_prediction_ds=False, batch_size=None):
    '''
    Suy luận sinh câu song song trên 2x GPU T4 (batch theo từng prompt để giữ đúng prompt_len với C2).
    - Nếu is_prediction_ds=False (Oracle GT): trả (refs, hyps) theo đúng thứ tự ds.
    - Nếu is_prediction_ds=True  (Cross DVC): trả dict {(game_id, cap_id): text}.
    '''
    net.eval()
    if batch_size is None:
        batch_size = CFG.SAMPLE_BATCH_PER_GPU if decode_mode == "D1" else 24

    # Nhóm index theo chuỗi prompt (" :" hoặc "[corner]:" ...)
    groups = defaultdict(list)
    for i, s in enumerate(ds.samples):
        p_str = format_event_prompt(s.get("label", ""), prompt_mode, 0.0)
        groups[p_str].append(i)

    work_batches = []
    for p_str, idxs in groups.items():
        for st in range(0, len(idxs), batch_size):
            work_batches.append((p_str, idxs[st : st + batch_size]))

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
                p_ids = GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"})
                p_t = torch.tensor(p_ids, dtype=torch.long, device=dev).unsqueeze(0)
                vfeats = torch.stack([ds[i][0] for i in idxs], dim=0).to(dev)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    gen_ids = w_net.generate_batch(vfeats, p_t, decode_mode=decode_mode, max_new_tokens=CFG.MAX_NEW_TOKENS)
                for row_i, orig_i in enumerate(idxs):
                    txt = decode_gpt_ids(gen_ids[row_i].cpu())
                    out.append((orig_i, txt))
        return out

    n_workers = min(2, max(1, NUM_GPUS))
    all_out = []
    if n_workers > 1 and len(work_batches) > 1:
        b0 = [b for k, b in enumerate(work_batches) if k % 2 == 0]
        b1 = [b for k, b in enumerate(work_batches) if k % 2 == 1]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, 0, b0, net0)
            f1 = ex.submit(_worker, 1, b1, net1)
            all_out.extend(f0.result())
            all_out.extend(f1.result())
    else:
        all_out.extend(_worker(0, work_batches, net0))

    if net1 is not None:
        del net1
    net.cpu()
    torch.cuda.empty_cache()

    all_out.sort(key=lambda x: x[0])
    if is_prediction_ds:
        return {(ds.samples[i]["game_id"], ds.samples[i]["cap_id"]): (txt if txt else "[PLAYER] controls the ball.") for i, txt in all_out}
    hyps = [txt for _, txt in all_out]
    refs = [ds.samples[i]["caption"] for i, _ in all_out]
    return refs, hyps

def ensure_stage1_weights(adapter_type, stage1_mode, window_sec, num_queries):
    '''
    Train hoặc tái sử dụng trọng số Stage 1 từ cache trên HF Hub:
    step2_branch_b_captioning/stage1_cache/S1_{V}_{P}_T{T}_M{M}/best.pth.tar
    '''
    if stage1_mode == "P1":
        return None
    cache_id = f"S1_{adapter_type}_{stage1_mode}_T{int(window_sec)}_M{int(num_queries)}"
    hf_dir = f"step2_branch_b_captioning/stage1_cache/{cache_id}"
    local_dir = os.path.join(CFG.WORK_TMP, cache_id)
    os.makedirs(local_dir, exist_ok=True)
    best_local = os.path.join(local_dir, "best.pth.tar")

    if CLOUD.exists(f"{hf_dir}/best.pth.tar") and CLOUD.exists(f"{hf_dir}/history.json"):
        hist = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if hist and hist.get("completed", False):
            p = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=local_dir)
            print(f"[STAGE 1 CACHE] Tai san {cache_id} tu HF (Best ValLoss={hist.get('best_val_loss', 0):.4f})")
            return p

    print(f"\n[STAGE 1 START] {cache_id} | epochs={CFG.S1_EPOCHS}")
    ds_tr = E2ESpotStage1Dataset(TRAIN_GAMES, window_sec=window_sec, text_embed_map=(TEXT_EMBED_MAP if stage1_mode == "P3" else None))
    ds_va = E2ESpotStage1Dataset(VALID_GAMES, window_sec=window_sec, text_embed_map=(TEXT_EMBED_MAP if stage1_mode == "P3" else None))
    dl_tr = DataLoader(ds_tr, batch_size=CFG.S1_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, drop_last=False)

    net = Stage1PretrainModel(adapter_type=adapter_type, mode=stage1_mode, window_sec=window_sec, num_queries=num_queries)
    wrapped = wrap_train_model(net)
    optimizer = torch.optim.AdamW(unwrap_net(wrapped).parameters(), lr=CFG.S1_LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.S1_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    hist_rows = []
    start_ep = 1
    best_val_loss = 9e9
    last_local = os.path.join(local_dir, "last.pth.tar")
    if CLOUD.exists(f"{hf_dir}/last.pth.tar"):
        dl_l = CLOUD.download_file(f"{hf_dir}/last.pth.tar", local_dir=local_dir)
        old_h = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if dl_l and os.path.exists(dl_l):
            ck = torch.load(dl_l, map_location="cpu")
            unwrap_net(wrapped).load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_val_loss = float(ck.get("best_val_loss", 9e9))
            if old_h:
                hist_rows = [r for r in old_h.get("epochs", []) if r["epoch"] < start_ep]
            for _ in range(start_ep - 1):
                scheduler.step()

    s1_best_dirty = False
    for ep in range(start_ep, CFG.S1_EPOCHS + 1):
        t0 = time.time()
        wrapped.train()
        tr_l = 0.0
        for vf, cls_y, t_vec in clean_tqdm(dl_tr, desc=f"{cache_id} Ep {ep:02d}/{CFG.S1_EPOCHS}"):
            vf, cls_y, t_vec = vf.to(DEVICE, non_blocking=True), cls_y.to(DEVICE, non_blocking=True), t_vec.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = wrapped(vf, cls_y, t_vec).mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unwrap_net(wrapped).parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_l += float(loss.item())
        scheduler.step()

        raw = unwrap_net(wrapped).eval()
        va_tot_l, va_cls_l, corr, tot = 0.0, 0.0, 0, 0
        with torch.no_grad():
            for vf, cls_y, t_vec in dl_va:
                vf, cls_y, t_vec = vf.to(DEVICE), cls_y.to(DEVICE), t_vec.to(DEVICE)
                z = raw.qformer(raw.adapter(vf))
                logits = raw.cls_head(z.mean(dim=1))
                va_cls_l += float(F.cross_entropy(logits, cls_y).item())
                va_tot_l += float(raw(vf, cls_y, t_vec).item())
                corr += int((logits.argmax(dim=1) == cls_y).sum().item())
                tot += cls_y.size(0)

        avg_tr = tr_l / max(1, len(dl_tr))
        avg_va_cls = va_cls_l / max(1, len(dl_va))
        avg_va_tot = va_tot_l / max(1, len(dl_va))
        acc = corr / max(1, tot)
        is_b = avg_va_tot < best_val_loss
        if is_b:
            best_val_loss = avg_va_tot
        print(f"Epoch [{ep:02d}/{CFG.S1_EPOCHS:02d}] | {cache_id} | TrLoss: {avg_tr:.4f} | ValTotLoss: {avg_va_tot:.4f} | ValClsLoss: {avg_va_cls:.4f} | ValAcc: {acc:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")
        hist_rows.append({"epoch": ep, "train_loss": avg_tr, "val_total_loss": avg_va_tot, "val_cls_loss": avg_va_cls, "val_acc": acc})

        torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "best_val_loss": best_val_loss}, last_local)
        if is_b:
            shutil.copy2(last_local, best_local)
            s1_best_dirty = True
        if (ep % 5 == 0) or (ep == CFG.S1_EPOCHS):
            CLOUD.upload_file(last_local, f"{hf_dir}/last.pth.tar")
            if s1_best_dirty and os.path.exists(best_local):
                CLOUD.upload_file(best_local, f"{hf_dir}/best.pth.tar")
                s1_best_dirty = False
        CLOUD.upload_json({"cache_id": cache_id, "completed": (ep == CFG.S1_EPOCHS), "best_val_loss": best_val_loss, "epochs": hist_rows}, f"{hf_dir}/history.json", tmp_dir=local_dir)

    if not os.path.exists(best_local) and CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        bp_dl = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=local_dir)
        if bp_dl and os.path.exists(bp_dl) and os.path.abspath(bp_dl) != os.path.abspath(best_local):
            shutil.copy2(bp_dl, best_local)
    if not os.path.exists(best_local) and os.path.exists(last_local):
        shutil.copy2(last_local, best_local)

    del wrapped, net, optimizer, ds_tr, ds_va
    free_gpu()
    return best_local

def run_branch_b_exp(
    exp_id, adapter_type, stage1_mode, schedule_mode, window_sec=30, num_queries=8,
    lr_vis=5e-5, lr_gpt=5e-5, lr_vis_2a=1e-4, wd=0.01, label_smoothing=0.0,
    min_epochs=0, prompt_mode="C1", prompt_dropout=0.0,
    hf_root="step2_branch_b_captioning/runs",
):
    '''
    Huấn luyện 1 model Captioning hoàn chỉnh (Nhánh B hoặc B_top1_C2):
    - Tái sử dụng Stage 1 từ cache HF.
    - Hỗ trợ G1 (1-pha) và G2 (Pha 2A khóa GPT-2 -> Pha 2B mở khóa với differential LR).
    - Cuối mỗi epoch tự sinh câu bằng 2x GPU T4 trên 98 trận Test -> chấm NLGEval + Distinct-2.
    - In 1 dòng plain text/epoch, sync ngay lên HF sau từng epoch.
    '''
    hf_dir = f"{hf_root}/{exp_id}"
    local_dir = os.path.join(CFG.WORK_TMP, exp_id)
    os.makedirs(local_dir, exist_ok=True)

    if CLOUD.exists(f"{hf_dir}/oracle_eval_summary.json") and CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        summ = CLOUD.download_json(f"{hf_dir}/oracle_eval_summary.json", tmp_dir=local_dir)
        if summ and summ.get("completed", False):
            bm = summ["best_metrics"]
            print(f"[SKIP {exp_id}] Da hoan tat tren HF | Oracle CIDEr={bm['CIDEr']:.4f} | METEOR={bm['METEOR']:.4f} | B4={bm['Bleu_4']:.4f} | Dist2={bm['Distinct_2']:.4f}")
            shutil.rmtree(local_dir, ignore_errors=True)
            return summ

    print(f"\n[START {exp_id}] V={adapter_type} | P={stage1_mode} | G={schedule_mode} | T={window_sec}s | M={num_queries} | lr_v={lr_vis:.1e} lr_g={lr_gpt:.1e} ls={label_smoothing} | prompt={prompt_mode}")
    s1_best_path = ensure_stage1_weights(adapter_type, stage1_mode, window_sec, num_queries)

    ds_tr = E2ESpotCaptionDataset(TRAIN_GAMES, window_sec=window_sec, prompt_mode=prompt_mode, prompt_dropout=prompt_dropout)
    ds_va = E2ESpotCaptionDataset(VALID_GAMES, window_sec=window_sec, prompt_mode=prompt_mode, prompt_dropout=0.0)
    ds_te = E2ESpotCaptionDataset(TEST_GAMES,  window_sec=window_sec, prompt_mode=prompt_mode, prompt_dropout=0.0)
    dl_tr = DataLoader(ds_tr, batch_size=CFG.CAP_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=False)

    net = Stage2CaptionGPT2(adapter_type=adapter_type, window_sec=window_sec, num_queries=num_queries, label_smoothing=label_smoothing)
    if s1_best_path and os.path.exists(s1_best_path):
        s1_sd = torch.load(s1_best_path, map_location="cpu")["state_dict"]
        net.load_state_dict({k: v for k, v in s1_sd.items() if k.startswith(("adapter.", "qformer."))}, strict=False)
        print(f"[{exp_id}] Da nap weights Stage 1 tu {os.path.basename(s1_best_path)}")

    # --- PHA 2A (chỉ chạy khi schedule_mode == "G2") ---
    if schedule_mode == "G2":
        p2a_done = False
        if CLOUD.exists(f"{hf_dir}/phase2a_best.pth.tar") and CLOUD.exists(f"{hf_dir}/phase2a_history.json"):
            h2a = CLOUD.download_json(f"{hf_dir}/phase2a_history.json", tmp_dir=local_dir)
            if h2a and len(h2a) >= CFG.P2A_EPOCHS:
                p2a_p = CLOUD.download_file(f"{hf_dir}/phase2a_best.pth.tar", local_dir=local_dir)
                net.load_state_dict(torch.load(p2a_p, map_location="cpu")["state_dict"])
                p2a_done = True
                print(f"[{exp_id} Pha 2A] Da co tren HF ({len(h2a)} ep), nap best va chuyen sang Pha 2B.")

        if not p2a_done:
            for p in net.gpt2.parameters():
                p.requires_grad = False
            for p in list(net.adapter.parameters()) + list(net.qformer.parameters()) + list(net.proj.parameters()):
                p.requires_grad = True
            wrap_2a = wrap_train_model(net)
            raw_2a = unwrap_net(wrap_2a)
            opt_2a = torch.optim.AdamW([p for p in raw_2a.parameters() if p.requires_grad], lr=lr_vis_2a, weight_decay=wd)
            sched_2a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2a, T_max=CFG.P2A_EPOCHS, eta_min=1e-5)
            scaler_2a = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
            h2a_rows, start_2a, best_2a_loss = [], 1, 9e9

            if CLOUD.exists(f"{hf_dir}/phase2a_last.pth.tar"):
                dl_2a = CLOUD.download_file(f"{hf_dir}/phase2a_last.pth.tar", local_dir=local_dir)
                old_2a = CLOUD.download_json(f"{hf_dir}/phase2a_history.json", tmp_dir=local_dir)
                if dl_2a and os.path.exists(dl_2a):
                    ck = torch.load(dl_2a, map_location="cpu")
                    raw_2a.load_state_dict(ck["state_dict"])
                    start_2a = int(ck.get("epoch", 0)) + 1
                    best_2a_loss = float(ck.get("best_loss", 9e9))
                    if old_2a:
                        h2a_rows = [r for r in old_2a if r["epoch"] < start_2a]
                    for _ in range(start_2a - 1):
                        sched_2a.step()

            p2a_best_local = os.path.join(local_dir, "phase2a_best.pth.tar")
            p2a_best_dirty = False
            for ep in range(start_2a, CFG.P2A_EPOCHS + 1):
                t0 = time.time()
                wrap_2a.train()
                tr_l = 0.0
                for vf, toks, lmask, _, _ in clean_tqdm(dl_tr, desc=f"{exp_id} 2A Ep {ep}/{CFG.P2A_EPOCHS}"):
                    vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
                    opt_2a.zero_grad(set_to_none=True)
                    loss = wrap_2a(vf, toks, lmask).mean()
                    if not torch.isfinite(loss):
                        continue
                    scaler_2a.scale(loss).backward()
                    scaler_2a.unscale_(opt_2a)
                    torch.nn.utils.clip_grad_norm_([p for p in raw_2a.parameters() if p.requires_grad], 1.0)
                    scaler_2a.step(opt_2a)
                    scaler_2a.update()
                    tr_l += float(loss.item())
                sched_2a.step()
                avg_tr = tr_l / max(1, len(dl_tr))
                is_b = avg_tr < best_2a_loss
                if is_b:
                    best_2a_loss = avg_tr
                print(f"Epoch [{ep:02d}/{CFG.P2A_EPOCHS:02d}] | {exp_id} [Pha 2A] | TrLoss: {avg_tr:.4f} | {time.time()-t0:.1f}s {'[*BEST*]' if is_b else ''}")
                h2a_rows.append({"epoch": ep, "train_loss": avg_tr})
                p2a_last = os.path.join(local_dir, "phase2a_last.pth.tar")
                torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_2a.state_dict().items()}, "best_loss": best_2a_loss}, p2a_last)
                if is_b:
                    shutil.copy2(p2a_last, p2a_best_local)
                    p2a_best_dirty = True
                if (ep % 5 == 0) or (ep == CFG.P2A_EPOCHS):
                    CLOUD.upload_file(p2a_last, f"{hf_dir}/phase2a_last.pth.tar")
                    if p2a_best_dirty and os.path.exists(p2a_best_local):
                        CLOUD.upload_file(p2a_best_local, f"{hf_dir}/phase2a_best.pth.tar")
                        p2a_best_dirty = False
                CLOUD.upload_json(h2a_rows, f"{hf_dir}/phase2a_history.json", tmp_dir=local_dir)
            net = raw_2a.cpu()
            del wrap_2a, opt_2a
            free_gpu()
            if os.path.exists(p2a_best_local):
                net.load_state_dict(torch.load(p2a_best_local, map_location="cpu")["state_dict"])
            elif CLOUD.exists(f"{hf_dir}/phase2a_best.pth.tar"):
                p2a_bp = CLOUD.download_file(f"{hf_dir}/phase2a_best.pth.tar", local_dir=local_dir)
                net.load_state_dict(torch.load(p2a_bp, map_location="cpu")["state_dict"])

    # --- PHA CHÍNH (G1 hoặc Pha 2B): Early Stopping theo Val Loss trên 92 trận Valid (chuẩn DeLTA gốc) ---
    for p in net.parameters():
        p.requires_grad = True
    max_ep = CFG.P2B_MAX_EPOCHS if schedule_mode == "G2" else CFG.G1_MAX_EPOCHS
    wrap_2b = wrap_train_model(net)
    raw_2b = unwrap_net(wrap_2b)

    vis_params = list(raw_2b.adapter.parameters()) + list(raw_2b.qformer.parameters()) + list(raw_2b.proj.parameters())
    gpt_params = list(raw_2b.gpt2.parameters())
    optimizer = torch.optim.AdamW([
        {"params": vis_params, "lr": lr_vis, "weight_decay": wd},
        {"params": gpt_params, "lr": lr_gpt, "weight_decay": wd},
    ])

    total_steps = max(1, len(dl_tr) * max_ep)
    warmup_steps = max(1, int(0.05 * total_steps))
    def _lr_fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    hist_2b, start_ep = [], 1
    best_val_loss, best_ep, no_imp = 9e9, 0, 0
    last_ckpt_name = "phase2b_last.pth.tar" if schedule_mode == "G2" else "stage2_last.pth.tar"
    best_ckpt_name = "phase2b_best.pth.tar" if schedule_mode == "G2" else "stage2_best.pth.tar"
    last_local = os.path.join(local_dir, last_ckpt_name)
    opt_local  = os.path.join(local_dir, "opt2b_resume.pt")

    if CLOUD.exists(f"{hf_dir}/{last_ckpt_name}"):
        dl_l = CLOUD.download_file(f"{hf_dir}/{last_ckpt_name}", local_dir=local_dir)
        old_h = CLOUD.download_json(f"{hf_dir}/history.json", tmp_dir=local_dir)
        if dl_l and os.path.exists(dl_l):
            ck = torch.load(dl_l, map_location="cpu")
            raw_2b.load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_val_loss = float(ck.get("best_val_loss", 9e9))
            best_ep = int(ck.get("best_ep", 0))
            no_imp = int(ck.get("no_imp", 0))
            if old_h:
                hist_2b = [r for r in old_h if r["epoch"] < start_ep]
            dl_opt = CLOUD.download_file(f"{hf_dir}/opt2b_resume.pt", local_dir=local_dir) if CLOUD.exists(f"{hf_dir}/opt2b_resume.pt") else opt_local
            if dl_opt and os.path.exists(dl_opt):
                opk = torch.load(dl_opt, map_location="cpu")
                optimizer.load_state_dict(opk["optimizer"])
                scheduler.load_state_dict(opk["scheduler"])
            else:
                for _ in range((start_ep - 1) * len(dl_tr)):
                    scheduler.step()
            print(f"[RESUME {exp_id}] Tiep tuc tu Epoch {start_ep}/{max_ep} (Best ValLoss={best_val_loss:.4f}, no_imp={no_imp})")

    best_local = os.path.join(local_dir, "best.pth.tar")
    best_dirty = False
    for ep in range(start_ep, max_ep + 1):
        t0 = time.time()
        wrap_2b.train()
        tr_l = 0.0
        for vf, toks, lmask, _, _ in clean_tqdm(dl_tr, desc=f"{exp_id} Ep {ep:02d}/{max_ep:02d}"):
            vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = wrap_2b(vf, toks, lmask).mean()
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_2b.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_l += float(loss.item())
        avg_tr = tr_l / max(1, len(dl_tr))

        # Chấm Val Loss trên 92 trận Valid (~3-5s/epoch)
        wrap_2b.eval()
        va_l = 0.0
        with torch.no_grad():
            for vf, toks, lmask, _, _ in dl_va:
                vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
                va_l += float(wrap_2b(vf, toks, lmask).mean().item())
        avg_va = va_l / max(1, len(dl_va))

        is_best = (avg_va < best_val_loss) or (best_ep == 0)
        if is_best:
            best_val_loss = avg_va
            best_ep = ep
            no_imp = 0
        else:
            if ep >= min_epochs:
                no_imp += 1

        elapsed = time.time() - t0
        tag = "[*BEST*]" if is_best else ""
        print(f"Epoch [{ep:02d}/{max_ep:02d}] | {exp_id} | TrLoss: {avg_tr:.4f} | ValLoss: {avg_va:.4f} | {elapsed:.1f}s {tag}")

        hist_2b.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "time_s": elapsed})
        torch.save({
            "epoch": ep,
            "state_dict": {k: v.cpu() for k, v in raw_2b.state_dict().items()},
            "best_val_loss": best_val_loss, "best_ep": best_ep, "no_imp": no_imp,
        }, last_local)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, opt_local)

        if is_best:
            shutil.copy2(last_local, best_local)
            best_dirty = True

        early_stopped = (ep >= min_epochs and no_imp >= CFG.CAP_PATIENCE)
        should_sync_ckpt = (ep % 5 == 0) or (ep == max_ep) or early_stopped
        if should_sync_ckpt:
            CLOUD.upload_file(last_local, f"{hf_dir}/{last_ckpt_name}")
            CLOUD.upload_file(opt_local, f"{hf_dir}/opt2b_resume.pt")
            if best_dirty and os.path.exists(best_local):
                CLOUD.upload_file(best_local, f"{hf_dir}/{best_ckpt_name}")
                CLOUD.upload_file(best_local, f"{hf_dir}/best.pth.tar")
                best_dirty = False
        CLOUD.upload_json(hist_2b, f"{hf_dir}/history.json", tmp_dir=local_dir)

        if early_stopped:
            print(f"[EARLY STOP] {exp_id} dung tai Ep {ep} (Best Ep={best_ep}, ValLoss={best_val_loss:.4f}).")
            break

    # Tải best.pth.tar (theo Val Loss) để chấm ĐÚNG 1 LẦN trên Valid & 1 LẦN trên Test
    if os.path.exists(best_local):
        raw_2b.load_state_dict(torch.load(best_local, map_location="cpu")["state_dict"])
    elif CLOUD.exists(f"{hf_dir}/best.pth.tar"):
        b_p = CLOUD.download_file(f"{hf_dir}/best.pth.tar", local_dir=local_dir)
        if b_p and os.path.exists(b_p):
            raw_2b.load_state_dict(torch.load(b_p, map_location="cpu")["state_dict"])

    refs_va, hyps_va = batched_caption_infer_2gpu(raw_2b, ds_va, prompt_mode=prompt_mode, decode_mode="D1", is_prediction_ds=False)
    val_m = evaluate_oracle_captioning(refs_va, hyps_va, game_ids=[s["game_id"] for s in ds_va.samples])
    val_score = oracle_composite_score(val_m)

    refs_te, hyps_te = batched_caption_infer_2gpu(raw_2b, ds_te, prompt_mode=prompt_mode, decode_mode="D1", is_prediction_ds=False)
    test_m = evaluate_oracle_captioning(refs_te, hyps_te, game_ids=[s["game_id"] for s in ds_te.samples])
    test_score = oracle_composite_score(test_m)
    CLOUD.upload_json([{"ref": r, "hyp": h} for r, h in zip(refs_te, hyps_te)], f"{hf_dir}/best_oracle_predictions_test.json", tmp_dir=local_dir)

    summary = {
        "exp_id": exp_id, "adapter": adapter_type, "stage1": stage1_mode, "schedule": schedule_mode,
        "window_sec": int(window_sec), "num_queries": int(num_queries),
        "lr_vis": lr_vis, "lr_gpt": lr_gpt, "wd": wd, "label_smoothing": label_smoothing,
        "prompt_mode": prompt_mode, "completed": True, "best_epoch": best_ep,
        "best_val_loss": float(best_val_loss),
        "val_score": float(val_score), "val_metrics": val_m,
        "best_score": float(test_score), "best_metrics": test_m,
    }
    print(
        f"[HOAN THANH {exp_id}] Ep={best_ep} (ValLoss={best_val_loss:.4f}) | "
        f"Valid Oracle: CIDEr={val_m['CIDEr']:.4f}, Dist2={val_m['Distinct_2']:.4f} | "
        f"Test Oracle: CIDEr={test_m['CIDEr']:.4f}, METEOR={test_m['METEOR']:.4f}, B4={test_m['Bleu_4']:.4f}, Dist2={test_m['Distinct_2']:.4f}, Trunc={test_m['Trunc_Rate']:.3f}"
    )
    CLOUD.upload_json(summary, f"{hf_dir}/oracle_eval_summary.json", tmp_dir=local_dir)
    del wrap_2b, net, optimizer, ds_tr, ds_va, ds_te, dl_tr, dl_va
    free_gpu()
    shutil.rmtree(local_dir, ignore_errors=True)
    return summary

# Smoke-test nhanh 1 batch (4 mẫu) cho cả D1 (Greedy) và D2 (Beam k=3) trước khi train 15 models
with torch.no_grad():
    _sm_net = Stage2CaptionGPT2("V1", window_sec=20, num_queries=8).to(DEVICE).eval()
    _sm_vf = torch.randn(4, time_to_frame_idx(20), CFG.FEATURE_DIM, device=DEVICE)
    _sm_p = torch.tensor(GPT2_ENC.encode("[corner]:"), dtype=torch.long, device=DEVICE).unsqueeze(0)
    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
        _o_d1 = _sm_net.generate_batch(_sm_vf, _sm_p, decode_mode="D1", max_new_tokens=16)
        _o_d2 = _sm_net.generate_batch(_sm_vf, _sm_p, decode_mode="D2", max_new_tokens=16)
    assert _o_d1.shape[0] == 4 and _o_d2.shape[0] == 4
    del _sm_net, _sm_vf, _sm_p, _o_d1, _o_d2
    free_gpu()
print("[ENGINE] San sang Engine Stage 1 + Stage 2 (Val Loss ES) + Smoke-Test D1/D2 OK.")

print("[ENGINE] San sang Engine Stage 1 + Stage 2 + Oracle Eval 2x GPU.")
""")

    # ==========================================================================
    # CELL 8: EXECUTE BATCH 2B.1 (6 MODELS ON T=30s, M=8 -> (V*, P*, G*))
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: THỰC THI ĐỢT 2B.1 (6 MODELS TRÊN T=30s, M=8) -> CHỐT (V*, P*, G*)
# ==============================================================================
BRANCH_B_RUNS = []

# --- Nhóm 2B.1a (Models 1-3): So sánh V1 vs V2 và G1 vs G2 dưới Stage 1 P2 ---
if should_run("2B1"):
    r1 = run_branch_b_exp("2B1_1_V1_P2_G2", "V1", "P2", "G2", window_sec=30, num_queries=8, lr_vis=5e-5, lr_gpt=1e-5, lr_vis_2a=1e-4)
    r2 = run_branch_b_exp("2B1_2_V2_P2_G1", "V2", "P2", "G1", window_sec=30, num_queries=8, lr_vis=5e-5, lr_gpt=5e-5)
    r3 = run_branch_b_exp("2B1_3_V2_P2_G2", "V2", "P2", "G2", window_sec=30, num_queries=8, lr_vis=5e-5, lr_gpt=1e-5, lr_vis_2a=1e-4)
    BRANCH_B_RUNS.extend([r1, r2, r3])
else:
    for eid in ["2B1_1_V1_P2_G2", "2B1_2_V2_P2_G1", "2B1_3_V2_P2_G2"]:
        s = CLOUD.download_json(f"step2_branch_b_captioning/runs/{eid}/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
        if s:
            BRANCH_B_RUNS.append(s)

# Chọn V_best & G_best từ B0 + {r1, r2, r3} DỰA TRÊN VALID (không rò rỉ Test)
def _sel_score(row):
    return row.get("val_score", row.get("best_score", -9e9))

pool_vg = list(BRANCH_B_RUNS)
if B0_REF and "oracle_gt" in B0_REF:
    pool_vg.append({
        "exp_id": "B0_full", "adapter": "V1", "stage1": "P2", "schedule": "G1",
        "window_sec": 30, "num_queries": 8,
        "val_score": oracle_composite_score(B0_REF["oracle_gt"]),
        "best_score": oracle_composite_score(B0_REF["oracle_gt"]), "best_metrics": B0_REF["oracle_gt"],
    })

best_vg_row = max(pool_vg, key=_sel_score) if pool_vg else None
V_BEST = best_vg_row["adapter"] if best_vg_row else "V2"
G_BEST = best_vg_row["schedule"] if best_vg_row else "G2"
print(f"[2B.1a (on Valid)] Chot V_best={V_BEST}, G_best={G_BEST} (Winner={best_vg_row['exp_id'] if best_vg_row else 'N/A'})")

# --- Nhóm 2B.1b (Models 4-6): Thử P1 (None) & P3 (15-cls + ITC) với V_best ---
if should_run("2B1"):
    r4 = run_branch_b_exp(
        f"2B1_4_{V_BEST}_P1_{G_BEST}", V_BEST, "P1", G_BEST, window_sec=30, num_queries=8,
        lr_vis=1e-4, lr_gpt=(1e-5 if G_BEST == "G2" else 5e-5), lr_vis_2a=1e-4, min_epochs=8
    )
    r5 = run_branch_b_exp(f"2B1_5_{V_BEST}_P3_G1", V_BEST, "P3", "G1", window_sec=30, num_queries=8, lr_vis=5e-5, lr_gpt=5e-5)
    r6 = run_branch_b_exp(f"2B1_6_{V_BEST}_P3_G2", V_BEST, "P3", "G2", window_sec=30, num_queries=8, lr_vis=5e-5, lr_gpt=1e-5, lr_vis_2a=1e-4)
    BRANCH_B_RUNS.extend([r4, r5, r6])
else:
    for eid in [f"2B1_4_{V_BEST}_P1_{G_BEST}", f"2B1_5_{V_BEST}_P3_G1", f"2B1_6_{V_BEST}_P3_G2"]:
        s = CLOUD.download_json(f"step2_branch_b_captioning/runs/{eid}/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
        if s:
            BRANCH_B_RUNS.append(s)

winner_2b1 = max(BRANCH_B_RUNS, key=_sel_score) if BRANCH_B_RUNS else None
V_STAR = winner_2b1["adapter"] if winner_2b1 else "V2"
P_STAR = winner_2b1["stage1"]  if winner_2b1 else "P3"
G_STAR = winner_2b1["schedule"] if winner_2b1 else "G2"
print(f"[2B.1 WINNER (on Valid)] Chot (V*, P*, G*) = ({V_STAR}, {P_STAR}, {G_STAR}) | Test CIDEr={winner_2b1['best_metrics']['CIDEr']:.4f} | METEOR={winner_2b1['best_metrics']['METEOR']:.4f}")
""")

    # ==========================================================================
    # CELL 9: EXECUTE BATCH 2B.2 (5 MODELS) & 2B.3 (4 MODELS) -> TOP-3 BRANCH B
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: THỰC THI ĐỢT 2B.2 (5 MODELS T_sec x M) & 2B.3 (4 MODELS HP) -> TOP-3 NHÁNH B
# ==============================================================================
LR_V_DEF = 5e-5
LR_G_DEF = 1e-5 if G_STAR == "G2" else 5e-5

# --- ĐỢT 2B.2a (3 models): Quét cửa sổ đối xứng T_sec in {16, 20, 24} tại M=8 ---
runs_2b2_win = []
for w_s in [16, 20, 24]:
    eid = f"2B2_{V_STAR}_{P_STAR}_{G_STAR}_T{w_s}_M8"
    if should_run("2B2"):
        r = run_branch_b_exp(eid, V_STAR, P_STAR, G_STAR, window_sec=w_s, num_queries=8, lr_vis=LR_V_DEF, lr_gpt=LR_G_DEF)
    else:
        r = CLOUD.download_json(f"step2_branch_b_captioning/runs/{eid}/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
    if r:
        runs_2b2_win.append(r)
        BRANCH_B_RUNS.append(r)

# Đối chiếu thêm T=30s từ 2B.1 trên VALID
t30_ref = next((r for r in BRANCH_B_RUNS if r["adapter"] == V_STAR and r["stage1"] == P_STAR and r["schedule"] == G_STAR and r["window_sec"] == 30 and r["num_queries"] == 8), None)
win_pool = runs_2b2_win + ([t30_ref] if t30_ref else [])
best_win_row = max(win_pool, key=_sel_score) if win_pool else None
T_STAR = int(best_win_row["window_sec"]) if best_win_row else 20
print(f"[2B.2a (on Valid)] Chot cua so toi uu T_sec* = {T_STAR}s (frames={time_to_frame_idx(T_STAR)})")

# --- ĐỢT 2B.2b (2 models): Quét M in {4, 16} tại T_sec* ---
runs_2b2_m = []
for m_q in [4, 16]:
    eid = f"2B2_{V_STAR}_{P_STAR}_{G_STAR}_T{T_STAR}_M{m_q}"
    if should_run("2B2"):
        r = run_branch_b_exp(eid, V_STAR, P_STAR, G_STAR, window_sec=T_STAR, num_queries=m_q, lr_vis=LR_V_DEF, lr_gpt=LR_G_DEF)
    else:
        r = CLOUD.download_json(f"step2_branch_b_captioning/runs/{eid}/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
    if r:
        runs_2b2_m.append(r)
        BRANCH_B_RUNS.append(r)

# Chọn Top-2 cấu hình (T_sec, M) duy nhất từ các runs của (V*, P*, G*) theo VALID
tm_candidates = {}
for r in BRANCH_B_RUNS:
    if (r.get("adapter"), r.get("stage1"), r.get("schedule")) != (V_STAR, P_STAR, G_STAR):
        continue
    key_tm = (int(r["window_sec"]), int(r["num_queries"]))
    if key_tm not in tm_candidates or _sel_score(r) > _sel_score(tm_candidates[key_tm]):
        tm_candidates[key_tm] = r
top2_tm = sorted(tm_candidates.values(), key=_sel_score, reverse=True)[:2]
print(f"[2B.2 TOP-2 (T_sec, M) on Valid] {[ (x['window_sec'], x['num_queries'], round(x.get('val_metrics', x['best_metrics'])['CIDEr'], 4)) for x in top2_tm ]}")

# --- ĐỢT 2B.3 (4 models): Tinh chỉnh 2 bộ siêu tham số trên Top-2 (T_sec, M) ---
HP_SETS = [
    ("HP1", 1e-4, 2e-5, 0.01, 0.05),
    ("HP2", 2e-4, 5e-5, 0.01, 0.10),
]

for rk_i, tm_row in enumerate(top2_tm, start=1):
    t_s, m_q = int(tm_row["window_sec"]), int(tm_row["num_queries"])
    for hp_name, lrv, lrg, wdec, ls_v in HP_SETS:
        eid = f"2B3_R{rk_i}_{V_STAR}_{P_STAR}_{G_STAR}_T{t_s}_M{m_q}_{hp_name}"
        if should_run("2B3"):
            r = run_branch_b_exp(
                eid, V_STAR, P_STAR, G_STAR, window_sec=t_s, num_queries=m_q,
                lr_vis=lrv, lr_gpt=lrg, wd=wdec, label_smoothing=ls_v
            )
        else:
            r = CLOUD.download_json(f"step2_branch_b_captioning/runs/{eid}/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
        if r:
            BRANCH_B_RUNS.append(r)

# --- Xếp hạng 15 models Nhánh B theo VALID (lọc Distinct-2 >= 0.015 trên Valid) & Chốt Top-3 Nhánh B ---
if not should_run("2B1") and not should_run("2B2") and not should_run("2B3") and CLOUD.exists("step2_branch_b_captioning/top3_configs.json"):
    _t3_obj = CLOUD.download_json("step2_branch_b_captioning/top3_configs.json", tmp_dir=CFG.WORK_TMP) or {}
    TOP3_B = [v for k in ["B_top1", "B_top2", "B_top3"] for v in [_t3_obj.get(k)] if v is not None] or _t3_obj.get("top", [])
    ranked_b = (CLOUD.download_json("step2_branch_b_captioning/branch_b_leaderboard.json", tmp_dir=CFG.WORK_TMP) or {}).get("leaderboard", TOP3_B)
else:
    valid_b = [r for r in BRANCH_B_RUNS if r.get("val_metrics", r["best_metrics"]).get("Distinct_2", 0.0) >= CFG.MIN_DISTINCT_2]
    ranked_b = sorted(valid_b or BRANCH_B_RUNS, key=_sel_score, reverse=True)
    TOP3_B = ranked_b[:3]
    factor_ablation_b = {
        "adapter_schedule_2B1a": [
            {"exp_id": r["exp_id"], "adapter": r["adapter"], "stage1": r["stage1"], "schedule": r["schedule"],
             "val_CIDEr": r.get("val_metrics", {}).get("CIDEr"), "test_CIDEr": r["best_metrics"]["CIDEr"],
             "test_METEOR": r["best_metrics"]["METEOR"], "test_Dist2": r["best_metrics"]["Distinct_2"]}
            for r in BRANCH_B_RUNS if r["exp_id"].startswith("2B1_")
        ],
        "window_and_queries_2B2": [
            {"exp_id": r["exp_id"], "window_sec": r["window_sec"], "num_queries": r["num_queries"],
             "val_CIDEr": r.get("val_metrics", {}).get("CIDEr"), "test_CIDEr": r["best_metrics"]["CIDEr"],
             "test_METEOR": r["best_metrics"]["METEOR"], "test_Dist2": r["best_metrics"]["Distinct_2"]}
            for r in BRANCH_B_RUNS if r["exp_id"].startswith("2B2_") or r["exp_id"].startswith("2B1_")
        ],
        "hyperparams_2B3": [
            {"exp_id": r["exp_id"], "lr_vis": r["lr_vis"], "lr_gpt": r["lr_gpt"], "label_smoothing": r["label_smoothing"],
             "val_CIDEr": r.get("val_metrics", {}).get("CIDEr"), "test_CIDEr": r["best_metrics"]["CIDEr"],
             "test_METEOR": r["best_metrics"]["METEOR"], "test_Dist2": r["best_metrics"]["Distinct_2"]}
            for r in BRANCH_B_RUNS if r["exp_id"].startswith("2B3_")
        ],
    }
    CLOUD.upload_json({"leaderboard": ranked_b}, "step2_branch_b_captioning/branch_b_leaderboard.json")
    CLOUD.upload_json(factor_ablation_b, "step2_branch_b_captioning/factor_ablation_summary.json")
    CLOUD.upload_json({"B_top1": TOP3_B[0], "B_top2": TOP3_B[1], "B_top3": TOP3_B[2]} if len(TOP3_B) >= 3 else {"top": TOP3_B}, "step2_branch_b_captioning/top3_configs.json")

print("\n[LEADERBOARD NHANH B — ORACLE GT CAPTIONING]")
for rk, row in enumerate(ranked_b, start=1):
    m = row["best_metrics"]
    vm = row.get("val_metrics", {})
    print(f"Rank {rk:02d} | {row['exp_id']:36s} | ValCIDEr={vm.get('CIDEr', 0):.4f} | Test CIDEr={m['CIDEr']:.4f} | METEOR={m['METEOR']:.4f} | B4={m['Bleu_4']:.4f} | Dist2={m['Distinct_2']:.4f}")
""")

    # ==========================================================================
    # CELL 10: STEP 3 MODEL — TRAIN B_TOP1_C2 WITH EVENT PROMPT C2
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 10: BƯỚC 3 — HUẤN LUYỆN B_top1_C2 VỚI EVENT PROMPT C2 (+ PROMPT DROPOUT 0.2)
# ==============================================================================
B_TOP1 = TOP3_B[0] if len(TOP3_B) > 0 else None
B_TOP1_C2 = None

if should_run("C2") and B_TOP1 is not None:
    B_TOP1_C2 = run_branch_b_exp(
        exp_id="B_top1_C2",
        adapter_type=B_TOP1["adapter"],
        stage1_mode=B_TOP1["stage1"],
        schedule_mode=B_TOP1["schedule"],
        window_sec=B_TOP1["window_sec"],
        num_queries=B_TOP1["num_queries"],
        lr_vis=B_TOP1["lr_vis"],
        lr_gpt=B_TOP1["lr_gpt"],
        wd=B_TOP1["wd"],
        label_smoothing=B_TOP1["label_smoothing"],
        prompt_mode="C2",
        prompt_dropout=0.2,
        hf_root="step3_cross_dvc_3x3",
    )
    print(f"[B_top1_C2 DONE] Oracle CIDEr={B_TOP1_C2['best_metrics']['CIDEr']:.4f} | METEOR={B_TOP1_C2['best_metrics']['METEOR']:.4f}")
else:
    B_TOP1_C2 = CLOUD.download_json("step3_cross_dvc_3x3/B_top1_C2/oracle_eval_summary.json", tmp_dir=CFG.WORK_TMP)
""")

    # ==========================================================================
    # CELL 11: CROSS-DVC 3x3 EVALUATION (D1 & D2) & FINAL SUMMARY
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 11: GHÉP CHÉO 3 × 3 END-TO-END DVC (D1 GREEDY & D2 BEAM k=3) TRÊN 98 TRẬN TEST
# ==============================================================================
if should_run("DVC"):
    if len(TOP3_A_PROPOSALS) < 1:
        raise RuntimeError("[LOI] Chua co proposals cua Nhanh A tren HF (step1_branch_a_spotting/top3_proposals/). Hay chay Notebook 1 truoc.")

    # Chuẩn bị danh sách (alias_A, alias_B, B_summary, hf_ckpt_subpath, prompt_mode)
    b_entries = []
    for idx_b, b_row in enumerate(TOP3_B, start=1):
        b_entries.append((f"B_top{idx_b}", b_row, f"step2_branch_b_captioning/runs/{b_row['exp_id']}/best.pth.tar", "C1"))
    if B_TOP1_C2 is not None:
        b_entries.append(("B_top1_C2", B_TOP1_C2, "step3_cross_dvc_3x3/B_top1_C2/best.pth.tar", "C2"))

    ALL_DVC_BENCHMARKS = []
    tmp_dvc_root = os.path.join(CFG.WORK_TMP, "cross_dvc_eval")
    os.makedirs(tmp_dvc_root, exist_ok=True)

    # Tải từng B model một lần để chạy trên tất cả Top-3 A x {D1, D2} (giảm số lần tải checkpoint)
    for b_alias, b_row, hf_ckpt, p_mode in b_entries:
        b_tmp = os.path.join(tmp_dvc_root, b_alias)
        os.makedirs(b_tmp, exist_ok=True)
        b_ckpt_p = CLOUD.download_file(hf_ckpt, local_dir=b_tmp)

        cap_net = Stage2CaptionGPT2(
            adapter_type=b_row["adapter"],
            window_sec=b_row["window_sec"],
            num_queries=b_row["num_queries"],
            label_smoothing=0.0,
        ).to(DEVICE)
        cap_net.load_state_dict(torch.load(b_ckpt_p, map_location=DEVICE)["state_dict"])
        cap_net.eval()

        for a_alias, a_info in TOP3_A_PROPOSALS.items():
            a_dir = a_info["dir"]
            for d_mode in ["D1", "D2"]:
                combo_id = f"{a_alias}__x__{b_alias}__{p_mode}__{d_mode}"
                combo_hf = f"step3_cross_dvc_3x3/combinations/{combo_id}"

                if CLOUD.exists(f"{combo_hf}/dvc_metrics.json"):
                    m_cached = CLOUD.download_json(f"{combo_hf}/dvc_metrics.json", tmp_dir=b_tmp)
                    if m_cached:
                        ALL_DVC_BENCHMARKS.append(m_cached)
                        print(f"[DVC SKIP] {combo_id:34s} | SODA_c={m_cached.get('SODA_c')} | CIDEr@30={m_cached['CIDEr']:.4f} | METEOR@30={m_cached['METEOR']:.4f}")
                        continue

                t0 = time.time()
                ds_pred = E2ESpotPredictionCaptionDataset(TEST_GAMES, a_dir, window_sec=b_row["window_sec"], prompt_mode=p_mode)
                cap_map = batched_caption_infer_2gpu(cap_net, ds_pred, prompt_mode=p_mode, decode_mode=d_mode, is_prediction_ds=True)

                combo_out_dir = os.path.join(b_tmp, combo_id)
                all_hyps, all_gids = [], []
                for g_id, g in enumerate(TEST_GAMES):
                    gn = g.replace("\\", "/").strip("/")
                    in_sp = os.path.join(a_dir, gn, "results_spotting.json")
                    if not os.path.exists(in_sp):
                        continue
                    with open(in_sp, "r", encoding="utf-8") as f:
                        pd_obj = json.load(f)
                    for c_id, ann in enumerate(pd_obj.get("predictions", [])):
                        cmt = cap_map.get((g_id, c_id), "[PLAYER] passes the ball.")
                        ann["comment"] = cmt
                        all_hyps.append(cmt)
                        all_gids.append(g_id)
                    gf = os.path.join(combo_out_dir, gn)
                    os.makedirs(gf, exist_ok=True)
                    with open(os.path.join(gf, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                        json.dump(pd_obj, f, indent=2)

                dvc_zip = os.path.join(b_tmp, f"{combo_id}_results_dense_captioning_test.zip")
                with zipfile.ZipFile(dvc_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                    for dp, _, fns in os.walk(combo_out_dir):
                        for fn in fns:
                            if fn == "results_dense_captioning.json":
                                fp = os.path.join(dp, fn)
                                zf.write(fp, os.path.relpath(fp, combo_out_dir))

                res_dvc = evaluate_dvc(
                    SoccerNet_path=CFG.LABELS_DIR,
                    Predictions_path=dvc_zip,
                    split=["test"],
                    version=2,
                    prediction_file="results_dense_captioning.json",
                    window_size=30,
                    include_SODA=True,
                )
                div = compute_diversity_metrics(all_hyps, game_ids=all_gids)
                combo_metrics = {
                    "combo_id": combo_id,
                    "A_alias": a_alias,
                    "A_exp_id": a_info.get("config", {}).get("exp_id", a_alias),
                    "B_alias": b_alias,
                    "B_exp_id": b_row.get("exp_id", b_alias),
                    "prompt_mode": p_mode,
                    "decode_mode": d_mode,
                    "n_captions": len(all_hyps),
                    "SODA_c": float(res_dvc["SODA_c"]) if res_dvc.get("SODA_c") is not None else None,
                    "CIDEr": float(res_dvc.get("CIDEr", 0.0)),
                    "METEOR": float(res_dvc.get("METEOR", 0.0)),
                    "Bleu_4": float(res_dvc.get("Bleu_4", 0.0)),
                    "ROUGE_L": float(res_dvc.get("ROUGE_L", 0.0)),
                    "Precision": float(res_dvc.get("Precision", 0.0)),
                    "Recall": float(res_dvc.get("Recall", 0.0)),
                    **div,
                    "time_s": round(time.time() - t0, 1),
                }
                CLOUD.upload_file(dvc_zip, f"{combo_hf}/results_dense_captioning_test.zip")
                CLOUD.upload_json(combo_metrics, f"{combo_hf}/dvc_metrics.json", tmp_dir=b_tmp)
                ALL_DVC_BENCHMARKS.append(combo_metrics)
                print(
                    f"[DVC DONE] {combo_id:34s} | SODA_c={combo_metrics['SODA_c']} | "
                    f"CIDEr@30={combo_metrics['CIDEr']:.4f} | METEOR@30={combo_metrics['METEOR']:.4f} | "
                    f"B4@30={combo_metrics['Bleu_4']:.4f} | Dist2={combo_metrics['Distinct_2']:.4f} | {combo_metrics['time_s']}s"
                )
                shutil.rmtree(combo_out_dir, ignore_errors=True)
                if os.path.exists(dvc_zip):
                    os.remove(dvc_zip)

        del cap_net
        free_gpu()
        shutil.rmtree(b_tmp, ignore_errors=True)

    ranked_dvc = sorted(
        ALL_DVC_BENCHMARKS,
        key=lambda x: ((x["SODA_c"] if x["SODA_c"] is not None else 0.0), x["CIDEr"], x["METEOR"]),
        reverse=True,
    )
    dvc_factor_ablation = {
        "by_decode_mode": {
            dm: {
                "mean_SODA_c": float(np.mean([x["SODA_c"] for x in ALL_DVC_BENCHMARKS if x["decode_mode"] == dm and x["SODA_c"] is not None] or [0.0])),
                "mean_CIDEr": float(np.mean([x["CIDEr"] for x in ALL_DVC_BENCHMARKS if x["decode_mode"] == dm] or [0.0])),
                "mean_Dist2_match": float(np.mean([x.get("Distinct_2_per_match", x["Distinct_2"]) for x in ALL_DVC_BENCHMARKS if x["decode_mode"] == dm] or [0.0])),
            }
            for dm in ["D1", "D2"]
        },
        "C1_vs_C2_on_B_top1": [
            {"combo_id": x["combo_id"], "prompt": x["prompt_mode"], "decode": x["decode_mode"],
             "SODA_c": x["SODA_c"], "CIDEr": x["CIDEr"], "METEOR": x["METEOR"],
             "Unique_Captions": x.get("Unique_Captions"), "Dist2_match": x.get("Distinct_2_per_match")}
            for x in ALL_DVC_BENCHMARKS if x["B_alias"] in ("B_top1", "B_top1_C2")
        ],
    }
    final_summary = {
        "references": {
            "DeLTA_Lab_Baidu": BAIDU_REF,
            "B0_full_E2ESpot": B0_REF,
        },
        "cross_dvc_3x3_ranked": ranked_dvc,
        "dvc_factor_ablation": dvc_factor_ablation,
        "best_e2espot_dvc": ranked_dvc[0] if ranked_dvc else None,
    }
    CLOUD.upload_json(final_summary, "step3_cross_dvc_3x3/final_3x3_benchmark_summary.json")

    print("\n[FINAL END-TO-END DVC BENCHMARK SUMMARY — 98 TEST GAMES]")
    if BAIDU_REF:
        print(f"REF DeLTA-Lab Baidu   | SODA_c={BAIDU_REF.get('SODA_c')} | CIDEr@30={BAIDU_REF.get('CIDEr', 0):.4f} | METEOR@30={BAIDU_REF.get('METEOR', 0):.4f} | B4@30={BAIDU_REF.get('Bleu_4', 0):.4f}")
    if B0_REF and "dvc" in B0_REF:
        d0 = B0_REF["dvc"]
        print(f"REF B0_full E2E-Spot  | SODA_c={d0.get('SODA_c')} | CIDEr@30={d0.get('CIDEr', 0):.4f} | METEOR@30={d0.get('METEOR', 0):.4f} | B4@30={d0.get('Bleu_4', 0):.4f}")
    for rk, row in enumerate(ranked_dvc[:12], start=1):
        print(f"Rank {rk:02d} | {row['combo_id']:34s} | SODA_c={row['SODA_c']} | CIDEr@30={row['CIDEr']:.4f} | METEOR@30={row['METEOR']:.4f} | B4@30={row['Bleu_4']:.4f} | Dist2={row['Distinct_2']:.4f}")

if os.path.exists("/kaggle/working"):
    regular_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk("/kaggle/working", followlinks=False)
        for fn in fns
        if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"[ZERO-DISK CHECK] /kaggle/working/ regular file bytes = {regular_bytes} Bytes ({regular_bytes / (1024**2):.2f} MB)")

print("[NB2 HOAN TAT] Toan bo thuc nghiem 26 models + Ghep cheo 3x3 da dong bo tren Hugging Face Hub!")
""")

    # Kiểm tra cú pháp AST cho tất cả các code cells
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            ast.parse(c["source"][0])

    out_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "notebooks", "02_model_experiments", "02_branch_b_captioning_and_cross_dvc.ipynb"))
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
    print(f"Generated NB2 -> {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_nb2()
