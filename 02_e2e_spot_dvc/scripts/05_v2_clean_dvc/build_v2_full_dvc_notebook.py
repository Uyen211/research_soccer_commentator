"""
Trình biên dịch Notebook Kaggle V2 (Phương án B):
1 Mô Hình Full DVC E2E Sạch (A3_k9 + Stage 1 P3 + Stage 2 B_V2_C2)
+ 2x Tesla T4 Song Song + Auto-Resume GitHub (v2-full-dvc)
+ Đầy đủ Metrics DeLTA Lab & V2 + Gap-Fill V2 (4.5s, 300s dedup)
+ Đo độ trễ 98 trận & 1 trận Full Streaming (Major + Gap-Fill)
+ Dựng Video Demo .mp4 từ .mkv gốc (edge-tts + .ass + ffmpeg).
"""

import ast
import json
import os


def build_notebook():
    cells = []
    ast_errors = []

    def add_md(source: str):
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in source.strip("\n").splitlines()],
            }
        )

    def add_code(source: str):
        clean_src = source.strip("\n")
        try:
            ast.parse(clean_src)
        except SyntaxError as e:
            ast_errors.append((len(cells), f"Line {e.lineno}: {e.msg}"))
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in clean_src.splitlines()],
            }
        )

    # ==========================================================================
    # CELL 0: MARKDOWN MANIFESTO
    # ==========================================================================
    add_md(r"""# SoccerCommentator V2 (Phương án B): 1 Mô Hình Full DVC Sạch + Gap-Fill V2 + Latency + Demo Video

**Kiến trúc 1 mô hình thống nhất (giữ sạch `16` Q-Former tokens đã đạt `0.5110` Oracle CIDEr):**
1. **Nhánh A (`A3_k9 V2`):** `LambdaLR` (Warmup `2` ep + Cosine `T_max=22`, kẹp sàn `0.05`, `max_epochs=45`, `patience=10`), chuẩn `actionness` NMS + `compute_amap=True`, chặn còi giao bóng Hiệp 1 (`half==1, t<=25s, whistle`), hiệu chuẩn **Event Gating** theo `Exact Precision@30s >= 0.65` trên Valid.
2. **Nhánh B (`Stage 1 P3` + `Stage 2 B_V2_C2`):**
   - `Stage 1 P3`: `batch_size=128` (`64`/GPU trên `2× T4`), `LambdaLR` (`T_max=15`, sàn `0.05`).
   - `Stage 2`: `lr_vis = lr_gpt = 5e-5`, `C2_PROMPT_DROPOUT = 0.35`, `LambdaLR` (`T_max=20`, sàn `0.05`, `max_epochs=30`, `patience=7`). Từ Epoch `6`, chọn `best.pth.tar` theo **`Val Oracle Greedy CIDEr` (cổng `Distinct_2 >= 0.015`)**.
3. **Đánh giá & Gap-Fill V2 & Demo:**
   - Trên `92` Valid: so sánh nhanh `{C1_always, C2_raw, C2_gated} × D1` và `BEST_PROMPT × D2` (không `SODA`) để chốt **1 cấu hình cuối `(BEST_PROMPT, BEST_DECODE)`**, rồi chấm **đúng 1 lần** cấu hình chốt trên `98` Test (đủ chuẩn DeLTA Lab `@30s`, `@5s`, `SODA_*` + V2).
   - **Gap-Fill V2 (`4.5s`):** Khử lặp cửa sổ `300s` (`Jaccard < 0.50`, `MiniLM < 0.85`), giữ bình luận đầu Hiệp 1 (`t >= 15s`) + lọc câu sai hiệp đấu.
   - **Đo độ trễ:** 98 trận DVC (`2× T4`) + 1 trận Full Streaming (`cuda:0`, `Major Event + Gap-Fill` $\to$ `RTF`).
   - **Video Demo:** Dựng `.mp4` từ `.mkv` gốc (`edge-tts` + `.srt`/`.ass` phân biệt màu + `ffmpeg sidechaincompress`), tuân thủ `Zero-Disk /tmp/` và đồng bộ GitHub Release `v2-full-dvc`.

*Điều chỉnh `CFG.RUN_STAGES` ở Cell 3 (`"ALL"` hoặc subset) nếu muốn chạy từng chặng hoặc resume sau khi ngắt phiên 12h.*""")

    # ==========================================================================
    # CELL 1: ENVIRONMENT, /tmp/ ROUTING, PACKAGES, clean_tqdm & CloudSyncManager
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 1: MÔI TRƯỜNG, /tmp/ ROUTING, PACKAGES, clean_tqdm & CloudSyncManager
# ==============================================================================
import os
import sys
import glob
import time
import json
import math
import copy
import random
import shutil
import zipfile
import logging
import warnings
import subprocess
import threading
import contextlib
import io
from collections import OrderedDict, Counter, defaultdict
from types import SimpleNamespace

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# 1. Định tuyến 100% cache sang /tmp/ để giữ /kaggle/working/ = 0.00 MB
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for _d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/nltk_data", "/tmp/v2_runs", "/tmp/e2espot_features", "/tmp/demo_v2", "/tmp/SoccerNet", "/tmp/gh_downloads"]:
    os.makedirs(_d, exist_ok=True)

if os.path.exists("/kaggle/working"):
    _sn_link = "/kaggle/working/SoccerNet"
    if not os.path.exists(_sn_link) and not os.path.islink(_sn_link):
        os.symlink("/tmp/SoccerNet", _sn_link)

# 2. Cài đặt thư viện cần thiết
def _pip_install(args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

_pip_install(["SoccerNet", "tiktoken", "huggingface_hub>=0.25.0", "nltk", "rouge-score", "scikit-learn", "transformers", "sentence-transformers", "edge-tts", "soundfile", "imageio-ffmpeg"])
try:
    import nlgeval  # noqa: F401
except ImportError:
    _pip_install(["--no-deps", "git+https://github.com/Maluuba/nlg-eval.git@master"])

import nltk
if "/tmp/nltk_data" not in nltk.data.path:
    nltk.data.path.append("/tmp/nltk_data")
for _pkg in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    try:
        nltk.download(_pkg, download_dir="/tmp/nltk_data", quiet=True)
    except Exception:
        pass

FFMPEG_BIN = shutil.which("ffmpeg")
if not FFMPEG_BIN:
    import imageio_ffmpeg
    FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
print(f"[ENV] ffmpeg = {FFMPEG_BIN}")

# 3. Monkey-patch Python 3.13 (BaseProcess.is_alive) & NLGEval (tắt SPICE Java) — idempotent
import multiprocessing.process as _mp_proc
if hasattr(_mp_proc.BaseProcess, "is_alive") and not getattr(_mp_proc.BaseProcess.is_alive, "_safe_is_alive_patched", False):
    _orig_is_alive = _mp_proc.BaseProcess.is_alive
    def _safe_is_alive(self):
        try:
            return _orig_is_alive(self)
        except AssertionError:
            return False
    _safe_is_alive._safe_is_alive_patched = True
    _mp_proc.BaseProcess.is_alive = _safe_is_alive

import nlgeval as _nlgeval_mod
if not getattr(_nlgeval_mod.NLGEval.__init__, "_spice_patched", False):
    _orig_nlg_init = _nlgeval_mod.NLGEval.__init__
    def _nlg_init_no_spice(self, no_overlap=False, no_skipthoughts=True, no_glove=True, metrics_to_omit=None, **kwargs):
        omit = list(metrics_to_omit) if metrics_to_omit else []
        if "SPICE" not in omit:
            omit.append("SPICE")
        _orig_nlg_init(self, no_overlap=no_overlap, no_skipthoughts=no_skipthoughts, no_glove=no_glove, metrics_to_omit=omit, **kwargs)
    _nlg_init_no_spice._spice_patched = True
    _nlgeval_mod.NLGEval.__init__ = _nlg_init_no_spice

# 4. Tắt HTTP log rác & chuẩn hóa clean_tqdm
for _noisy in ["httpx", "httpcore", "urllib3", "requests", "filelock", "huggingface_hub", "transformers", "sentence_transformers"]:
    _lg = logging.getLogger(_noisy)
    _lg.setLevel(logging.WARNING)
    _lg.propagate = False

from tqdm import tqdm
def clean_tqdm(iterable=None, desc="", total=None, leave=False):
    return tqdm(iterable, desc=desc, total=total, file=sys.stdout, mininterval=1.0, ascii=True, leave=leave, dynamic_ncols=True)

# 5. Secrets & CloudSyncManager (GitHub Repo + Release v2-full-dvc)
import requests
from huggingface_hub import snapshot_download, hf_hub_download
try:
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
except Exception:
    pass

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
    HEAVY_EXTS = (".pth.tar", ".pt", ".pth", ".ckpt", ".zip", ".tar.gz", ".npy", ".bin", ".safetensors", ".onnx", ".mp4", ".mkv", ".wav", ".mp3")
    MAX_GIT_BYTES = 45 * 1024 * 1024
    RELEASE_GROUPS = [
        ("v2_full_dvc/", "v2-full-dvc", "V2 Full DVC Clean + Gap-Fill V2 & Demo"),
        ("final_full_50ep/", "final-full-50ep", "Final Full 50-Epoch Models & DVC"),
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
        self._lock = threading.Lock()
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
        with self._lock:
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

    def get_asset_download_url(self, subpath):
        subpath = subpath.lstrip("/")
        tag, _, aname = self.resolve_release(subpath)
        if aname in self.release_assets_by_tag.get(tag, {}):
            return self.release_assets_by_tag[tag][aname].get("browser_download_url", "")
        return f"https://github.com/{self.repo_id}/blob/main/{subpath}"

    def upload_json(self, obj, subpath, tmp_dir="/tmp/v2_runs"):
        os.makedirs(tmp_dir, exist_ok=True)
        safe_name = subpath.lstrip("/").replace("/", "_")
        tmp_p = os.path.join(tmp_dir, safe_name)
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
    # CELL 2: 2x TESLA T4, SEED, BALANCED LOSS DATA PARALLEL, LambdaLR & LATENCY
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 2: KHỞI TẠO 2x TESLA T4, SEED, BalancedLossDataParallel & LambdaLR
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import concurrent.futures

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0

def set_deterministic_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_deterministic_seed(42)

def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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

class BalancedLossDataParallel(nn.Module):
    '''Bọc model (và optional loss_fn) chạy AMP FP16 an toàn trên DataParallel (2x T4).'''
    def __init__(self, net, loss_fn=None):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn

    def forward(self, *inputs, targets=None):
        is_cuda = inputs[0].is_cuda
        with torch.amp.autocast("cuda", enabled=is_cuda, dtype=torch.float16):
            if self.loss_fn is None:
                loss = self.net(*inputs)
            else:
                logits = self.net(*inputs)
                loss = self.loss_fn(logits.float(), targets)
        return loss.unsqueeze(0)

def wrap_train_model(net, loss_fn=None):
    net = net.to(DEVICE)
    wrapped = BalancedLossDataParallel(net, loss_fn).to(DEVICE)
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

def eval_loss_safe(wrap, raw, *inputs, targets=None):
    '''Tránh lỗi DataParallel scatter rỗng (NaN) khi batch cuối của dl_va có size < NUM_GPUS.'''
    bs = inputs[0].size(0)
    if NUM_GPUS > 1 and bs < NUM_GPUS:
        with torch.amp.autocast("cuda", enabled=inputs[0].is_cuda, dtype=torch.float16):
            if targets is None:
                return float(raw(*inputs).item())
            return float(wrap.module.loss_fn(raw(*inputs).float(), targets).item())
    return float(wrap(*inputs, targets=targets).mean().item())

def build_clamped_warmup_cosine_scheduler(optimizer, total_warmup, cosine_total, min_ratio=0.05):
    '''
    1 scheduler LambdaLR duy nhất:
    - [0 .. total_warmup): tăng tuyến tính 0 -> 1.0
    - [total_warmup .. total_warmup + cosine_total]: Cosine decay 1.0 -> min_ratio
    - Sau đó: kẹp cứng ở min_ratio (không bao giờ bật tăng ngược lại).
    '''
    w = max(0, int(total_warmup))
    c = max(1, int(cosine_total))
    mr = float(min_ratio)

    def _lr_fn(step):
        if w > 0 and step < w:
            return max(1e-3, float(step + 1) / float(w))
        prog = min(1.0, float(max(0, step - w)) / float(c))
        return max(mr, mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

print(f"[GPU] DEVICE={DEVICE} | NUM_GPUS={NUM_GPUS}" + (f" ({torch.cuda.get_device_name(0)})" if NUM_GPUS > 0 else ""))
free_gpu()
""")

    # ==========================================================================
    # CELL 3: SINGLE-SOURCE CFG V2
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: CẤU HÌNH TOÀN CỤC CFG V2 (SINGLE SOURCE OF TRUTH)
# ==============================================================================
CFG = SimpleNamespace(
    GH_ROOT="v2_full_dvc",
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    HF_VIDEO_REPO="SoccerNet/SoccerNet_raw_HQ",
    HF_VIDEO_REV="videos-224p",
    LABELS_DIR="/tmp/SoccerNet",
    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/v2_runs",
    DEMO_DIR="/tmp/demo_v2",

    # Đặc trưng E2E-Spot 736d @ 25/12 FPS
    FPS_E2E=25.0 / 12.0,
    FEATURE_DIM=736,
    D_MODEL=768,
    TEXT_EMBED_DIM=384,
    # getMetaDataTask("caption", "SoccerNet", 2) trả về 13 lớp (loại time/funfact/attendance trong 15 nhãn thô, thêm placeholder 'comments')
    NUM_CLASSES_CAPTION=13,

    # Nhánh A (A3_k9 V2) — LambdaLR Warmup+Cosine ngắn đúng nhịp (T_max=22) + patience=10
    SPOT_MAX_EPOCHS=45,
    SPOT_WARMUP_EPOCHS=2,
    SPOT_COSINE_TMAX=22,
    SPOT_MIN_RATIO=0.05,
    SPOT_PATIENCE=10,
    SPOT_LR=3e-4,
    SPOT_WD=1e-2,
    SPOT_FG_WEIGHT=10.0,
    SPOT_RADIUS=1,
    SPOT_CHUNK_LEN=256,
    SPOT_CHUNK_STRIDE=192,
    SPOT_BATCH_SIZE=64,
    SPOT_EVAL_CHUNK=1024,
    SPOT_EVAL_OVERLAP=16,

    # NMS & Event Gating trên Valid
    AMAP_NMS_THRESH=0.01,
    NMS_MODES=["actionness"],
    NMS_WINDOWS_SEC=[20, 25, 30],
    NMS_THRESHOLDS=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    MIN_SPOTS_PER_GAME=60.0,
    MAX_SPOTS_PER_GAME=100.0,
    BLOCK_H1_WHISTLE_SEC=25.0,
    GATING_TARGET_PREC=0.65,
    GATING_MIN_VAL_SUPPORT=5,

    # Nhánh B Stage 1 (P3) — batch_size=128 (64/GPU trên 2x T4 cho Contrastive ITC)
    S1_BATCH_SIZE=128,
    S1_EPOCHS=25,
    S1_WARMUP_EPOCHS=1,
    S1_COSINE_TMAX=15,
    S1_MIN_RATIO=0.05,
    S1_PATIENCE=6,
    S1_LR=1e-4,
    S1_WD=1e-2,

    # Nhánh B Stage 2 (B_V2_C2 sạch, 16 Q-Former tokens)
    CAP_WINDOW_SEC=30,
    CAP_NUM_QUERIES=16,
    CAP_MAX_EPOCHS=30,
    CAP_PATIENCE=7,
    CAP_WARMUP_RATIO=0.05,
    CAP_COSINE_TMAX=20,
    CAP_MIN_RATIO=0.05,
    CAP_BATCH_SIZE=32,      # 16 / GPU trên 2x T4
    CAP_LR_VIS=5e-5,
    CAP_LR_GPT=5e-5,
    CAP_WD=0.01,
    C2_PROMPT_DROPOUT=0.35,
    VAL_ORACLE_START_EP=6,
    MIN_DISTINCT_2=0.015,

    # Suy luận, Decoding, Gap-Fill V2, Latency 1 Trận & Demo Video
    SAMPLE_BATCH_PER_GPU=64,
    BEAM_BATCH_PER_GPU=32,
    FILLER_BATCH_PER_GPU=64,
    MAX_NEW_TOKENS=100,
    MAX_FILLER_TOKENS=64,
    DECODE_MODES=["D1", "D2"],
    PROMPT_STRATEGIES=["C1_always", "C2_raw", "C2_gated"],
    LATENCY_WARMUP_GAMES=2,
    FALLBACK_CAPTION="[PLAYER] controls the ball.",

    # Gap-Fill V2 (4.5s, 300s dedup window, giữ bình luận H1 từ t >= 15s)
    SPEAK_RATE_WPS=3.0,
    PAUSE_SEC=4.5,
    WAIT_SEC=4.5,
    H1_FILL_START_SEC=15.0,
    MIN_SPEAK_SEC=7.71,
    SKIP_STEP_SEC=8.0,
    DEDUP_WIN_SEC=300.0,
    JACCARD_2GRAM_MAX=0.50,
    MINILM_COS_MAX=0.85,

    # Benchmark 1 Trận & Video Demo
    LATENCY_1GAME="england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal",
    DEMO_GAME="england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal",
    DEMO_HALF=2,
    TTS_VOICE="en-GB-RyanNeural",
    TTS_RATE="+15%",
    ORIG_AUDIO_VOL=0.10,

    # "ALL" hoặc set con: {"A", "S1", "B_V2", "DVC_EVAL", "GAPFILL_LATENCY", "DEMO_VIDEO"}
    RUN_STAGES="ALL",
)

def should_run(tag):
    if CFG.RUN_STAGES == "ALL" or CFG.RUN_STAGES is None:
        return True
    return tag in CFG.RUN_STAGES

print(f"[CFG V2] GH_ROOT={CFG.GH_ROOT} | S1_BS={CFG.S1_BATCH_SIZE} | CAP_LR={CFG.CAP_LR_VIS}/{CFG.CAP_LR_GPT} | DROPOUT={CFG.C2_PROMPT_DROPOUT} | WAIT={CFG.WAIT_SEC}s")
""")

    # ==========================================================================
    # CELL 4: DATA STAGING, DICT_EVENT & MINILM CACHE
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: TẢI NHÃN (281/92/98), E2E-SPOT FEATURES 736d & CACHE MINILM (P3)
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

LABEL_FILENAME, _, _RAW_DICT_EVENT, _ = getMetaDataTask("caption", "SoccerNet", 2)
EVENT_NAMES = list(_RAW_DICT_EVENT.keys())
DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}
INV_DICT_EVENT = {i: ev for i, ev in enumerate(EVENT_NAMES)}
CFG.NUM_CLASSES_CAPTION = len(EVENT_NAMES)
print(f"[METADATA] {CFG.NUM_CLASSES_CAPTION} classes: {DICT_EVENT}")

TRAIN_GAMES = [g.replace("\\", "/").strip("/") for g in getListGames("train", task="caption")]
VALID_GAMES = [g.replace("\\", "/").strip("/") for g in getListGames("valid", task="caption")]
TEST_GAMES  = [g.replace("\\", "/").strip("/") for g in getListGames("test", task="caption")]
print(f"[SPLITS] Train={len(TRAIN_GAMES)} | Valid={len(VALID_GAMES)} | Test={len(TEST_GAMES)} | Classes={len(EVENT_NAMES)}")

def time_to_frame_idx(t_sec, fps=CFG.FPS_E2E):
    return int(round(float(t_sec) * float(fps)))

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
    return 0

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

def format_gametime(half_idx, t_sec):
    t_int = max(0, int(round(float(t_sec))))
    mm, ss = divmod(t_int, 60)
    return f"{int(half_idx) + 1} - {mm:02d}:{ss:02d}"

PARSED_ANNS_CACHE = {}
for g in clean_tqdm(TRAIN_GAMES + VALID_GAMES + TEST_GAMES, desc="Parse Labels"):
    lp = os.path.join(CFG.LABELS_DIR, g, LABEL_FILENAME)
    items = []
    if os.path.exists(lp):
        with open(lp, "r", encoding="utf-8") as f:
            raw_anns = json.load(f).get("annotations", [])
        for cap_id, ann in enumerate(raw_anns):
            ev = str(ann.get("label", ""))
            if ev not in DICT_EVENT:
                continue
            gt_str = str(ann.get("gameTime", "")).strip()
            try:
                h_num = int(gt_str.split(" - ")[0])
            except Exception:
                continue
            if h_num not in (1, 2):
                continue
            t_sec = parse_ann_timestamp_sec(ann)
            cap = str(ann.get("anonymized") or ann.get("description") or "").strip()
            items.append({
                "cap_id": cap_id, "half_idx": h_num - 1, "time_sec": t_sec,
                "frame": time_to_frame_idx(t_sec), "cls_idx": int(DICT_EVENT[ev]),
                "label": ev, "caption": cap, "visibility": str(ann.get("visibility", "shown")),
            })
    PARSED_ANNS_CACHE[g] = items

ALL_CAPTION_TEXTS = sorted({a["caption"] for g in (TRAIN_GAMES + VALID_GAMES) for a in PARSED_ANNS_CACHE[g] if a["caption"]})
MINILM_CACHE_FILE = os.path.join(CFG.WORK_TMP, "train_val_caption_minilm_fp16.pt")
if os.path.exists(MINILM_CACHE_FILE):
    TEXT_EMBED_MAP = torch.load(MINILM_CACHE_FILE, map_location="cpu")
else:
    print(f"[P3 CACHE] Pre-computing all-MiniLM-L6-v2 cho {len(ALL_CAPTION_TEXTS)} cau Train+Valid...")
    _st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEVICE))
    _vecs = _st_model.encode(ALL_CAPTION_TEXTS, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    TEXT_EMBED_MAP = {txt: torch.tensor(_vecs[i], dtype=torch.float16) for i, txt in enumerate(ALL_CAPTION_TEXTS)}
    torch.save(TEXT_EMBED_MAP, MINILM_CACHE_FILE)
    del _st_model, _vecs
    free_gpu()
print(f"[P3 CACHE] San sang {len(TEXT_EMBED_MAP)} text embeddings (384d fp16).")
""")

    # ==========================================================================
    # CELL 5: LRUFeatureMmapPool, PROMPTS & DATASETS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: LRUFeatureMmapPool, format_event_prompt & DATASETS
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

def format_event_prompt(event_label, prompt_strategy="C2_raw", confidence=1.0, gating_thresholds=None, prompt_dropout=0.0):
    if prompt_strategy in ("C1", "C1_always"):
        return ":"
    if prompt_dropout > 0.0 and random.random() < prompt_dropout:
        return ":"
    raw_lbl = str(event_label).strip()
    if prompt_strategy == "C2_gated" and gating_thresholds is not None:
        th = float(gating_thresholds.get(raw_lbl, 1.0))
        if float(confidence) < th:
            return ":"
    clean_lbl = raw_lbl if raw_lbl else "open-play"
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
                    cls_target = a["cls_idx"] + 1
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
    def __init__(self, games_list, window_sec=30, prompt_mode="C2", prompt_dropout=0.0):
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
        p_str = format_event_prompt(s["label"], self.prompt_mode, prompt_dropout=self.prompt_dropout)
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
    # CELL 6: ARCHITECTURES, NMS, EVENT GATING & FULL EVALUATORS
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: MÔ HÌNH V2 (A3_k9, P3, B_V2_C2), NMS, EVENT GATING & EVALUATORS
# ==============================================================================
import re
import nlgeval
from transformers import GPT2LMHeadModel
from SoccerNet.Evaluation.ActionSpotting import average_mAP
from SoccerNet.Evaluation.DenseVideoCaptioning import evaluate as evaluate_dvc

NLG_SCORER = nlgeval.NLGEval(no_glove=True, no_skipthoughts=True)

def quiet_call(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return fn(*args, **kwargs)

# --- 1. Nhánh A: A3_k9 + WeightedSequenceCELoss ---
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

# --- 2. Nhánh B: VisualAdapterV2 + RelativeTimePE Q-Former + Stage 1 P3 + Stage 2 GPT2 ---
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

class Stage2CaptionGPT2V2(nn.Module):
    def __init__(self, window_sec=30.0, num_queries=16):
        super().__init__()
        self.adapter = VisualAdapterV2(CFG.FEATURE_DIM, CFG.D_MODEL, dropout=0.1)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.proj = nn.Linear(CFG.D_MODEL, CFG.D_MODEL)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2", low_cpu_mem_usage=False)
        self.gpt2.tie_weights()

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
                do_sample=False, num_beams=2, repetition_penalty=1.2, no_repeat_ngram_size=3,
                early_stopping=True, use_cache=True, eos_token_id=EOT_TOKEN_ID, pad_token_id=EOT_TOKEN_ID,
            )
        raise ValueError(f"Unknown decode_mode: {decode_mode}")

    @torch.no_grad()
    def generate_captions(self, vfeats, prompt_ids_tensor, decode_mode="D1", max_new_tokens=100):
        return self.generate_from_prefix(self.encode_visual_prefix(vfeats), prompt_ids_tensor, decode_mode=decode_mode, max_new_tokens=max_new_tokens)

    @torch.no_grad()
    def generate_filler_candidates(self, vfeats, prompt_ids_tensor, num_beams=2, num_return=2, max_new_tokens=64):
        z_vis = self.encode_visual_prefix(vfeats)
        bs = z_vis.size(0)
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=vfeats.device)
        return self.gpt2.generate(
            inputs_embeds=combined, attention_mask=attn_mask, max_new_tokens=max_new_tokens,
            do_sample=False, num_beams=num_beams, num_return_sequences=num_return,
            repetition_penalty=1.2, no_repeat_ngram_size=3, early_stopping=True,
            use_cache=True, eos_token_id=EOT_TOKEN_ID, pad_token_id=EOT_TOKEN_ID,
        )

# --- 3. NMS Actionness, Chặn còi đầu H1 & Event Gating ---
def run_nms_actionness(probs_16, window_frames, thresh):
    if probs_16.shape[0] == 0:
        return []
    act_probs = probs_16[:, 1:]
    scores = np.max(act_probs, axis=1).astype(np.float32).copy()
    best_cls = np.argmax(act_probs, axis=1)
    half_w = max(1, int(window_frames) // 2)
    n_f = len(scores)
    spots = []
    while True:
        mv = float(np.max(scores))
        if mv < thresh:
            break
        mi = int(np.argmax(scores))
        spots.append((mi, mv, int(best_cls[mi])))
        scores[max(0, mi - half_w) : min(n_f, mi + half_w)] = -1.0
    spots.sort(key=lambda x: x[0])
    return spots

def suppress_h1_early_whistle(spots_h1, fps=CFG.FPS_E2E, cutoff_sec=CFG.BLOCK_H1_WHISTLE_SEC):
    whistle_cls = DICT_EVENT.get("whistle", -1)
    out = []
    for f_idx, conf, cls_0_14 in spots_h1:
        if cls_0_14 == whistle_cls and (f_idx / fps) <= cutoff_sec:
            continue
        out.append((f_idx, conf, cls_0_14))
    return out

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

def compute_exact_class_stats(game_spots_list, spot_ds, tol_sec=15.0):
    fps = CFG.FPS_E2E
    cls_stats = {ev: {"gt": 0, "pred": 0, "exact_tp": 0, "pairs": []} for ev in EVENT_NAMES}
    fp_h1_0_10m = 0
    for g, s1, s2 in game_spots_list:
        gt_anns = spot_ds.gt_by_game[g]
        for a in gt_anns:
            cls_stats[a["label"]]["gt"] += 1
        for h_idx, spots in [(0, s1), (1, s2)]:
            gt_h = [a for a in gt_anns if a["half_idx"] == h_idx]
            gt_times = [a["time_sec"] for a in gt_h]
            for f_idx, conf, cls_0_14 in spots:
                t_sec = f_idx / fps
                lbl = INV_DICT_EVENT.get(cls_0_14, "")
                cls_stats[lbl]["pred"] += 1
                any_hit = any(abs(t_sec - gt_t) <= tol_sec for gt_t in gt_times)
                if h_idx == 0 and t_sec <= 600.0 and not any_hit:
                    fp_h1_0_10m += 1
                exact_hit = any((a["cls_idx"] == cls_0_14 and abs(t_sec - a["time_sec"]) <= tol_sec) for a in gt_h)
                if exact_hit:
                    cls_stats[lbl]["exact_tp"] += 1
                cls_stats[lbl]["pairs"].append((float(conf), bool(exact_hit)))
    per_class = {}
    for ev, st in cls_stats.items():
        per_class[ev or "<open-play>"] = {
            "gt": st["gt"], "pred": st["pred"], "exact_tp": st["exact_tp"],
            "exact_prec_30s": round(st["exact_tp"] / max(1, st["pred"]), 4),
        }
    return per_class, int(fp_h1_0_10m), cls_stats

def calibrate_event_gating_thresholds(val_probs, val_ds, window_sec, base_thresh, target_prec=CFG.GATING_TARGET_PREC, min_support=CFG.GATING_MIN_VAL_SUPPORT):
    w_frames = time_to_frame_idx(window_sec)
    game_spots = []
    for g, p1, p2 in val_probs:
        s1 = suppress_h1_early_whistle(run_nms_actionness(p1, w_frames, base_thresh))
        s2 = run_nms_actionness(p2, w_frames, base_thresh)
        game_spots.append((g, s1, s2))
    _, _, cls_stats = compute_exact_class_stats(game_spots, val_ds, tol_sec=15.0)
    thresholds = {}
    report = {}
    cand_ths = [round(float(x), 2) for x in np.arange(base_thresh, 0.71, 0.05)]
    for ev, st in cls_stats.items():
        pairs = st["pairs"]
        chosen_th = 1.0
        chosen_prec = 0.0
        chosen_n = 0
        for th in cand_ths:
            kept = [hit for conf, hit in pairs if conf >= th]
            if len(kept) >= min_support:
                prec = sum(kept) / len(kept)
                if prec >= target_prec:
                    chosen_th = th
                    chosen_prec = prec
                    chosen_n = len(kept)
                    break
        thresholds[ev] = float(chosen_th)
        report[ev or "<open-play>"] = {"tau": float(chosen_th), "valid_kept": int(chosen_n), "valid_exact_prec": round(float(chosen_prec), 4)}
    return thresholds, report

def evaluate_spotting_full(game_probs_list, spot_ds, window_sec=30, thresh=0.20, save_dir=None, compute_amap=True, apply_h1_block=True):
    fps = CFG.FPS_E2E
    w_frames = time_to_frame_idx(window_sec, fps=fps)
    pred_times_by_gh, gt_times_by_gh, game_spots_list = {}, {}, []
    targets_np, detections_np, closests_np = [], [], []
    vector_size = int(math.ceil(90 * 60 * fps))

    for g, p1, p2 in game_probs_list:
        gt_anns = spot_ds.gt_by_game[g]
        for h_idx in [0, 1]:
            gt_times_by_gh[(g, h_idx)] = [a["time_sec"] for a in gt_anns if a["half_idx"] == h_idx]

        s1 = run_nms_actionness(p1, w_frames, thresh)
        if apply_h1_block:
            s1 = suppress_h1_early_whistle(s1, fps=fps, cutoff_sec=CFG.BLOCK_H1_WHISTLE_SEC)
        s2 = run_nms_actionness(p2, w_frames, thresh)
        game_spots_list.append((g, s1, s2))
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
                if float(thresh) <= eff_th:
                    amap_spots = cur_spots
                else:
                    amap_spots = run_nms_actionness(p_arr, w_frames, eff_th)
                    if apply_h1_block and h_idx == 0:
                        amap_spots = suppress_h1_early_whistle(amap_spots, fps=fps, cutoff_sec=CFG.BLOCK_H1_WHISTLE_SEC)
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
        "W_nms": window_sec, "nms_mode": "actionness", "thresh": float(thresh),
        "F1_30s": m30["f1"], "Prec_30s": m30["precision"], "Rec_30s": m30["recall"],
        "F1_5s": m5["f1"], "spots_per_game": m30["n_pred"] / max(1, len(game_probs_list)), "total_spots": m30["n_pred"],
    }
    if compute_amap:
        a_loose, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(12) * 5 + 5)
        a_med,   _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.array([30]))
        a_tight, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.arange(5) * 1 + 1)
        a_at_5,  _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.array([5]))
        a_at_60, _, _, _, _, _ = average_mAP(targets_np, detections_np, closests_np, fps, deltas=np.array([60]))
        out.update({
            "a_mAP": float(a_loose), "a_mAP_30": float(a_med), "a_mAP_tight": float(a_tight),
            "Spotting_mAP_at_5": float(a_at_5), "Spotting_mAP_at_30": float(a_med), "Spotting_mAP_at_60": float(a_at_60),
        })
        per_class, fp_h1_0_10m, _ = compute_exact_class_stats(game_spots_list, spot_ds, tol_sec=15.0)
        out["fp_h1_0_10m"] = fp_h1_0_10m
        out["per_class_exact_30s"] = per_class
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
            by_g[gid].append(s.strip().lower())
        per_g_d2, dup_rates, adj_rates = [], [], []
        for gs in by_g.values():
            gb = [f"{s.split()[i]}_{s.split()[i+1]}" for s in gs for i in range(max(0, len(s.split()) - 1))]
            if gb:
                per_g_d2.append(len(set(gb)) / len(gb))
            if gs:
                dup_rates.append(1.0 - (len(set(gs)) / len(gs)))
                if len(gs) > 1:
                    adj_rates.append(sum(1 for i in range(len(gs) - 1) if gs[i] == gs[i + 1]) / (len(gs) - 1))
        out["Distinct_2_per_match"] = float(sum(per_g_d2) / max(1, len(per_g_d2)))
        out["Within_Match_Dup_Pct"] = round(float(100.0 * sum(dup_rates) / max(1, len(dup_rates))), 2)
        out["Adjacent_Repeat_Pct"] = round(float(100.0 * sum(adj_rates) / max(1, len(adj_rates))), 2)
    return out

def count_half_hallucinations(pred_items_all):
    n_err = 0
    for it in pred_items_all:
        h = int(it.get("half", 1))
        t_s = parse_ann_timestamp_sec(it)
        low = str(it.get("comment", "")).lower()
        if h == 1 and any(k in low for k in ["second half", "final whistle", "full time", "full-time"]):
            n_err += 1
        elif h == 1 and t_s < 2400.0 and "half-time" in low:
            n_err += 1
        elif h == 2 and any(k in low for k in ["first half", "half-time"]):
            n_err += 1
    return int(n_err)

def evaluate_oracle_captioning(refs, hyps, game_ids=None):
    scores = quiet_call(NLG_SCORER.compute_metrics, ref_list=[refs], hyp_list=hyps)
    div = compute_diversity_metrics(hyps, game_ids=game_ids)
    return {
        "Bleu_1": float(scores.get("Bleu_1", 0.0)), "Bleu_2": float(scores.get("Bleu_2", 0.0)),
        "Bleu_3": float(scores.get("Bleu_3", 0.0)), "Bleu_4": float(scores.get("Bleu_4", 0.0)),
        "METEOR": float(scores.get("METEOR", 0.0)), "ROUGE_L": float(scores.get("ROUGE_L", 0.0)),
        "CIDEr": float(scores.get("CIDEr", 0.0)), **div,
    }

def evaluate_dvc_full(dvc_zip, split_name="test", fast_valid=False):
    res_30 = quiet_call(
        evaluate_dvc, SoccerNet_path=CFG.LABELS_DIR, Predictions_path=dvc_zip,
        split=[split_name], version=2, prediction_file="results_dense_captioning.json",
        window_size=30, include_SODA=(not fast_valid),
    )
    metrics_30 = {k: float(v) for k, v in res_30.items() if isinstance(v, (int, float)) and not str(k).startswith("SODA_")}
    if fast_valid:
        return {"at_30s": metrics_30, "at_5s": {}, "SODA": {}}
    res_5 = quiet_call(
        evaluate_dvc, SoccerNet_path=CFG.LABELS_DIR, Predictions_path=dvc_zip,
        split=[split_name], version=2, prediction_file="results_dense_captioning.json",
        window_size=5, include_SODA=False,
    )
    metrics_5 = {k: float(v) for k, v in res_5.items() if isinstance(v, (int, float)) and not str(k).startswith("SODA_")}
    soda_m    = {k: float(v) for k, v in res_30.items() if isinstance(v, (int, float)) and str(k).startswith("SODA_")}
    if "SODA_c" not in soda_m and "SODA_METEOR_f1" in soda_m:
        soda_m["SODA_c"] = soda_m["SODA_METEOR_f1"]
    return {"at_30s": metrics_30, "at_5s": metrics_5, "SODA": soda_m}

def batched_caption_infer_2gpu(net, ds, prompt_strategy="C2_raw", gating_thresholds=None, decode_mode="D1"):
    net.eval()
    bs = CFG.SAMPLE_BATCH_PER_GPU if decode_mode == "D1" else CFG.BEAM_BATCH_PER_GPU
    groups = defaultdict(list)
    for i, s in enumerate(ds.samples):
        p_str = format_event_prompt(s.get("label", ""), prompt_strategy, float(s.get("confidence", 1.0)), gating_thresholds, 0.0)
        groups[p_str].append(i)
    work_batches = [(p_str, idxs[st : st + bs]) for p_str, idxs in groups.items() for st in range(0, len(idxs), bs)]

    sd_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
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
                    gen_ids = w_net.generate_captions(vfeats, p_t, decode_mode=decode_mode, max_new_tokens=CFG.MAX_NEW_TOKENS)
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

print("[ARCH & EVAL V2] San sang kien truc + LambdaLR + NMS/Gating + Full Evaluators DeLTA Lab.")
""")

    # ==========================================================================
    # CELL 7: TRAIN 1 BRANCH A V2 + VALID NMS + GATING CALIB + TEST TASK 1
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: TRAIN 1 NHÁNH A V2 (45 EP, LambdaLR) + NMS + GATING + TEST TASK 1
# ==============================================================================
GH_A_DIR = f"{CFG.GH_ROOT}/branch_a"
A_SUMMARY_PATH = f"{GH_A_DIR}/branch_a_v2_summary.json"
A_ZIP_PATH = f"{GH_A_DIR}/results_spotting_test.zip"
A_LOCAL_DIR = os.path.join(CFG.WORK_TMP, "branch_a")
os.makedirs(A_LOCAL_DIR, exist_ok=True)

FINAL_A_SUMMARY = None
if should_run("A"):
    if CLOUD.exists(A_SUMMARY_PATH) and CLOUD.exists(f"{GH_A_DIR}/best.pth.tar") and CLOUD.exists(A_ZIP_PATH):
        FINAL_A_SUMMARY = CLOUD.download_json(A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
        print(f"[SKIP A] Da co Nhanh A V2 tren GitHub | Test a_mAP={FINAL_A_SUMMARY['test_metrics']['a_mAP']:.4f} | F1@30s={FINAL_A_SUMMARY['test_metrics']['F1_30s']:.4f}")
    else:
        ds_tr_a = E2ESpotSpottingSequenceDataset(TRAIN_GAMES, chunk_len=CFG.SPOT_CHUNK_LEN, chunk_stride=CFG.SPOT_CHUNK_STRIDE, radius=CFG.SPOT_RADIUS)
        dl_tr_a = DataLoader(ds_tr_a, batch_size=CFG.SPOT_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

        net_a = A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2)
        loss_a = WeightedSequenceCELoss(CFG.NUM_CLASSES_CAPTION + 1, fg_weight=CFG.SPOT_FG_WEIGHT)
        wrap_a = wrap_train_model(net_a, loss_a)
        opt_a = torch.optim.AdamW(unwrap_net(wrap_a).parameters(), lr=CFG.SPOT_LR, weight_decay=CFG.SPOT_WD)
        sched_a = build_clamped_warmup_cosine_scheduler(
            opt_a,
            total_warmup=CFG.SPOT_WARMUP_EPOCHS * len(dl_tr_a),
            cosine_total=CFG.SPOT_COSINE_TMAX * len(dl_tr_a),
            min_ratio=CFG.SPOT_MIN_RATIO,
        )
        scaler_a = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        history_a, start_ep_a = [], 1
        best_val_amap, best_ep_a, no_imp_a = -1.0, 0, 0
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
                if old_h:
                    history_a = [r for r in old_h.get("epochs", []) if r["epoch"] < start_ep_a]
                dl_opt = CLOUD.download_file(f"{GH_A_DIR}/opt_resume.pt", local_dir=A_LOCAL_DIR) if CLOUD.exists(f"{GH_A_DIR}/opt_resume.pt") else None
                if dl_opt and os.path.exists(dl_opt):
                    opk = torch.load(dl_opt, map_location="cpu")
                    opt_a.load_state_dict(opk["optimizer"])
                    sched_a.load_state_dict(opk["scheduler"])
                    if "scaler" in opk:
                        scaler_a.load_state_dict(opk["scaler"])
                print(f"[RESUME A] Ep {start_ep_a}/{CFG.SPOT_MAX_EPOCHS} (Best Val a_mAP={best_val_amap:.4f}, no_imp={no_imp_a}, lr={opt_a.param_groups[0]['lr']:.2e})")

        best_dirty_a = False
        for ep in range(start_ep_a, CFG.SPOT_MAX_EPOCHS + 1):
            t0 = time.time()
            wrap_a.train()
            tr_l = 0.0
            for x, y in clean_tqdm(dl_tr_a, desc=f"A_V2 Ep {ep:02d}/{CFG.SPOT_MAX_EPOCHS}"):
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
                sched_a.step()
                tr_l += float(loss.item())

            avg_tr = tr_l / max(1, len(dl_tr_a))
            raw_a = unwrap_net(wrap_a)
            val_probs = infer_spotting_probs_games(raw_a, VAL_SPOT_DS)
            val_res = evaluate_spotting_full(val_probs, VAL_SPOT_DS, window_sec=30, thresh=0.20, compute_amap=True)
            del val_probs

            cur_amap = val_res["a_mAP"]
            cur_lr = opt_a.param_groups[0]["lr"]
            is_best = cur_amap > best_val_amap
            if is_best:
                best_val_amap, best_ep_a, no_imp_a = cur_amap, ep, 0
            else:
                no_imp_a += 1

            elapsed = time.time() - t0
            print(f"Epoch [{ep:02d}/{CFG.SPOT_MAX_EPOCHS:02d}] | A_V2 | Loss: {avg_tr:.4f} | Val a_mAP: {cur_amap:.4f} | F1@30s: {val_res['F1_30s']:.4f} | SPG: {val_res['spots_per_game']:.1f} | lr: {cur_lr:.2e} | {elapsed:.1f}s {'[*BEST*]' if is_best else ''}")
            history_a.append({"epoch": ep, "train_loss": avg_tr, "lr": cur_lr, "val_a_mAP": cur_amap, "val_F1_30s": val_res["F1_30s"], "val_spg": val_res["spots_per_game"], "time_s": elapsed})

            torch.save({
                "epoch": ep, "state_dict": {k: v.cpu() for k, v in raw_a.state_dict().items()},
                "best_val_a_mAP": best_val_amap, "best_ep": best_ep_a, "no_improve": no_imp_a,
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

        if not os.path.exists(best_p):
            CLOUD.download_file(f"{GH_A_DIR}/best.pth.tar", local_dir=A_LOCAL_DIR)
        raw_a = unwrap_net(wrap_a)
        raw_a.load_state_dict(torch.load(best_p, map_location="cpu")["state_dict"])

        val_probs = infer_spotting_probs_games(raw_a, VAL_SPOT_DS)
        nms_grid = []
        for w_s in clean_tqdm(CFG.NMS_WINDOWS_SEC, desc="NMS Valid Grid"):
            for th_v in CFG.NMS_THRESHOLDS:
                mv = evaluate_spotting_full(val_probs, VAL_SPOT_DS, window_sec=w_s, thresh=th_v, compute_amap=True)
                nms_grid.append(mv)

        in_range = [x for x in nms_grid if CFG.MIN_SPOTS_PER_GAME <= x["spots_per_game"] <= CFG.MAX_SPOTS_PER_GAME]
        best_nms_val = max(in_range or nms_grid, key=lambda x: (0.7 * x["a_mAP"] + 0.3 * x["F1_30s"], -abs(x["spots_per_game"] - 80.0)))
        W_STAR, TH_STAR = best_nms_val["W_nms"], best_nms_val["thresh"]

        gating_thresholds, gating_report = calibrate_event_gating_thresholds(val_probs, VAL_SPOT_DS, W_STAR, TH_STAR)
        del val_probs

        pred_test_dir = os.path.join(A_LOCAL_DIR, "test_preds")
        test_probs = infer_spotting_probs_games(raw_a, TEST_SPOT_DS)
        test_final = evaluate_spotting_full(test_probs, TEST_SPOT_DS, window_sec=W_STAR, thresh=TH_STAR, save_dir=pred_test_dir, compute_amap=True)
        del test_probs

        zip_local = zip_prediction_dir(pred_test_dir, os.path.join(A_LOCAL_DIR, "results_spotting_test.zip"), "results_spotting.json")
        CLOUD.upload_file(zip_local, A_ZIP_PATH)
        CLOUD.upload_json({"grid": nms_grid, "selected_valid": best_nms_val}, f"{GH_A_DIR}/nms_valid_grid.json", tmp_dir=A_LOCAL_DIR)

        FINAL_A_SUMMARY = {
            "completed": True, "arch": "A3_k9_V2", "best_epoch": best_ep_a,
            "W_nms": W_STAR, "thresh": TH_STAR, "nms_mode": "actionness",
            "gating_thresholds": gating_thresholds, "gating_valid_report": gating_report,
            "val_metrics": best_nms_val, "test_metrics": test_final,
        }
        CLOUD.upload_json(FINAL_A_SUMMARY, A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
        print(f"[NHANH A V2 XONG] Valid=(W={W_STAR}s, th={TH_STAR}) -> Test a_mAP={test_final['a_mAP']:.4f} | mAP@30={test_final['Spotting_mAP_at_30']:.4f} | Tight={test_final['a_mAP_tight']:.4f} | F1@30s={test_final['F1_30s']:.4f} | FP_H1_0_10m={test_final['fp_h1_0_10m']}")
        del wrap_a, net_a, opt_a, ds_tr_a
        free_gpu()
else:
    FINAL_A_SUMMARY = CLOUD.download_json(A_SUMMARY_PATH, tmp_dir=A_LOCAL_DIR)
""")

    # ==========================================================================
    # CELL 8: TRAIN 1 STAGE 1 (P3, bs=128) & 1 STAGE 2 B_V2_C2 (Val CIDEr Best) + TASK 2
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: TRAIN 1 STAGE 1 (P3, bs=128) & 1 STAGE 2 (B_V2_C2) + TEST TASK 2
# ==============================================================================
def ensure_stage1_p3_v2():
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
    dl_va = DataLoader(ds_va, batch_size=CFG.S1_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True, drop_last=False)

    net = Stage1PretrainModel(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES)
    wrap = wrap_train_model(net)
    opt = torch.optim.AdamW(unwrap_net(wrap).parameters(), lr=CFG.S1_LR, weight_decay=CFG.S1_WD)
    sched = build_clamped_warmup_cosine_scheduler(
        opt,
        total_warmup=CFG.S1_WARMUP_EPOCHS * len(dl_tr),
        cosine_total=CFG.S1_COSINE_TMAX * len(dl_tr),
        min_ratio=CFG.S1_MIN_RATIO,
    )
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
            print(f"[RESUME STAGE 1] Ep {start_ep}/{CFG.S1_EPOCHS}")

    best_dirty = False
    for ep in range(start_ep, CFG.S1_EPOCHS + 1):
        t0 = time.time()
        wrap.train()
        tr_l = 0.0
        for vf, cy, tv in clean_tqdm(dl_tr, desc=f"Stage1_P3 Ep {ep:02d}/{CFG.S1_EPOCHS}"):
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
            sched.step()
            tr_l += float(loss.item())

        raw = unwrap_net(wrap).eval()
        va_l = 0.0
        with torch.no_grad():
            for vf, cy, tv in dl_va:
                vf, cy, tv = vf.to(DEVICE, non_blocking=True), cy.to(DEVICE, non_blocking=True), tv.to(DEVICE, non_blocking=True)
                va_l += eval_loss_safe(wrap, raw, vf, cy, tv)
        avg_tr, avg_va = tr_l / max(1, len(dl_tr)), va_l / max(1, len(dl_va))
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

if should_run("S1"):
    ensure_stage1_p3_v2()

GH_B_DIR = f"{CFG.GH_ROOT}/branch_b_v2"
B_SUMMARY_PATH = f"{GH_B_DIR}/oracle_eval_v2_summary.json"
B_LOCAL_DIR = os.path.join(CFG.WORK_TMP, "branch_b_v2")
os.makedirs(B_LOCAL_DIR, exist_ok=True)

FINAL_B_SUMMARY = None
if should_run("B_V2"):
    if CLOUD.exists(B_SUMMARY_PATH) and CLOUD.exists(f"{GH_B_DIR}/best.pth.tar"):
        FINAL_B_SUMMARY = CLOUD.download_json(B_SUMMARY_PATH, tmp_dir=B_LOCAL_DIR)
        print(f"[SKIP B_V2] Da co tren GitHub | Oracle Test C2 CIDEr={FINAL_B_SUMMARY['test_oracle_C2']['CIDEr']:.4f}")
    else:
        s1_best_p = ensure_stage1_p3_v2()
        ds_tr = E2ESpotCaptionDataset(TRAIN_GAMES, window_sec=CFG.CAP_WINDOW_SEC, prompt_mode="C2", prompt_dropout=CFG.C2_PROMPT_DROPOUT)
        ds_va_c2 = E2ESpotCaptionDataset(VALID_GAMES, window_sec=CFG.CAP_WINDOW_SEC, prompt_mode="C2", prompt_dropout=0.0)
        ds_te_c2 = E2ESpotCaptionDataset(TEST_GAMES,  window_sec=CFG.CAP_WINDOW_SEC, prompt_mode="C2", prompt_dropout=0.0)
        ds_te_c1 = E2ESpotCaptionDataset(TEST_GAMES,  window_sec=CFG.CAP_WINDOW_SEC, prompt_mode="C1", prompt_dropout=0.0)
        dl_tr = DataLoader(ds_tr, batch_size=CFG.CAP_BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=True)
        dl_va = DataLoader(ds_va_c2, batch_size=64, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_fn_gpt, drop_last=False)

        net = Stage2CaptionGPT2V2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES)
        if s1_best_p and os.path.exists(s1_best_p):
            s1_sd = torch.load(s1_best_p, map_location="cpu")["state_dict"]
            net.load_state_dict({k: v for k, v in s1_sd.items() if k.startswith(("adapter.", "qformer."))}, strict=False)
            print("[B_V2] Da nap Adapter+QFormer tu Stage 1 P3.")

        wrap = wrap_train_model(net)
        raw = unwrap_net(wrap)
        vis_params = list(raw.adapter.parameters()) + list(raw.qformer.parameters()) + list(raw.proj.parameters())
        gpt_params = list(raw.gpt2.parameters())
        opt = torch.optim.AdamW([
            {"params": vis_params, "lr": CFG.CAP_LR_VIS, "weight_decay": CFG.CAP_WD},
            {"params": gpt_params, "lr": CFG.CAP_LR_GPT, "weight_decay": CFG.CAP_WD},
        ])
        sched = build_clamped_warmup_cosine_scheduler(
            opt,
            total_warmup=max(1, int(CFG.CAP_WARMUP_RATIO * CFG.CAP_COSINE_TMAX * len(dl_tr))),
            cosine_total=CFG.CAP_COSINE_TMAX * len(dl_tr),
            min_ratio=CFG.CAP_MIN_RATIO,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        hist, start_ep = [], 1
        best_score, best_vl, best_ep, no_imp = -1.0, 9e9, 0, 0
        last_p = os.path.join(B_LOCAL_DIR, "last.pth.tar")
        best_p = os.path.join(B_LOCAL_DIR, "best.pth.tar")
        opt_p  = os.path.join(B_LOCAL_DIR, "opt_resume.pt")

        if os.path.exists(last_p):
            dl_l = last_p
            old_h = json.load(open(os.path.join(B_LOCAL_DIR, "history.json"))) if os.path.exists(os.path.join(B_LOCAL_DIR, "history.json")) else None
        elif CLOUD.exists(f"{GH_B_DIR}/last.pth.tar"):
            dl_l = CLOUD.download_file(f"{GH_B_DIR}/last.pth.tar", local_dir=B_LOCAL_DIR)
            old_h = CLOUD.download_json(f"{GH_B_DIR}/history.json", tmp_dir=B_LOCAL_DIR)
        else:
            dl_l, old_h = None, None
        if dl_l and os.path.exists(dl_l):
            ck = torch.load(dl_l, map_location="cpu")
            raw.load_state_dict(ck["state_dict"])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_score = float(ck.get("best_score", -1.0))
            best_vl = float(ck.get("best_val_loss", 9e9))
            best_ep = int(ck.get("best_ep", 0))
            no_imp = int(ck.get("no_imp", 0))
            if old_h:
                hist = [r for r in old_h if r["epoch"] < start_ep]
            dl_opt = opt_p if os.path.exists(opt_p) else (CLOUD.download_file(f"{GH_B_DIR}/opt_resume.pt", local_dir=B_LOCAL_DIR) if CLOUD.exists(f"{GH_B_DIR}/opt_resume.pt") else None)
            if dl_opt and os.path.exists(dl_opt):
                opk = torch.load(dl_opt, map_location="cpu")
                opt.load_state_dict(opk["optimizer"])
                sched.load_state_dict(opk["scheduler"])
                if "scaler" in opk:
                    scaler.load_state_dict(opk["scaler"])
            print(f"[RESUME B_V2] Ep {start_ep}/{CFG.CAP_MAX_EPOCHS} (Best Val CIDEr={best_score:.4f}, Best ValLoss={best_vl:.4f}, no_imp={no_imp})")

        best_dirty = False
        for ep in range(start_ep, CFG.CAP_MAX_EPOCHS + 1):
            t0 = time.time()
            wrap.train()
            tr_l = 0.0
            for vf, toks, lmask, _, _ in clean_tqdm(dl_tr, desc=f"B_V2 Ep {ep:02d}/{CFG.CAP_MAX_EPOCHS}"):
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
                sched.step()
                tr_l += float(loss.item())

            wrap.eval()
            va_l = 0.0
            with torch.no_grad():
                for vf, toks, lmask, _, _ in dl_va:
                    vf, toks, lmask = vf.to(DEVICE, non_blocking=True), toks.to(DEVICE, non_blocking=True), lmask.to(DEVICE, non_blocking=True)
                    va_l += eval_loss_safe(wrap, raw, vf, toks, lmask)
            avg_tr, avg_va = tr_l / max(1, len(dl_tr)), va_l / max(1, len(dl_va))
            improved_vl = avg_va < best_vl
            best_vl = min(best_vl, avg_va)

            val_cider, val_d2 = None, None
            if ep >= CFG.VAL_ORACLE_START_EP:
                r_va, h_va = batched_caption_infer_2gpu(raw, ds_va_c2, prompt_strategy="C2_raw", decode_mode="D1")
                vm = evaluate_oracle_captioning(r_va, h_va, game_ids=[s["game_id"] for s in ds_va_c2.samples])
                val_cider, val_d2 = float(vm["CIDEr"]), float(vm["Distinct_2"])
                wrap = wrap_train_model(raw)
                raw = unwrap_net(wrap)
                cur_score = val_cider if val_d2 >= CFG.MIN_DISTINCT_2 else (0.1 * val_cider)
                is_b = cur_score > best_score
                if is_b:
                    best_score, best_ep, no_imp = cur_score, ep, 0
                else:
                    no_imp += 1
            else:
                is_b = improved_vl or (best_ep == 0)
                if is_b:
                    best_ep = ep

            lr_v, lr_g = opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]
            elapsed = time.time() - t0
            orc_str = f" | Val CIDEr={val_cider:.4f} Dist2={val_d2:.4f}" if val_cider is not None else ""
            print(f"Epoch [{ep:02d}/{CFG.CAP_MAX_EPOCHS:02d}] | B_V2 | TrLoss={avg_tr:.4f} | ValLoss={avg_va:.4f}{orc_str} | lr={lr_v:.2e}/{lr_g:.2e} | {elapsed:.1f}s {'[*BEST*]' if is_b else ''}")
            hist.append({"epoch": ep, "train_loss": avg_tr, "val_loss": avg_va, "val_cider": val_cider, "val_dist2": val_d2, "lr_vis": lr_v, "lr_gpt": lr_g, "time_s": elapsed})

            torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "best_score": best_score, "best_val_loss": best_vl, "best_ep": best_ep, "no_imp": no_imp}, last_p)
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict()}, opt_p)
            if is_b:
                shutil.copy2(last_p, best_p)
                best_dirty = True

            es = (ep >= CFG.VAL_ORACLE_START_EP and no_imp >= CFG.CAP_PATIENCE)
            if (ep % 5 == 0) or (ep == CFG.CAP_MAX_EPOCHS) or es:
                print(f"[CLOUD] Dang upload checkpoint B_V2 (Ep {ep})...", flush=True)
                CLOUD.upload_file(last_p, f"{GH_B_DIR}/last.pth.tar")
                CLOUD.upload_file(opt_p, f"{GH_B_DIR}/opt_resume.pt")
                if best_dirty and os.path.exists(best_p):
                    CLOUD.upload_file(best_p, f"{GH_B_DIR}/best.pth.tar")
                    best_dirty = False
            CLOUD.upload_json(hist, f"{GH_B_DIR}/history.json", tmp_dir=B_LOCAL_DIR)
            if es:
                print(f"[EARLY STOP B_V2] Dung tai Ep {ep} (Best Ep={best_ep}, Val CIDEr={best_score:.4f}).")
                break

        if not os.path.exists(best_p):
            CLOUD.download_file(f"{GH_B_DIR}/best.pth.tar", local_dir=B_LOCAL_DIR)
        raw.load_state_dict(torch.load(best_p, map_location="cpu")["state_dict"])

        _, hyps_te_c1 = batched_caption_infer_2gpu(raw, ds_te_c1, prompt_strategy="C1_always", decode_mode="D1")
        refs_te_c2, hyps_te_c2 = batched_caption_infer_2gpu(raw, ds_te_c2, prompt_strategy="C2_raw", decode_mode="D1")
        m_c1 = evaluate_oracle_captioning(refs_te_c2, hyps_te_c1, game_ids=[s["game_id"] for s in ds_te_c1.samples])
        m_c2 = evaluate_oracle_captioning(refs_te_c2, hyps_te_c2, game_ids=[s["game_id"] for s in ds_te_c2.samples])

        FINAL_B_SUMMARY = {
            "exp_id": "branch_b_v2", "completed": True, "best_epoch": best_ep,
            "best_val_cider": float(best_score), "best_val_loss": float(best_vl),
            "test_oracle_C1": m_c1, "test_oracle_C2": m_c2,
        }
        CLOUD.upload_json(FINAL_B_SUMMARY, B_SUMMARY_PATH, tmp_dir=B_LOCAL_DIR)
        print(f"[B_V2 DONE] Test Oracle C1 CIDEr={m_c1['CIDEr']:.4f} | Test Oracle C2 CIDEr={m_c2['CIDEr']:.4f} | METEOR={m_c2['METEOR']:.4f} | Dist2={m_c2['Distinct_2']:.4f}")
        del wrap, net, opt, ds_tr, ds_va_c2, ds_te_c1, ds_te_c2
        free_gpu()
else:
    FINAL_B_SUMMARY = CLOUD.download_json(B_SUMMARY_PATH, tmp_dir=B_LOCAL_DIR)
""")

    # ==========================================================================
    # CELL 9: END-TO-END DVC V2 (VALID COMPARISON + 98 TEST + LATENCY)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 9: END-TO-END DVC V2 (VALID + 98 TEST, 2x T4 SONG SONG) & LATENCY
# ==============================================================================
GH_DVC_DIR = f"{CFG.GH_ROOT}/dvc_eval"
DVC_SUMMARY_PATH = f"{GH_DVC_DIR}/dvc_v2_summary.json"
DVC_TMP = os.path.join(CFG.WORK_TMP, "dvc_eval_v2")
os.makedirs(DVC_TMP, exist_ok=True)

DVC_SUMMARY = None
if should_run("DVC_EVAL"):
    if CLOUD.exists(DVC_SUMMARY_PATH):
        DVC_SUMMARY = CLOUD.download_json(DVC_SUMMARY_PATH, tmp_dir=DVC_TMP)
        print(f"[SKIP DVC_EVAL] Da co tren GitHub | BEST_COMBO_ID={DVC_SUMMARY.get('best_combo_id')}")
    else:
        a_sum = FINAL_A_SUMMARY or CLOUD.download_json(f"{CFG.GH_ROOT}/branch_a/branch_a_v2_summary.json", tmp_dir=DVC_TMP)
        a_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/branch_a/best.pth.tar", local_dir=DVC_TMP)
        b_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/branch_b_v2/best.pth.tar", local_dir=DVC_TMP)
        assert a_sum and a_ckpt_p and b_ckpt_p, "[LOI] Thieu checkpoint Nhanh A hoac Nhanh B V2!"

        W_STAR, TH_STAR = a_sum["W_nms"], a_sum["thresh"]
        GATING_TH = a_sum.get("gating_thresholds", {})
        w_frames = time_to_frame_idx(W_STAR)
        n_workers = min(2, max(1, NUM_GPUS))
        warmup_per_gpu = max(1, CFG.LATENCY_WARMUP_GAMES // n_workers)

        net_a0 = A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2)
        net_a0.load_state_dict(torch.load(a_ckpt_p, map_location="cpu")["state_dict"])
        net_a0.eval()

        def _run_branch_a_games(games_list, measure_latency=False):
            indexed = list(enumerate(games_list))
            def _worker(dev_idx, sub_idx, w_net):
                dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
                w_net = w_net.to(dev).eval()
                recs, lats = [], []
                with torch.no_grad():
                    for local_i, (g_id, g) in enumerate(sub_idx):
                        _sync_cuda(dev); t0 = time.perf_counter()
                        h1 = FEAT_POOL.get_full_half(g, 0)
                        h2 = FEAT_POOL.get_full_half(g, 1)
                        _sync_cuda(dev); t1 = time.perf_counter()
                        p1 = infer_seq_half_probs(w_net, h1, dev)
                        p2 = infer_seq_half_probs(w_net, h2, dev)
                        _sync_cuda(dev); t2 = time.perf_counter()
                        s1 = suppress_h1_early_whistle(run_nms_actionness(p1, w_frames, TH_STAR))
                        s2 = run_nms_actionness(p2, w_frames, TH_STAR)
                        preds = spots_to_predictions(s1, s2, fps=CFG.FPS_E2E)
                        _sync_cuda(dev); t3 = time.perf_counter()
                        recs.append((g_id, g, preds))
                        if measure_latency and local_i >= warmup_per_gpu:
                            lats.append({"game": g, "n_spots": len(preds), "T_A_io_ms": (t1 - t0) * 1000.0, "T_A_forward_ms": (t2 - t1) * 1000.0, "T_A_nms_ms": (t3 - t2) * 1000.0, "T_A_total_ms": (t3 - t0) * 1000.0})
                return recs, lats
            recs_all, lats_all = [], []
            if n_workers > 1:
                net_a1 = copy.deepcopy(net_a0)
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(_worker, 0, indexed[0::2], net_a0)
                    f1 = ex.submit(_worker, 1, indexed[1::2], net_a1)
                    r0, l0 = f0.result(); r1, l1 = f1.result()
                recs_all.extend(r0 + r1); lats_all.extend(l0 + l1); del net_a1
            else:
                r0, l0 = _worker(0, indexed, net_a0); recs_all.extend(r0); lats_all.extend(l0)
            recs_all.sort(key=lambda x: x[0])
            return recs_all, lats_all

        val_a_recs, _ = _run_branch_a_games(VALID_GAMES, measure_latency=False)
        test_a_recs, test_a_lats = _run_branch_a_games(TEST_GAMES, measure_latency=True)
        a_lat_by_game = {r["game"]: r for r in test_a_lats}
        del net_a0; free_gpu()

        net_b0 = Stage2CaptionGPT2V2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES)
        net_b0.load_state_dict(torch.load(b_ckpt_p, map_location="cpu")["state_dict"])
        net_b0.eval()
        net_b1 = copy.deepcopy(net_b0) if n_workers > 1 else None
        clip_len_b = time_to_frame_idx(CFG.CAP_WINDOW_SEC)

        def _run_dvc_combo(records, split_name, p_strat, d_mode, combo_id, measure_latency=False):
            combo_out = os.path.join(DVC_TMP, f"{split_name}_{combo_id}")
            if os.path.exists(combo_out):
                shutil.rmtree(combo_out)
            os.makedirs(combo_out, exist_ok=True)
            bs_gen = CFG.SAMPLE_BATCH_PER_GPU if d_mode == "D1" else CFG.BEAM_BATCH_PER_GPU

            def _worker(dev_idx, sub_recs, w_net):
                dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
                w_net = w_net.to(dev).eval()
                lats, hyps, items_all = [], [], []
                with torch.no_grad():
                    for local_i, (g_id, g, preds) in enumerate(sub_recs):
                        _sync_cuda(dev); tb0 = time.perf_counter()
                        slices, p_groups = [], defaultdict(list)
                        for c_i, ann in enumerate(preds):
                            h_idx = parse_ann_half_idx(ann)
                            c_f = time_to_frame_idx(parse_ann_timestamp_sec(ann))
                            slices.append(FEAT_POOL.get_symmetric_slice(g, h_idx, c_f, clip_len_b))
                            p_str = format_event_prompt(ann.get("label", ""), p_strat, float(ann.get("confidence", 1.0)), GATING_TH, 0.0)
                            p_groups[p_str].append(c_i)
                        _sync_cuda(dev); tb1 = time.perf_counter()

                        t_vis_acc, t_gen_acc = 0.0, 0.0
                        cap_by_idx = {}
                        for p_str, idxs in p_groups.items():
                            p_t = torch.tensor(GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"}), dtype=torch.long, device=dev).unsqueeze(0)
                            for st in range(0, len(idxs), bs_gen):
                                sub_i = idxs[st : st + bs_gen]
                                vf = torch.from_numpy(np.stack([slices[k] for k in sub_i], axis=0)).to(dev)
                                _sync_cuda(dev); tv0 = time.perf_counter()
                                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                                    z_vis = w_net.encode_visual_prefix(vf)
                                _sync_cuda(dev); tv1 = time.perf_counter()
                                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                                    gen_ids = w_net.generate_from_prefix(z_vis, p_t, decode_mode=d_mode, max_new_tokens=CFG.MAX_NEW_TOKENS)
                                _sync_cuda(dev); tv2 = time.perf_counter()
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
                            hyps.append((g_id, c_i, cmt))
                            items_all.append(item)
                        gf = os.path.join(combo_out, g.replace("\\", "/").strip("/"))
                        os.makedirs(gf, exist_ok=True)
                        with open(os.path.join(gf, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                            json.dump({"UrlLocal": g, "predictions": out_preds}, f, indent=2)
                        tp1 = time.perf_counter()

                        if measure_latency and local_i >= warmup_per_gpu and g in a_lat_by_game:
                            t_sl = (tb1 - tb0) * 1000.0
                            t_b = t_sl + t_vis_acc + t_gen_acc
                            t_pk = (tp1 - tp0) * 1000.0
                            lats.append({"T_B_slice_ms": t_sl, "T_B_visual_ms": t_vis_acc, "T_B_gpt_gen_ms": t_gen_acc, "T_B_total_ms": t_b, "T_pack_ms": t_pk, "T_DVC_total_ms": a_lat_by_game[g]["T_A_total_ms"] + t_b + t_pk, "ms_per_caption": t_b / max(1, len(preds))})
                return lats, hyps, items_all

            b_lats, raw_hyps, all_items = [], [], []
            if net_b1 is not None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(_worker, 0, records[0::2], net_b0)
                    f1 = ex.submit(_worker, 1, records[1::2], net_b1)
                    l0, h0, it0 = f0.result(); l1, h1, it1 = f1.result()
                b_lats.extend(l0 + l1); raw_hyps.extend(h0 + h1); all_items.extend(it0 + it1)
            else:
                l0, h0, it0 = _worker(0, records, net_b0)
                b_lats.extend(l0); raw_hyps.extend(h0); all_items.extend(it0)

            raw_hyps.sort(key=lambda x: (x[0], x[1]))
            dvc_zip = zip_prediction_dir(combo_out, os.path.join(DVC_TMP, f"{split_name}_{combo_id}.zip"), "results_dense_captioning.json")
            dvc_eval = evaluate_dvc_full(dvc_zip, split_name=split_name, fast_valid=(split_name == "valid"))
            div = compute_diversity_metrics([x[2] for x in raw_hyps], game_ids=[x[0] for x in raw_hyps])
            div["Half_Hallucinations"] = count_half_hallucinations(all_items)
            row = {"combo_id": combo_id, "prompt_strategy": p_strat, "decode_mode": d_mode, "n_captions": len(raw_hyps), **dvc_eval, "diversity": div}
            if split_name == "test":
                CLOUD.upload_file(dvc_zip, f"{GH_DVC_DIR}/{combo_id}_results_dense_captioning_test.zip")
                CLOUD.upload_json(row, f"{GH_DVC_DIR}/{combo_id}_metrics.json", tmp_dir=DVC_TMP)
            shutil.rmtree(combo_out, ignore_errors=True)
            if os.path.exists(dvc_zip):
                os.remove(dvc_zip)
            return row, b_lats

        val_cache_sub = f"{GH_DVC_DIR}/valid_dvc_results.json"
        if CLOUD.exists(val_cache_sub):
            val_dvc_results = CLOUD.download_json(val_cache_sub, tmp_dir=DVC_TMP) or []
            print(f"[SKIP VALID DVC] Da tai {len(val_dvc_results)} ket qua Valid tu GitHub.")
        else:
            val_dvc_results = []
            for p_strat in clean_tqdm(CFG.PROMPT_STRATEGIES, desc="Valid Prompt Selection (D1)"):
                cid = f"A_V2__B_V2__{p_strat}__D1"
                row_v, _ = _run_dvc_combo(val_a_recs, "valid", p_strat, "D1", cid, measure_latency=False)
                val_dvc_results.append(row_v)
                print(f"[VALID DVC {cid}] CIDEr@30={row_v['at_30s'].get('CIDEr', 0):.4f} | METEOR@30={row_v['at_30s'].get('METEOR', 0):.4f} | Dist2={row_v['diversity'].get('Distinct_2', 0):.4f} | Dup={row_v['diversity'].get('Within_Match_Dup_Pct')}%")
            p_pool = [r for r in val_dvc_results if r["diversity"].get("Distinct_2", 0.0) >= CFG.MIN_DISTINCT_2]
            best_p_row = max(p_pool or val_dvc_results, key=lambda r: (r["at_30s"].get("CIDEr", 0.0), r["at_30s"].get("METEOR", 0.0)))
            best_p_strat = best_p_row["prompt_strategy"]
            if "D2" in CFG.DECODE_MODES:
                cid_d2 = f"A_V2__B_V2__{best_p_strat}__D2"
                row_d2, _ = _run_dvc_combo(val_a_recs, "valid", best_p_strat, "D2", cid_d2, measure_latency=False)
                val_dvc_results.append(row_d2)
                print(f"[VALID DVC {cid_d2}] CIDEr@30={row_d2['at_30s'].get('CIDEr', 0):.4f} | METEOR@30={row_d2['at_30s'].get('METEOR', 0):.4f} | Dist2={row_d2['diversity'].get('Distinct_2', 0):.4f} | Dup={row_d2['diversity'].get('Within_Match_Dup_Pct')}%")
            CLOUD.upload_json(val_dvc_results, val_cache_sub, tmp_dir=DVC_TMP)

        valid_pool = [r for r in val_dvc_results if r["diversity"].get("Distinct_2", 0.0) >= CFG.MIN_DISTINCT_2]
        best_val_combo = max(valid_pool or val_dvc_results, key=lambda r: (r["at_30s"].get("CIDEr", 0.0), -r["diversity"].get("Within_Match_Dup_Pct", 100.0)))
        BEST_COMBO_ID = best_val_combo["combo_id"]
        BEST_P_STRAT = best_val_combo["prompt_strategy"]
        BEST_D_MODE = best_val_combo["decode_mode"]
        print(f"[CHOT CAU HINH CUOI TREN VALID] {BEST_COMBO_ID} -> Cham 1 lan tren 98 tran Test...")

        latency_report = {
            "device": f"{n_workers}x {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU",
            "warmup_games_excluded": warmup_per_gpu * n_workers,
            "measured_games": len(test_a_lats),
            "branch_a": {k: summarize_latency([r[k] for r in test_a_lats]) for k in ["T_A_io_ms", "T_A_forward_ms", "T_A_nms_ms", "T_A_total_ms"]},
            "dvc_configs": {},
        }
        row_t, b_lats = _run_dvc_combo(test_a_recs, "test", BEST_P_STRAT, BEST_D_MODE, BEST_COMBO_ID, measure_latency=True)
        test_dvc_results = [row_t]
        latency_report["dvc_configs"][BEST_COMBO_ID] = {k: summarize_latency([r[k] for r in b_lats]) for k in ["T_B_slice_ms", "T_B_visual_ms", "T_B_gpt_gen_ms", "T_B_total_ms", "T_pack_ms", "T_DVC_total_ms", "ms_per_caption"]}
        print(f"[TEST DVC {BEST_COMBO_ID}] SODA_c={row_t['SODA'].get('SODA_c')} | CIDEr@30={row_t['at_30s'].get('CIDEr', 0):.4f} | CIDEr@5={row_t['at_5s'].get('CIDEr', 0):.4f} | Dup={row_t['diversity'].get('Within_Match_Dup_Pct')}%")

        DVC_SUMMARY = {"completed": True, "best_combo_id": BEST_COMBO_ID, "valid_dvc_results": val_dvc_results, "test_dvc_results": test_dvc_results}
        CLOUD.upload_json(latency_report, f"{GH_DVC_DIR}/latency_98_games_v2.json", tmp_dir=DVC_TMP)
        CLOUD.upload_json(DVC_SUMMARY, DVC_SUMMARY_PATH, tmp_dir=DVC_TMP)
        del net_b0
        if net_b1 is not None:
            del net_b1
        free_gpu()
else:
    DVC_SUMMARY = CLOUD.download_json(DVC_SUMMARY_PATH, tmp_dir=DVC_TMP)
""")

    # ==========================================================================
    # CELL 10: GAP-FILL V2 (4.5s, 300s DEDUP) ON 98 TEST + 1-GAME STREAMING LATENCY
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 10: GAP-FILL V2 (4.5s, 300s DEDUP) TRÊN 98 TEST & BENCHMARK 1 TRẬN ĐẦY ĐỦ
# ==============================================================================
GH_GF_DIR = f"{CFG.GH_ROOT}/gap_fill_v2"
GF_SUMMARY_PATH = f"{GH_GF_DIR}/gap_fill_v2_summary.json"
GF_TMP = os.path.join(CFG.WORK_TMP, "gap_fill_v2")
os.makedirs(GF_TMP, exist_ok=True)
FILLED_OUT_DIR = os.path.join(GF_TMP, "filled_test")

if should_run("GAPFILL_LATENCY"):
    _gf_done = CLOUD.exists(GF_SUMMARY_PATH) and CLOUD.exists(f"{GH_GF_DIR}/results_dense_captioning_filled_v2_test.zip") and CLOUD.exists(f"{CFG.GH_ROOT}/dvc_eval/latency_1game_major_plus_gapfill.json")
    if _gf_done:
        _gf_s = CLOUD.download_json(GF_SUMMARY_PATH, tmp_dir=GF_TMP)
        _l1_s = CLOUD.download_json(f"{CFG.GH_ROOT}/dvc_eval/latency_1game_major_plus_gapfill.json", tmp_dir=GF_TMP)
        print(f"[SKIP GAPFILL_LATENCY] Da co tren GitHub | Total={_gf_s.get('n_total')} | RTF={_l1_s.get('RTF')}")
if should_run("GAPFILL_LATENCY") and not _gf_done:
    from sentence_transformers import SentenceTransformer

    dvc_sum = DVC_SUMMARY or CLOUD.download_json(f"{CFG.GH_ROOT}/dvc_eval/dvc_v2_summary.json", tmp_dir=GF_TMP)
    a_sum = FINAL_A_SUMMARY or CLOUD.download_json(f"{CFG.GH_ROOT}/branch_a/branch_a_v2_summary.json", tmp_dir=GF_TMP)
    best_cid = dvc_sum["best_combo_id"]
    best_zip_p = CLOUD.download_file(f"{CFG.GH_ROOT}/dvc_eval/{best_cid}_results_dense_captioning_test.zip", local_dir=GF_TMP)
    b_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/branch_b_v2/best.pth.tar", local_dir=GF_TMP)
    a_ckpt_p = CLOUD.download_file(f"{CFG.GH_ROOT}/branch_a/best.pth.tar", local_dir=GF_TMP)

    MAJOR_DIR = os.path.join(GF_TMP, "major_extracted")
    if os.path.exists(MAJOR_DIR):
        shutil.rmtree(MAJOR_DIR)
    with zipfile.ZipFile(best_zip_p, "r") as zf:
        zf.extractall(MAJOR_DIR)

    MAJOR_JSON_BY_GAME = {}
    for jp in sorted(glob.glob(os.path.join(MAJOR_DIR, "**", "results_dense_captioning.json"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(jp), MAJOR_DIR).replace("\\", "/").strip("/")
        MAJOR_JSON_BY_GAME[rel] = jp

    net_gf = Stage2CaptionGPT2V2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES)
    if getattr(net_gf.gpt2.lm_head.weight, "is_meta", False):
        net_gf.gpt2.lm_head.weight = net_gf.gpt2.transformer.wte.weight
    net_gf.load_state_dict(torch.load(b_ckpt_p, map_location="cpu")["state_dict"])
    net_gf.gpt2.tie_weights()
    net_gf.eval()

    OPEN_PLAY_IDS = GPT2_ENC.encode("[open-play]:", allowed_special={"<|endoftext|>"})
    CLIP_LEN_B = time_to_frame_idx(CFG.CAP_WINDOW_SEC)

    def jaccard_2gram(a, b):
        wa, wb = str(a).lower().split(), str(b).lower().split()
        sa = {f"{wa[i]}_{wa[i+1]}" for i in range(max(0, len(wa) - 1))}
        sb = {f"{wb[i]}_{wb[i+1]}" for i in range(max(0, len(wb) - 1))}
        return (len(sa & sb) / len(sa | sb)) if (sa or sb) else 0.0

    def encode_minilm_cached(texts, st_model, cache_dict):
        missing = [t for t in texts if t and t not in cache_dict]
        if missing:
            vecs = st_model.encode(missing, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
            for t, v in zip(missing, vecs):
                cache_dict[t] = v
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.stack([cache_dict[t] for t in texts], axis=0)

    def passes_filler_filter(cand, max_words, half_idx, t_cur, ref_texts, ref_embeds, st_model, cache_dict):
        c = " ".join(str(cand).strip().split())
        words = c.split()
        if len(words) < 5 or len(words) > max_words or not c.endswith((".", "!", "?")):
            return False, len(words)
        low = c.lower()
        if half_idx == 0 and any(k in low for k in ["second half", "final whistle", "full time", "full-time"]):
            return False, len(words)
        if half_idx == 0 and t_cur < 2400.0 and "half-time" in low:
            return False, len(words)
        if half_idx == 1 and any(k in low for k in ["first half", "half-time"]):
            return False, len(words)
        for rt in ref_texts:
            if jaccard_2gram(c, rt) >= CFG.JACCARD_2GRAM_MAX:
                return False, len(words)
        if len(ref_texts) > 0:
            c_emb = encode_minilm_cached([c], st_model, cache_dict)[0]
            if float(np.max(np.dot(ref_embeds, c_emb))) >= CFG.MINILM_COS_MAX:
                return False, len(words)
        return True, len(words)

    def prepare_gap_windows(game, by_half):
        major_by_half, t_half_by_half, gap_states = {0: [], 1: []}, {}, []
        for h_idx in [0, 1]:
            n_f = FEAT_POOL.get_half_len(game, h_idx)
            t_half = float(n_f) / float(CFG.FPS_E2E) if n_f > 0 else 0.0
            t_half_by_half[h_idx] = t_half
            maj = []
            for ann in by_half.get(h_idx, []):
                t_st = parse_ann_timestamp_sec(ann)
                cmt = str(ann.get("comment") or CFG.FALLBACK_CAPTION).strip()
                dur = max(1, len(cmt.split())) / float(CFG.SPEAK_RATE_WPS)
                maj.append({
                    "gameTime": str(ann.get("gameTime") or format_gametime(h_idx, t_st)),
                    "label": str(ann.get("label", "")),
                    "position": str(ann.get("position") or int(round(t_st * 1000))),
                    "half": str(ann.get("half") or (h_idx + 1)),
                    "confidence": str(ann.get("confidence", "1.0000")),
                    "comment": cmt, "is_filler": False,
                    "t_start": round(float(t_st), 3), "t_end": round(float(t_st + dur), 3),
                })
            maj.sort(key=lambda x: x["t_start"])
            major_by_half[h_idx] = maj
            if t_half <= 0.0:
                continue
            wins = [(None, None)] if not maj else ([(None, maj[0])] + [(maj[i], maj[i + 1]) for i in range(len(maj) - 1)] + [(maj[-1], None)])
            for prev_ev, next_ev in wins:
                t_cur = (CFG.H1_FILL_START_SEC if h_idx == 0 else CFG.PAUSE_SEC) if prev_ev is None else (prev_ev["t_end"] + CFG.WAIT_SEC)
                bound_end = (t_half - CFG.PAUSE_SEC) if next_ev is None else (next_ev["t_start"] - CFG.PAUSE_SEC)
                if (bound_end - t_cur) >= CFG.MIN_SPEAK_SEC:
                    gap_states.append({"game": game, "half_idx": h_idx, "t_cur": t_cur, "bound_end": bound_end, "next_comment": next_ev["comment"] if next_ev else None})
        return major_by_half, t_half_by_half, gap_states

    # --- Phần 10A: Chạy Gap-Fill V2 trên 98 Trận Test (2x T4 song song) ---
    if os.path.exists(FILLED_OUT_DIR):
        shutil.rmtree(FILLED_OUT_DIR)
    os.makedirs(FILLED_OUT_DIR, exist_ok=True)
    n_workers = min(2, max(1, NUM_GPUS))
    workers_net = [net_gf] + ([copy.deepcopy(net_gf)] if n_workers > 1 else [])
    shards = [TEST_GAMES[i::n_workers] for i in range(n_workers)]
    pbar_lock = threading.Lock()
    gf_pbar = clean_tqdm(desc=f"Gap-Fill V2 ({n_workers}x T4)", total=len(TEST_GAMES))

    def _gf_shard(dev_idx, sub_games, w_net):
        dev = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
        w_net = w_net.to(dev).eval()
        st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(dev))
        cache_dict = {}
        prompt_t = torch.tensor(OPEN_PLAY_IDS, dtype=torch.long, device=dev).unsqueeze(0)
        game_ctx, active_pool, all_maj_txts = {}, [], []

        for g in sub_games:
            with open(MAJOR_JSON_BY_GAME[g], "r", encoding="utf-8") as f:
                preds = json.load(f).get("predictions", [])
            by_half = {0: [], 1: []}
            for ann in preds:
                by_half[parse_ann_half_idx(ann)].append(ann)
            maj_h, th_h, g_states = prepare_gap_windows(g, by_half)
            hist_win = {h: [(m["t_start"], m["comment"]) for m in maj_h[h]] for h in (0, 1)}
            game_ctx[g] = {"maj": maj_h, "th": th_h, "fil": {0: [], 1: []}, "hist": hist_win}
            all_maj_txts.extend(m["comment"] for h in (0, 1) for m in maj_h[h])
            if g_states:
                active_pool.extend(g_states)
            else:
                out_g = os.path.join(FILLED_OUT_DIR, g.replace("\\", "/").strip("/"))
                os.makedirs(out_g, exist_ok=True)
                with open(os.path.join(out_g, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                    json.dump({"UrlLocal": g, "predictions": maj_h[0] + maj_h[1]}, f, indent=2)
                del game_ctx[g]
                with pbar_lock:
                    gf_pbar.update(1)
        if all_maj_txts:
            encode_minilm_cached(all_maj_txts, st_model, cache_dict)

        bs_gen = int(CFG.FILLER_BATCH_PER_GPU)
        wave_idx = 0
        while active_pool:
            wave_idx += 1
            if wave_idx == 1 or wave_idx % 5 == 0:
                print(f"[GF GPU{dev_idx}] Wave {wave_idx} | active_windows={len(active_pool)}", flush=True)
            cands = []
            for st_off in range(0, len(active_pool), bs_gen):
                chunk = active_pool[st_off : st_off + bs_gen]
                slices = [FEAT_POOL.get_symmetric_slice(st["game"], st["half_idx"], time_to_frame_idx(st["t_cur"]), CLIP_LEN_B) for st in chunk]
                vf = torch.from_numpy(np.stack(slices, axis=0)).to(dev)
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
                    gen_ids = w_net.generate_filler_candidates(vf, prompt_t, num_beams=2, num_return=2, max_new_tokens=CFG.MAX_FILLER_TOKENS).cpu()
                for ri in range(0, gen_ids.size(0), 2):
                    cands.append([decode_gpt_ids(gen_ids[ri]), decode_gpt_ids(gen_ids[ri + 1])])
            flat_txts = [" ".join(c.strip().split()) for pair in cands for c in pair if c and c.strip()]
            if flat_txts:
                encode_minilm_cached(flat_txts, st_model, cache_dict)

            next_pool, still_games = [], set()
            for st, pair in zip(active_pool, cands):
                g, h_i, t_c = st["game"], st["half_idx"], st["t_cur"]
                max_w = int(math.floor((st["bound_end"] - t_c) * CFG.SPEAK_RATE_WPS))
                refs = [txt for ts, txt in game_ctx[g]["hist"][h_i] if (t_c - CFG.DEDUP_WIN_SEC) <= ts <= t_c]
                if st["next_comment"]:
                    refs.append(st["next_comment"])
                ref_embs = encode_minilm_cached(refs, st_model, cache_dict)
                chosen, nw = None, 0
                for cand in pair:
                    ok, n_w = passes_filler_filter(cand, max_w, h_i, t_c, refs, ref_embs, st_model, cache_dict)
                    if ok:
                        chosen, nw = " ".join(cand.strip().split()), n_w
                        break
                if chosen is not None:
                    dur = max(1, nw) / float(CFG.SPEAK_RATE_WPS)
                    game_ctx[g]["fil"][h_i].append({
                        "gameTime": format_gametime(h_i, t_c), "label": "", "position": str(int(round(t_c * 1000))),
                        "half": str(h_i + 1), "confidence": "1.0000", "comment": chosen,
                        "is_filler": True, "t_start": round(float(t_c), 3), "t_end": round(float(t_c + dur), 3),
                    })
                    game_ctx[g]["hist"][h_i].append((t_c, chosen))
                    t_next = t_c + dur + CFG.WAIT_SEC
                else:
                    t_next = t_c + CFG.SKIP_STEP_SEC
                if (st["bound_end"] - t_next) >= CFG.MIN_SPEAK_SEC:
                    st["t_cur"] = t_next
                    next_pool.append(st)
                    still_games.add(g)

            for g in [gm for gm in list(game_ctx.keys()) if gm not in still_games]:
                ctx = game_ctx.pop(g)
                merged = sorted(ctx["maj"][0] + ctx["fil"][0] + ctx["maj"][1] + ctx["fil"][1], key=lambda x: (int(x["half"]), int(x["position"])))
                out_g = os.path.join(FILLED_OUT_DIR, g.replace("\\", "/").strip("/"))
                os.makedirs(out_g, exist_ok=True)
                with open(os.path.join(out_g, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                    json.dump({"UrlLocal": g, "predictions": merged}, f, indent=2)
                with pbar_lock:
                    gf_pbar.update(1)
            active_pool = next_pool
        del st_model

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_gf_shard, idx, shards[idx], workers_net[idx]) for idx in range(n_workers)]
        for ft in futs:
            ft.result()
    gf_pbar.close()
    if len(workers_net) > 1:
        del workers_net[1]

    # Thống kê Gap-Fill V2 trên 98 trận
    all_fil_txts, all_merged_items, gaps_before, gaps_after, per_game_dups = [], [], [], [], []
    n_maj_tot, n_fil_tot, n_h1_early_fil = 0, 0, 0
    for g in TEST_GAMES:
        with open(os.path.join(FILLED_OUT_DIR, g.replace("\\", "/").strip("/"), "results_dense_captioning.json"), "r", encoding="utf-8") as f:
            items = json.load(f).get("predictions", [])
        all_merged_items.extend(items)
        g_norm = [x["comment"].strip().lower() for x in items]
        if g_norm:
            per_game_dups.append(1.0 - (len(set(g_norm)) / len(g_norm)))
        for h_i in (0, 1):
            t_h = FEAT_POOL.get_half_len(g, h_i) / CFG.FPS_E2E
            ih = [x for x in items if int(x["half"]) == h_i + 1]
            mh = [x for x in ih if not x["is_filler"]]
            fh = [x for x in ih if x["is_filler"]]
            n_maj_tot += len(mh); n_fil_tot += len(fh)
            if h_i == 0:
                n_h1_early_fil += sum(1 for x in fh if x["t_start"] <= 600.0)
            all_fil_txts.extend(x["comment"] for x in fh)
            if mh:
                gaps_before.extend([mh[0]["t_start"]] + [max(0.0, mh[k+1]["t_start"] - mh[k]["t_end"]) for k in range(len(mh)-1)] + [max(0.0, t_h - mh[-1]["t_end"])])
            if ih:
                gaps_after.extend([ih[0]["t_start"]] + [max(0.0, ih[k+1]["t_start"] - ih[k]["t_end"]) for k in range(len(ih)-1)] + [max(0.0, t_h - ih[-1]["t_end"])])

    gf_zip = zip_prediction_dir(FILLED_OUT_DIR, os.path.join(GF_TMP, "results_dense_captioning_filled_v2_test.zip"), "results_dense_captioning.json")
    gf_summary = {
        "best_major_combo_id": best_cid, "wait_sec": CFG.WAIT_SEC, "dedup_win_sec": CFG.DEDUP_WIN_SEC,
        "n_major": n_maj_tot, "n_filler": n_fil_tot, "n_total": n_maj_tot + n_fil_tot,
        "mean_gap_before_s": round(float(np.mean(gaps_before)), 2), "mean_gap_after_s": round(float(np.mean(gaps_after)), 2),
        "pct_gap_gt_30s_after": round(float(100.0 * np.mean(np.array(gaps_after) > 30.0)), 2),
        "within_match_dup_pct": round(float(100.0 * np.mean(per_game_dups)), 2),
        "h1_0_10m_fillers": int(n_h1_early_fil), "half_hallucinations": count_half_hallucinations(all_merged_items),
        "filler_diversity": compute_diversity_metrics(all_fil_txts),
    }
    CLOUD.upload_file(gf_zip, f"{GH_GF_DIR}/results_dense_captioning_filled_v2_test.zip")
    CLOUD.upload_json(gf_summary, GF_SUMMARY_PATH, tmp_dir=GF_TMP)
    print(f"[GAP-FILL V2] Total={gf_summary['n_total']} ({n_maj_tot} Maj + {n_fil_tot} Fil) | Gap={gf_summary['mean_gap_before_s']}s->{gf_summary['mean_gap_after_s']}s | Dup={gf_summary['within_match_dup_pct']}%")

    # --- Phần 10B: Benchmark Độ Trễ Streaming 1 Trận Đầy Đủ (Major + Gap-Fill trên cuda:0) ---
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net_a_1g = A3_LocalConv1D(CFG.FEATURE_DIM, 256, CFG.NUM_CLASSES_CAPTION + 1, kernel_size=9, dropout=0.2).to(dev0).eval()
    net_a_1g.load_state_dict(torch.load(a_ckpt_p, map_location="cpu")["state_dict"])
    net_b_1g = net_gf.to(dev0).eval()
    st_1g = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(dev0))
    prompt_open_1g = torch.tensor(OPEN_PLAY_IDS, dtype=torch.long, device=dev0).unsqueeze(0)

    g_bm = CFG.LATENCY_1GAME if FEAT_POOL.get_half_len(CFG.LATENCY_1GAME, 0) > 0 else TEST_GAMES[0]
    w_frames = time_to_frame_idx(a_sum["W_nms"])
    th_star = a_sum["thresh"]
    gating_th = a_sum.get("gating_thresholds", {})
    p_strat_1g = "C2_gated" if "C2_gated" in best_cid else ("C1_always" if "C1_always" in best_cid else "C2_raw")
    d_mode_1g = "D2" if "D2" in best_cid else "D1"

    def _bench_1game():
        _sync_cuda(dev0); t_start_all = time.perf_counter()
        t_a0 = time.perf_counter()
        h1, h2 = FEAT_POOL.get_full_half(g_bm, 0), FEAT_POOL.get_full_half(g_bm, 1)
        p1, p2 = infer_seq_half_probs(net_a_1g, h1, dev0), infer_seq_half_probs(net_a_1g, h2, dev0)
        s1 = suppress_h1_early_whistle(run_nms_actionness(p1, w_frames, th_star))
        s2 = run_nms_actionness(p2, w_frames, th_star)
        preds_a = spots_to_predictions(s1, s2, fps=CFG.FPS_E2E)
        _sync_cuda(dev0); t_a_sec = time.perf_counter() - t_a0

        maj_lats_ms, by_h = [], {0: [], 1: []}
        for ann in preds_a:
            _sync_cuda(dev0); tm0 = time.perf_counter()
            h_i = parse_ann_half_idx(ann)
            vf = torch.from_numpy(FEAT_POOL.get_symmetric_slice(g_bm, h_i, time_to_frame_idx(parse_ann_timestamp_sec(ann)), CLIP_LEN_B)).unsqueeze(0).to(dev0)
            p_str = format_event_prompt(ann.get("label", ""), p_strat_1g, float(ann.get("confidence", 1.0)), gating_th, 0.0)
            p_t = torch.tensor(GPT2_ENC.encode(p_str, allowed_special={"<|endoftext|>"}), dtype=torch.long, device=dev0).unsqueeze(0)
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev0.type == "cuda"), dtype=torch.float16):
                gid = net_b_1g.generate_captions(vf, p_t, decode_mode=d_mode_1g, max_new_tokens=CFG.MAX_NEW_TOKENS)
            ann["comment"] = decode_gpt_ids(gid[0].cpu()) or CFG.FALLBACK_CAPTION
            by_h[h_i].append(ann)
            _sync_cuda(dev0); maj_lats_ms.append((time.perf_counter() - tm0) * 1000.0)

        maj_h, th_h, wins = prepare_gap_windows(g_bm, by_h)
        gf_lats_ms, c_dict = [], {}
        hist_1g = {h: [(m["t_start"], m["comment"]) for m in maj_h[h]] for h in (0, 1)}
        for st in wins:
            t_c = st["t_cur"]
            while (st["bound_end"] - t_c) >= CFG.MIN_SPEAK_SEC:
                _sync_cuda(dev0); tg0 = time.perf_counter()
                vf = torch.from_numpy(FEAT_POOL.get_symmetric_slice(g_bm, st["half_idx"], time_to_frame_idx(t_c), CLIP_LEN_B)).unsqueeze(0).to(dev0)
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev0.type == "cuda"), dtype=torch.float16):
                    gids = net_b_1g.generate_filler_candidates(vf, prompt_open_1g, num_beams=2, num_return=2, max_new_tokens=CFG.MAX_FILLER_TOKENS).cpu()
                refs = [txt for ts, txt in hist_1g[st["half_idx"]] if (t_c - CFG.DEDUP_WIN_SEC) <= ts <= t_c]
                if st["next_comment"]:
                    refs.append(st["next_comment"])
                ref_embs = encode_minilm_cached(refs, st_1g, c_dict)
                max_w = int(math.floor((st["bound_end"] - t_c) * CFG.SPEAK_RATE_WPS))
                chosen, nw = None, 0
                for ri in range(2):
                    ok, n_w = passes_filler_filter(decode_gpt_ids(gids[ri]), max_w, st["half_idx"], t_c, refs, ref_embs, st_1g, c_dict)
                    if ok:
                        chosen, nw = "ok", n_w; break
                _sync_cuda(dev0); gf_lats_ms.append((time.perf_counter() - tg0) * 1000.0)
                t_c += (max(1, nw) / float(CFG.SPEAK_RATE_WPS) + CFG.WAIT_SEC) if chosen else CFG.SKIP_STEP_SEC
        _sync_cuda(dev0)
        tot_s = time.perf_counter() - t_start_all
        match_dur = sum(th_h.values())
        return {
            "game": g_bm, "match_duration_s": round(match_dur, 2),
            "T_BranchA_s": round(t_a_sec, 3), "T_Major_event_ms": summarize_latency(maj_lats_ms),
            "T_GapFill_step_ms": summarize_latency(gf_lats_ms), "T_Full_Match_s": round(tot_s, 3),
            "RTF": round(tot_s / max(1.0, match_dur), 4),
        }

    _ = _bench_1game()  # 1 lượt warmup
    lat_1g = _bench_1game()
    CLOUD.upload_json(lat_1g, f"{CFG.GH_ROOT}/dvc_eval/latency_1game_major_plus_gapfill.json", tmp_dir=GF_TMP)
    print(f"[LATENCY 1-GAME] {lat_1g['game']} | Full={lat_1g['T_Full_Match_s']}s / {lat_1g['match_duration_s']}s -> RTF={lat_1g['RTF']}")
    del net_gf, net_a_1g, st_1g
    free_gpu()
""")

    # ==========================================================================
    # CELL 11: DEMO VIDEO .MP4 FROM RAW .MKV + UPLOAD + ZERO-DISK CHECK
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 11: DỰNG VIDEO DEMO .MP4 TỪ .MKV GỐC (edge-tts + .ass + ffmpeg) & ZERO-DISK
# ==============================================================================
if should_run("DEMO_VIDEO"):
    import asyncio
    import edge_tts
    import soundfile as sf

    demo_game_used, demo_mkv_path = None, None
    for g_cand in [CFG.DEMO_GAME] + [g for g in TEST_GAMES if g != CFG.DEMO_GAME][:10]:
        try:
            dl_p = hf_hub_download(repo_id=CFG.HF_VIDEO_REPO, filename=f"{g_cand}/{CFG.DEMO_HALF}_224p.mkv", repo_type="dataset", revision=CFG.HF_VIDEO_REV, local_dir=CFG.DEMO_DIR, token=HF_TOKEN)
            if dl_p and os.path.exists(dl_p):
                demo_game_used, demo_mkv_path = g_cand, dl_p
                break
        except Exception:
            continue
    assert demo_mkv_path and os.path.exists(demo_mkv_path), "Khong tai duoc .mkv demo tu SoccerNet_raw_HQ!"

    res_p = subprocess.run([FFMPEG_BIN, "-i", demo_mkv_path], text=True, capture_output=True)
    has_orig_audio = "Audio:" in res_p.stderr
    video_dur_sec = FEAT_POOL.get_half_len(demo_game_used, CFG.DEMO_HALF - 1) / CFG.FPS_E2E
    for ln in res_p.stderr.splitlines():
        if "Duration:" in ln:
            try:
                hh, mm, ss = ln.split("Duration:")[1].split(",")[0].strip().split(":")
                video_dur_sec = int(hh) * 3600 + int(mm) * 60 + float(ss)
            except Exception:
                pass
            break

    _demo_json_p = os.path.join(FILLED_OUT_DIR, demo_game_used, "results_dense_captioning.json")
    if not os.path.exists(_demo_json_p):
        _gf_zip_p = CLOUD.download_file(f"{CFG.GH_ROOT}/gap_fill_v2/results_dense_captioning_filled_v2_test.zip", local_dir=CFG.DEMO_DIR)
        assert _gf_zip_p and os.path.exists(_gf_zip_p), "Khong tai duoc results_dense_captioning_filled_v2_test.zip tu GitHub!"
        os.makedirs(FILLED_OUT_DIR, exist_ok=True)
        with zipfile.ZipFile(_gf_zip_p, "r") as _zf:
            _zf.extractall(FILLED_OUT_DIR)
    with open(_demo_json_p, "r", encoding="utf-8") as f:
        half_items = [copy.deepcopy(x) for x in json.load(f).get("predictions", []) if int(x.get("half", 1)) == int(CFG.DEMO_HALF)]
    half_items.sort(key=lambda x: float(x["t_start"]))

    TTS_TMP_DIR = os.path.join(CFG.DEMO_DIR, "tts_clips")
    if os.path.exists(TTS_TMP_DIR):
        shutil.rmtree(TTS_TMP_DIR)
    os.makedirs(TTS_TMP_DIR, exist_ok=True)
    TARGET_SR = 24000

    async def _synth_all(items):
        sem = asyncio.Semaphore(6)
        pbar = clean_tqdm(desc="TTS edge-tts", total=len(items))
        async def _w(txt, mp3_p):
            async with sem:
                try:
                    for _ in range(3):
                        try:
                            await edge_tts.Communicate(txt, voice=CFG.TTS_VOICE, rate=CFG.TTS_RATE).save(mp3_p)
                            return
                        except Exception:
                            await asyncio.sleep(1.0)
                finally:
                    pbar.update(1)
        await asyncio.gather(*[_w(it["comment"], os.path.join(TTS_TMP_DIR, f"clip_{i:04d}.mp3")) for i, it in enumerate(items)])
        pbar.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        ex.submit(lambda: asyncio.run(_synth_all(half_items))).result()

    for idx, it in enumerate(clean_tqdm(half_items, desc="MP3->WAV")):
        mp3_p = os.path.join(TTS_TMP_DIR, f"clip_{idx:04d}.mp3")
        wav_p = os.path.join(TTS_TMP_DIR, f"clip_{idx:04d}.wav")
        if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 0:
            subprocess.run([FFMPEG_BIN, "-y", "-i", mp3_p, "-ar", str(TARGET_SR), "-ac", "1", wav_p], check=True, capture_output=True)
            arr, sr = sf.read(wav_p, dtype="float32")
            it["wav_path"], it["real_dur"] = wav_p, float(len(arr)) / float(sr)
        else:
            it["wav_path"], it["real_dur"] = None, 0.0

    final_clips = []
    for idx, it in enumerate(half_items):
        if not it["wav_path"] or it["real_dur"] <= 0.0:
            continue
        nxt_st = half_items[idx + 1]["t_start"] if (idx + 1 < len(half_items)) else video_dur_sec
        max_allow = max(0.2, nxt_st - it["t_start"] - 0.8)
        if it["real_dur"] > max_allow:
            spd = it["real_dur"] / max_allow
            if it["is_filler"]:
                if spd <= 1.25:
                    fw = it["wav_path"].replace(".wav", "_fast.wav")
                    subprocess.run([FFMPEG_BIN, "-y", "-i", it["wav_path"], "-filter:a", f"atempo={spd:.4f}", fw], check=True, capture_output=True)
                    arr_f, sr_f = sf.read(fw, dtype="float32")
                    it["wav_path"], it["real_dur"] = fw, float(len(arr_f)) / float(sr_f)
                    final_clips.append(it)
            else:
                if spd > 1.0:
                    fw = it["wav_path"].replace(".wav", "_fast.wav")
                    subprocess.run([FFMPEG_BIN, "-y", "-i", it["wav_path"], "-filter:a", f"atempo={min(1.45, spd):.4f}", fw], check=True, capture_output=True)
                    arr_f, sr_f = sf.read(fw, dtype="float32")
                    it["wav_path"], it["real_dur"] = fw, float(len(arr_f)) / float(sr_f)
                it["hard_cap_end"] = max(it["t_start"] + 0.2, nxt_st - 0.15)
                final_clips.append(it)
        else:
            final_clips.append(it)

    track_buf = np.zeros(int(math.ceil(video_dur_sec * TARGET_SR)) + TARGET_SR, dtype=np.float32)
    for it in final_clips:
        arr, _ = sf.read(it["wav_path"], dtype="float32")
        if "hard_cap_end" in it:
            ml = max(1, int(round((it["hard_cap_end"] - it["t_start"]) * TARGET_SR)))
            if len(arr) > ml:
                arr = arr[:ml].copy()
                fn = min(int(0.05 * TARGET_SR), len(arr))
                if fn > 0:
                    arr[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
                it["real_dur"] = float(len(arr)) / float(TARGET_SR)
        st_s = max(0, int(round(it["t_start"] * TARGET_SR)))
        en_s = min(len(track_buf), st_s + len(arr))
        if en_s > st_s:
            track_buf[st_s:en_s] += arr[: (en_s - st_s)]
    pk = float(np.max(np.abs(track_buf))) if len(track_buf) > 0 else 1.0
    if pk > 0.98:
        track_buf *= (0.98 / pk)
    commentary_wav = os.path.join(CFG.DEMO_DIR, "commentary_track.wav")
    sf.write(commentary_wav, track_buf, TARGET_SR)

    def _fmt_srt(s):
        ms = max(0, int(round(s * 1000)))
        hh, rem = divmod(ms, 3600000); mm, rem = divmod(rem, 60000); ss, mmm = divmod(rem, 1000)
        return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"

    def _fmt_ass(s):
        cs = max(0, int(round(s * 100)))
        hh, rem = divmod(cs, 360000); mm, rem = divmod(rem, 6000); ss, cc = divmod(rem, 100)
        return f"{hh:d}:{mm:02d}:{ss:02d}.{cc:02d}"

    srt_p = os.path.join(CFG.DEMO_DIR, "demo_v2_filled.srt")
    ass_p = os.path.join(CFG.DEMO_DIR, "demo_v2_filled.ass")
    ass_hdr = "\n".join([
        "[Script Info]", "Title: SoccerCommentator V2 Demo", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720", "WrapStyle: 0", "",
        "[V4+ Styles]", "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: EventStyle,DejaVu Sans,30,&H0000D7FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,1,2,40,40,36,1",
        "Style: FillerStyle,DejaVu Sans,28,&H00FFFF00,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.0,1,2,40,40,36,1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", "",
    ])
    with open(srt_p, "w", encoding="utf-8") as fs, open(ass_p, "w", encoding="utf-8") as fa:
        fa.write(ass_hdr)
        for idx, it in enumerate(final_clips):
            t0 = it["t_start"]
            nxt_t0 = final_clips[idx + 1]["t_start"] if (idx + 1 < len(final_clips)) else video_dur_sec
            t1 = min(video_dur_sec, max(t0 + 0.3, nxt_t0 - 0.05), t0 + max(1.2, it["real_dur"]))
            tag_str = "[BO SUNG]" if it["is_filler"] else f"[EVENT - {(it['label'].strip().upper() or 'OPEN-PLAY')}]"
            st_name = "FillerStyle" if it["is_filler"] else "EventStyle"
            line_txt = f"{tag_str} {it['comment']}"
            fs.write(f"{idx + 1}\n{_fmt_srt(t0)} --> {_fmt_srt(t1)}\n{line_txt}\n\n")
            fa.write(f"Dialogue: 0,{_fmt_ass(t0)},{_fmt_ass(t1)},{st_name},,0,0,0,,{line_txt.replace(chr(10), ' ').replace('{', '(').replace('}', ')')}\n")

    demo_mp4 = os.path.join(CFG.DEMO_DIR, "demo_match_v2_filled.mp4")
    ass_esc = ass_p.replace("\\", "/").replace(":", "\\:")
    if has_orig_audio and CFG.ORIG_AUDIO_VOL > 0.0:
        fc = f"[0:v]scale=854:480:flags=bilinear,ass='{ass_esc}'[vout];[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={CFG.ORIG_AUDIO_VOL}[bg];[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[fg][sc];[bg][sc]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=300[bg_duck];[bg_duck][fg]amix=inputs=2:duration=first:normalize=0[aout]"
    else:
        fc = f"[0:v]scale=854:480:flags=bilinear,ass='{ass_esc}'[vout];[1:a]aformat=sample_rates=44100:channel_layouts=stereo[aout]"
    subprocess.run([FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "warning", "-i", demo_mkv_path, "-i", commentary_wav, "-filter_complex", fc, "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-threads", "0", "-c:a", "aac", "-b:a", "192k", "-shortest", demo_mp4], check=True)

    CLOUD.upload_file(srt_p, f"{CFG.GH_ROOT}/demo/demo_v2_filled.srt")
    CLOUD.upload_file(ass_p, f"{CFG.GH_ROOT}/demo/demo_v2_filled.ass")
    CLOUD.upload_file(demo_mp4, f"{CFG.GH_ROOT}/demo/demo_match_v2_filled.mp4")
    print(f"[DEMO URL] {CLOUD.get_asset_download_url(f'{CFG.GH_ROOT}/demo/demo_match_v2_filled.mp4')}")
    shutil.rmtree(TTS_TMP_DIR, ignore_errors=True)

if os.path.exists("/kaggle/working"):
    reg_bytes = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk("/kaggle/working", followlinks=False) for fn in fns if not os.path.islink(os.path.join(dp, fn)))
    print(f"[ZERO-DISK CHECK] /kaggle/working/ = {reg_bytes} Bytes ({reg_bytes / (1024**2):.2f} MB)")
print("[HOAN TAT V2] Pipeline 1 Mo Hinh Full DVC V2 + Gap-Fill V2 + Latency + Demo da san sang!")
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
        "05_v2_clean_dvc",
        "01_v2_full_dvc_clean_gapfill_demo.ipynb",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)

    print(f"[BUILD OK] Da tao thanh cong {out_path} ({len(cells)} cells, AST 100% PASS)")


if __name__ == "__main__":
    build_notebook()
