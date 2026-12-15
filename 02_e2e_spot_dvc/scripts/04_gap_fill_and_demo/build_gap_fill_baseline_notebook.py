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
    # CELL 0: MANIFESTO & SƠ ĐỒ THỰC THI
    # ==========================================================================
    add_md(r"""# 🎙️ GAP-FILL BASELINE V1 (ZERO-RETRAIN) & VIDEO DEMO CÓ PHỤ ĐỀ + ÂM THANH
## Tái sử dụng `Final_A × branch_b_c2 × D2` trên 98 trận Test + Bồi bình luận khoảng trống & Render Demo `.mp4`

> **Tóm tắt luồng thực thi (9 Cells — Kaggle `2× Tesla T4`, Zero-Disk `/tmp/`):**
> 1. **Tái sử dụng 100% đầu ra `Final_A × branch_b_c2 × D2`:** Tải trực tiếp `dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip` (`98` trận Test, `9,921` câu sự kiện chính) và checkpoint `branch_b_c2__best.pth.tar` từ GitHub Release `final-full-50ep`.
> 2. **Cơ chế điền khoảng trống Pause-Aware (Padding 2 phía):** Với mọi khoảng trống (đầu hiệp, giữa 2 câu, cuối hiệp), giữ khoảng nghỉ `2.14s` ở cả hai đầu (`captioning trước + padding` và `padding + captioning sau`), cắt `63 frames` (`30s`) quanh mốc `t`, truyền prompt `"[open-play]:"` vào `branch_b_c2`, sinh 2 ứng viên Beam (`num_beams=3, no_repeat_ngram_size=3`), lọc độ dài tròn câu theo tốc độ đọc dự phòng `SPEAK_RATE_WPS = 3.0` từ/s và lọc trùng nhẹ (`Jaccard 2-gram < 0.50`, `MiniLM cosine < 0.85`).
> 3. **Song song `2× T4` cho 98 trận Test:** Đóng gói `results_dense_captioning_filled_test.zip` (Release `gap-fill-baseline-v1`) + báo cáo định lượng `gap_fill_summary.json` (nhánh `main`).
> 4. **Render Video Demo 1 hiệp (`.mkv` → `.mp4`):** Tổng hợp giọng đọc `edge-tts` (`en-GB-RyanNeural`, chỉ đọc text thuần), chống đè tuyệt đối (không xô lệch câu sự kiện chính), ghép track WAV trong Python, xuất phụ đề `.ass`/`.srt` phân biệt rõ **`[EVENT - <LABEL>]`** (vàng đậm) và **`[BO SUNG]`** (xanh ngọc), và upload `demo_match_filled.mp4` lên Release `gap-fill-baseline-v1`.""")

    # ==========================================================================
    # CELL 1: MÔI TRƯỜNG, /tmp/ ROUTING, CÀI GÓI & CLOUDSYNCMANAGER
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 1: MÔI TRƯỜNG, /tmp/ ROUTING, CÀI GÓI TTS/FFMPEG & CLOUDSYNCMANAGER
# ==============================================================================
import os
import sys
import gc
import json
import time
import math
import glob
import copy
import shutil
import random
import asyncio
import zipfile
import logging
import warnings
import threading
import subprocess
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# 1. Điều hướng toàn bộ cache/dữ liệu vào /tmp/ — Giữ /kaggle/working/ = 0 MB
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for d in ["/tmp/hf_cache", "/tmp/torch_cache", "/tmp/e2espot_features", "/tmp/gap_fill_work", "/tmp/demo", "/tmp/gh_downloads"]:
    os.makedirs(d, exist_ok=True)

# 2. Cài đặt thư viện cần thiết (idempotent)
print("[INIT] Dang kiem tra va cai dat thu vien phu thuoc...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "edge-tts", "tiktoken", "sentence-transformers",
    "huggingface_hub>=0.25.0", "hf_transfer",
    "SoccerNet", "imageio-ffmpeg", "soundfile", "transformers"
], check=True)

FFMPEG_BIN = shutil.which("ffmpeg")
if not FFMPEG_BIN and os.path.exists("/usr/bin"):
    try:
        subprocess.run(["apt-get", "update", "-qq"], check=False, capture_output=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=False, capture_output=True)
        FFMPEG_BIN = shutil.which("ffmpeg")
    except Exception:
        pass
if not FFMPEG_BIN:
    import imageio_ffmpeg
    FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
FFPROBE_BIN = shutil.which("ffprobe")
print(f"[FFMPEG] Binary: {FFMPEG_BIN} | ffprobe: {FFPROBE_BIN or 'N/A (fallback ffmpeg probe)'}")

# Monkey-patch Python 3.13 multiprocessing is_alive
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

# 3. Clean Logger & TQDM ra sys.stdout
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
def clean_tqdm(iterable=None, desc="", total=None):
    return tqdm(iterable, desc=desc, total=total, file=sys.stdout, mininterval=1.0, leave=True, ncols=90, ascii=True)

# 4. Secrets & CloudSyncManager (GitHub Repo + Releases)
import requests
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files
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
    HEAVY_EXTS = (
        ".pth.tar", ".pt", ".pth", ".ckpt", ".zip", ".tar.gz",
        ".bin", ".safetensors", ".onnx", ".mp4", ".mkv", ".wav", ".mp3"
    )
    MAX_GIT_BYTES = 45 * 1024 * 1024
    RELEASE_GROUPS = [
        ("gap_fill_baseline_v1/", "gap-fill-baseline-v1", "Gap-Fill Baseline V1 & Video Demo"),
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
                json={"tag_name": tag, "name": title, "body": f"Automated assets for {title}.", "draft": False, "prerelease": False},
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

    def upload_json(self, obj, subpath, tmp_dir="/tmp/gap_fill_work"):
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_p = os.path.join(tmp_dir, os.path.basename(subpath))
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        return self.upload_file(tmp_p, subpath)

    def get_asset_download_url(self, subpath):
        subpath = subpath.lstrip("/")
        tag, _, aname = self.resolve_release(subpath)
        asset = self.release_assets_by_tag.get(tag, {}).get(aname)
        if asset:
            return asset.get("browser_download_url")
        return None

CLOUD = CloudSyncManager(repo_id="Uyen211/SoccerNet-DeLTA-E2ESpot-Models", token=GITHUB_TOKEN)
""")

    # ==========================================================================
    # CELL 2: CẤU HÌNH CFG & THIẾT LẬP GPU (2x T4)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 2: CẤU HÌNH CFG & THIẾT LẬP GPU (2x T4)
# ==============================================================================
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def set_deterministic_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

set_deterministic_seed(42)
N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
DEVICE = torch.device("cuda:0" if N_GPUS > 0 else "cpu")
if N_GPUS > 0:
    gpu_names = [torch.cuda.get_device_name(i) for i in range(N_GPUS)]
    print(f"[GPU] Phat hien {N_GPUS} GPU: {gpu_names}")
else:
    print("[GPU] Khong co GPU, chay tren CPU.")

CFG = SimpleNamespace(
    HF_FEATURE_REPO="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    HF_VIDEO_REPO="SoccerNet/SoccerNet_raw_HQ",
    HF_VIDEO_REV="videos-224p",
    GH_OUTPUT_REPO="Uyen211/SoccerNet-DeLTA-E2ESpot-Models",
    GH_ROOT="final_full_50ep",
    GH_OUT_ROOT="gap_fill_baseline_v1",

    FEAT_DIR="/tmp/e2espot_features",
    WORK_TMP="/tmp/gap_fill_work",
    DEMO_DIR="/tmp/demo",

    # Đặc trưng & Kiến trúc Nhánh B C2
    FPS_E2E=25.0 / 12.0,
    FEATURE_DIM=736,
    D_MODEL=768,
    CAP_WINDOW_SEC=30,
    CAP_NUM_QUERIES=16,
    CLIP_LEN=63,
    MAX_NEW_TOKENS=64,
    BEAM_BATCH_PER_GPU=48,
    FALLBACK_CAPTION="[PLAYER] controls the ball.",

    # Tham số Gap-Fill Baseline (tốc độ đọc dôi dư an toàn 3.0 từ/s)
    SPEAK_RATE_WPS=3.0,
    PAUSE_SEC=2.14,
    WAIT_SEC=2.14,
    MIN_SPEAK_SEC=7.71,     # Mean open-play 23.13 từ / 3.0 từ/s
    SKIP_STEP_SEC=8.0,
    JACCARD_2GRAM_MAX=0.50,
    MINILM_COS_MAX=0.85,

    # Tham số Video Demo
    DEMO_GAME="england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal",
    DEMO_HALF=2,
    TTS_VOICE="en-GB-RyanNeural",
    TTS_RATE="+15%",
    ORIG_AUDIO_VOL=0.10,
)

print(
    f"[CFG] SPEAK_RATE={CFG.SPEAK_RATE_WPS} wps | PAUSE=WAIT={CFG.PAUSE_SEC}s | "
    f"MIN_SPEAK={CFG.MIN_SPEAK_SEC}s | DEMO={CFG.DEMO_GAME} (H{CFG.DEMO_HALF})"
)
""")

    # ==========================================================================
    # CELL 3: TẢI TÀI NGUYÊN TEST (.zip & .pth.tar) & FEATURES 98 TRẬN TEST
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 3: TẢI KẾT QUẢ TEST DVC, CHECKPOINT BRANCH_B_C2 & FEATURES 98 TRẬN TEST
# ==============================================================================
MAJOR_ZIP_SUBPATH = f"{CFG.GH_ROOT}/dvc_eval/Final_A__branch_b_c2__D2_results_dense_captioning_test.zip"
CKPT_SUBPATH = f"{CFG.GH_ROOT}/branch_b_c2/best.pth.tar"

major_zip_path = CLOUD.download_file(MAJOR_ZIP_SUBPATH, local_dir="/tmp/gh_downloads")
assert major_zip_path and os.path.exists(major_zip_path), f"Khong tai duoc {MAJOR_ZIP_SUBPATH}"

ckpt_path = CLOUD.download_file(CKPT_SUBPATH, local_dir="/tmp/gh_downloads")
assert ckpt_path and os.path.exists(ckpt_path), f"Khong tai duoc {CKPT_SUBPATH}"

MAJOR_EXTRACT_DIR = os.path.join(CFG.WORK_TMP, "major_dvc_test")
if os.path.exists(MAJOR_EXTRACT_DIR):
    shutil.rmtree(MAJOR_EXTRACT_DIR)
os.makedirs(MAJOR_EXTRACT_DIR, exist_ok=True)

with zipfile.ZipFile(major_zip_path, "r") as zf:
    zf.extractall(MAJOR_EXTRACT_DIR)

# Cấu trúc bên trong zip: trực tiếp 98 entry <league>/<season>/<game>/results_dense_captioning.json
MAJOR_JSON_BY_GAME = {}
for jp in sorted(glob.glob(os.path.join(MAJOR_EXTRACT_DIR, "**", "results_dense_captioning.json"), recursive=True)):
    rel_dir = os.path.relpath(os.path.dirname(jp), MAJOR_EXTRACT_DIR).replace("\\", "/").strip("/")
    MAJOR_JSON_BY_GAME[rel_dir] = jp

TEST_GAMES = sorted(MAJOR_JSON_BY_GAME.keys())
print(f"[DATA] Da giai nen {len(TEST_GAMES)} tran Test tu {os.path.basename(major_zip_path)}")
assert len(TEST_GAMES) > 0, "Danh sach TEST_GAMES rong!"

# Kiểm tra Kaggle Input hoặc chỉ tải đúng 98 trận Test từ HF
for kp in ["/kaggle/input/soccernet-caption-e2espot-features", "/kaggle/input/e2espot-features-soccernet-caption"]:
    if os.path.exists(kp) and len(os.listdir(kp)) > 0:
        CFG.FEAT_DIR = kp
        print(f"[DATA] Su dung E2E-Spot features tu Kaggle Input: {CFG.FEAT_DIR}")
        break
else:
    missing_patterns = []
    for g in TEST_GAMES:
        f1 = os.path.join(CFG.FEAT_DIR, g, "1_e2espot.npy")
        f2 = os.path.join(CFG.FEAT_DIR, g, "2_e2espot.npy")
        if not (os.path.exists(f1) and os.path.exists(f2)):
            missing_patterns.append(f"{g}/*_e2espot.npy")
    if missing_patterns:
        print(f"[DATA] Dang tai E2E-Spot features cho {len(missing_patterns)} tran Test con thieu tu HF...")
        snapshot_download(
            repo_id=CFG.HF_FEATURE_REPO,
            repo_type="dataset",
            allow_patterns=missing_patterns,
            local_dir=CFG.FEAT_DIR,
            token=HF_TOKEN,
            max_workers=8,
        )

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
    return 0

def format_gametime(half_idx, t_sec):
    t_int = max(0, int(round(float(t_sec))))
    mm, ss = divmod(t_int, 60)
    return f"{int(half_idx) + 1} - {mm:02d}:{ss:02d}"

complete_feats = sum(
    1 for g in TEST_GAMES
    if os.path.exists(os.path.join(CFG.FEAT_DIR, g, "1_e2espot.npy"))
    and os.path.exists(os.path.join(CFG.FEAT_DIR, g, "2_e2espot.npy"))
)
print(f"[DATA] Features san sang: {complete_feats}/{len(TEST_GAMES)} tran Test.")
""")

    # ==========================================================================
    # CELL 4: LRUFEATUREMMAPPOOL, STAGE2CAPTIONGPT2 & BỘ LỌC TRÙNG LẶP
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 4: LRUFEATUREMMAPPOOL, STAGE2CAPTIONGPT2 (BRANCH_B_C2) & BỘ LỌC TRÙNG
# ==============================================================================
import tiktoken
from transformers import GPT2LMHeadModel
from sentence_transformers import SentenceTransformer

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

FEAT_POOL = LRUFeatureMmapPool(CFG.FEAT_DIR, feature_dim=CFG.FEATURE_DIM, max_open=1024)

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

class Stage2CaptionGPT2(nn.Module):
    def __init__(self, window_sec=30.0, num_queries=16, label_smoothing=0.0):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.adapter = VisualAdapterV2(CFG.FEATURE_DIM, CFG.D_MODEL, dropout=0.1)
        self.qformer = QFormerVideoPooling(CFG.D_MODEL, 8, 4, 0.1, num_queries, window_sec)
        self.proj = nn.Linear(CFG.D_MODEL, CFG.D_MODEL)
        self.gpt2 = GPT2LMHeadModel.from_pretrained("gpt2")

    @torch.inference_mode()
    def encode_visual_prefix(self, vfeats):
        return self.proj(self.qformer(self.adapter(vfeats)))

    @torch.inference_mode()
    def generate_filler_candidates(self, vfeats, prompt_ids_tensor, num_beams=2, num_return=2, max_new_tokens=64):
        z_vis = self.encode_visual_prefix(vfeats)
        bs = z_vis.size(0)
        p_emb = self.gpt2.transformer.wte(prompt_ids_tensor).expand(bs, -1, -1)
        combined = torch.cat([z_vis, p_emb], dim=1)
        attn_mask = torch.ones((bs, combined.size(1)), dtype=torch.long, device=z_vis.device)
        return self.gpt2.generate(
            inputs_embeds=combined,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            num_return_sequences=num_return,
            repetition_penalty=1.2,
            early_stopping=True,
            use_cache=True,
            eos_token_id=EOT_TOKEN_ID,
            pad_token_id=EOT_TOKEN_ID,
        )

def decode_gpt_ids(ids_row):
    toks = []
    for t in ids_row.tolist():
        if t == EOT_TOKEN_ID:
            break
        if 0 <= t < GPT2_ENC.n_vocab:
            toks.append(t)
    return GPT2_ENC.decode(toks).strip()

# Nạp checkpoint branch_b_c2 (weights_only=False cho PyTorch 2.6+)
print(f"[MODEL] Dang nap checkpoint {os.path.basename(ckpt_path)}...")
_raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
_sd = _raw_ckpt["state_dict"] if isinstance(_raw_ckpt, dict) and "state_dict" in _raw_ckpt else _raw_ckpt
NET_B0 = Stage2CaptionGPT2(window_sec=CFG.CAP_WINDOW_SEC, num_queries=CFG.CAP_NUM_QUERIES, label_smoothing=0.0)
NET_B0.load_state_dict(_sd)
NET_B0.eval()
del _raw_ckpt, _sd

# Bộ lọc trùng lặp nhẹ (Jaccard 2-gram + all-MiniLM-L6-v2 trên GPU/CPU với cache riêng)
def encode_minilm_cached(texts, st_model, cache_dict):
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    missing = [t for t in dict.fromkeys(texts) if t not in cache_dict]
    if missing:
        vecs = st_model.encode(missing, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
        for t, v in zip(missing, vecs):
            cache_dict[t] = v
    return np.stack([cache_dict[t] for t in texts], axis=0)

def jaccard_2gram(s1, s2):
    w1 = [w.strip(".,!?;:\"'()[]") for w in s1.lower().split() if w.strip(".,!?;:\"'()[]")]
    w2 = [w.strip(".,!?;:\"'()[]") for w in s2.lower().split() if w.strip(".,!?;:\"'()[]")]
    b1 = set(zip(w1, w1[1:])) if len(w1) >= 2 else set(w1)
    b2 = set(zip(w2, w2[1:])) if len(w2) >= 2 else set(w2)
    if not b1 or not b2:
        return 0.0
    return len(b1 & b2) / float(len(b1 | b2))

def passes_quality_and_dedup(cand, max_words, ref_texts, ref_embeds, st_model, cache_dict):
    cand_clean = " ".join(cand.strip().split())
    if not cand_clean:
        return False, 0
    words = cand_clean.split()
    n_words = len(words)
    if n_words < 5 or n_words > max_words:
        return False, n_words
    if not cand_clean.endswith((".", "!", "?")):
        return False, n_words
    for rt in ref_texts:
        if jaccard_2gram(cand_clean, rt) >= CFG.JACCARD_2GRAM_MAX:
            return False, n_words
    if len(ref_texts) > 0:
        c_emb = encode_minilm_cached([cand_clean], st_model, cache_dict)[0]
        sims = np.dot(ref_embeds, c_emb)
        if float(np.max(sims)) >= CFG.MINILM_COS_MAX:
            return False, n_words
    return True, n_words

OPEN_PLAY_PROMPT_IDS = GPT2_ENC.encode("[open-play]:", allowed_special={"<|endoftext|>"})
print("[MODEL] Da nap thanh cong Stage2CaptionGPT2 (branch_b_c2)!")
""")

    # ==========================================================================
    # CELL 5: BỘ ĐIỀU PHỐI FILL_HALF_GAPS (PADDING 2 PHÍA + VÒNG LẶP CUỐN CHIẾU)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 5: BỘ ĐIỀU PHỐI FILL_HALF_GAPS (PADDING 2 PHÍA + VÒNG LẶP CUỐN CHIẾU)
# ==============================================================================
def estimate_speech_duration(text, wps=CFG.SPEAK_RATE_WPS):
    n_words = max(1, len(str(text).strip().split()))
    return float(n_words) / float(wps)

def compute_gap_metrics(events_sorted, t_half):
    '''Tính thống kê khoảng lặng giữa các câu liên tiếp trong 1 hiệp.'''
    if t_half <= 0:
        return []
    if not events_sorted:
        return [float(t_half)]
    gaps = []
    gaps.append(max(0.0, events_sorted[0]["t_start"]))
    for i in range(len(events_sorted) - 1):
        gaps.append(max(0.0, events_sorted[i + 1]["t_start"] - events_sorted[i]["t_end"]))
    gaps.append(max(0.0, t_half - events_sorted[-1]["t_end"]))
    return gaps

def prepare_game_gap_states(game, by_half_anns):
    '''Chuẩn bị danh sách toàn bộ khoảng trống cần điền của 1 trận.'''
    major_by_half = {0: [], 1: []}
    t_half_by_half = {}
    gap_states = []

    for h_idx in [0, 1]:
        n_f = FEAT_POOL.get_half_len(game, h_idx)
        t_half = float(n_f) / float(CFG.FPS_E2E) if n_f > 0 else 0.0
        t_half_by_half[h_idx] = t_half

        major_items = []
        for ann in by_half_anns.get(h_idx, []):
            t_st = parse_ann_timestamp_sec(ann)
            cmt = str(ann.get("comment") or CFG.FALLBACK_CAPTION).strip()
            dur = estimate_speech_duration(cmt, CFG.SPEAK_RATE_WPS)
            major_items.append({
                "gameTime": str(ann.get("gameTime") or format_gametime(h_idx, t_st)),
                "label": str(ann.get("label", "")),
                "position": str(ann.get("position") or int(round(t_st * 1000))),
                "half": str(ann.get("half") or (h_idx + 1)),
                "confidence": str(ann.get("confidence", "1.0000")),
                "comment": cmt,
                "is_filler": False,
                "t_start": round(float(t_st), 3),
                "t_end": round(float(t_st + dur), 3),
            })
        major_items.sort(key=lambda x: x["t_start"])
        major_by_half[h_idx] = major_items
        if t_half <= 0.0:
            continue

        gap_windows = []
        if not major_items:
            gap_windows.append((None, None))
        else:
            gap_windows.append((None, major_items[0]))
            for i in range(len(major_items) - 1):
                gap_windows.append((major_items[i], major_items[i + 1]))
            gap_windows.append((major_items[-1], None))

        for gw_idx, (prev_ev, next_ev) in enumerate(gap_windows):
            t_cur = CFG.PAUSE_SEC if prev_ev is None else (prev_ev["t_end"] + CFG.WAIT_SEC)
            bound_end = (t_half - CFG.PAUSE_SEC) if next_ev is None else (next_ev["t_start"] - CFG.PAUSE_SEC)
            if (bound_end - t_cur) < CFG.MIN_SPEAK_SEC:
                continue
            recent = []
            if prev_ev is not None:
                if gw_idx >= 2 and major_items[gw_idx - 2] is not None:
                    recent.append(major_items[gw_idx - 2]["comment"])
                recent.append(prev_ev["comment"])
            gap_states.append({
                "game": game,
                "half_idx": h_idx,
                "t_cur": t_cur,
                "bound_end": bound_end,
                "recent_before": recent[-2:],
                "next_comment": next_ev["comment"] if next_ev is not None else None,
            })

    return major_by_half, t_half_by_half, gap_states

def finalize_game_outputs(major_by_half, fillers_by_half, t_half_by_half):
    merged_all, gaps_before, gaps_after, filler_words = [], [], [], []
    for h_idx in [0, 1]:
        maj = major_by_half[h_idx]
        fil = fillers_by_half[h_idx]
        m_h = sorted(maj + fil, key=lambda x: (int(x["half"]), int(x["position"])))
        merged_all.extend(m_h)
        t_h = t_half_by_half[h_idx]
        gaps_before.extend(compute_gap_metrics(maj, t_h))
        gaps_after.extend(compute_gap_metrics(m_h, t_h))
        filler_words.extend(len(x["comment"].split()) for x in fil)

    merged_all.sort(key=lambda x: (int(x["half"]), int(x["position"])))
    n_maj = len(major_by_half[0]) + len(major_by_half[1])
    n_fil = len(fillers_by_half[0]) + len(fillers_by_half[1])
    return merged_all, n_maj, n_fil, gaps_before, gaps_after, filler_words
""")

    # ==========================================================================
    # CELL 6: CHẠY TOÀN BỘ 98 TRẬN TEST (SONG SONG 2x T4) & ĐỒNG BỘ GITHUB
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 6: CHẠY GAP-FILL CHO 98 TRẬN TEST (SONG SONG 2x T4) & UPLOAD GITHUB
# ==============================================================================
FILLED_OUT_DIR = os.path.join(CFG.WORK_TMP, "filled_test")
if os.path.exists(FILLED_OUT_DIR):
    shutil.rmtree(FILLED_OUT_DIR)
os.makedirs(FILLED_OUT_DIR, exist_ok=True)

n_workers = min(2, N_GPUS) if N_GPUS >= 2 else 1
net_workers = [NET_B0]
if n_workers > 1:
    net_workers.append(copy.deepcopy(NET_B0))

shards = [TEST_GAMES[i::n_workers] for i in range(n_workers)]
PBAR_LOCK = threading.Lock()
GAME_PBAR = clean_tqdm(desc=f"Gap-Fill ({n_workers}x GPU)", total=len(TEST_GAMES))

def _process_game_shard(dev_idx, games_sub, w_net):
    dev = torch.device(f"cuda:{dev_idx}" if N_GPUS > 0 else "cpu")
    w_net = w_net.to(dev).eval()
    st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(dev))
    cache_dict = {}
    prompt_tensor = torch.tensor(OPEN_PLAY_PROMPT_IDS, dtype=torch.long, device=dev).unsqueeze(0)

    local_stats = {
        "n_games": 0, "n_major": 0, "n_fillers": 0,
        "gaps_before": [], "gaps_after": [], "filler_words": [],
    }

    game_ctx = {}
    active_pool = []
    all_major_txts = []

    for g in games_sub:
        with open(MAJOR_JSON_BY_GAME[g], "r", encoding="utf-8") as f:
            preds = json.load(f).get("predictions", [])
        by_half = {0: [], 1: []}
        for ann in preds:
            by_half[parse_ann_half_idx(ann)].append(ann)
        maj_h, th_h, g_states = prepare_game_gap_states(g, by_half)
        game_ctx[g] = {"maj": maj_h, "th": th_h, "fil": {0: [], 1: []}}
        all_major_txts.extend(m["comment"] for h in (0, 1) for m in maj_h[h])
        if g_states:
            active_pool.extend(g_states)
        else:
            # Trận không có khoảng trống nào cần điền -> xuất ngay
            all_merged, n_maj, n_fil, gb, ga, fw = finalize_game_outputs(maj_h, game_ctx[g]["fil"], th_h)
            out_dir_g = os.path.join(FILLED_OUT_DIR, g.replace("\\", "/").strip("/"))
            os.makedirs(out_dir_g, exist_ok=True)
            with open(os.path.join(out_dir_g, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                json.dump({"UrlLocal": g, "predictions": all_merged}, f, indent=2, ensure_ascii=False)
            local_stats["gaps_before"].extend(gb)
            local_stats["gaps_after"].extend(ga)
            local_stats["n_major"] += n_maj
            local_stats["n_fillers"] += n_fil
            local_stats["filler_words"].extend(fw)
            local_stats["n_games"] += 1
            del game_ctx[g]
            with PBAR_LOCK:
                GAME_PBAR.update(1)

    if all_major_txts:
        encode_minilm_cached(all_major_txts, st_model, cache_dict)

    bs_gen = int(CFG.BEAM_BATCH_PER_GPU)
    wave_idx = 0
    while active_pool:
        wave_idx += 1
        tw0 = time.perf_counter()
        all_cands = []
        for s_off in range(0, len(active_pool), bs_gen):
            chunk = active_pool[s_off : s_off + bs_gen]
            slices = [
                FEAT_POOL.get_symmetric_slice(st["game"], st["half_idx"], time_to_frame_idx(st["t_cur"]), CFG.CLIP_LEN)
                for st in chunk
            ]
            vf = torch.from_numpy(np.stack(slices, axis=0)).to(dev)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
                    gen_ids = w_net.generate_filler_candidates(
                        vf, prompt_tensor, num_beams=2, num_return=2, max_new_tokens=CFG.MAX_NEW_TOKENS
                    )
            gen_cpu = gen_ids.cpu()
            for row_i in range(0, gen_cpu.size(0), 2):
                all_cands.append([decode_gpt_ids(gen_cpu[row_i]), decode_gpt_ids(gen_cpu[row_i + 1])])

        flat_cand_txts = [
            " ".join(c.strip().split())
            for pair in all_cands for c in pair
            if c and c.strip()
        ]
        if flat_cand_txts:
            encode_minilm_cached(flat_cand_txts, st_model, cache_dict)

        next_pool = []
        still_active_games = set()
        for st, pair in zip(active_pool, all_cands):
            g = st["game"]
            t_cur = st["t_cur"]
            max_words = int(math.floor((st["bound_end"] - t_cur) * CFG.SPEAK_RATE_WPS))
            ref_texts = list(st["recent_before"])
            if st["next_comment"] is not None:
                ref_texts.append(st["next_comment"])
            ref_embeds = encode_minilm_cached(ref_texts, st_model, cache_dict)

            chosen = None
            chosen_words = 0
            for cand in pair:
                ok, nw = passes_quality_and_dedup(cand, max_words, ref_texts, ref_embeds, st_model, cache_dict)
                if ok:
                    chosen = " ".join(cand.strip().split())
                    chosen_words = nw
                    break

            if chosen is not None:
                dur = float(chosen_words) / float(CFG.SPEAK_RATE_WPS)
                h_idx = st["half_idx"]
                game_ctx[g]["fil"][h_idx].append({
                    "gameTime": format_gametime(h_idx, t_cur),
                    "label": "",
                    "position": str(int(round(t_cur * 1000))),
                    "half": str(h_idx + 1),
                    "confidence": "0.0000",
                    "comment": chosen,
                    "is_filler": True,
                    "t_start": round(float(t_cur), 3),
                    "t_end": round(float(t_cur + dur), 3),
                })
                st["recent_before"] = (st["recent_before"] + [chosen])[-2:]
                st["t_cur"] = t_cur + dur + CFG.WAIT_SEC
            else:
                st["t_cur"] = t_cur + CFG.SKIP_STEP_SEC

            if (st["bound_end"] - st["t_cur"]) >= CFG.MIN_SPEAK_SEC and int(math.floor((st["bound_end"] - st["t_cur"]) * CFG.SPEAK_RATE_WPS)) >= 5:
                next_pool.append(st)
                still_active_games.add(g)

        finished_games = [g for g in list(game_ctx.keys()) if g not in still_active_games]
        for g in finished_games:
            ctx = game_ctx.pop(g)
            all_merged, n_maj, n_fil, gb, ga, fw = finalize_game_outputs(ctx["maj"], ctx["fil"], ctx["th"])
            out_dir_g = os.path.join(FILLED_OUT_DIR, g.replace("\\", "/").strip("/"))
            os.makedirs(out_dir_g, exist_ok=True)
            with open(os.path.join(out_dir_g, "results_dense_captioning.json"), "w", encoding="utf-8") as f:
                json.dump({"UrlLocal": g, "predictions": all_merged}, f, indent=2, ensure_ascii=False)
            local_stats["gaps_before"].extend(gb)
            local_stats["gaps_after"].extend(ga)
            local_stats["n_major"] += n_maj
            local_stats["n_fillers"] += n_fil
            local_stats["filler_words"].extend(fw)
            local_stats["n_games"] += 1
            with PBAR_LOCK:
                GAME_PBAR.update(1)

        if dev_idx == 0:
            print(f"[GPU:{dev_idx}] Wave {wave_idx}: {len(active_pool)} gaps -> {len(next_pool)} tiep tuc | {time.perf_counter()-tw0:.1f}s")
        active_pool = next_pool

    del st_model
    return local_stats

t0_all = time.perf_counter()
with ThreadPoolExecutor(max_workers=n_workers) as ex:
    futs = [ex.submit(_process_game_shard, idx, shards[idx], net_workers[idx]) for idx in range(n_workers)]
    shard_results = [ft.result() for ft in futs]
GAME_PBAR.close()
elapsed_all = time.perf_counter() - t0_all

# Giải phóng bản sao mô hình trên GPU phụ
if len(net_workers) > 1:
    del net_workers[1]
free_gpu()

# Tổng hợp thống kê trước vs sau
total_major = sum(r["n_major"] for r in shard_results)
total_fillers = sum(r["n_fillers"] for r in shard_results)
all_gb = np.array([v for r in shard_results for v in r["gaps_before"]], dtype=np.float32)
all_ga = np.array([v for r in shard_results for v in r["gaps_after"]], dtype=np.float32)
all_fw = np.array([v for r in shard_results for v in r["filler_words"]], dtype=np.float32)

def _safe_arr_stat(arr, fn, default=0.0):
    return round(float(fn(arr)), 2) if len(arr) > 0 else float(default)

summary_report = {
    "config": {
        "speak_rate_wps": CFG.SPEAK_RATE_WPS,
        "pause_sec": CFG.PAUSE_SEC,
        "wait_sec": CFG.WAIT_SEC,
        "min_speak_sec": CFG.MIN_SPEAK_SEC,
        "skip_step_sec": CFG.SKIP_STEP_SEC,
        "jaccard_2gram_max": CFG.JACCARD_2GRAM_MAX,
        "minilm_cos_max": CFG.MINILM_COS_MAX,
    },
    "n_games": len(TEST_GAMES),
    "runtime_sec": round(elapsed_all, 2),
    "captions_before_major": int(total_major),
    "captions_added_filler": int(total_fillers),
    "captions_after_total": int(total_major + total_fillers),
    "avg_captions_per_game_before": round(total_major / max(1, len(TEST_GAMES)), 2),
    "avg_captions_per_game_after": round((total_major + total_fillers) / max(1, len(TEST_GAMES)), 2),
    "filler_words_mean": _safe_arr_stat(all_fw, np.mean),
    "gap_sec_before": {
        "mean": _safe_arr_stat(all_gb, np.mean),
        "median": _safe_arr_stat(all_gb, np.median),
        "p95": _safe_arr_stat(all_gb, lambda a: np.percentile(a, 95)),
        "max": _safe_arr_stat(all_gb, np.max),
        "pct_gt_30s": _safe_arr_stat(all_gb, lambda a: np.mean(a > 30.0) * 100.0),
    },
    "gap_sec_after": {
        "mean": _safe_arr_stat(all_ga, np.mean),
        "median": _safe_arr_stat(all_ga, np.median),
        "p95": _safe_arr_stat(all_ga, lambda a: np.percentile(a, 95)),
        "max": _safe_arr_stat(all_ga, np.max),
        "pct_gt_30s": _safe_arr_stat(all_ga, lambda a: np.mean(a > 30.0) * 100.0),
    },
}

print(f"\n[GAP-FILL HOAN TAT] Thoi gian: {elapsed_all:.1f}s | {len(TEST_GAMES)} tran Test")
print(f"  * Truoc (Major only): {total_major} cau ({summary_report['avg_captions_per_game_before']}/tran) | Gap mean={summary_report['gap_sec_before']['mean']}s | >30s={summary_report['gap_sec_before']['pct_gt_30s']}%")
print(f"  * Bo sung (Filler)  : +{total_fillers} cau (mean {summary_report['filler_words_mean']} tu/cau)")
print(f"  * Sau (Merged)      : {total_major + total_fillers} cau ({summary_report['avg_captions_per_game_after']}/tran) | Gap mean={summary_report['gap_sec_after']['mean']}s | >30s={summary_report['gap_sec_after']['pct_gt_30s']}%")

# Đóng gói ZIP 98 trận & Upload lên GitHub
filled_zip_path = os.path.join(CFG.WORK_TMP, "results_dense_captioning_filled_test.zip")
with zipfile.ZipFile(filled_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for dp, _, fns in os.walk(FILLED_OUT_DIR):
        for fn in fns:
            if fn == "results_dense_captioning.json":
                fp = os.path.join(dp, fn)
                zf.write(fp, os.path.relpath(fp, FILLED_OUT_DIR))

CLOUD.upload_json(summary_report, f"{CFG.GH_OUT_ROOT}/gap_fill_summary.json", tmp_dir=CFG.WORK_TMP)
ok_zip = CLOUD.upload_file(filled_zip_path, f"{CFG.GH_OUT_ROOT}/results_dense_captioning_filled_test.zip")
print(f"[GITHUB SYNC] summary JSON & filled ZIP ({os.path.getsize(filled_zip_path)/(1024**2):.2f} MB) upload={ok_zip}")
""")

    # ==========================================================================
    # CELL 7: TẠO VIDEO DEMO .MP4 TỪ .MKV GỐC (ÂM THANH TTS + PHỤ ĐỀ PHÂN BIỆT)
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 7: TẠO VIDEO DEMO .MP4 TỪ .MKV GỐC (ÂM THANH TTS + PHỤ ĐỀ PHÂN BIỆT)
# ==============================================================================
import edge_tts
import soundfile as sf

# 1. Tải 1 file .mkv gốc từ HF SoccerNet/SoccerNet_raw_HQ (branch videos-224p)
candidate_games = [CFG.DEMO_GAME] + [g for g in TEST_GAMES if g != CFG.DEMO_GAME]
demo_game_used = None
demo_mkv_path = None

for g_cand in candidate_games[:15]:
    hf_rel = f"{g_cand}/{CFG.DEMO_HALF}_224p.mkv"
    try:
        dl_p = hf_hub_download(
            repo_id=CFG.HF_VIDEO_REPO,
            filename=hf_rel,
            repo_type="dataset",
            revision=CFG.HF_VIDEO_REV,
            local_dir=CFG.DEMO_DIR,
            token=HF_TOKEN,
        )
        if dl_p and os.path.exists(dl_p):
            demo_game_used = g_cand
            demo_mkv_path = dl_p
            break
    except Exception:
        continue

assert demo_mkv_path and os.path.exists(demo_mkv_path), "Khong tai duoc file .mkv demo nao tu SoccerNet_raw_HQ!"
print(f"[DEMO VIDEO] Da tai .mkv goc: {demo_mkv_path} ({os.path.getsize(demo_mkv_path)/(1024**2):.2f} MB)")

# Kiểm tra thông tin video & xem .mkv có audio stream không
def probe_media(path):
    cmd = [FFMPEG_BIN, "-i", path]
    res = subprocess.run(cmd, text=True, capture_output=True)
    stderr = res.stderr
    has_audio = "Audio:" in stderr
    dur_sec = 0.0
    for line in stderr.splitlines():
        if "Duration:" in line:
            try:
                t_str = line.split("Duration:")[1].split(",")[0].strip()
                hh, mm, ss = t_str.split(":")
                dur_sec = int(hh) * 3600 + int(mm) * 60 + float(ss)
            except Exception:
                pass
            break
    return dur_sec, has_audio

video_dur_sec, has_orig_audio = probe_media(demo_mkv_path)
if video_dur_sec <= 0:
    video_dur_sec = FEAT_POOL.get_half_len(demo_game_used, CFG.DEMO_HALF - 1) / CFG.FPS_E2E
print(f"[DEMO VIDEO] Thoi luong={video_dur_sec:.2f}s | Co audio goc={has_orig_audio}")

# 2. Đọc danh sách câu bình luận (major + filler) của hiệp demo
demo_json_path = os.path.join(FILLED_OUT_DIR, demo_game_used, "results_dense_captioning.json")
with open(demo_json_path, "r", encoding="utf-8") as f:
    demo_preds = json.load(f).get("predictions", [])

half_items = [copy.deepcopy(x) for x in demo_preds if int(x.get("half", 1)) == int(CFG.DEMO_HALF)]
half_items.sort(key=lambda x: float(x["t_start"]))
print(f"[DEMO CAP] Hiep {CFG.DEMO_HALF}: {len(half_items)} cau (Major={sum(not x['is_filler'] for x in half_items)} | Bo sung={sum(x['is_filler'] for x in half_items)})")

# 3. Sinh audio TTS thuần text qua edge-tts (chạy trong thread riêng để an toàn với Jupyter event loop)
TTS_TMP_DIR = os.path.join(CFG.DEMO_DIR, "tts_clips")
if os.path.exists(TTS_TMP_DIR):
    shutil.rmtree(TTS_TMP_DIR)
os.makedirs(TTS_TMP_DIR, exist_ok=True)

TARGET_SR = 24000

async def _synth_one(idx, text, mp3_p):
    comm = edge_tts.Communicate(text, voice=CFG.TTS_VOICE, rate=CFG.TTS_RATE)
    await comm.save(mp3_p)

async def _synth_all(items):
    sem = asyncio.Semaphore(6)
    pbar = clean_tqdm(desc="TTS edge-tts", total=len(items))
    async def _worker(idx, txt, mp3_p):
        async with sem:
            try:
                for _att in range(3):
                    try:
                        await _synth_one(idx, txt, mp3_p)
                        return
                    except Exception:
                        await asyncio.sleep(1.0)
            finally:
                pbar.update(1)
    tasks = []
    for idx, it in enumerate(items):
        mp3_p = os.path.join(TTS_TMP_DIR, f"clip_{idx:04d}.mp3")
        tasks.append(_worker(idx, it["comment"], mp3_p))
    await asyncio.gather(*tasks)
    pbar.close()

def run_async_safe(coro):
    with ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()

print("[DEMO TTS] Dang tong hop giong doc edge-tts (chi doc noi dung thuan)...")
run_async_safe(_synth_all(half_items))

# Chuyển từng mp3 -> wav 24kHz mono & đo độ dài thật
for idx, it in enumerate(clean_tqdm(half_items, desc="MP3->WAV", total=len(half_items))):
    mp3_p = os.path.join(TTS_TMP_DIR, f"clip_{idx:04d}.mp3")
    wav_p = os.path.join(TTS_TMP_DIR, f"clip_{idx:04d}.wav")
    if os.path.exists(mp3_p) and os.path.getsize(mp3_p) > 0:
        subprocess.run([FFMPEG_BIN, "-y", "-i", mp3_p, "-ar", str(TARGET_SR), "-ac", "1", wav_p], check=True, capture_output=True)
        audio_arr, sr = sf.read(wav_p, dtype="float32")
        it["wav_path"] = wav_p
        it["real_dur"] = float(len(audio_arr)) / float(sr)
    else:
        it["wav_path"] = None
        it["real_dur"] = 0.0

# 4. Chống đè tuyệt đối (không làm lệch mốc của câu sự kiện chính)
final_demo_clips = []
for idx, it in enumerate(half_items):
    if not it["wav_path"] or it["real_dur"] <= 0.0:
        continue
    nxt_start = half_items[idx + 1]["t_start"] if (idx + 1 < len(half_items)) else video_dur_sec
    max_allowed = max(0.2, nxt_start - it["t_start"] - 0.8)

    if it["real_dur"] > max_allowed:
        need_speed = it["real_dur"] / max_allowed
        if it["is_filler"]:
            if need_speed <= 1.25:
                fast_wav = it["wav_path"].replace(".wav", "_fast.wav")
                subprocess.run([FFMPEG_BIN, "-y", "-i", it["wav_path"], "-filter:a", f"atempo={need_speed:.4f}", fast_wav], check=True, capture_output=True)
                arr_f, sr_f = sf.read(fast_wav, dtype="float32")
                it["wav_path"] = fast_wav
                it["real_dur"] = float(len(arr_f)) / float(sr_f)
                final_demo_clips.append(it)
            else:
                continue  # Bỏ filler nếu bị tràn quá 1.25x để không đè câu kế tiếp
        else:
            # Câu sự kiện chính: giữ nguyên mốc bắt đầu; tăng tốc tối đa 1.45x nếu quá sát câu sau
            if need_speed > 1.0:
                use_speed = min(1.45, need_speed)
                fast_wav = it["wav_path"].replace(".wav", "_fast.wav")
                subprocess.run([FFMPEG_BIN, "-y", "-i", it["wav_path"], "-filter:a", f"atempo={use_speed:.4f}", fast_wav], check=True, capture_output=True)
                arr_f, sr_f = sf.read(fast_wav, dtype="float32")
                it["wav_path"] = fast_wav
                it["real_dur"] = float(len(arr_f)) / float(sr_f)
            it["hard_cap_end"] = max(it["t_start"] + 0.2, nxt_start - 0.15)
            final_demo_clips.append(it)
    else:
        final_demo_clips.append(it)

print(f"[DEMO SYNC] Giu lai {len(final_demo_clips)}/{len(half_items)} clips hop le (0% de tieng).")

# 5. Ghép toàn bộ track âm thanh trong Python thành 1 file commentary_track.wav duy nhất
total_samples = int(math.ceil(video_dur_sec * TARGET_SR)) + TARGET_SR
track_buf = np.zeros(total_samples, dtype=np.float32)

for it in final_demo_clips:
    arr, _ = sf.read(it["wav_path"], dtype="float32")
    if "hard_cap_end" in it:
        max_len = max(1, int(round((it["hard_cap_end"] - it["t_start"]) * TARGET_SR)))
        if len(arr) > max_len:
            arr = arr[:max_len].copy()
            fade_n = min(int(0.05 * TARGET_SR), len(arr))
            if fade_n > 0:
                arr[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            it["real_dur"] = float(len(arr)) / float(TARGET_SR)
    st_samp = max(0, int(round(it["t_start"] * TARGET_SR)))
    en_samp = min(total_samples, st_samp + len(arr))
    if en_samp > st_samp:
        track_buf[st_samp:en_samp] += arr[: (en_samp - st_samp)]

peak = float(np.max(np.abs(track_buf))) if len(track_buf) > 0 else 1.0
if peak > 0.98:
    track_buf = track_buf * (0.98 / peak)

commentary_wav_path = os.path.join(CFG.DEMO_DIR, "commentary_track.wav")
sf.write(commentary_wav_path, track_buf, TARGET_SR)

# 6. Xuất phụ đề .ass (phân màu Event vàng đậm vs Bổ sung xanh ngọc) & .srt
def fmt_srt_time(sec):
    ms = max(0, int(round(sec * 1000)))
    hh, rem = divmod(ms, 3600000)
    mm, rem = divmod(rem, 60000)
    ss, mmm = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{mmm:03d}"

def fmt_ass_time(sec):
    cs = max(0, int(round(sec * 100)))
    hh, rem = divmod(cs, 360000)
    mm, rem = divmod(rem, 6000)
    ss, cc = divmod(rem, 100)
    return f"{hh:d}:{mm:02d}:{ss:02d}.{cc:02d}"

srt_path = os.path.join(CFG.DEMO_DIR, "demo_filled.srt")
ass_path = os.path.join(CFG.DEMO_DIR, "demo_filled.ass")

ass_header = "\n".join([
    "[Script Info]",
    "Title: SoccerCommentator Gap-Fill Demo",
    "ScriptType: v4.00+",
    "PlayResX: 1280",
    "PlayResY: 720",
    "WrapStyle: 0",
    "",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: EventStyle,DejaVu Sans,30,&H0000D7FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,1,2,40,40,36,1",
    "Style: FillerStyle,DejaVu Sans,28,&H00FFFF00,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2.0,1,2,40,40,36,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    "",
])

with open(srt_path, "w", encoding="utf-8") as f_srt, open(ass_path, "w", encoding="utf-8") as f_ass:
    f_ass.write(ass_header)
    for idx, it in enumerate(final_demo_clips):
        t0 = it["t_start"]
        nxt_t0 = final_demo_clips[idx + 1]["t_start"] if (idx + 1 < len(final_demo_clips)) else video_dur_sec
        t1 = min(video_dur_sec, max(t0 + 0.3, nxt_t0 - 0.05), t0 + max(1.2, it["real_dur"]))
        if it["is_filler"]:
            tag_str = "[BO SUNG]"
            style_name = "FillerStyle"
        else:
            lbl = it["label"].strip().upper() if it["label"].strip() else "OPEN-PLAY"
            tag_str = f"[EVENT - {lbl}]"
            style_name = "EventStyle"
        line_txt = f"{tag_str} {it['comment']}"
        f_srt.write(f"{idx + 1}\n{fmt_srt_time(t0)} --> {fmt_srt_time(t1)}\n{line_txt}\n\n")
        safe_ass = line_txt.replace("\n", " ").replace("{", "(").replace("}", ")")
        f_ass.write(f"Dialogue: 0,{fmt_ass_time(t0)},{fmt_ass_time(t1)},{style_name},,0,0,0,,{safe_ass}\n")

# 7. Render 1 lệnh ffmpeg duy nhất: .mkv + commentary_track.wav + .ass -> demo_match_filled.mp4
demo_mp4_path = os.path.join(CFG.DEMO_DIR, "demo_match_filled.mp4")
ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")

if has_orig_audio and CFG.ORIG_AUDIO_VOL > 0.0:
    filter_complex = (
        f"[0:v]scale=854:480:flags=bilinear,ass='{ass_escaped}'[vout];"
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={CFG.ORIG_AUDIO_VOL}[bg];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[fg][sc];"
        f"[bg][sc]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=300[bg_duck];"
        f"[bg_duck][fg]amix=inputs=2:duration=first:normalize=0[aout]"
    )
else:
    filter_complex = (
        f"[0:v]scale=854:480:flags=bilinear,ass='{ass_escaped}'[vout];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo[aout]"
    )

ffmpeg_cmd = [
    FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "warning",
    "-i", demo_mkv_path,
    "-i", commentary_wav_path,
    "-filter_complex", filter_complex,
    "-map", "[vout]",
    "-map", "[aout]",
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-threads", "0",
    "-c:a", "aac", "-b:a", "192k",
    "-shortest",
    demo_mp4_path,
]
print("[DEMO RENDER] Dang chay ffmpeg ghep am thanh + phu de (.mkv -> .mp4)...")
subprocess.run(ffmpeg_cmd, check=True)
print(f"[DEMO RENDER OK] {demo_mp4_path} ({os.path.getsize(demo_mp4_path)/(1024**2):.2f} MB)")
""")

    # ==========================================================================
    # CELL 8: UPLOAD VIDEO DEMO LÊN GITHUB, IN LINK TẢI & KIỂM CHỨNG ZERO-DISK
    # ==========================================================================
    add_code(r"""# ==============================================================================
# Cell 8: UPLOAD DEMO LÊN GITHUB, IN LINK TẢI & KIỂM CHỨNG ZERO-DISK
# ==============================================================================
ok_srt = CLOUD.upload_file(srt_path, f"{CFG.GH_OUT_ROOT}/demo/demo_filled.srt")
ok_ass = CLOUD.upload_file(ass_path, f"{CFG.GH_OUT_ROOT}/demo/demo_filled.ass")
ok_mp4 = CLOUD.upload_file(demo_mp4_path, f"{CFG.GH_OUT_ROOT}/demo/demo_match_filled.mp4")

zip_url = CLOUD.get_asset_download_url(f"{CFG.GH_OUT_ROOT}/results_dense_captioning_filled_test.zip")
mp4_url = CLOUD.get_asset_download_url(f"{CFG.GH_OUT_ROOT}/demo/demo_match_filled.mp4")

print(f"[GITHUB UPLOAD] srt={ok_srt} | ass={ok_ass} | mp4={ok_mp4}")
print(f"  -> Filled Test ZIP URL : {zip_url}")
print(f"  -> Demo Video MP4 URL  : {mp4_url}")

# Dọn dẹp thư mục tạm trong /tmp/ để giải phóng đĩa
for tmp_clean in [TTS_TMP_DIR, MAJOR_EXTRACT_DIR]:
    if os.path.exists(tmp_clean):
        shutil.rmtree(tmp_clean, ignore_errors=True)

if os.path.exists("/kaggle/working"):
    reg_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk("/kaggle/working", followlinks=False)
        for fn in fns if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"[ZERO-DISK CHECK] /kaggle/working/ = {reg_bytes} Bytes ({reg_bytes / (1024**2):.2f} MB)")
print("[HOAN TAT] Da chay xong Gap-Fill Baseline V1 (98 tran Test) & Video Demo!")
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
        "04_gap_fill_and_demo",
        "01_gap_fill_baseline_and_videodemo.ipynb",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)

    print(f"[BUILD OK] Da tao thanh cong {out_path} ({len(cells)} cells, AST 100% PASS)")


if __name__ == "__main__":
    build_notebook()
