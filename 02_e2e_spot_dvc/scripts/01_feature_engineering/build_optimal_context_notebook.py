#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tự động biên dịch Kaggle Notebook:
08_Optimal_E2E_Temporal_Context_Window.ipynb (Phiên bản Đã Sửa Lỗi — v2)

Khắc phục triệt để các lỗi toán học & thực nghiệm ở bản v1:
1. Sửa lỗi sai nhóm nhãn ('penalty-missed' & 'soccer-ball-own' thuộc 'high_impact', không phải 'contextual');
   tách riêng 'contextual' (attendance/funfact) khỏi phân tích động lực học hành động sân cỏ.
2. Sửa lỗi tràn biên ngầm định gây 99.88% ở T=30s: Kiểm tra chặt center_k ± half_win nằm trọn trong độ dài hiệp thực tế.
3. Sửa lỗi Min-Max stretching & FWHM lấy đầu-cuối (từng thổi phồng 6.8% thành 'active duration = 28.32s'):
   Bổ sung 200 mẫu Non-Event Background thật cùng trận để đo % vượt nền thật và FWHM liên tục quanh đỉnh chính.
4. Sửa lỗi 'Energy Ratio' tầm thường (vốn tỷ lệ tuyến tính với L_T/63) -> thay bằng:
   (a) Excess Velocity Energy trên nền Non-Event BG, và (b) Match-Demeaned Deviation Energy.
5. Sửa lỗi 'Trajectory CKA' bị nhiễm tương đồng tĩnh cấp trận đấu (match identity leakage):
   Trừ vector trung bình của chính hiệp đấu (Match-Mean Subtraction) trước khi tính Self-CKA & Cross-CKA.
6. Bổ sung Trục 3B quyết định: Đo trực tiếp đường cong Context-Window Probing (5-fold Match-Level GroupKFold Macro-F1)
   trên toàn dải T in {1, 2, 4, 6, 8, 10, 16, 20, 30}s và so sánh Symmetric vs Pre-biased vs Post-biased.
7. Sửa lỗi ghi chú Cell 1 ('32 visual tokens' -> '8 visual tokens' đúng chuẩn DeLTA Lab netvlad.py).
"""

import os
import json
import ast


def build_optimal_context_notebook():
    cells = []

    # ==============================================================================
    # Cell 1: Markdown - Header, Research Scope & Corrected Foundations
    # ==============================================================================
    c1_md = """# ⏱️ OPTIMAL TEMPORAL CONTEXT WINDOW (V2 CORRECTED): E2E-SPOT (2.0833 FPS) VS BAIDU (1.0 FPS)
## Khảo Sát Định Lượng Cửa Sổ Thời Gian Tối Ưu Cho Soccer Dense Video Captioning

> **Bối cảnh thực nghiệm:**
> * **Baidu Baseline (DeLTA Lab):** Dùng cửa sổ cố định **30 giây** ($[-15\\text{s}, +15\\text{s}]$ @ $1.0\\text{ FPS} = 30\\text{ frames} \\times 8576\\text{d}$) qua `QFormerVideoPooling` nén thành **8 visual tokens** (`num_tokens=8` trong `netvlad.py`) rồi đưa vào GPT-2.
> * **Bài toán đặt ra cho E2E-Spot ($25/12 \\approx 2.0833\\text{ FPS}, 736\\text{d}$):** Nếu cắt quá ngắn ($1\\text{ frame}$) sẽ mất toàn bộ ngữ cảnh pha bóng; nếu lấy quá dài ($30\\text{s} = 63\\text{ frames}$) liệu có bị loãng nhiễu hay dư thừa token?
> * **Các lỗi của bản v1 đã được sửa triệt để trong v2:**
>   1. Loại bỏ `contextual` (`attendance`/`funfact`) khỏi đường cong hành động, đối chiếu trực tiếp với **200 đoạn Non-Event Background thật** và sửa lỗi tràn biên (`99.88%`).
>   2. Bỏ Min-Max stretching phóng đại nhiễu (`28.32s`), dùng **% Excess Velocity trên nền BG** và **FWHM liên tục quanh đỉnh**.
>   3. Trừ **trung bình hiệp đấu (Match-Mean Demeaning)** trước khi tính **Self-CKA & Cross-CKA**, triệt tiêu rò rỉ nhận diện trận đấu.
>   4. Bổ sung **Trục 3B: Direct Context-Window Probing (5-fold Match-Level GroupKFold)** để đo trực tiếp ở cửa sổ $T$ nào khả năng phân biệt hành động đạt đỉnh và bắt đầu bão hòa/loãng.

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               5 TRỤC ĐO LƯỜNG CHUẨN HÓA (V2 CORRECTED — E2E-SPOT CONTEXT)              │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. EXCESS VELOCITY PROFILE SO VỚI NON-EVENT BACKGROUND:                                │
│    • Delta_t = ||v_hat_t - v_hat_{t-1}||_2 (L2-normalized), tách riêng từng nhóm.      │
│    • So trực tiếp với đường nền Non-Event BG (±SEM) & đo FWHM liên tục quanh đỉnh.     │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. NĂNG LƯỢNG BIẾN ĐỘNG & BẤT ĐỐI XỨNG QUANH t* (MATCH-DEMEANED & EXCESS ENERGY):      │
│    • Excess Velocity Energy & Match-Demeaned Deviation Energy theo dải T in [1..30]s.  │
│    • Phân tích bất đối xứng Pre vs Post alpha tách riêng từng nhóm hành động.          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. MATCH-DEMEANED TRAJECTORY CKA (SELF-CKA & CROSS-CKA):                               │
│    • Đo CKA(E2E_T_res, E2E_30s_res) và CKA(Baidu_30s_res, E2E_T_res) sau khi trừ mean. │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3B. CONTEXT-WINDOW ACTION PROBING CURVE (5-FOLD MATCH-LEVEL GROUPKFOLD):               │
│    • Quét T in {1, 2, 4, 6, 8, 10, 16, 20, 30}s (Symmetric vs Pre-biased vs Post-biased)│
│    • Đo Macro-F1 & Balanced Acc phân loại nhóm hành động theo độ rộng cửa sổ T.        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. ĐIỂM BÃO HÒA & KHUYẾN NGHỊ DẢI T* CHO ABLATION TRÊN GPT-2:                          │
│    • Tổng hợp bằng chứng CKA + Context Probing + Token Budget -> gợi ý vùng T*.        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```"""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c1_md]})

    # ==============================================================================
    # Cell 2: Code - Environment Setup, Logging, Kaggle Secrets & Dual GPU Check
    # ==============================================================================
    c2_code = """# ==============================================================================
# Cell 2: THIẾT LẬP MÔI TRƯỜNG, NẠP HF_TOKEN & CẤU HÌNH TÍNH TOÁN
# ==============================================================================
import os
import sys
import gc
import json
import time
import random
import shutil
import logging
import warnings
import subprocess
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

WORKSPACE_DIR = "/tmp/analysis_workspace_context_v2"
PLOTS_DIR = os.path.join(WORKSPACE_DIR, "plots")
DATA_DIR = os.path.join(WORKSPACE_DIR, "data")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

class CleanLogFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not any(k in msg for k in ["HTTP Request:", "huggingface.co", "urllib3", "connection"])

logger = logging.getLogger("OptimalContextV2")
logger.setLevel(logging.INFO)
for h in list(logger.handlers):
    logger.removeHandler(h)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
sh.addFilter(CleanLogFilter())
logger.addHandler(sh)

logger.info("📦 Đang kiểm tra và cài đặt thư viện...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "SoccerNet", "huggingface_hub", "scikit-learn", "scipy", "seaborn", "matplotlib"
], check=True)

from kaggle_secrets import UserSecretsClient
from huggingface_hub import hf_hub_download, snapshot_download, login
from huggingface_hub.utils import disable_progress_bars
disable_progress_bars()

HF_TOKEN = None
try:
    user_secrets = UserSecretsClient()
    HF_TOKEN = user_secrets.get_secret("HF_TOKEN")
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN
        login(token=HF_TOKEN, add_to_git_credential=False)
        logger.info("🔑 [Kaggle Secrets] Đã xác thực HF_TOKEN!")
except Exception as e:
    logger.info(f"ℹ️ [Kaggle Secrets] Không tìm thấy HF_TOKEN ({e}).")

def set_deterministic_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_deterministic_seed(42)

num_gpus = torch.cuda.device_count()
device_main = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
FPS_BAIDU = 1.0
FPS_E2E = 25.0 / 12.0  # 2.0833333333333335 FPS
logger.info(f"🚀 Thiết bị: {device_main} ({num_gpus} GPU) | Baidu FPS={FPS_BAIDU:.4f} | E2E FPS={FPS_E2E:.4f}")
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c2_code]})

    # ==============================================================================
    # Cell 3: Code - Labels Download, Clean Taxonomy & Clustered Stratified Sampling
    # ==============================================================================
    c3_code = """# ==============================================================================
# Cell 3: TẢI NHÃN & LẤY MẪU PHÂN TẦNG GOM CỤM (~36-45 TRẬN ĐA DẠNG)
# ==============================================================================
import glob
from collections import defaultdict
from SoccerNet.Downloader import SoccerNetDownloader

SOCCERNET_DIR = "/tmp/SoccerNet_Labels"
os.makedirs(SOCCERNET_DIR, exist_ok=True)
cached_meta_path = os.path.join(DATA_DIR, "sampled_events_v2.csv")

all_label_files = glob.glob(f"{SOCCERNET_DIR}/**/Labels-caption.json", recursive=True)
if len(all_label_files) == 0:
    try:
        snapshot_download(
            repo_id="SoccerNet/SN-Labels",
            repo_type="dataset",
            allow_patterns="*Labels-caption.json",
            local_dir=SOCCERNET_DIR
        )
    except Exception:
        SoccerNetDownloader(LocalDirectory=SOCCERNET_DIR).downloadGames(
            files=["Labels-caption.json"], task="caption", split=["train", "valid", "test"], verbose=False
        )
    all_label_files = glob.glob(f"{SOCCERNET_DIR}/**/Labels-caption.json", recursive=True)

all_annotations = []
ann_lookup = defaultdict(list)

for fpath in all_label_files:
    parts = fpath.replace("\\\\", "/").split("/")
    if len(parts) < 4:
        continue
    canonical_game = f"{parts[-4]}/{parts[-3]}/{parts[-2]}"
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        for a in data.get("annotations", []):
            game_time_str = str(a.get("gameTime", "1 - 00:00")).strip()
            lbl = str(a.get("label", "")).strip().lower()
            caption_text = a.get("anonymized", "") or a.get("commentary", "") or a.get("description", "") or ""
            if " - " in game_time_str:
                try:
                    game_half = int(game_time_str.split(" - ")[0].strip())
                except Exception:
                    game_half = int(a.get("half", 1))
            else:
                game_half = int(a.get("half", 1))
            if game_half not in [1, 2]:
                continue
            pos_val = a.get("position")
            if pos_val is not None and str(pos_val).isdigit():
                t_sec = float(pos_val) / 1000.0
            else:
                try:
                    m_str, s_str = game_time_str.split(" - ")[-1].split(":")
                    t_sec = float(m_str) * 60.0 + float(s_str)
                except Exception:
                    continue
            ann_lookup[(canonical_game, game_half)].append(t_sec)
            all_annotations.append({
                "game": canonical_game,
                "half": game_half,
                "time_sec": t_sec,
                "label": lbl,
                "caption": caption_text
            })
    except Exception:
        continue

for k in ann_lookup:
    ann_lookup[k].sort()

df_all = pd.DataFrame(all_annotations)
df_all = df_all[(df_all["time_sec"] >= 16.0) & (df_all["time_sec"] <= 2660.0)].reset_index(drop=True)

def assign_action_group(lbl):
    if lbl == "" or lbl == "open-play":
        return "open_play"
    elif lbl in ["soccer-ball", "soccer-ball-own", "penalty", "penalty-missed", "y-card", "r-card", "yr-card"]:
        return "high_impact"
    elif lbl in ["corner", "whistle", "substitution", "injury", "time"]:
        return "set_piece"
    else:
        return "contextual"

df_all["group"] = df_all["label"].apply(assign_action_group)

game_counts = df_all.groupby(["game", "group"]).size().unstack(fill_value=0)
for col in ["high_impact", "set_piece", "contextual", "open_play"]:
    if col not in game_counts.columns:
        game_counts[col] = 0

game_scores = (
    game_counts["contextual"] * 4 +
    game_counts["high_impact"] * 3 +
    game_counts["set_piece"] * 2 +
    game_counts["open_play"] * 1
)
sorted_candidate_games = game_scores.sort_values(ascending=False).index.tolist()

selected_games_pool = sorted_candidate_games[:36]
df_pool = df_all[df_all["game"].isin(selected_games_pool)].reset_index(drop=True)

SAMPLES_PER_GROUP = {"open_play": 150, "high_impact": 100, "set_piece": 100, "contextual": 50}
sampled_subsets = []
for grp, target_n in SAMPLES_PER_GROUP.items():
    sub = df_pool[df_pool["group"] == grp]
    cur_idx = 36
    while len(sub) < target_n and cur_idx < len(sorted_candidate_games):
        selected_games_pool.append(sorted_candidate_games[cur_idx])
        df_pool = df_all[df_all["game"].isin(selected_games_pool)].reset_index(drop=True)
        sub = df_pool[df_pool["group"] == grp]
        cur_idx += 1
    sampled_subsets.append(sub.sample(n=min(len(sub), target_n), random_state=42))

df_sampled = pd.concat(sampled_subsets, ignore_index=True).reset_index(drop=True)
unique_games = sorted(df_sampled["game"].unique().tolist())
rng_split = random.Random(42)
rng_split.shuffle(unique_games)
n_train_games = int(len(unique_games) * 0.70)
train_games_set = set(unique_games[:n_train_games])
df_sampled["split"] = df_sampled["game"].apply(lambda g: "train" if g in train_games_set else "test")
df_sampled.to_csv(cached_meta_path, index=False)

print("\\n" + "="*80)
print(f"📊 MẪU SỰ KIỆN ĐỒNG BỘ (V2): {len(df_sampled)} mẫu từ {len(unique_games)} trận")
for grp, count in df_sampled["group"].value_counts().items():
    print(f"   • '{grp}': {count} mẫu ({count/len(df_sampled)*100:.1f}%)")
print("="*80)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c3_code]})

    # ==============================================================================
    # Cell 4: Code - Streaming Extraction + Match-Mean Demeaning + True Background
    # ==============================================================================
    c4_code = """# ==============================================================================
# Cell 4: TRÍCH XUẤT CHUỖI 30s + MATCH-MEAN DEMEANING + 200 MẪU NON-EVENT BG THẬT
# ==============================================================================
from concurrent.futures import ThreadPoolExecutor, as_completed
from SoccerNet.Downloader import SoccerNetDownloader

ALLOW_SYNTHETIC_FALLBACK = False
HF_E2E_REPO = "Elysia211/SoccerNet-Caption-E2ESpot-Features"
unique_games_needed = sorted(df_sampled["game"].unique().tolist())

game_to_events = defaultdict(list)
for idx, row in df_sampled.iterrows():
    game_to_events[row["game"]].append((idx, int(row["half"]), float(row["time_sec"])))

baidu_sec_offsets = np.arange(-15, 15)  # 30 frames: [-15s .. +14s], tâm t* ở idx 15
e2e_frame_offsets = np.arange(-31, 32)  # 63 frames: [-31 .. +31], tâm t* ở idx 31
bg_per_half_target = max(3, int(np.ceil(220 / (len(unique_games_needed) * 2))))

def process_single_game_worker(args):
    g, worker_id = args
    worker_dir = f"/tmp/SN_context_w{worker_id}"
    os.makedirs(worker_dir, exist_ok=True)
    g_dir = os.path.join(worker_dir, g)
    os.makedirs(g_dir, exist_ok=True)
    rng_local = np.random.default_rng(abs(hash(g)) % (2**32))

    for h in [1, 2]:
        b_file = f"{h}_baidu_soccer_embeddings.npy"
        if not os.path.exists(os.path.join(g_dir, b_file)):
            try:
                hf_hub_download(
                    repo_id="SoccerNet/SN-Features",
                    filename=f"{g}/{b_file}",
                    revision="baidu-soccer-embeddings",
                    repo_type="dataset",
                    local_dir=worker_dir
                )
            except Exception:
                try:
                    SoccerNetDownloader(LocalDirectory=worker_dir).downloadGame(game=g, files=[b_file], verbose=False)
                except Exception:
                    pass

        e_file = f"{h}_e2espot.npy"
        if not os.path.exists(os.path.join(g_dir, e_file)):
            try:
                hf_hub_download(
                    repo_id=HF_E2E_REPO,
                    filename=f"{g}/{e_file}",
                    repo_type="dataset",
                    token=os.environ.get("HF_TOKEN"),
                    local_dir=worker_dir
                )
            except Exception:
                pass

    maps = {}
    half_means = {}
    for h in [1, 2]:
        b_path = os.path.join(g_dir, f"{h}_baidu_soccer_embeddings.npy")
        if not os.path.exists(b_path):
            b_path = os.path.join(g_dir, "baidu_soccer_embeddings.npy")
        e_path = os.path.join(g_dir, f"{h}_e2espot.npy")
        if os.path.exists(b_path) and os.path.exists(e_path):
            m_b = np.load(b_path, mmap_mode="r")
            m_e = np.load(e_path, mmap_mode="r")
            # Tính mean toàn hiệp để trừ Match-Identity Bias khi tính Trajectory CKA
            mu_b = np.mean(np.array(m_b, dtype=np.float32), axis=0, keepdims=True)
            mu_e = np.mean(np.array(m_e, dtype=np.float32), axis=0, keepdims=True)
            maps[h] = (m_b, m_e, int(m_b.shape[0]), int(m_e.shape[0]))
            half_means[h] = (mu_b, mu_e)

    ev_results = []
    for sample_idx, half, t_sec in game_to_events.get(g, []):
        if half not in maps:
            ev_results.append((sample_idx, None))
            continue
        m_b, m_e, T_b, T_e = maps[half]
        mu_b, mu_e = half_means[half]

        idx_b = np.round(t_sec + baidu_sec_offsets).astype(int)
        center_e = int(round(t_sec * FPS_E2E))
        idx_e = center_e + e2e_frame_offsets

        # Kiểm tra biên chặt: KHÔNG lặp frame cuối (triệt tiêu lỗi 99.88% ở bản v1)
        if idx_b[0] < 0 or idx_b[-1] >= T_b or idx_e[0] < 0 or idx_e[-1] >= T_e:
            ev_results.append((sample_idx, None))
            continue

        b_seq = np.array(m_b[idx_b], dtype=np.float32)
        e_seq = np.array(m_e[idx_e], dtype=np.float32)
        b_res = b_seq - mu_b
        e_res = e_seq - mu_e
        ev_results.append((sample_idx, (b_seq, e_seq, b_res, e_res)))

    # Trích xuất Non-Event Background THẬT (cách mọi caption >= 20s)
    bg_results = []
    for h, (m_b, m_e, T_b, T_e) in maps.items():
        mu_b, mu_e = half_means[h]
        max_sec_h = min(T_b - 20.0, (T_e / FPS_E2E) - 20.0)
        if max_sec_h <= 30.0:
            continue
        anns = np.array(ann_lookup.get((g, h), []), dtype=np.float64)
        cand_secs = np.arange(20.0, max_sec_h, 6.0)
        if len(anns) > 0:
            dists = np.min(np.abs(cand_secs[:, None] - anns[None, :]), axis=1)
            clean_bg = cand_secs[dists >= 20.0]
        else:
            clean_bg = cand_secs
        if len(clean_bg) > 0:
            chosen = rng_local.choice(clean_bg, size=min(bg_per_half_target, len(clean_bg)), replace=False)
            for t_bg in chosen:
                idx_b = np.round(t_bg + baidu_sec_offsets).astype(int)
                idx_e = int(round(t_bg * FPS_E2E)) + e2e_frame_offsets
                if idx_b[0] >= 0 and idx_b[-1] < T_b and idx_e[0] >= 0 and idx_e[-1] < T_e:
                    b_s = np.array(m_b[idx_b], dtype=np.float32)
                    e_s = np.array(m_e[idx_e], dtype=np.float32)
                    bg_results.append((b_s, e_s, b_s - mu_b, e_s - mu_e))

    del maps, half_means
    shutil.rmtree(g_dir, ignore_errors=True)
    return ev_results, bg_results

raw_ev = [None] * len(df_sampled)
raw_bg = []

workers_count = max(4, num_gpus * 2)
tasks = [(g, i % workers_count) for i, g in enumerate(unique_games_needed)]
logger.info(f"⚡ Đang trích xuất chuỗi 30s + match-mean + BG thật từ {len(unique_games_needed)} trận...")

with ThreadPoolExecutor(max_workers=workers_count) as executor:
    futs = [executor.submit(process_single_game_worker, t) for t in tasks]
    for fut in tqdm(as_completed(futs), total=len(futs), desc="Streaming Dual-Worker", unit="trận"):
        ev_res, bg_res = fut.result()
        for s_idx, payload in ev_res:
            raw_ev[s_idx] = payload
        raw_bg.extend(bg_res)

valid_idx = [i for i, p in enumerate(raw_ev) if p is not None]
if len(valid_idx) < len(df_sampled):
    logger.warning(f"⚠️ Đã loại {len(df_sampled) - len(valid_idx)} mẫu chạm biên video.")
df_sampled = df_sampled.iloc[valid_idx].reset_index(drop=True)
df_sampled.to_csv(cached_meta_path, index=False)

if len(df_sampled) < 300 and not ALLOW_SYNTHETIC_FALLBACK:
    raise RuntimeError("❌ Không đủ dữ liệu thực để phân tích! Kiểm tra HF_TOKEN.")

X_baidu_seq = np.stack([raw_ev[i][0] for i in valid_idx], axis=0)
X_e2e_seq   = np.stack([raw_ev[i][1] for i in valid_idx], axis=0)
X_baidu_res = np.stack([raw_ev[i][2] for i in valid_idx], axis=0)
X_e2e_res   = np.stack([raw_ev[i][3] for i in valid_idx], axis=0)
del raw_ev

rng_bg = np.random.default_rng(42)
sel_bg = rng_bg.choice(len(raw_bg), size=min(200, len(raw_bg)), replace=False)
X_baidu_bg_seq = np.stack([raw_bg[i][0] for i in sel_bg], axis=0)
X_e2e_bg_seq   = np.stack([raw_bg[i][1] for i in sel_bg], axis=0)
X_baidu_bg_res = np.stack([raw_bg[i][2] for i in sel_bg], axis=0)
X_e2e_bg_res   = np.stack([raw_bg[i][3] for i in sel_bg], axis=0)
del raw_bg
gc.collect()

# L2-normalize từng frame
def l2_norm(arr):
    return arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-12)

X_baidu_norm    = l2_norm(X_baidu_seq)
X_e2e_norm      = l2_norm(X_e2e_seq)
X_baidu_bg_norm = l2_norm(X_baidu_bg_seq)
X_e2e_bg_norm   = l2_norm(X_e2e_bg_seq)

# Khẳng định không có chuỗi nào bị đóng băng do clip biên
assert np.min(np.sum(np.var(X_e2e_norm, axis=1), axis=1)) > 1e-6, "Phát hiện chuỗi E2E bất biến!"

print("\\n" + "="*80)
print(f"✅ DỮ LIỆU ĐÃ KIỂM ĐỊNH NGHIÊM NGẶT:")
print(f"   • Sự kiện hợp lệ:    {len(df_sampled)} (Baidu {X_baidu_seq.shape}, E2E {X_e2e_seq.shape})")
print(f"   • Non-Event BG thật: {len(X_e2e_bg_seq)} chuỗi 30s (>=20s cách mọi nhãn)")
print("="*80)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c4_code]})

    # ==============================================================================
    # Cell 5: Code - Axis 1: Excess Velocity Profile vs Non-Event BG & Connected FWHM
    # ==============================================================================
    c5_code = """# ==============================================================================
# Cell 5: [TRỤC 1] EXCESS VELOCITY PROFILE SO VỚI NON-EVENT BG & CONNECTED FWHM
# ==============================================================================
action_mask = (df_sampled["group"] != "contextual").values
ctx_mask    = (df_sampled["group"] == "contextual").values

delta_b_all = np.linalg.norm(X_baidu_norm[:, 1:, :] - X_baidu_norm[:, :-1, :], axis=-1)
delta_b_bg  = np.linalg.norm(X_baidu_bg_norm[:, 1:, :] - X_baidu_bg_norm[:, :-1, :], axis=-1)
time_b_steps = np.arange(-14.5, 14.5, 1.0)

delta_e_all = np.linalg.norm(X_e2e_norm[:, 1:, :] - X_e2e_norm[:, :-1, :], axis=-1)
delta_e_bg  = np.linalg.norm(X_e2e_bg_norm[:, 1:, :] - X_e2e_bg_norm[:, :-1, :], axis=-1)
time_e_steps = np.arange(-30.5, 31.5, 1.0) / FPS_E2E

# Đường nền Non-Event Background (hằng số chuẩn hóa thực sự)
bg_mean_b = float(np.mean(delta_b_bg))
bg_mean_e = float(np.mean(delta_e_bg))

mean_b_act = np.mean(delta_b_all[action_mask], axis=0)
mean_e_act = np.mean(delta_e_all[action_mask], axis=0)

excess_pct_b = (mean_b_act / (bg_mean_b + 1e-12) - 1.0) * 100.0
excess_pct_e = (mean_e_act / (bg_mean_e + 1e-12) - 1.0) * 100.0

def connected_fwhm(curve, t_axis):
    \"\"\"Tìm vùng FWHM liên tục chứa đỉnh cực đại trên đường % vượt nền (chỉ tính phần > 0).\"\"\"
    peak_idx = int(np.argmax(curve))
    peak_val = float(curve[peak_idx])
    if peak_val <= 0:
        return float(t_axis[peak_idx]), float(t_axis[peak_idx]), 0.0
    half_lvl = 0.5 * peak_val
    left, right = peak_idx, peak_idx
    while left > 0 and curve[left - 1] >= half_lvl:
        left -= 1
    while right < len(curve) - 1 and curve[right + 1] >= half_lvl:
        right += 1
    return float(t_axis[left]), float(t_axis[right]), float(t_axis[right] - t_axis[left])

t_start_b, t_end_b, dur_b = connected_fwhm(excess_pct_b, time_b_steps)
t_start_e, t_end_e, dur_e = connected_fwhm(excess_pct_e, time_e_steps)

print("="*85)
print("📈 TRỤC 1: BIẾN THIÊN VẬN TỐC SO VỚI NON-EVENT BACKGROUND THẬT (KHÔNG MIN-MAX GIẢ):")
print(f"   • Baidu (Action Events, n={np.sum(action_mask)}):")
print(f"     - Nền Non-Event BG = {bg_mean_b:.4f} | Đỉnh Action = {np.max(mean_b_act):.4f} "
      f"(+{np.max(excess_pct_b):.2f}% tại t={time_b_steps[np.argmax(mean_b_act)]:+.1f}s)")
print(f"     - Connected FWHM trên nền BG: [{t_start_b:+.1f}s, {t_end_b:+.1f}s] (độ rộng {dur_b:.1f}s)")
print(f"   • E2E-Spot (Action Events, n={np.sum(action_mask)}):")
print(f"     - Nền Non-Event BG = {bg_mean_e:.4f} | Đỉnh Action = {np.max(mean_e_act):.4f} "
      f"(+{np.max(excess_pct_e):.2f}% tại t={time_e_steps[np.argmax(mean_e_act)]:+.2f}s)")
print(f"     - Connected FWHM trên nền BG: [{t_start_e:+.2f}s, {t_end_e:+.2f}s] (độ rộng {dur_e:.2f}s)")
print("="*85)

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
axes[0].plot(time_b_steps, excess_pct_b, label="Baidu Action Events (% Excess vs Non-Event BG)", color="#1976D2", lw=2.2, marker="o", ms=4)
axes[0].plot(time_e_steps, excess_pct_e, label="E2E-Spot Action Events (% Excess vs Non-Event BG)", color="#E65100", lw=2.5)
axes[0].axhline(0.0, color="gray", ls="--", label="Non-Event Background Baseline (0%)")
axes[0].axvline(0.0, color="red", ls=":", label="Caption Timestamp t* (0s)")
if dur_e > 0:
    axes[0].axvspan(t_start_e, t_end_e, color="#FFE0B2", alpha=0.4, label=f"E2E Connected FWHM: [{t_start_e:+.1f}s, {t_end_e:+.1f}s]")
axes[0].set_ylabel("% Vượt Nền Non-Event BG", fontweight="bold")
axes[0].set_title("Biểu Đồ Tốc Độ Biến Thiên Thực Tế So Với Đường Nền Non-Event Background", fontweight="bold")
axes[0].grid(True, ls=":", alpha=0.6)
axes[0].legend(loc="upper right")

group_colors = {"open_play": "#388E3C", "high_impact": "#D32F2F", "set_piece": "#7B1FA2", "contextual": "#757575"}
for grp, col in group_colors.items():
    m_g = (df_sampled["group"] == grp).values
    if np.sum(m_g) > 0:
        g_exc = (np.mean(delta_e_all[m_g], axis=0) / (bg_mean_e + 1e-12) - 1.0) * 100.0
        axes[1].plot(time_e_steps, g_exc, label=f"{grp} (n={np.sum(m_g)})", color=col, lw=2.0)
axes[1].axhline(0.0, color="gray", ls="--", label="Non-Event BG (0%)")
axes[1].axvline(0.0, color="red", ls=":")
axes[1].set_xlabel("Độ lệch thời gian so với mốc t* (giây)", fontweight="bold")
axes[1].set_ylabel("E2E % Vượt Nền BG", fontweight="bold")
axes[1].set_title("E2E-Spot % Vượt Nền Theo Từng Nhóm Nhãn (Action vs Contextual Control)", fontweight="bold")
axes[1].grid(True, ls=":", alpha=0.6)
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_temporal_velocity_profile.png"), dpi=250)
plt.show()
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c5_code]})

    # ==============================================================================
    # Cell 6: Code - Axis 2 & 4: Match-Demeaned Deviation Energy, Excess Energy & Asymmetry
    # ==============================================================================
    c6_code = """# ==============================================================================
# Cell 6: [TRỤC 2 & 4] NĂNG LƯỢNG DƯ THỪA ĐỘNG HỌC & BẤT ĐỐI XỨNG PRE/POST
# ==============================================================================
T_SWEEP_SEC = [1, 2, 4, 6, 8, 10, 16, 20, 30]
CENTER_E2E_FRAME = 31
CENTER_BAIDU_FRAME = 15

# 1. Năng lượng lệch khỏi trung bình trận đấu (Match-Demeaned Deviation Energy) trên nhóm Action
e2e_dev_all = np.linalg.norm(X_e2e_res[action_mask], axis=-1) ** 2       # [N_act, 63]
b_dev_all   = np.linalg.norm(X_baidu_res[action_mask], axis=-1) ** 2     # [N_act, 30]
e2e_dev_sum30 = np.sum(e2e_dev_all, axis=1) + 1e-12
b_dev_sum30   = np.sum(b_dev_all, axis=1) + 1e-12

# 2. Năng lượng xung vận tốc vượt nền Non-Event BG (Excess Velocity Energy, tính trên tổng năng lượng Action)
excess_step_e = np.maximum(0.0, delta_e_all[action_mask] - bg_mean_e)   # [N_act, 62]
excess_step_b = np.maximum(0.0, delta_b_all[action_mask] - bg_mean_b)   # [N_act, 29]
excess_e_total30 = float(np.sum(excess_step_e)) + 1e-12
excess_b_total30 = float(np.sum(excess_step_b)) + 1e-12

energy_results = []
for T in T_SWEEP_SEC:
    half_f_e = int(round((T / 2.0) * FPS_E2E))
    ks_e = max(0, CENTER_E2E_FRAME - half_f_e)
    ke_e = min(63, CENTER_E2E_FRAME + half_f_e + 1)
    L_T_e = ke_e - ks_e

    dev_ratio_e = float(np.mean(np.sum(e2e_dev_all[:, ks_e:ke_e], axis=1) / e2e_dev_sum30) * 100.0)
    exc_ratio_e = float(np.sum(excess_step_e[:, ks_e:max(ks_e+1, ke_e-1)]) / excess_e_total30 * 100.0)

    half_f_b = int(round(T / 2.0))
    ks_b = max(0, CENTER_BAIDU_FRAME - half_f_b)
    ke_b = min(30, CENTER_BAIDU_FRAME + half_f_b + 1)
    L_T_b = ke_b - ks_b

    dev_ratio_b = float(np.mean(np.sum(b_dev_all[:, ks_b:ke_b], axis=1) / b_dev_sum30) * 100.0)
    exc_ratio_b = float(np.sum(excess_step_b[:, ks_b:max(ks_b+1, ke_b-1)]) / excess_b_total30 * 100.0)

    energy_results.append({
        "T_sec": T,
        "frames_e2e": L_T_e,
        "match_dev_energy_e2e_pct": dev_ratio_e,
        "excess_vel_energy_e2e_pct": exc_ratio_e,
        "frames_baidu": L_T_b,
        "match_dev_energy_baidu_pct": dev_ratio_b,
        "excess_vel_energy_baidu_pct": exc_ratio_b,
    })

df_energy = pd.DataFrame(energy_results)
print("="*90)
print("📊 TRỤC 2: NĂNG LƯỢNG BIẾN ĐỘNG TÍCH LŨY (ACTION EVENTS, KHÔNG BAO GỒM CONTEXTUAL):")
print(df_energy.to_string(index=False))

# 3. Khảo sát Bất đối xứng Pre-Event [-15s, 0s) vs Post-Event (0s, +15s] trên Excess Velocity
pre_steps  = np.sum(np.maximum(0.0, delta_e_all[:, :31] - bg_mean_e), axis=1)
post_steps = np.sum(np.maximum(0.0, delta_e_all[:, 31:] - bg_mean_e), axis=1)

asymmetry_by_group = {}
print("\\n⚖️ TRỤC 4: CHỈ SỐ BẤT ĐỐI XỨNG PRE vs POST (EXCESS VELOCITY ENERGY):")
for grp in ["open_play", "high_impact", "set_piece", "contextual"]:
    m_g = (df_sampled["group"] == grp).values
    if np.sum(m_g) > 0:
        mu_pre = float(np.mean(pre_steps[m_g]))
        mu_post = float(np.mean(post_steps[m_g]))
        val = (mu_pre - mu_post) / (mu_pre + mu_post + 1e-12)
    else:
        val = 0.0
    asymmetry_by_group[grp] = val
    print(f"   • '{grp:12s}': alpha = {val:+.4f} ({'Thiên Pre (buildup)' if val > 0.02 else ('Thiên Post (reaction)' if val < -0.02 else 'Cân bằng')})")
mu_pre_act = float(np.mean(pre_steps[action_mask]))
mu_post_act = float(np.mean(post_steps[action_mask]))
print(f"   • Toàn bộ Action Events (bỏ contextual): alpha = {(mu_pre_act - mu_post_act) / (mu_pre_act + mu_post_act + 1e-12):+.4f}")
print("="*90)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c6_code]})

    # ==============================================================================
    # Cell 7: Code - Axis 3 (Match-Demeaned CKA) & Axis 3B (Direct Context Probing Curve)
    # ==============================================================================
    c7_code = """# ==============================================================================
# Cell 7: [TRỤC 3 & 3B] MATCH-DEMEANED TRAJECTORY CKA & DIRECT CONTEXT PROBING CURVE
# ==============================================================================
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score, balanced_accuracy_score

def compute_linear_cka_dual_gram(X1_np, X2_np, dev=device_main):
    with torch.no_grad():
        t1 = torch.from_numpy(X1_np).float().to(dev)
        t2 = torch.from_numpy(X2_np).float().to(dev)
        t1_c = t1 - t1.mean(dim=0, keepdim=True)
        t2_c = t2 - t2.mean(dim=0, keepdim=True)
        K1 = t1_c @ t1_c.T
        K2 = t2_c @ t2_c.T
        val = (torch.sum(K1 * K2) / (torch.norm(K1, p="fro") * torch.norm(K2, p="fro") + 1e-12)).item()
        del t1, t2, t1_c, t2_c, K1, K2
        return float(val)

# --- TRỤC 3: CKA TRÊN CHUỖI ĐÃ TRỪ TRUNG BÌNH TRẬN (LOẠI BỎ MATCH IDENTITY LEAKAGE) ---
X_b_30s_res_flat = X_baidu_res[action_mask].reshape(int(np.sum(action_mask)), -1)
X_e_30s_res_flat = X_e2e_res[action_mask].reshape(int(np.sum(action_mask)), -1)

cka_rows = []
for T in T_SWEEP_SEC:
    half_f_e = int(round((T / 2.0) * FPS_E2E))
    ks_e = max(0, CENTER_E2E_FRAME - half_f_e)
    ke_e = min(63, CENTER_E2E_FRAME + half_f_e + 1)

    half_f_b = int(round(T / 2.0))
    ks_b = max(0, CENTER_BAIDU_FRAME - half_f_b)
    ke_b = min(30, CENTER_BAIDU_FRAME + half_f_b + 1)

    sub_e_res = X_e2e_res[action_mask, ks_e:ke_e, :].reshape(int(np.sum(action_mask)), -1)
    sub_b_res = X_baidu_res[action_mask, ks_b:ke_b, :].reshape(int(np.sum(action_mask)), -1)

    # 1. Self-Trajectory CKA: E2E trong T giây giữ được bao nhiêu cấu trúc quỹ đạo của chính E2E 30s
    self_cka = compute_linear_cka_dual_gram(X_e_30s_res_flat, sub_e_res)
    # 2. Cross-Modal CKA: E2E trong T giây vs Baidu 30s (đã trừ mean trận)
    cross_cka_30s = compute_linear_cka_dual_gram(X_b_30s_res_flat, sub_e_res)
    # 3. Matched-Window CKA: E2E(T) vs Baidu(T) (đã trừ mean trận)
    matched_cka = compute_linear_cka_dual_gram(sub_b_res, sub_e_res)

    cka_rows.append({
        "T_sec": T,
        "frames_e2e": ke_e - ks_e,
        "self_traj_cka_demeaned": self_cka,
        "cross_traj_cka_demeaned": cross_cka_30s,
        "matched_win_cka_demeaned": matched_cka
    })

df_cka = pd.DataFrame(cka_rows)
df_cka["rel_cross_cka_pct"] = (df_cka["cross_traj_cka_demeaned"] / (df_cka["cross_traj_cka_demeaned"].max() + 1e-12)) * 100.0
df_cka["rel_self_cka_pct"]  = (df_cka["self_traj_cka_demeaned"] / (df_cka["self_traj_cka_demeaned"].max() + 1e-12)) * 100.0

print("="*90)
print("📊 TRỤC 3: MATCH-DEMEANED TRAJECTORY CKA (KHÔNG NHIỄM BIAS TĨNH CẤP TRẬN):")
print(df_cka.to_string(index=False))

# --- TRỤC 3B: DIRECT CONTEXT-WINDOW PROBING (5-FOLD MATCH-LEVEL GROUPKFOLD) ---
# Kiểm chứng trực tiếp xem T bao nhiêu giây cho Macro-F1 phân loại 3 nhóm hành động cao nhất
# (nếu T quá ngắn -> thiếu ngữ cảnh; nếu T quá dài -> bị loãng nhiễu bởi pha bóng kế cận!)
grp3_map = {"open_play": 0, "high_impact": 1, "set_piece": 2}
y_act3 = np.array([grp3_map[g] for g in df_sampled.loc[action_mask, "group"]])
groups_match = df_sampled.loc[action_mask, "game"].values
X_e_act_full = X_e2e_seq[action_mask]

gkf = GroupKFold(n_splits=min(5, len(np.unique(groups_match))))

def _fit_torch_logreg_gpu_08(X_tr_s, y_tr_arr, C_val, n_classes, device):
    X_t = torch.from_numpy(np.ascontiguousarray(X_tr_s, dtype=np.float32)).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(y_tr_arr, dtype=np.int64)).to(device)
    counts = torch.bincount(y_t, minlength=n_classes).float().clamp(min=1.0)
    cls_weights = (len(y_t) / (n_classes * counts)).to(device)
    weight_sum = float(cls_weights[y_t].sum().item())

    model = torch.nn.Linear(X_t.shape[1], n_classes).to(device)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    criterion = torch.nn.CrossEntropyLoss(weight=cls_weights)
    reg_coeff = 0.5 / (float(C_val) * max(weight_sum, 1.0))
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=60, history_size=10, line_search_fn="strong_wolfe"
    )
    def closure():
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t) + reg_coeff * torch.sum(model.weight ** 2)
        loss.backward()
        return loss
    optimizer.step(closure)
    return model

def eval_window_probing(ks, ke):
    sub = X_e_act_full[:, ks:ke, :]
    # Gộp Mean + Max pool trên cửa sổ [ks, ke) -> [N_act, 1472]
    feat_pool = np.concatenate([np.mean(sub, axis=1), np.max(sub, axis=1)], axis=1)
    fold_f1s, fold_baccs = [], []
    use_gpu = torch.cuda.is_available()
    dev = torch.device("cuda:0") if use_gpu else torch.device("cpu")
    Cs = np.logspace(-3, 1, 5)
    for tr_i, te_i in gkf.split(feat_pool, y_act3, groups_match):
        if use_gpu:
            try:
                from sklearn.model_selection import StratifiedKFold
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                cv_splits = list(skf.split(feat_pool[tr_i], y_act3[tr_i]))
                best_C, best_f1 = 0.1, -1.0
                for C_val in Cs:
                    f1_cv = []
                    for f_tr, f_va in cv_splits:
                        sc = StandardScaler()
                        X_f_tr = sc.fit_transform(feat_pool[tr_i][f_tr])
                        X_f_va = sc.transform(feat_pool[tr_i][f_va])
                        m = _fit_torch_logreg_gpu_08(X_f_tr, y_act3[tr_i][f_tr], C_val, 3, dev)
                        with torch.no_grad():
                            p_va = torch.argmax(m(torch.from_numpy(np.ascontiguousarray(X_f_va, dtype=np.float32)).to(dev)), dim=1).cpu().numpy()
                        f1_cv.append(f1_score(y_act3[tr_i][f_va], p_va, average="macro"))
                    if float(np.mean(f1_cv)) > best_f1:
                        best_f1 = float(np.mean(f1_cv))
                        best_C = float(C_val)
                sc_full = StandardScaler()
                X_tr_s = sc_full.fit_transform(feat_pool[tr_i])
                X_te_s = sc_full.transform(feat_pool[te_i])
                m_full = _fit_torch_logreg_gpu_08(X_tr_s, y_act3[tr_i], best_C, 3, dev)
                with torch.no_grad():
                    preds = torch.argmax(m_full(torch.from_numpy(np.ascontiguousarray(X_te_s, dtype=np.float32)).to(dev)), dim=1).cpu().numpy()
                fold_f1s.append(f1_score(y_act3[te_i], preds, average="macro"))
                fold_baccs.append(balanced_accuracy_score(y_act3[te_i], preds))
                continue
            except Exception:
                pass
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=Cs,
                cv=3,
                max_iter=1000,
                class_weight="balanced",
                scoring="f1_macro",
                random_state=42,
                n_jobs=-1
            )
        )
        clf.fit(feat_pool[tr_i], y_act3[tr_i])
        preds = clf.predict(feat_pool[te_i])
        fold_f1s.append(f1_score(y_act3[te_i], preds, average="macro"))
        fold_baccs.append(balanced_accuracy_score(y_act3[te_i], preds))
    return float(np.mean(fold_f1s)), float(np.mean(fold_baccs))

probing_rows = []
for T in tqdm(T_SWEEP_SEC, desc="Trục 3B Context Probing"):
    # Đồng bộ chính xác số frame L_T với Trục 2 & Trục 3 để không lệch khi merge bảng
    half_s = int(round((T / 2.0) * FPS_E2E))
    ks_sym = max(0, CENTER_E2E_FRAME - half_s)
    ke_sym = min(63, CENTER_E2E_FRAME + half_s + 1)
    total_f = ke_sym - ks_sym

    # 1. Cửa sổ đối xứng [-T/2, +T/2]
    f1_sym, bacc_sym = eval_window_probing(ks_sym, ke_sym)

    # 2. Cửa sổ thiên quá khứ (70% trước t*, 30% sau t*)
    pre_len = int(round(total_f * 0.7))
    ks_pre = max(0, min(63 - total_f, CENTER_E2E_FRAME - pre_len))
    ke_pre = ks_pre + total_f
    f1_pre, _ = eval_window_probing(ks_pre, ke_pre)

    # 3. Cửa sổ thiên tương lai (30% trước t*, 70% sau t*)
    pre_len2 = int(round(total_f * 0.3))
    ks_post = max(0, min(63 - total_f, CENTER_E2E_FRAME - pre_len2))
    ke_post = ks_post + total_f
    f1_post, _ = eval_window_probing(ks_post, ke_post)

    probing_rows.append({
        "T_sec": T,
        "frames_e2e": total_f,
        "probe_f1_symmetric": round(f1_sym, 4),
        "probe_bacc_symmetric": round(bacc_sym, 4),
        "probe_f1_pre_biased": round(f1_pre, 4),
        "probe_f1_post_biased": round(f1_post, 4),
    })

df_probe_win = pd.DataFrame(probing_rows)
print("\\n" + "="*90)
print("🎯 TRỤC 3B: CONTEXT-WINDOW PROBING (5-FOLD MATCH-LEVEL GROUPKFOLD MACRO-F1):")
print(df_probe_win.to_string(index=False))
print("="*90)
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c7_code]})

    # ==============================================================================
    # Cell 8: Code - Combined Evidence Plots, Safe Thresholds & Export
    # ==============================================================================
    c8_code = """# ==============================================================================
# Cell 8: [TRỤC 5] ĐỒ THỊ TỔNG HỢP BẰNG CHỨNG, KHUYẾN NGHỊ T* & ĐÓNG GÓI BÁO CÁO
# ==============================================================================
from IPython.display import display, HTML

df_decision = df_energy.merge(df_cka, on=["T_sec", "frames_e2e"]).merge(df_probe_win, on=["T_sec", "frames_e2e"])
df_decision.to_csv(os.path.join(DATA_DIR, "optimal_window_sweep_v2.csv"), index=False)

def safe_first_ge(df, col, thresh):
    sub = df[df[col] >= thresh]
    return sub.iloc[0] if len(sub) > 0 else df.iloc[-1]

row_self_85 = safe_first_ge(df_decision, "self_traj_cka_demeaned", 0.85)
row_self_90 = safe_first_ge(df_decision, "self_traj_cka_demeaned", 0.90)
row_cross_90 = safe_first_ge(df_decision, "rel_cross_cka_pct", 90.0)
row_best_probe = df_decision.loc[df_decision["probe_f1_symmetric"].idxmax()]

best_f1_sym = float(row_best_probe["probe_f1_symmetric"])
row_probe_95pct = safe_first_ge(df_decision, "probe_f1_symmetric", 0.95 * best_f1_sym)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel 1: Match-Demeaned CKA & Excess Energy vs T
axes[0].plot(df_decision["T_sec"], df_decision["self_traj_cka_demeaned"] * 100.0, marker="o", lw=2.5, color="#1565C0", label="Demeaned Self-Trajectory CKA (%)")
axes[0].plot(df_decision["T_sec"], df_decision["rel_cross_cka_pct"], marker="s", lw=2.2, ls="--", color="#00838F", label="Relative Cross-CKA vs Baidu 30s (%)")
axes[0].plot(df_decision["T_sec"], df_decision["excess_vel_energy_e2e_pct"], marker="^", lw=2.2, color="#E65100", label="Excess Velocity Energy Captured (%)")
axes[0].axhline(90.0, color="gray", ls=":", alpha=0.7, label="Ngưỡng 90%")
axes[0].set_title("1. Match-Demeaned CKA & Excess Energy Saturation", fontweight="bold")
axes[0].set_xlabel("Độ dài cửa sổ T (giây)")
axes[0].set_ylabel("Tỷ lệ bảo toàn (%)")
axes[0].set_ylim(0, 105)
axes[0].grid(True, ls=":", alpha=0.6)
axes[0].legend(loc="lower right")

# Panel 2: Direct Context-Window Probing Macro-F1 (Symmetric vs Pre vs Post)
axes[1].plot(df_decision["T_sec"], df_decision["probe_f1_symmetric"], marker="o", lw=2.5, color="#2E7D32", label="Symmetric [-T/2, +T/2]")
axes[1].plot(df_decision["T_sec"], df_decision["probe_f1_pre_biased"], marker="^", lw=1.8, ls="--", color="#7B1FA2", label="Pre-biased (70% Pre / 30% Post)")
axes[1].plot(df_decision["T_sec"], df_decision["probe_f1_post_biased"], marker="v", lw=1.8, ls="-.", color="#D32F2F", label="Post-biased (30% Pre / 70% Post)")
axes[1].axvline(float(row_best_probe["T_sec"]), color="#2E7D32", ls=":", label=f"Peak Probing T*={float(row_best_probe['T_sec']):.0f}s (F1={best_f1_sym:.4f})")
axes[1].set_title("2. Context Probing Macro-F1 (5-Fold Match GroupKFold)", fontweight="bold")
axes[1].set_xlabel("Độ dài cửa sổ T (giây)")
axes[1].set_ylabel("Macro-F1 (3 Action Groups)")
axes[1].grid(True, ls=":", alpha=0.6)
axes[1].legend(loc="lower right")

plt.tight_layout()
plot_path_s = os.path.join(PLOTS_DIR, "02_saturation_and_context_probing.png")
plt.savefig(plot_path_s, dpi=250)
plt.show()

print("="*90)
print("🎯 TỔNG HỢP KHUYẾN NGHỊ CỬA SỔ THỜI GIAN TỪ SỐ LIỆU THỰC TẾ:")
print(f"   • Mốc Demeaned Self-CKA >= 0.85: T = {row_self_85['T_sec']:.0f}s ({int(row_self_85['frames_e2e'])} frames) | Self-CKA = {row_self_85['self_traj_cka_demeaned']:.4f}")
print(f"   • Mốc Demeaned Self-CKA >= 0.90: T = {row_self_90['T_sec']:.0f}s ({int(row_self_90['frames_e2e'])} frames) | Self-CKA = {row_self_90['self_traj_cka_demeaned']:.4f}")
print(f"   • Mốc Cross-CKA >= 90% trần 30s: T = {row_cross_90['T_sec']:.0f}s ({int(row_cross_90['frames_e2e'])} frames) | Raw Cross-CKA = {row_cross_90['cross_traj_cka_demeaned']:.4f}")
print(f"   • Đỉnh Context Probing Macro-F1: T = {row_best_probe['T_sec']:.0f}s ({int(row_best_probe['frames_e2e'])} frames) | F1 = {best_f1_sym:.4f}")
print(f"   • Mốc đạt >= 95% đỉnh Probing:  T = {row_probe_95pct['T_sec']:.0f}s ({int(row_probe_95pct['frames_e2e'])} frames) | F1 = {row_probe_95pct['probe_f1_symmetric']:.4f}")
print("="*90)

final_report = {
    "dataset_sample_size_events": len(df_sampled),
    "dataset_action_events_only": int(np.sum(action_mask)),
    "dataset_non_event_bg": len(X_e2e_bg_seq),
    "velocity_fwhm_over_non_event_bg": {
        "baidu_start_sec": t_start_b,
        "baidu_end_sec": t_end_b,
        "baidu_fwhm_sec": dur_b,
        "baidu_peak_excess_pct": float(np.max(excess_pct_b)),
        "e2e_start_sec": t_start_e,
        "e2e_end_sec": t_end_e,
        "e2e_fwhm_sec": dur_e,
        "e2e_peak_excess_pct": float(np.max(excess_pct_e)),
    },
    "asymmetry_excess_velocity_by_group": asymmetry_by_group,
    "recommendations": {
        "demeaned_self_cka_085_sec": float(row_self_85["T_sec"]),
        "demeaned_self_cka_090_sec": float(row_self_90["T_sec"]),
        "cross_cka_90pct_sec": float(row_cross_90["T_sec"]),
        "probing_peak_sec": float(row_best_probe["T_sec"]),
        "probing_peak_f1": best_f1_sym,
        "probing_95pct_peak_sec": float(row_probe_95pct["T_sec"]),
    },
    "sweep_table": df_decision.to_dict(orient="records")
}

with open(os.path.join(WORKSPACE_DIR, "optimal_temporal_window_report.json"), "w", encoding="utf-8") as f:
    json.dump(final_report, f, indent=2, ensure_ascii=False)

zip_path = "/kaggle/working/optimal_context_window_results_v2"
shutil.make_archive(zip_path, "zip", WORKSPACE_DIR)
zip_file = f"{zip_path}.zip"
zip_size = os.path.getsize(zip_file) / (1024**2)
logger.info(f"Đã đóng gói thành công: {zip_file} ({zip_size:.2f} MB)")

display(HTML(f'''
    <div style="background: #e8f5e9; border: 2px solid #2e7d32; border-radius: 8px; padding: 16px; margin: 15px 0;">
        <h3 style="color: #2e7d32; margin-top: 0;">🎉 BÁO CÁO CỬA SỔ THỜI GIAN TỐI ƯU (V2 CORRECTED) ĐÃ HOÀN TẤT!</h3>
        <p style="margin-bottom: 12px; font-size: 14px; color: #1b5e20;">
            Đã cập nhật Non-Event BG baseline, Match-Demeaned CKA và đường cong Direct Context Probing 5-fold GroupKFold.
        </p>
        <a href="{zip_file}" download="optimal_context_window_results_v2.zip"
           style="display: inline-block; background-color: #2e7d32; color: white; padding: 10px 20px; border-radius: 5px; text-decoration: none; font-weight: bold; font-size: 14px;">
            ⬇️ TẢI GÓI KẾT QUẢ V2 (ZIP) VỀ MÁY TÍNH
        </a>
    </div>
'''))
"""
    cells.append({"cell_type": "code", "metadata": {}, "source": [c8_code]})

    # ==============================================================================
    # Cell 9: Markdown - Scientific Conclusion & Guidelines
    # ==============================================================================
    c9_md = """# 🎯 KẾT LUẬN & HƯỚNG DẪN ĐỌC KẾT QUẢ V2 CHO THỬ NGHIỆM CAPTIONING

1. **Đọc Trục 1 (Velocity Excess vs Non-Event BG):** Xem độ rộng `FWHM` và mức `% vượt nền` thực sự (đã bỏ Min-Max giả và bỏ `attendance`/`funfact`) để thấy xung động của E2E-Spot quanh mốc $t^*$ của `Labels-caption.json`.
2. **Đọc Trục 3 & 3B (Match-Demeaned CKA & Context Probing):**
   * `Self-Trajectory CKA` và `Cross-Trajectory CKA` sau khi trừ mean trận cho biết tốc độ hội tụ cấu trúc quỹ đạo thật.
   * Đường cong **Context Probing Macro-F1 (Symmetric vs Pre-biased vs Post-biased)** trực tiếp trả lời: ở $T$ ngắn mô hình thiếu ngữ cảnh gì, ở $T$ nào đạt đỉnh phân tách, và mở rộng lên $30\\text{s}$ có làm loãng tín hiệu hay không — làm căn cứ chọn dải $T_{\\text{sec}}$ đưa vào ablation thực tế trên GPT-2."""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c9_md]})

    print(">> Đang kiểm tra cú pháp AST cho toàn bộ code cells (Notebook 08 v2)...")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            try:
                ast.parse("".join(c["source"]))
            except SyntaxError as e:
                print(f"❌ Lỗi cú pháp tại Cell {idx + 1}: {e}")
                raise e
    print("✅ Kiểm tra AST thành công: 100% Code cells hợp lệ!")

    notebook_dict = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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
        "nbformat_minor": 0
    }

    out_notebook_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "notebooks", "01_feature_engineering", "03_optimal_context_window_v2.ipynb")
    )
    os.makedirs(os.path.dirname(out_notebook_path), exist_ok=True)
    with open(out_notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2, ensure_ascii=False)
    print(f"🎉 Đã sinh thành công Notebook 08 v2 tại: {out_notebook_path}")


if __name__ == "__main__":
    build_optimal_context_notebook()
