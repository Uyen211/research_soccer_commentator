import os
import json
import ast

def build_label_audit_notebook():
    notebook_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "notebooks", "01_feature_engineering", r"01_audit_labels.ipynb"))
    cells = []

    # ==============================================================================
    # Cell 1: Markdown
    # ==============================================================================
    c1_md = """# 📊 Kiểm Toán Toàn Diện Phân Phối 10 Nhãn SoccerNet-Caption (Train / Valid / Test)
## Đối Chiếu Hệ Thống 10 Lớp v5 với Tập Dữ Liệu Thực Tế (471 Trận Đấu)

Notebook này dùng để thống kê chi tiết và minh bạch số lượng dữ liệu thực tế cho từng nhãn trong 10 nhãn sự kiện của hệ thống **DeLTA + E2E-Spot v5**:
* **Lớp 0**: Background (Nền tĩnh)
* **Lớp 1**: Open Play `""` (Pha bóng sống tấn công: sút bóng, dẫn bóng, ban bật - chiếm 63.96%)
* **Lớp 2**: `corner` (Phạt góc - chiếm 11.85%)
* **Lớp 3**: `substitution` (Thay người - chiếm 7.24%)
* **Lớp 4**: `y-card` (Thẻ vàng - chiếm 5.17%)
* **Lớp 5**: `whistle` (Tiếng còi trọng tài - chiếm 3.84%)
* **Lớp 6**: `soccer-ball` (Bàn thắng / Cú sút / Bàn phản lưới `soccer-ball-own` - chiếm 3.89%)
* **Lớp 7**: `injury` (Chấn thương - chiếm 1.28%)
* **Lớp 8**: `penalty` (Phạt đền / `penalty-missed` - chiếm 0.53%)
* **Lớp 9**: `r-card` (Thẻ đỏ trực tiếp / 2 thẻ vàng `yr-card` - chiếm 0.26%)
* **Lớp 10**: `time` (Bù giờ / Hết giờ - chiếm 1.98%)

Hỗ trợ chạy tự động cả trên môi trường máy cục bộ (nếu đã có folder labels) hoặc trên **Kaggle / Colab** (tự động tải gộp nhãn siêu tốc)."""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [c1_md]})

    # ==============================================================================
    # Cell 2: Setup & Import
    # ==============================================================================
    c2_code = """# ==============================================================================
# Cell 1: THIẾT LẬP MÔI TRƯỜNG & TẢI GỘP NHÃN CHÍNH THỨC
# ==============================================================================
import os, sys, json, glob
from collections import Counter, defaultdict
import pandas as pd

# Cài đặt nếu chạy trên Kaggle/Colab
try:
    import SoccerNet
    from huggingface_hub import snapshot_download
except ImportError:
    os.system("pip install -q SoccerNet huggingface_hub pandas tabulate")
    from huggingface_hub import snapshot_download

try:
    from SoccerNet.Downloader import getListGames, SoccerNetDownloader
except ImportError:
    try:
        from SoccerNet.utils import getListGames
        from SoccerNet.Downloader import SoccerNetDownloader
    except ImportError:
        from SoccerNet.Evaluation.utils import getListGames
        from SoccerNet.Downloader import SoccerNetDownloader

# Đường dẫn nhãn
LOCAL_DIR_LABELS = "model-nghien-cuu/src/eda/output/soccernet_caption"
KAGGLE_DIR_LABELS = "/tmp/SoccerNet"

if os.path.exists(LOCAL_DIR_LABELS):
    ROOT_LABELS = LOCAL_DIR_LABELS
    print(f"📁 Sử dụng thư mục nhãn cục bộ có sẵn: {ROOT_LABELS}")
else:
    ROOT_LABELS = KAGGLE_DIR_LABELS
    print(f"📥 Đang đồng bộ nhãn SoccerNet-Caption từ HF Hub vào: {ROOT_LABELS}...")
    try:
        snapshot_download(repo_id="SoccerNet/SN-Labels", repo_type="dataset", allow_patterns="*Labels-caption.json", local_dir=ROOT_LABELS)
        print("   ✅ Tải gộp nhãn thành công qua HF Snapshot!")
    except Exception:
        try:
            downloader = SoccerNetDownloader(LocalDirectory=ROOT_LABELS)
            for sp in ["train", "valid", "test"]:
                downloader.downloadGames(files=["Labels-caption.json"], task="caption", split=[sp], verbose=False)
            print("   ✅ Tải gộp nhãn thành công qua SoccerNetDownloader!")
        except Exception as e:
            print(f"   ℹ️ Thông báo: {e}")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c2_code]})

    # ==============================================================================
    # Cell 3: Logic Mapping & Thống Kê Phân Phối
    # ==============================================================================
    c3_code = """# ==============================================================================
# Cell 2: ĐỐI CHIẾU HỆ THỐNG 10 LỚP VỚI CÁC SPLIT (TRAIN / VALID / TEST)
# ==============================================================================
SOCCERNET_CAPTION_CLASSES = [
    "background",
    "",             # Lớp 1: Open Play (63.96%)
    "corner",       # Lớp 2: 11.85%
    "substitution", # Lớp 3: 7.24%
    "y-card",       # Lớp 4: 5.17%
    "whistle",      # Lớp 5: 3.84%
    "soccer-ball",  # Lớp 6: 3.89% (Bàn thắng + Phản lưới)
    "injury",       # Lớp 7: 1.28%
    "penalty",      # Lớp 8: 0.53% (Phạt đền + Penalty hỏng)
    "r-card",       # Lớp 9: 0.26% (Thẻ đỏ trực tiếp + 2 thẻ vàng)
    "time"          # Lớp 10: 1.98% (Hết giờ / Bù giờ)
]

def map_label_to_class(raw_label):
    \"\"\"Ánh xạ chuẩn mực bao bọc toàn bộ các sub-tags và edge-cases vào 10 lớp chính.\"\"\"
    if raw_label is None or raw_label == "" or raw_label == '""':
        return 1
    raw = str(raw_label).strip().lower()
    if raw == "yr-card" or raw == "yellow->red card" or "yellow->red" in raw:
        return 9
    if raw == "penalty-missed":
        return 8
    if raw == "soccer-ball-own":
        return 6
    for idx in range(2, len(SOCCERNET_CAPTION_CLASSES)):
        cls_name = SOCCERNET_CAPTION_CLASSES[idx]
        if raw == cls_name or cls_name in raw:
            return idx
    return 1

# Lấy danh sách trận theo split
splits = {
    "Train": getListGames(split=["train"], task="caption"),
    "Valid": getListGames(split=["valid"], task="caption"),
    "Test":  getListGames(split=["test"],  task="caption")
}

print("="*85)
print(f"⚽ TỔNG QUAN TRẬN ĐẤU: Train={len(splits['Train'])} | Valid={len(splits['Valid'])} | Test={len(splits['Test'])} | Tổng={len(splits['Train'])+len(splits['Valid'])+len(splits['Test'])} trận")
print("="*85)

stats_by_split = {sp: Counter() for sp in splits}
raw_tags_by_split = {sp: Counter() for sp in splits}
total_annotations_by_split = {sp: 0 for sp in splits}

for sp, games in splits.items():
    for game in games:
        g_norm = game.replace("\\\\", "/").strip("/")
        # Thử tìm file json
        candidates = [
            os.path.join(ROOT_LABELS, g_norm, "Labels-caption.json"),
            os.path.join(ROOT_LABELS, game, "Labels-caption.json")
        ]
        label_file = None
        for c in candidates:
            if os.path.exists(c):
                label_file = c
                break
        
        if not label_file:
            continue
            
        try:
            with open(label_file, "r", encoding="utf-8") as f:
                anns = json.load(f).get("annotations", [])
                for ann in anns:
                    raw = ann.get("label", "")
                    cls_id = map_label_to_class(raw)
                    stats_by_split[sp][cls_id] += 1
                    raw_tags_by_split[sp][raw] += 1
                    total_annotations_by_split[sp] += 1
        except Exception:
            pass
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c3_code]})

    # ==============================================================================
    # Cell 4: Render Bảng Thống Kê Chi Tiết
    # ==============================================================================
    c4_code = """# ==============================================================================
# Cell 3: BẢNG THỐNG KÊ CHI TIẾT SỐ LƯỢNG MẪU MỖI LỚP (TRAIN / VALID / TEST)
# ==============================================================================
rows = []
total_all = sum(total_annotations_by_split.values())

for cls_id in range(1, 11):
    c_name = SOCCERNET_CAPTION_CLASSES[cls_id]
    display_name = f'Lớp {cls_id:02d}: <Open Play "">' if c_name == "" else f'Lớp {cls_id:02d}: {c_name}'
    
    n_train = stats_by_split["Train"][cls_id]
    n_val   = stats_by_split["Valid"][cls_id]
    n_test  = stats_by_split["Test"][cls_id]
    n_total = n_train + n_val + n_test
    pct     = (n_total / total_all * 100) if total_all > 0 else 0
    
    rows.append({
        "Lớp (Class ID & Name)": display_name,
        "Train (Số mẫu)": f"{n_train:,}",
        "Valid (Số mẫu)": f"{n_val:,}",
        "Test (Số mẫu)": f"{n_test:,}",
        "Tổng Toàn Bộ": f"{n_total:,}",
        "Tỷ lệ (%)": f"{pct:.2f}%"
    })

# Hàng Tổng cộng
rows.append({
    "Lớp (Class ID & Name)": "👉 TỔNG CỘNG TẤT CẢ",
    "Train (Số mẫu)": f"{total_annotations_by_split['Train']:,}",
    "Valid (Số mẫu)": f"{total_annotations_by_split['Valid']:,}",
    "Test (Số mẫu)": f"{total_annotations_by_split['Test']:,}",
    "Tổng Toàn Bộ": f"{total_all:,}",
    "Tỷ lệ (%)": "100.00%"
})

df_summary = pd.DataFrame(rows)
try:
    from IPython.display import display
    print("\\n📊 BẢNG PHÂN PHỐI SỐ LƯỢNG DỮ LIỆU CÁC LỚP TRÊN SOCCERNET-CAPTION:")
    display(df_summary)
except Exception:
    print(df_summary.to_string(index=False))
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c4_code]})

    # ==============================================================================
    # Cell 5: Chi tiết các nhãn phụ (Edge-cases)
    # ==============================================================================
    c5_code = """# ==============================================================================
# Cell 4: PHÂN TÍCH CHI TIẾT CÁC NHÃN BIÊN (EDGE CASES & SUB-TAGS)
# ==============================================================================
print("\\n" + "="*85)
print("🔍 BÁO CÁO CÁC SUB-TAGS VÀ NHÃN HIẾM GẶP TRÊN TOÀN BỘ 471 TRẬN:")
print("="*85)

combined_raw = Counter()
for sp in splits:
    combined_raw.update(raw_tags_by_split[sp])

for tag, count in combined_raw.most_common():
    mapped_cls = map_label_to_class(tag)
    cls_name = SOCCERNET_CAPTION_CLASSES[mapped_cls]
    c_str = '<Open Play "">' if cls_name == "" else cls_name
    print(f"• Tag: {repr(tag):<20} | Số lượng: {count:>5d} ({count/total_all*100:>5.2f}%) | Ánh xạ vào: Lớp {mapped_cls:02d} ({c_str})")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [c5_code]})

    notebook = {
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

    print(">> Đang kiểm tra cú pháp AST cho notebook kiểm toán nhãn...")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            try:
                ast.parse(src)
                print(f"   ✅ Cell {idx}: Hợp lệ 100%!")
            except SyntaxError as e:
                print(f"   ❌ Cell {idx} LỖI CÚ PHÁP: {e}")
                raise e

    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    print(f"\n🎉 [HOÀN TẤT] Đã tạo thành công Notebook kiểm toán nhãn tại:\n   👉 {notebook_path}")

if __name__ == "__main__":
    build_label_audit_notebook()
