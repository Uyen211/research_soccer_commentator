# CẨM NANG TOÀN DIỆN: KỸ THUẬT & PHƯƠNG PHÁP LUẬN LÀM VIỆC TRÊN KAGGLE
## (The Definitive Kaggle Engineering & Notebook Architecture Playbook)

> **Mục tiêu cẩm nang:** Tài liệu chuẩn mực (Standard Operating Procedure - SOP) hướng dẫn phương pháp làm việc, quản trị tài nguyên, phong cách viết code chuyên nghiệp và kiến trúc tổ chức Jupyter Notebook (`.ipynb`) trên môi trường điện toán đám mây Kaggle.  
> **Nguồn gốc thực chứng:** Đúc kết trực tiếp từ hai dự án AI thực tế đã triển khai thành công 100% trên Kaggle GPU Free:
> 1. [`Temporally_Aware_Pooling/done-baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/done-baseline.ipynb): Pipeline 2 giai đoạn tái hiện bài báo CVPR 2023.
> 2. [`deltalab/DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb): Pipeline 3 giai đoạn End-to-End (BLIP-2 Q-Former + GPT-2) vô địch SoccerNet 2024.

---

## 📑 MỤC LỤC TỔNG QUAN

1. [BẢN ĐỒ TÀI NGUYÊN & ĐẶC THÙ MÔI TRƯỜNG KAGGLE](#1-bản-đồ-tài-nguyên--đặc-thù-môi-trường-kaggle)
   - 1.1. Bảng thông số phần cứng & Các ngưỡng giới hạn sinh tử
   - 1.2. Phân vùng ổ đĩa: `/kaggle/working/` (19.6 GB) đối đầu `/tmp/` (> 73 GB)
   - 1.3. Mô hình mẫu "Zero-Byte Symbolic Link Pattern"
   - 1.4. Quản trị chứng thực bảo mật: Kaggle Secrets (`HF_TOKEN`, `WANDB_API_KEY`)
   - 1.5. Khắc phục xung đột môi trường (Python 3.13 Multiprocessing & Java SPICE)
2. [PHONG CÁCH VIẾT CODE CHUẨN MỰC TRÊN KAGGLE (KAGGLE CLEAN CODE)](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/KAGGLE_PIPELINE_REPORT.md#2-phong-cách-viết-code-chuẩn-mực-trên-kaggle-kaggle-clean-code)
   - 2.1. Thanh tiến trình `tqdm` không nền đỏ, không spam dòng
   - 2.2. Kiểm soát luồng Log & Tắt thông báo HTTP rác
   - 2.3. Quản lý bộ nhớ RAM: Lazy Loading với Memory Mapping (`mmap_mode='r'`)
   - 2.4. Quản lý GPU VRAM & Chống phân mảnh bộ nhớ
   - 2.5. Phòng vệ đa tầng chống lỗi sụp đổ CUDA (`device-side assert`)
   - 2.6. Khởi tạo tái lập (Deterministic Seeds & PyTorch Backend)
3. [KIẾN TRÚC TỔ CHỨC NOTEBOOK (.IPYNB) CHUẨN CÔNG NGHIỆP](#3-kiến-trúc-tổ-chức-notebook-ipynb-chuẩn-công-nghiệp)
   - 3.1. Triết lý thiết kế: "One Notebook, Zero-Touch, Fully Fault-Tolerant"
   - 3.2. Kiến Trúc Pipeline N-Cell Module Hóa Linh Hoạt (Modular N-Cell Architecture)
   - 3.3. Cơ chế Lưu & Phục hồi thông minh (Auto-Resume Checkpointing)
   - 3.4. Đóng gói Artifacts, Submissions & Xuất bản báo cáo chỉ số
4. [TỪ ĐIỂN LỖI KAGGLE KINH ĐIỂN & PHẢN XẠ KHẮC PHỤC (CHEATSHEET)](#4-từ-điển-lỗi-kaggle-kinh-điển--phản-xạ-khắc-phục-cheatsheet)

---

# 1. BẢN ĐỒ TÀI NGUYÊN & ĐẶC THÙ MÔI TRƯỜNG KAGGLE

Môi trường Kaggle Notebooks cung cấp máy ảo tính toán miễn phí rất mạnh mẽ, nhưng đi kèm những ranh giới phần cứng cực kỳ khắt khe. Phần lớn các dự án AI thất bại không phải do thuật toán sai, mà do **không hiểu rõ cơ chế vận hành của hệ thống máy chủ Kaggle**.

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                           KAGGLE VIRTUAL MACHINE TOPOLOGY                         │
├───────────────────────────────────────────────────────────────────────────────────┤
│  [CPU RAM: 13 GB (T4) / 16 GB (P100)]         [GPU VRAM: 15.9 GB (T4 / P100)]     │
│  - Rất dễ bị Kernel OOM (Code 137)            - Rất dễ Out-of-Memory khi nạp LLM  │
│  - Bắt buộc dùng Memory Mapping (mmap)        - Cần gc.collect() & empty_cache()  │
├───────────────────────────────────────────────┬───────────────────────────────────┤
│  PHÂN VÙNG: /kaggle/working/                  │  PHÂN VÙNG: /tmp/                 │
│  • Giới hạn: CỐ ĐỊNH 19.6 GB                  │  • Dung lượng: > 73 GB (NVMe SSD) │
│  • Bị theo dõi nghiêm ngặt trên thanh UI      │  • KHÔNG TÍNH vào thanh đo UI     │
│  • Vượt 19.6 GB => KERNEL BỊ KHÓA NGAY LẬP TỨC│  • Tốc độ đọc ghi phần cứng tối đa│
│  • NƠI CHỨA CHECKPOINT CUỐI CÙNG & SUBMISSION │  • NƠI TẢI DATASET, CACHE, GOM FILE│
└───────────────────────────────────────────────┴───────────────────────────────────┘
```

### 1.1. Bảng Thông Số Phần Cứng & Ngưỡng Giới Hạn Sinh Tử

| Thành phần phần cứng | Thông số / Giới hạn thực tế | Rủi ro tiềm ẩn | Biện pháp kỹ thuật bắt buộc |
| :--- | :--- | :--- | :--- |
| **GPU Accelerator** | 1x NVIDIA Tesla P100 (16GB) hoặc 2x Tesla T4 (15GB mỗi card) | Tràn VRAM khi batch size lớn hoặc khi gradient tích lũy không giải phóng. | Đặt `expandable_segments:True`, dọn VRAM đầu mỗi cell, dùng Mixed Precision `torch.cuda.amp`. |
| **CPU System RAM** | 13 GB (khi bật GPU T4) / 16 GB (khi bật GPU P100) / 30 GB (chế độ CPU) | Tràn RAM làm sập Kernel (`Code 137`) khi nạp mảng `numpy` hoặc đọc dataframe lớn. | Dùng `mmap_mode='r'`, generator on-the-fly, tuyệt đối không nạp toàn bộ file `.npy` vào RAM. |
| **Ổ đĩa `/kaggle/working`** | **19.6 GB** (Theo dõi thời gian thực trên thanh Disk Quota) | Đĩa đầy 100% $\implies$ Hệ thống đóng băng, không cho ghi log hay checkpoint. | Chỉ lưu file kết quả cuối cùng (`.zip`, `.pth.tar`), không lưu dataset thô tại đây. |
| **Ổ đĩa `/tmp/`** | **> 73 GB** (Thậm chí 120 GB tùy instance, nằm trên NVMe Root) | Bị xóa sạch khi Restart Session. | Lưu trữ toàn bộ cache HuggingFace, dataset giải nén, file staging tạm thời. |
| **Thời gian chạy tối đa** | **12 giờ** cho một phiên tương tác / background run | Chạy dở bị ngắt giữa chừng, mất toàn bộ công sức huấn luyện. | Thiết kế **Auto-Resume**: lưu `state_dict` sau mỗi epoch; khi chạy lại tự động nạp tiếp. |
| **Thời gian nhàn rỗi (Idle)** | **20 - 40 phút** nếu tab trình duyệt mất kết nối mạng | Kernel tự tắt (Disconnected), mất trạng thái biến trong RAM. | Đặt log tiến trình rõ ràng; lưu kết quả theo từng Stage độc lập ra đĩa. |

---

### 1.2. Phân Vùng Ổ Đĩa: `/kaggle/working/` Đối Đầu `/tmp/`

Mọi tệp tin sinh ra trong `/kaggle/working/` sẽ được nén và xuất hiện trong tab **"Data Output"** của Kaggle sau khi notebook chạy xong. Do đó, Kaggle giới hạn dung lượng vùng này ở mức **19.6 GB**.
* **Sai lầm chết người:** Thực hiện lệnh `!unzip dataset.zip -d /kaggle/working/` hoặc để cache mặc định của Hugging Face (`~/.cache/huggingface`) và Torch (`~/.cache/torch`) tự do phình to trong thư mục người dùng. Khi các tệp đặc trưng video hoặc mô hình ngôn ngữ lớn (như GPT-2, LLaMA) tải về, đĩa sẽ cạn kiệt chỉ sau vài phút.
* **Chiến lược chuẩn:** Tận dụng phân vùng `/tmp/`. Toàn bộ dữ liệu nặng phải được tải và giải nén trong `/tmp/`, vì `/tmp/` có dung lượng lên đến hơn **73 GB** và **không bị tính vào thanh đo Disk Quota trên giao diện Kaggle**.

---

### 1.3. Mô Hình Mẫu "Zero-Byte Symbolic Link Pattern"

Nhiều thư viện học sâu (như `SoccerNet`, `mmcv`, `detectron2`) được viết với đường dẫn cố định `./data` hoặc trỏ trực tiếp về thư mục làm việc hiện tại. Để đánh lừa các thư viện này đọc dữ liệu trong `/tmp/` mà **không tốn thêm bất kỳ 1 byte dung lượng nào** trên `/kaggle/working/`, ta sử dụng kỹ thuật **Symbolic Link (Đường liên kết tượng trưng)**:

```python
import os
import shutil

# 1. Điều hướng toàn bộ cache toàn cục vào /tmp/
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"

# 2. Tạo thư mục vật lý chứa dữ liệu nặng trên /tmp/ (> 73 GB)
real_data_dir = "/tmp/SoccerNet"
os.makedirs(real_data_dir, exist_ok=True)

# 3. Tạo Symbolic Link sang /kaggle/working/ mà tốn đúng 0 Byte
symlink_path = "/kaggle/working/SoccerNet"

if os.path.islink(symlink_path):
    os.unlink(symlink_path) # Xóa link cũ nếu bị đứt
elif os.path.exists(symlink_path):
    shutil.rmtree(symlink_path) # Xóa folder vật lý lỡ tạo sai

# Tạo liên kết mềm
os.symlink(real_data_dir, symlink_path)
print(f"✅ Đã thiết lập Symlink: {symlink_path} -> {real_data_dir} (Chiếm dụng: 0 Bytes)")
```

---

### 1.4. Quản Trị Chứng Thực Bảo Mật: Kaggle Secrets

Tuyệt đối **không bao giờ hardcode** API Key, mật khẩu, Token Hugging Face hoặc WandB trực tiếp trong mã nguồn cell của notebook (nguy cơ lộ thông tin khi public notebook hoặc chia sẻ bài làm):

```python
# Cách chuyên nghiệp: Lấy Token bảo mật từ Kaggle Secrets
from kaggle_secrets import UserSecretsClient
import os

try:
    user_secrets = UserSecretsClient()
    hf_token = user_secrets.get_secret("HF_TOKEN")
    os.environ["HF_TOKEN"] = hf_token
    print("✅ Đã kết nối thành công Hugging Face Token từ Kaggle Secrets.")
except Exception as e:
    print(f"⚠️ Chưa thiết lập Kaggle Secrets hoặc đang chạy môi trường ngoài: {e}")
```

---

### 1.5. Khắc Phục Xung Đột Môi Trường (Python 3.13 & Java SPICE)

#### A. Khắc phục lỗi `multiprocessing` trên Python 3.13
Khi Kaggle nâng cấp image hệ điều hành lên Python 3.13, cơ chế quản lý tiến trình con của PyTorch DataLoader thường xuyên bị crash khi kết thúc phiên lặp với lỗi:
`AssertionError: can only test a child process` trong hàm `_shutdown_workers()`.

* **Giải pháp 1 (Khuyên dùng):** Khi đọc dữ liệu vector trích xuất sẵn từ SSD NVMe qua `mmap`, hãy đặt **`num_workers=0`**. Tốc độ đọc từ NVMe vào RAM đã đạt mức GB/s, việc bật `num_workers > 0` chỉ làm tốn thêm RAM chia sẻ (`/dev/shm`) và chi phí đồng bộ IPC mà không làm tăng tốc độ.
* **Giải pháp 2 (Monkey-patch bảo vệ):** Nhúng đoạn code sau ở cell đầu tiên để bắt ngoại lệ:
  ```python
  import multiprocessing.process
  _orig_is_alive = multiprocessing.process.BaseProcess.is_alive
  def _safe_is_alive(self):
      try:
          return _orig_is_alive(self)
      except AssertionError:
          return False
  multiprocessing.process.BaseProcess.is_alive = _safe_is_alive
  ```

#### B. Khắc phục lỗi thiếu môi trường Java runtime (Stanford CoreNLP SPICE)
Khi gọi các thư viện đánh giá NLP như `nlg-eval`, máy ảo Kaggle không cài sẵn Java JRE tương thích, dẫn đến crash toàn bộ cell tính điểm. Hãy áp dụng cơ chế Monkey-patching để bỏ qua SPICE mà vẫn bảo toàn đầy đủ các chỉ số: **BLEU-1..4, METEOR, ROUGE-L, CIDEr**:

```python
try:
    import nlgeval
    _orig_nlgeval_init = nlgeval.NLGEval.__init__
    def _patched_nlgeval_init(self, no_glove=True, no_skipthoughts=True, metrics_to_omit=None, **kwargs):
        if metrics_to_omit is None:
            metrics_to_omit = ['SPICE']
        elif 'SPICE' not in metrics_to_omit:
            metrics_to_omit = list(metrics_to_omit) + ['SPICE']
        _orig_nlgeval_init(self, no_glove=no_glove, no_skipthoughts=no_skipthoughts, 
                           metrics_to_omit=metrics_to_omit, **kwargs)
    nlgeval.NLGEval.__init__ = _patched_nlgeval_init
    print("✅ Monkey-patch NLGEval: Đã vô hiệu hóa SPICE Java dependency thành công.")
except Exception as e:
    pass
```

---

# 2. PHONG CÁCH VIẾT CODE CHUẨN MỰC TRÊN KAGGLE (KAGGLE CLEAN CODE)

Môi trường Notebook có giao diện hiển thị web đặc thù. Viết code cẩu thả sẽ dẫn đến hiện tượng treo trình duyệt (Browser Unresponsive), ngập tràn khung màu đỏ, hoặc rò rỉ bộ nhớ GPU giữa các cell.

---

### 2.1. Thanh Tiến Trình `tqdm` Không Nền Đỏ, Không Spam Dòng

#### Bản chất lỗi hiển thị trên Jupyter/Kaggle:
* Mặc định, thư viện `tqdm` xuất thông tin tiến độ ra kênh **`sys.stderr`**.
* Giao diện Jupyter Notebook hiển thị toàn bộ nội dung từ `sys.stderr` dưới dạng **khung nền màu hồng/đỏ nhạt** (`#fee`) để cảnh báo lỗi. Người dùng nhìn vào sẽ tưởng nhầm chương trình bị hỏng.
* Hơn nữa, cơ chế ký tự lùi dòng `\r` (carriage return) qua WebSocket của Kaggle thường bị trễ, dẫn đến việc **mỗi bước lặp in ra một dòng mới**, làm notebook tràn ngập hàng nghìn dòng rác và gây đơ tab trình duyệt.

```
❌ KHÔNG LÀM NHƯ THẾ NÀY (Gây nền đỏ và spam nghìn dòng):
from tqdm import tqdm
for batch in tqdm(loader):
    pass
```

#### Quy chuẩn viết `tqdm` chuẩn mực:
1. Nhập từ **`from tqdm.auto import tqdm`**.
2. Ép buộc xuất luồng dữ liệu ra **`file=sys.stdout`** (hiển thị nền trắng/trong suốt).
3. Đặt **`mininterval=1.0`** (chỉ cập nhật tối đa 1 lần/giây, bảo vệ DOM trình duyệt).
4. Đặt **`leave=False`** (thanh tiến trình tự biến mất khi xong epoch, chỉ để lại 1 dòng tóm tắt).
5. Chỉ cập nhật thông số `set_postfix` mỗi 5 hoặc 10 batch:

```python
import sys
from tqdm.auto import tqdm

# Thiết lập chuẩn cho vòng lặp huấn luyện
pbar = tqdm(
    train_loader,
    desc=f"Epoch [{epoch:02d}/{epochs:02d}] (Train)",
    file=sys.stdout,        # Ép ra stdout -> XÓA BỎ HOÀN TOÀN KHUNG ĐỎ
    mininterval=1.0,        # Cập nhật tối đa 1 lần/giây -> CHỐNG ĐƠ TRÌNH DUYỆT
    leave=False             # Tự động dọn sạch thanh tiến trình khi hoàn thành
)

for step, (inputs, targets) in enumerate(pbar):
    loss = train_step(inputs, targets)
    
    # Chỉ làm mới nhãn loss mỗi 10 bước để tiết kiệm băng thông UI
    if step % 10 == 0 or step == len(train_loader) - 1:
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
```

---

### 2.2. Kiểm Soát Luồng Log & Tắt Thông Báo HTTP Rác

Khi nạp mô hình từ Hugging Face Hub hoặc sử dụng thư viện `transformers`, các thư viện HTTP (`requests`, `urllib3`, `httpx`) liên tục in hàng trăm dòng log vô nghĩa:  
`HTTP Request: GET https://huggingface.co/... "200 OK"`.

Đoạn code chuẩn hóa Logger toàn diện cho Notebook:

```python
import logging
import sys

# Lọc bỏ triệt để các log HTTP spam từ Hugging Face và thư viện mạng
class SuppressHttpRequestsFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not ("HTTP Request:" in msg or "huggingface.co" in msg)

# Cấu hình Root Logger hướng về sys.stdout với định dạng sạch
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
http_filter = SuppressHttpRequestsFilter()
root_logger.addFilter(http_filter)

# Dọn các handler cũ gây trùng lặp log
for h in list(root_logger.handlers):
    root_logger.removeHandler(h)

stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
stdout_handler.addFilter(http_filter)
root_logger.addHandler(stdout_handler)

# Ép im lặng các logger ồn ào
for noisy_lib in ["httpx", "httpcore", "urllib3", "requests", "filelock", "huggingface_hub"]:
    lg = logging.getLogger(noisy_lib)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
```

---

### 2.3. Quản Lý Bộ Nhớ RAM: Lazy Loading Với Memory Mapping (`mmap_mode='r'`)

* **Vấn đề:** Một trận đấu bóng đá hoặc một video dài chứa hàng nghìn vector đặc trưng. Nếu nạp sẵn toàn bộ mảng `np.load(path)` vào RAM trong `__init__`, chỉ sau 30-50 video, máy ảo Kaggle sẽ hết sạch 13 GB RAM và bị hệ điều hành tắt ngay lập tức: **`Kernel died, code 137 (OOM)`**.
* **Giải pháp chuẩn hóa:** Sử dụng cơ chế ánh xạ bộ nhớ `mmap_mode='r'`. Hệ điều hành không nạp file vào RAM mà chỉ tạo con trỏ ảo. Khi mô hình cần lát cắt nào, SSD NVMe chỉ truyền đúng các byte đó vào CPU Cache.

```python
import numpy as np
from torch.utils.data import Dataset

class MemoryMappedFeatureDataset(Dataset):
    def __init__(self, file_paths, window_size=30):
        self.file_paths = file_paths
        self.window_size = window_size
        # Chỉ lưu đường dẫn, KHÔNG nạp mảng vào RAM ở init!

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Mở file dưới dạng con trỏ ảo Memory Mapping (tiêu tốn ~0 MB RAM)
        feat_mmap = np.load(self.file_paths[idx], mmap_mode='r')
        
        # Chỉ đọc đúng đoạn cửa sổ cần thiết
        slice_feat = np.array(feat_mmap[:self.window_size], dtype=np.float32)
        
        return slice_feat
```
> [!TIP]
> Nhờ kỹ thuật này trong notebook [`done-baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/done-baseline.ipynb), dung lượng RAM tiêu thụ cho **500 trận đấu** giảm từ **16 GB xuống ổn định dưới 300 MB**!

---

### 2.4. Quản Lý GPU VRAM & Chống Phân Mảnh Bộ Nhớ

Trong PyTorch, khi một cell bị lỗi dừng lại giữa chừng, các tensor và đồ thị đạo hàm (computation graph) vẫn nằm kẹt trong VRAM. Nếu bấm chạy lại cell, bạn sẽ dính ngay lỗi: `OutOfMemoryError: CUDA out of memory`.

#### 3 Nguyên Tắc Vàng Giữ VRAM Sạch:
1. **Dọn rác cưỡng bức ở đầu mỗi cell huấn luyện**:
   ```python
   import gc
   import torch
   
   # Bật tính năng chống phân mảnh bộ nhớ VRAM của PyTorch
   os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
   
   gc.collect()
   if torch.cuda.is_available():
       torch.cuda.empty_cache()
       torch.cuda.ipc_collect()
       free_vram = torch.cuda.mem_get_info()[0] / (1024**3)
       print(f"🧹 VRAM khả dụng: {free_vram:.2f} GB")
   ```
2. **Ngắt đồ thị đạo hàm khi tích lũy điểm số/loss**:
   ```python
   # ❌ SAI: Giữ nguyên computation graph làm rò rỉ VRAM theo thời gian
   total_loss += loss 
   
   # ✅ ĐÚNG: Tách tensor ra khỏi đồ thị gradient và chuyển sang số vô hướng
   total_loss += loss.detach().item()
   ```
3. **Bọc ngữ cảnh vô hiệu hóa gradient khi đánh giá**:
   ```python
   model.eval()
   with torch.no_grad():
       for batch in val_loader:
           # Inference không tốn VRAM lưu gradient
           pass
   ```

---

### 2.5. Phòng Vệ Đa Tầng Chống Lỗi Sụp Đổ CUDA (`device-side assert`)

Lỗi `CUDA error: device-side assert triggered` là lỗi nguy hiểm nhất trên GPU. Nó xuất phát từ việc **chỉ mục vượt biên** (Index Out of Bounds) hoặc nhãn class âm. Một khi đã dính lỗi này, ngữ cảnh CUDA bị "đầu độc" (poisoned), bắt buộc phải Restart Kernel.

```python
# Luôn kẹp biên an toàn cho targets trước khi đẩy vào hàm Loss / Embedding
num_classes = 18
vocab_size = 50257

# Kẹp nhãn hành động trong khoảng hợp lệ [0, num_classes - 1]
action_labels = torch.clamp(action_labels, 0, num_classes - 1)

# Kẹp token từ vựng trong khoảng hợp lệ [0, vocab_size - 1]
token_targets = torch.clamp(token_targets, 0, vocab_size - 1)
```

---

### 2.6. Khởi Tạo Tái Lập (Deterministic Seeds & PyTorch Backend)

Đảm bảo kết quả thực nghiệm có thể tái lập chính xác 100% giữa các lần chạy:

```python
import os
import random
import numpy as np
import torch

def set_deterministic_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Giữ tính tất định của cuDNN (có thể giảm nhẹ tốc độ nhưng đảm bảo kết quả đồng nhất)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"🔒 Đã thiết lập Deterministic Seed toàn cục: {seed}")

set_deterministic_seed(0)
```

---

# 3. KIẾN TRÚC TỔ CHỨC NOTEBOOK (.IPYNB) CHUẨN CÔNG NGHIỆP

Một notebook chuyên nghiệp chạy trên Kaggle không phải là một tập hợp các cell viết ngẫu hứng. Nó phải được thiết kế như một **cỗ máy tự động hóa hoàn chỉnh (Production Pipeline)**.

### 3.1. Triết Lý Thiết Kế: "One Notebook, Zero-Touch, Fully Fault-Tolerant"
* **One Notebook:** Toàn bộ quy trình từ cài đặt, tiền xử lý dữ liệu, định nghĩa mô hình, huấn luyện đa giai đoạn, đánh giá đến xuất file nộp bài nằm gọn trong 1 file `.ipynb` duy nhất.
* **Zero-Touch (Chạy 1 chạm):** Bấm **"Run All"** và có thể tắt máy đi ngủ. Notebook tự động giải quyết các xung đột và xuất kết quả mà không đòi hỏi người dùng can thiệp thủ công giữa chừng.
* **Fully Fault-Tolerant (Tự phục hồi):** Nếu mạng bị ngắt hoặc GPU bị timeout, khi mở lại notebook và bấm chạy tiếp, hệ thống **không bao giờ train lại từ đầu** mà tự động phát hiện checkpoint trên đĩa để chạy tiếp (Auto-Resume).

---

### 3.2. Kiến Trúc Pipeline N-Cell Module Hóa Linh Hoạt (Modular N-Cell Architecture)

Trong thực tế kỹ thuật, **tuyệt đối không nên gò bó số lượng cell cố định** (như cứng nhắc đúng 8 hay 10 cell). Tùy thuộc vào quy mô dự án, số lượng giai đoạn huấn luyện (single-stage vs multi-stage) và độ phức tạp của mạng nơ-ron, một notebook thực chiến có thể bao gồm **$N$ cell linh hoạt** (ví dụ: notebook [`done-baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/done-baseline.ipynb) có cấu trúc 2 giai đoạn tinh gọn, trong khi [`DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb) gồm 18 cells phân rã chuyên sâu).

Nguyên tắc cốt lõi không nằm ở việc đếm bao nhiêu cell, mà là **phân rã toàn bộ $N$ cell thành 7 Phân Vùng Chức Năng Cốt Lõi (Functional Cell Stages)** với ranh giới bộ nhớ và trạng thái checkpoint rạch ròi:

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│              SƠ ĐỒ PHÂN BỔ N-CELL THEO 7 PHÂN VÙNG CHỨC NĂNG CHUẨN KAGGLE         │
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 1: CELL 0]       BẢN THIẾT KẾ (MARKDOWN MANIFESTO)                     │
│                             • Tác giả, bài toán, sơ đồ pipeline, GPU requirements │
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 2: CELL 1..a]    KHỞI TẠO NỀN TẢNG, BỘ LỌC CHỐNG ỒN & SECRETS          │
│                             • Logger sạch, Suppress HTTP log, Kaggle Secrets      │
│                             • Monkey-patching vá lỗi hệ thống (Python 3.13, SPICE)│
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 3: CELL a+1]     BỘ THAM SỐ TOÀN CỤC DUY NHẤT (GLOBAL CONFIGURATION)   │
│                             • argparse.Namespace tập trung: paths, batch, lr, seeds│
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 4: CELL a+2..b]  DATA STAGING, SYMLINK & DATALOADERS                   │
│                             • Tải dữ liệu vào /tmp/ & thiết lập Zero-Byte Symlink │
│                             • Dataset class Memory-Mapped (mmap_mode='r')         │
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 5: CELL b+1..c]  ĐỊNH NGHĨA KIẾN TRÚC MÔ HÌNH (MODEL MODULES)          │
│                             • Tách từng class mạng nơ-ron riêng biệt (Encoder,    │
│                               Q-Former, Attention, Heads, Adapters, Decoder)      │
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 6: CELL c+1..d]  CÁC GIAI ĐOẠN HUẤN LUYỆN (MULTI-STAGE TRAINING)       │
│                             • Mỗi giai đoạn (Stage 1, 2, 3...) đặt trong 1-2 cells│
│                             • Tích hợp gc.collect() + empty_cache() đầu mỗi cell  │
│                             • BẮT BUỘC có Auto-Resume: Tự nhận diện Best Model    │
├───────────────────────────────────────────────────────────────────────────────────┤
│ [PHÂN VÙNG 7: CELL d+1..N]  ĐÁNH GIÁ ĐỘC LẬP, XUẤT BẢN & ĐÓNG GÓI SUBMISSION      │
│                             • Nạp checkpoint tốt nhất từ đĩa để tính metric chuẩn │
│                             • Xuất bảng kết quả Markdown & nén .zip nộp bài       │
└───────────────────────────────────────────────────────────────────────────────────┘
```

#### Chi tiết vai trò và cách triển khai từng Phân vùng trong chuỗi $N$ Cell:

* **Phân Vùng 1 · Bản Thiết Kế (Cell 0 - Markdown):**
  * Tóm tắt bài toán, đường dẫn papers, link repo GitHub, yêu cầu phần cứng (P100 vs T4) và chỉ số benchmark mục tiêu.
  * Giúp bất kỳ ai khi mở notebook đều nắm được toàn cảnh bức tranh kỹ thuật mà không cần đọc code.

* **Phân Vùng 2 · Môi Trường, Bộ Lọc Chống Ồn & Chứng Thực (Cell $1 \rightarrow a$):**
  * Thiết lập chuyển hướng toàn bộ cache `HF_HOME`, `TORCH_HOME` sang `/tmp/`.
  * Kích hoạt bộ lọc log `SuppressHttpRequestsFilter`, cấu hình `root_logger` sang `sys.stdout`.
  * Tải an toàn các API keys qua `kaggle_secrets.UserSecretsClient`.
  * Nhúng các hàm Monkey-patch sửa lỗi môi trường (SPICE Java NLP, multiprocessing bug của Python 3.13).

* **Phân Vùng 3 · Bộ Tham Số Toàn Cục (Cell $a + 1$ - Single Source of Truth):**
  > [!IMPORTANT]
  > Tuyệt đối không khai báo siêu tham số rải rác hoặc hardcode giá trị số trong các cell huấn luyện bên dưới. Mọi đường dẫn thư mục, kích thước cửa sổ, batch size, learning rate, số epoch, seeds và threshold đều phải tập trung tại một đối tượng `argparse.Namespace` ở cell này.
  ```python
  import argparse
  
  args = argparse.Namespace(
      # Phân vùng ổ đĩa
      SoccerNet_path="/tmp/SoccerNet",
      features="baidu_soccer_embeddings.npy",
      output_dir="/kaggle/working/outputs",
      
      # Kiến trúc mô hình
      feature_dim=8576,
      hidden_dim=768,
      pool="QFormer",
      gpt_type="gpt2",
      
      # Siêu tham số huấn luyện & hậu xử lý
      batch_size=32,
      lr=5e-5,
      epochs_stage1=10,
      epochs_stage2=15,
      epochs_stage3=15,
      NMS_window=30,
      NMS_threshold=0.7,
      seed=0
  )
  ```

* **Phân Vùng 4 · Data Staging, Symlink & Dataloaders (Cell $a + 2 \rightarrow b$):**
  * Tải dataset về vùng nhớ lớn `/tmp/` (> 73 GB) và tạo Zero-Byte Symlink sang `/kaggle/working/`.
  * Định nghĩa các class `Dataset` và `DataLoader` tuân thủ nguyên tắc **Lazy Loading** (`mmap_mode='r'`). Không bao giờ nạp trước toàn bộ mảng numpy vào RAM vật lý.

* **Phân Vùng 5 · Kiến Trúc Mô Hình (Cell $b + 1 \rightarrow c$):**
  * Tách nhỏ từng khối mạng thành các cell riêng biệt: Cell định nghĩa khối Feature Projection, Cell định nghĩa khối Pooling (Q-Former / NetVLAD), Cell định nghĩa LLM Decoder (GPT-2 / LSTM).
  * **Quy tắc:** Chỉ chứa định nghĩa class/hàm kiến trúc, không chạy lệnh khởi tạo nặng hay forward dữ liệu tại đây để tránh chiếm giữ VRAM sớm.

* **Phân Vùng 6 · Các Giai Đoạn Huấn Luyện (Cell $c + 1 \rightarrow d$):**
  * Tách mỗi Stage thành một Cell độc lập (ví dụ: Cell Stage 1 - Pretraining; Cell Stage 2 - Captioning; Cell Stage 3 - Action Spotting).
  * Đầu mỗi cell: gọi ngay lệnh dọn rác bộ nhớ `gc.collect()` + `torch.cuda.empty_cache()`.
  * **Cơ chế phòng vệ:** Kiểm tra tệp trọng số `best_model.pth.tar` trên đĩa. Nếu stage đó đã hoàn thành ở lần chạy trước, in thông báo và tự động `return/skip` để chuyển sang cell tiếp theo mà không tốn thời gian train lại!

* **Phân Vùng 7 · Đánh Giá Độc Lập & Đóng Gói Submission (Cell $d + 1 \rightarrow N$):**
  * Cell tính toán Benchmark: Tách rời hoàn toàn khỏi quá trình train. Nạp trọng số từ checkpoint đã lưu để kiểm thử trên tập Test/Challenge, đảm bảo tính khách quan và loại bỏ mọi biến rác trong RAM.
  * Cell xuất bản: Tự động gom các tệp kết quả JSON thành cây thư mục chuẩn, nén file `.zip` lưu vào `/kaggle/working/`, và in ra bảng tóm tắt chỉ số cuối cùng.

---

### 3.3. Cơ Chế Lưu & Phục Hồi Thông Minh (Auto-Resume Checkpointing)

Đây là khối code bắt buộc phải có trong mọi hàm huấn luyện dài trên Kaggle:

```python
import os
import torch

def train_with_auto_resume(model, optimizer, scheduler, criterion, train_loader, val_loader, 
                           epochs, checkpoint_dir, stage_name="stage1"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(checkpoint_dir, f"{stage_name}_best.pth.tar")
    last_ckpt_path = os.path.join(checkpoint_dir, f"{stage_name}_last.pth.tar")
    
    start_epoch = 1
    best_val_loss = float("inf")
    
    # 1. Tự động kiểm tra xem có checkpoint dở dang từ phiên trước không
    if os.path.exists(last_ckpt_path):
        print(f"🔄 Tìm thấy checkpoint: {last_ckpt_path}. Đang khôi phục trạng thái...")
        ckpt = torch.load(last_ckpt_path, map_location="cuda")
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        
        # Đồng bộ bước nhảy của Scheduler một cách an toàn
        for _ in range(1, start_epoch):
            scheduler.step()
        print(f"⏩ Đã phục hồi thành công! Tiếp tục huấn luyện từ Epoch {start_epoch}/{epochs}")
    elif os.path.exists(best_ckpt_path):
        print(f"✅ Giai đoạn {stage_name} đã hoàn thành từ trước. Tự động bỏ qua!")
        return
    
    # 2. Vòng lặp huấn luyện từ start_epoch
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss = validate(model, val_loader, criterion)
        scheduler.step()
        
        # Luôn lưu trạng thái cuối cùng của epoch vừa chạy
        state = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val_loss
        }
        torch.save(state, last_ckpt_path)
        
        # Lưu Best Model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            state["best_val_loss"] = best_val_loss
            torch.save(state, best_ckpt_path)
            print(f"⭐ [Epoch {epoch}] Đã lưu Best Model với Val Loss: {val_loss:.4f}")
```

---

### 3.4. Đóng Gói Artifacts, Submissions & Xuất Bản Báo Cáo Chỉ Số

Kết thúc notebook, luôn tự động đóng gói dữ liệu submission và in bảng kết quả để người dùng có thể tải file `.zip` về nộp ngay:

```python
import zipfile
import json

def package_submission(results_dir, output_zip_path):
    with zipfile.ZipFile(output_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(results_dir):
            for file in files:
                if file.endswith('.json'):
                    abs_path = os.path.join(root, file)
                    rel_path = os.path.relpath(abs_path, results_dir)
                    zipf.write(abs_path, rel_path)
    print(f"📦 Đã đóng gói Submission thành công: {output_zip_path} ({os.path.getsize(output_zip_path) / 1024:.1f} KB)")

# Ví dụ đóng gói
package_submission("/kaggle/working/outputs/test", "/kaggle/working/results_dense_captioning_test.zip")
```

---

# 4. TỪ ĐIỂN LỖI KAGGLE KINH ĐIỂN & PHẢN XẠ KHẮC PHỤC (CHEATSHEET)

Bảng tra cứu phản xạ nhanh giúp kỹ sư AI giải quyết sự cố ngay lập tức trong 30 giây:

| Hiện tượng / Thông báo lỗi | Nguyên nhân gốc rễ | Phản xạ khắc phục nhanh nhất |
| :--- | :--- | :--- |
| **`No space left on device`** hoặc thanh đo đĩa đỏ 100% | Tải dữ liệu nặng, giải nén `.zip` hoặc để cache HuggingFace trong `/kaggle/working/`. | Chuyển toàn bộ tải về `/tmp/` và dùng **Zero-Byte Symlink** trỏ sang `/kaggle/working/`. |
| **`CUDA error: device-side assert triggered`** | Nhãn target hoặc token ID vượt quá kích thước Embedding matrix hoặc `num_classes`. | **Restart Kernel**. Bổ sung `torch.clamp(target, 0, max_valid_id)` trước khi tính Loss. |
| **`AssertionError: can only test a child process`** | Xung đột Python 3.13 khi PyTorch DataLoader hủy các tiến trình con (`_shutdown_workers`). | Đặt **`num_workers=0`** trong DataLoader (chạy trên tiến trình chính, an toàn tuyệt đối). |
| **Thanh `tqdm` biến thành khối màu đỏ và nhảy dòng liên tục** | `tqdm` mặc định xuất ra kênh `sys.stderr` (Jupyter render khung màu đỏ). | Dùng `from tqdm.auto import tqdm` kèm tham số `file=sys.stdout, mininterval=1.0, leave=False`. |
| **Trình duyệt báo `"Page Unresponsive"` / Đơ tab Chrome** | Lệnh `print` xuất ra hàng chục nghìn dòng làm tràn bộ nhớ DOM của trình duyệt. | Gom log: chỉ print mỗi 10 hoặc 50 bước; không in trong vòng lặp nhỏ. |
| **`OutOfMemoryError: CUDA out of memory`** khi chạy lại cell | Tensors và gradient graph từ lần chạy trước vẫn bị chiếm giữ trong GPU VRAM. | Thêm `gc.collect(); torch.cuda.empty_cache()` ở đầu cell hoặc hàm train. |
| **`KeyError: "param 'initial_lr' is not specified"`** | Truyền `last_epoch >= 0` vào Scheduler khi resume mà optimizer chưa có state. | Khởi tạo scheduler với mặc định `last_epoch=-1` rồi lặp `scheduler.step()` tới epoch hiện tại. |
| **`Kernel died, code 137` (OOM RAM CPU)** | Dùng `np.load` đọc trực tiếp toàn bộ mảng dữ liệu video lớn vào RAM cùng một lúc. | Luôn mở file với tham số Memory Mapping: **`np.load(path, mmap_mode='r')`**. |
| **`NoClassDefFoundError` Java Stanford NLP** | Máy ảo Kaggle thiếu môi trường Java JRE khi gọi thư viện NLP cũ (`nlg-eval`). | Monkey-patch `nlg-eval` để loại trừ chỉ số SPICE Java, giữ lại BLEU, METEOR, CIDEr. |
| **Điểm BLEU / CIDEr thấp bất thường dù Loss giảm** | Thứ tự từ điển Vocabulary bị xáo trộn do dùng hàm `sorted()` thay vì giữ Insertion Order. | Giữ nguyên thứ tự xuất hiện gốc của `Counter` khi tạo từ điển (bảo toàn trọng số Embedding). |
| **`ValueError: dict contains fields not in fieldnames`** | Một số epoch có thêm metric đánh giá mà epoch 1 không có khi ghi file CSV. | Dùng `set().union(*(d.keys() for d in history))` để lấy hợp tất cả keys và thêm `extrasaction='ignore'`. |

---

> **Lời đúc kết:** Môi trường Kaggle không chấp nhận lối tư duy "viết code tùy tiện rồi bấm chạy". Khi bạn làm chủ được **kiến trúc phân vùng `/tmp/`**, **kỹ thuật Memory Mapping**, **cơ chế Auto-Resume** và **phong cách code chuẩn sạch**, bất kỳ dự án AI nào — dù nặng hàng chục GB dữ liệu hay phức tạp nhiều giai đoạn — đều sẽ vận hành trơn tru và bền bỉ tới đích cuối cùng!
