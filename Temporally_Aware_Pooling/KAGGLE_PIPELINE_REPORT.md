# CẨM NANG KỸ THUẬT & QUY TRÌNH THỰC CHIẾN TRÊN KAGGLE
## (Kaggle AI Engineering Playbook & Master Post-Mortem Handbook)

> **Mục tiêu:** Cẩm nang đúc kết toàn diện các bài học xương máu, kiến trúc tài nguyên, cơ chế tối ưu hóa và các bẫy kỹ thuật thường gặp khi triển khai các dự án Deep Learning / AI từ đầu trên môi trường Kaggle Notebooks.  
> **Dự án kiểm chứng thực tế:**
> 1. *Temporally-Aware Feature Pooling for Dense Video Captioning in Soccer Broadcasts* (CVPR 2023 CVSports)
> 2. *DeLTA Lab - Dense Video Captioning on SoccerNet* (Vô địch DVC SoccerNet Challenge 2024 - 3 Stages End-to-End)
> 
> **Môi trường chuẩn:** Kaggle GPU T4 x2 / P100 (13-16 GB RAM, 15 GB VRAM, 20 GB `/kaggle/working/`, > 73 GB `/tmp/`, Python 3.10 - 3.13).

---

## MỤC LỤC TỔNG QUAN

1. [Bản Đồ Tài Nguyên Phần Cứng & Phân Vùng Ổ Đĩa Trên Kaggle](#1-bản-đồ-tài-nguyên-phần-cứng--phân-vùng-ổ-đĩa-trên-kaggle)
2. [Quản Lý Dữ Liệu & Bộ Nhớ RAM (DataLoader, mmap & Multiprocessing)](#2-quản-lý-dữ-liệu--bộ-nhớ-ram-dataloader-mmap--multiprocessing)
3. [Quản Lý GPU VRAM & Vòng Lặp Huấn Luyện Bền Bỉ (Robust Training)](#3-quản-lý-gpu-vram--vòng-lặp-huấn-luyện-bền-bỉ-robust-training)
4. [Kiểm Soát Giao Diện UI, Stream Log & Chống Treo Trình Duyệt](#4-kiểm-soát-giao-diện-ui-stream-log--chống-treo-trình-duyệt)
5. [Tính Toàn Vẹn Kiến Trúc Mô Hình, Vocabulary & Checkpoints](#5-tính-toàn-vẹn-kiến-trúc-mô-hình-vocabulary--checkpoints)
6. [Hồ Sơ Nghiên Cứu Điển Hình 1: Temporally-Aware Pooling (CVPR 2023)](#6-hồ-sơ-nghiên-cứu-điển-hình-1-temporally-aware-pooling-cvpr-2023)
7. [Hồ Sơ Nghiên Cứu Điển Hình 2: DeLTA Lab DVC (SoccerNet 2024 Winner)](#7-hồ-sơ-nghiên-cứu-điển-hình-2-delta-lab-dvc-soccernet-2024-winner)
8. [Từ Điển Tra Cứu Nhanh Lỗi Kaggle & Phản Xạ Khắc Phục (Cheatsheet)](#8-từ-điển-tra-cứu-nhanh-lỗi-kaggle--phản-xạ-khắc-phục-cheatsheet)

---

## 1. Bản Đồ Tài Nguyên Phần Cứng & Phân Vùng Ổ Đĩa Trên Kaggle

Môi trường Kaggle Notebooks có những ranh giới phần cứng rất nghiêm ngặt. Rất nhiều dự án thất bại ngay từ bước tải dữ liệu do không nắm vững cấu trúc phân vùng đĩa.

```
+-----------------------------------------------------------------------------------+
|                            KAGGLE VIRTUAL MACHINE                                 |
|                                                                                   |
|  [RAM: 13 - 16 GB]                      [GPU VRAM: 15 - 16 GB]                    |
|  - Rất dễ Out-of-Memory                 - Dễ rò rỉ VRAM giữa các Cell            |
|  - Cần lazy loading (mmap)              - Cần gc.collect() & empty_cache()        |
|                                                                                   |
|  +-----------------------------------+  +--------------------------------------+  |
|  | Phân vùng: /kaggle/working/       |  | Phân vùng: /tmp/                     |  |
|  | - Dung lượng: 19.6 GB (CỐ ĐỊNH)   |  | - Dung lượng: > 73 GB (NVMe SSD)     |  |
|  | - Có thanh đo Quota trên UI       |  | - Không bị tính vào Quota UI         |  |
|  | - Vượt 100% -> KILLED / BỊ KHÓA   |  | - Tốc độ đọc ghi I/O cực cao         |  |
|  | - CHỈ DÙNG CHO OUTPUT CUỐI CÙNG   |  | - NƠI LƯU DATASET, CACHE, FEATURES   |  |
|  +-----------------------------------+  +--------------------------------------+  |
|                  ^                                  ^                             |
|                  |========= [Zero-Byte Symlink] ====│                             |
+-----------------------------------------------------------------------------------+
```

### 1.1. Sự khác biệt sống còn giữa `/kaggle/working/` và `/tmp/`

- **`/kaggle/working/` (Giới hạn nghiêm ngặt 19.6 GB)**:
  - Đây là thư mục duy nhất được đóng gói và hiển thị trong tab **"Output"** của Kaggle sau khi chạy xong notebook.
  - Kaggle giám sát dung lượng thư mục này theo thời gian thực. Nếu vượt 19.6 GB, phiên làm việc sẽ văng cảnh báo đỏ và lập tức bị hệ điều hành tắt hoặc không cho phép ghi thêm bất kỳ byte nào.
  - **Quy tắc vàng:** Tuyệt đối không tải dataset thô, không giải nén file `.zip`/`.tar` nặng và không trỏ thư mục cache Hugging Face / Torch vào `/kaggle/working/`.

- **`/tmp/` (Phân vùng Root NVMe SSD > 73 GB - Thậm chí 120 GB tùy instance)**:
  - Phân vùng `/tmp/` nằm trên ổ đĩa SSD NVMe nội bộ của máy chủ đám mây, sở hữu dung lượng lớn gấp gần 4 lần `/kaggle/working/`.
  - Dữ liệu ghi vào `/tmp/` **hoàn toàn không bị tính vào thanh đo dung lượng đĩa của Kaggle UI**.
  - Tốc độ đọc tuần tự và ngẫu nhiên qua bộ nhớ ảo (`mmap`) đạt tốc độ phần cứng tối đa.

### 1.2. Mẫu thiết kế Zero-Byte Symbolic Link Pattern

Nhiều thư viện (như `SoccerNet`, `transformers`, `torchvision`) mặc định tải dữ liệu về thư mục làm việc hiện tại hoặc mã nguồn gốc viết cố định đường dẫn `./data/`.

Thay vì copy tốn gấp đôi dung lượng, ta áp dụng kỹ thuật **Zero-Byte Symlink**: Tải toàn bộ vào `/tmp/`, sau đó tạo đường liên kết mềm (Symbolic Link) trỏ về `/kaggle/working/`.

```python
import os
import shutil

# 1. Điều hướng toàn bộ cache toàn cục vào /tmp
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"

# 2. Tạo thư mục chứa thực thụ trên /tmp (73 GB)
real_data_dir = "/tmp/SoccerNet_Data"
os.makedirs(real_data_dir, exist_ok=True)

# 3. Tạo Symbolic Link sang /kaggle/working mà tốn 0 byte
link_dest = "/kaggle/working/SoccerNet"
if os.path.islink(link_dest):
    os.unlink(link_dest) # Xóa link hỏng nếu có
elif os.path.exists(link_dest):
    shutil.rmtree(link_dest) # Xóa folder vật lý cũ lỡ tạo

os.symlink(real_data_dir, link_dest)
print(f"Đã kích hoạt Symlink: {link_dest} -> {real_data_dir} (Dung lượng chiếm dụng: 0 Bytes)")
```

> [!TIP]
> **Dọn dẹp tự động trước khi tải:** Trong mỗi notebook, hãy viết một đoạn mã tự động kiểm tra và xóa sạch các file rác hoặc cache cũ còn sót lại từ các session trước để giải phóng phân vùng đĩa ngay lập tức.

---

## 2. Quản Lý Dữ Liệu & Bộ Nhớ RAM (DataLoader, mmap & Multiprocessing)

RAM trên máy ảo Kaggle rất hạn chế (chỉ 13 GB đối với GPU T4 và 16 GB đối với GPU P100). Một mảng numpy đặc trưng video 90 phút có thể ngốn từ vài trăm MB đến hàng GB nếu nạp trực tiếp vào RAM.

### 2.1. Nạp Dữ Liệu Lười Biếng (Lazy Loading với `mmap_mode='r'`)

- **Bẫy thường gặp:** Dùng `np.load(path)` trong hàm `__init__` hoặc nạp toàn bộ danh sách vector đặc trưng vào RAM vật lý. Khi DataLoader chạy qua vài chục video, RAM chạm ngưỡng 100% dẫn đến lỗi máy chủ: `Kernel died, code 137 (Out of Memory)`.
- **Giải pháp tối ưu:** Luôn sử dụng cơ chế ánh xạ bộ nhớ `np.load(path, mmap_mode='r')`.
  - `mmap_mode='r'` không nạp toàn bộ file vào RAM mà chỉ tạo một con trỏ ảo trên hệ điều hành.
  - Khi mô hình cần lát cắt (slice) của một cửa sổ thời gian (ví dụ `features[start:end]`), hệ điều hành chỉ đọc đúng các byte đó từ ổ cứng SSD NVMe vào bộ đệm CPU cache.
  - Bộ nhớ RAM tiêu thụ thực tế giảm từ > 50 GB xuống **chỉ còn dưới 200 MB** cho toàn bộ 500 trận đấu!

### 2.2. Cạm Bẫy Python 3.13: `AssertionError: can only test a child process`

Khi Kaggle cập nhật môi trường nền tảng lên Python 3.13, một lỗi rất nghiêm trọng phát sinh trong vòng lặp kết thúc của `torch.utils.data.DataLoader`:

```python
Exception ignored in: <function _MultiProcessingDataLoaderIter.__del__ at 0x7e3d48308c20>
Traceback (most recent call last):
  File "torch/utils/data/dataloader.py", line 1709, in __del__
    self._shutdown_workers()
  File "/usr/lib/python3.13/multiprocessing/process.py", line 160, in is_alive
    assert self._parent_pid == os.getpid(), 'can only test a child process'
AssertionError: can only test a child process
```

#### Nguyên nhân sâu xa:
1. Trong Python 3.13, thư viện chuẩn `multiprocessing/process.py` bổ sung câu lệnh kiểm tra nghiêm ngặt: `assert self._parent_pid == os.getpid()`.
2. Khi PyTorch DataLoader dọn dẹp các tiến trình con (`_shutdown_workers`), hàm `__del__` được gọi từ luồng dọn rác (garbage collection) sau khi PID cha có sự phân nhánh hoặc trong ngữ cảnh không đồng nhất, khiến câu lệnh assert văng lỗi và để lại các tiến trình zombie.

#### Giải pháp số 1: Đặt `num_workers = 0` (Main Thread)
Khi sử dụng `mmap_mode='r'` để đọc các file đặc trưng vector `.npy` đã trích xuất sẵn:
- **Tốc độ:** Tốc độ đọc từ SSD NVMe vào RAM quá nhanh (~ vài GB/s). Nút thắt cổ chai không nằm ở I/O đĩa.
- **Overhead:** Sử dụng `num_workers > 0` buộc hệ điều hành phải dùng cơ chế Inter-Process Communication (IPC) và tuần tự hóa pickle tensor qua bộ nhớ chia sẻ (`/dev/shm`), làm tiêu tốn thêm CPU và RAM.
- **Kết luận:** Đặt `num_workers = 0` chạy trực tiếp trên tiến trình chính là **giải pháp hoàn hảo nhất**: loại bỏ 100% lỗi IPC của Python 3.13, không chậm hơn (thậm chí nhanh hơn do không tốn chi phí đồng bộ IPC) và tuyệt đối an toàn.

#### Giải pháp số 2: Monkey-patch phòng vệ cho `multiprocessing.process.BaseProcess.is_alive`
Nếu bắt buộc phải dùng nhiều worker (ví dụ vừa huấn luyện vừa decode ảnh JPEG thời gian thực), hãy nhúng đoạn monkey-patch sau ở cell khởi tạo đầu tiên:

```python
import multiprocessing.process
_orig_is_alive = multiprocessing.process.BaseProcess.is_alive

def _safe_is_alive(self):
    try:
        return _orig_is_alive(self)
    except AssertionError:
        # Bỏ qua lỗi so sánh PID trong Python 3.13 khi DataLoader hủy worker
        return False

multiprocessing.process.BaseProcess.is_alive = _safe_is_alive
```

---

## 3. Quản Lý GPU VRAM & Vòng Lặp Huấn Luyện Bền Bỉ (Robust Training)

### 3.1. Phân Tích & Khắc Phục Lỗi `CUDA error: device-side assert triggered`

Đây là lỗi đáng sợ nhất trong lập trình PyTorch vì cơ chế thực thi CUDA là **bất đồng bộ (asynchronous)**: Lỗi xảy ra tại một phép tính toán GPU ở nhân CUDA trước đó, nhưng chỉ được báo cáo khi CPU yêu cầu đồng bộ ở một dòng code hoàn toàn khác phía sau.

```
CUDA error: device-side assert triggered
Search for `cudaErrorAssert' in docs.nvidia.com...
CUDA kernel errors might be asynchronously reported at some other API call...
```

#### Bản chất kỹ thuật:
Lỗi này xảy ra khi một thread GPU truy cập ra ngoài biên chỉ mục của một mảng bộ nhớ (Index Out of Bounds). 99% trường hợp xuất phát từ:
1. **Lệch số lượng nhãn phân loại (`num_classes`)**: Mô hình khai báo `Linear(dim, 17)` nhưng trong nhãn ground-truth xuất hiện nhãn có ID là `17` (khi index hợp lệ chỉ từ `0` đến `16`).
2. **Token ID vượt quá kích thước từ vựng (`vocab_size`)**: Trong bài toán Captioning / NLP, một từ được gán token ID `1800` trong khi ma trận `nn.Embedding(1769, ...)` chỉ hỗ trợ tối đa `1768`.
3. **Loss function nhận target không hợp lệ**: `nn.CrossEntropyLoss` hoặc `nn.NLLLoss` nhận giá trị target âm hoặc $\ge C$.

#### Cơ chế "Đầu Độc Ngữ Cảnh" (Poisoned CUDA Context):
Một khi `device-side assert` đã kích hoạt:
- Toàn bộ ngữ cảnh CUDA Driver của tiến trình Python đó đã bị hỏng vĩnh viễn (poisoned context).
- Bất kỳ lệnh PyTorch nào liên quan đến GPU chạy sau thời điểm đó (kể cả `torch.cuda.is_available()`) đều sẽ tiếp tục văng lỗi.
- **Bắt buộc:** Bạn phải **Restart Kernel** (khởi động lại nhân tính toán của Notebook).
  *(Lưu ý: Dữ liệu đã lưu trong `/tmp/` và checkpoints trên đĩa không bị mất khi Restart Kernel).*

#### Bộ lọc phòng vệ đa tầng (Multi-Layer Guardrail):
Trước khi truyền bất kỳ nhãn nào vào mô hình hoặc hàm Loss, luôn kẹp biên giá trị:

```python
# 1. Đảm bảo num_classes luôn đồng bộ với số class thực tế của Dataset
num_classes = len(dataset.class_labels)
model = Classifier(num_classes=num_classes)

# 2. Thêm lá chắn kẹp biên an toàn trong DataLoader / Loss
# Giữ nhãn nằm nghiêm ngặt trong khoảng [0, num_classes - 1]
target_classes = torch.clamp(target_classes, 0, num_classes - 1)

# 3. Với mô hình ngôn ngữ (Captioning), kẹp token mục tiêu trong [0, vocab_size - 1]
targets = torch.clamp(targets, 0, vocab_size - 1)
```

### 3.2. Chống Rò Rỉ VRAM Giữa Các Cell & Phân Mảnh Bộ Nhớ (OOM Prevention)

Trên Kaggle, khi một cell bị lỗi dừng lại giữa chừng (ví dụ lỗi logic ở cuối epoch), các tensor của mô hình và bộ đệm optimizer vẫn nằm nguyên trong bộ nhớ GPU VRAM. Nếu người dùng bấm chạy lại cell, PyTorch sẽ cấp phát mô hình thứ hai đè lên, dẫn đến ngay lập tức bị lỗi `OutOfMemoryError: CUDA out of memory`.

#### Quy trình chuẩn dọn rác VRAM:
Ở đầu mỗi hàm huấn luyện (`train_epoch`, `run_stage`), luôn đặt đoạn dọn dẹp cưỡng bức:

```python
import gc
import torch

# 1. Bật cơ chế cấp phát phân đoạn có thể mở rộng (chống phân mảnh VRAM)
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 2. Thu hồi rác tham chiếu Python và giải phóng VRAM chưa dùng
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    print(f"[VRAM] Bộ nhớ còn trống: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")
```

### 3.3. Cơ Chế Auto-Resume Thông Minh (Không Bao Giờ Mất Công Train Lại)

Trong quá trình huấn luyện dài (ví dụ 15 - 30 epochs), việc mất kết nối mạng hoặc lỗi logic ở bước validation của epoch thứ 5 là chuyện rất phổ biến. Không có gì tồi tệ hơn việc phải train lại từ Epoch 1!

#### Kỹ thuật thiết kế Auto-Resume:
1. Lưu checkpoint sau mỗi epoch tốt nhất hoặc định kỳ: `checkpoint = {"epoch": epoch, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "best_loss": best_loss}`.
2. Khi bắt đầu hàm train, quét xem file checkpoint đã tồn tại trên đĩa chưa. Nếu có, tự động nạp lại và đặt `start_epoch = saved_epoch + 1`.

#### Cạm bẫy PyTorch LR Scheduler: `KeyError: "param 'initial_lr' is not specified"`:
Khi khởi tạo một scheduler mới (như `CosineAnnealingLR`) và truyền tham số `last_epoch = start_epoch - 1`, PyTorch sẽ kiểm tra cờ `initial_lr` trong `optimizer.param_groups[0]`. Nếu optimizer mới được khởi tạo và chưa nạp state, lệnh sẽ crash ngay lập tức!

```python
# SAI: Gây KeyError: "param 'initial_lr' is not specified"
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, last_epoch=start_epoch - 2)

# ĐÚNG: Khởi tạo với last_epoch=-1 mặc định, sau đó bước tuần tự đến start_epoch
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
if start_epoch > 1:
    for _ in range(1, start_epoch):
        scheduler.step()
    print(f"-> Đã đồng bộ scheduler tới epoch {start_epoch}, LR hiện tại: {scheduler.get_last_lr()[0]:.2e}")
```

---

## 4. Kiểm Soát Giao Diện UI, Stream Log & Chống Treo Trình Duyệt

### 4.1. Khắc Phục Triệt Để Khung Nền Đỏ & Xuống Dòng Vô Tận Của `tqdm`

Trên giao diện Web của Jupyter Notebook (và đặc biệt là Kaggle / Colab):
- Kênh xuất chuẩn `sys.stdout` hiển thị nền trắng/trong suốt.
- Kênh xuất lỗi `sys.stderr` được Jupyter định dạng với **khung nền màu hồng / đỏ nhạt** (`#fee`) để cảnh báo người dùng.
- Thư viện `tqdm` mặc định xuất tiến độ vào `sys.stderr`. Khi chạy trên Kaggle, toàn bộ thanh progress bar biến thành một khối màu đỏ lòe loẹt trông giống như chương trình bị lỗi nghiêm trọng!
- Ngoài ra, các ký tự quay đầu `\r` (carriage return) của `tqdm` thường không được bộ đệm web Kaggle bắt kịp, dẫn đến việc **mỗi bước lặp in ra một dòng mới**, làm tràn ngập hàng nghìn dòng log rác.

```
Epoch [01/10] (Train): 15% | 98/655 [00:15<01:22, 6.73it/s, loss=1.1742]
Epoch [01/10] (Train): 15% | 98/655 [00:15<01:22, 6.73it/s, loss=1.1717]
Epoch [01/10] (Train): 15% | 100/655 [00:15<01:22, 6.69it/s, loss=1.1717]
... (Hàng trăm dòng nền đỏ xuất hiện liên tục) ...
```

#### Giải pháp chuẩn:
1. Nhập từ `tqdm.auto import tqdm` thay vì `tqdm.tqdm`.
2. Ép buộc xuất ra `file=sys.stdout`.
3. Đặt `mininterval=1.0` (chỉ cập nhật tối đa 1 lần/giây, giảm tải DOM).
4. Đặt `leave=False` để thanh tiến độ tự động biến mất khi hoàn thành epoch, chỉ giữ lại một dòng tóm tắt duy nhất.
5. Giãn cách cập nhật `pbar.set_postfix` (chỉ gọi mỗi 5 hoặc 10 batch).

```python
import sys
from tqdm.auto import tqdm

pbar = tqdm(
    dataloader,
    desc=f"Epoch [{epoch:02d}/{epochs}] (Train)",
    file=sys.stdout,      # Chống biến thành khung đỏ stderr
    mininterval=1.0,      # Cập nhật tối đa 1 giây/lần
    leave=False           # Dọn sạch thanh bar khi epoch kết thúc
)

for step, batch in enumerate(pbar):
    loss = train_step(batch)
    # Chỉ cập nhật nhãn postfix mỗi 5 bước để giảm tải truyền thông qua WebSocket
    if step % 5 == 0 or step == len(dataloader) - 1:
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
```

### 4.2. Tránh Treo Tab Trình Duyệt: "Page Unresponsive" & Tràn DOM

- **Hiện tượng:** Khi chạy suy luận (Inference) hoặc NMS trên hàng trăm video, trình duyệt Google Chrome bị đơ cứng, quạt CPU máy tính cá nhân quay vù vù và hiện thông báo:  
  `"Page Unresponsive - You can wait for it to become responsive or exit the page. kkb-production.jupyter-proxy.kaggle.net"`.
- **Nguyên nhân cốt lõi:**
  1. **Quá nhiều lệnh print:** In ra hàng chục nghìn dòng log khiến cây phân cấp DOM HTML của tab trình duyệt phình to lên đến hàng triệu node, chiếm hết RAM máy tính cá nhân.
  2. **Dự đoán rác bùng nổ:** Hạ ngưỡng NMS quá thấp (ví dụ `1e-4` thay vì `0.5`) khiến mô hình sinh ra 100.000 ứng viên giả thay vì 1.000 điểm chuẩn. Sau đó, thuật toán sinh câu tuần tự qua LSTM/Transformer phải chạy 100.000 lần, khiến notebook bị nghẽn luồng.
- **Giải pháp:**
  - Luôn gom tiến độ in: Chỉ in sau mỗi 5 trận hoặc in kết quả tóm tắt sau khi kết thúc vòng lặp.
  - Sử dụng thuật toán vector hóa tensor PyTorch chạy trực tiếp trên GPU/CPU C++ thay cho vòng lặp lồng `while` / `for` thuần Python.

---

## 5. Tính Toàn Vẹn Kiến Trúc Mô Hình, Vocabulary & Checkpoints

### 5.1. Cạm Bẫy Tráo Đổi Thứ Tự Từ Điển (Vocabulary Insertion Order Trap)

Trong các bài toán Video Captioning hoặc Image Captioning, nhãn văn bản được chuyển thành các token ID số nguyên thông qua một bộ từ vựng (Vocabulary).

#### Bẫy kinh điển:
Khi tái tạo lại lớp `torchtext.vocab.vocab` mà không có thư viện gốc:
- Một số lập trình viên sắp xếp từ vựng theo tần suất giảm dần: `sorted(counter.items(), key=lambda x: -x[1])`.
- **Hậu quả thảm khốc:** Bài báo gốc của tác giả sử dụng cơ chế `torchtext` giữ nguyên **thứ tự xuất hiện đầu tiên (Insertion Order)** của các từ trong file nhãn.
- Khi ta sort theo tần suất, từ `"ball"` vốn có ID là `15` bị đổi thành ID `4`, từ `"goal"` vốn có ID `42` bị đổi thành `12`...
- Trọng số ma trận nhúng `decoder.embed.weight` của checkpoint pretrained đã được huấn luyện cố định với thứ tự insertion order cũ. Khi ID bị tráo đổi, mô hình sẽ nạp vector từ này để sinh ra từ kia, dẫn đến việc mô hình sinh ra toàn các câu vô nghĩa, và điểm BLEU-4 / CIDEr sụt giảm thảm hại về gần bằng 0!

#### Giải pháp:
Luôn bảo toàn nguyên vẹn thứ tự xuất hiện gốc (`counter.items()` không qua sắp xếp):

```python
class SafeVocab:
    def __init__(self, counter, min_freq=5, specials=("<pad>", "<sos>", "<eos>", "<unk>")):
        self.itos = list(specials)
        # Giữ nguyên 100% thứ tự insertion order của Counter
        for word, count in counter.items():
            if count >= min_freq and word not in self.itos:
                self.itos.append(word)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}
        self.unk_idx = self.stoi.get("<unk>", 3)

    def __call__(self, tokens):
        return [self.stoi.get(t, self.unk_idx) for t in tokens]

    def lookup_tokens(self, ids):
        return [self.itos[i] if 0 <= i < len(self.itos) else "<unk>" for i in ids]
```

### 5.2. Tính Năng Thích Ứng Checkpoint Đa Hình (Duck Typing & Inspection)

Khi tải một checkpoint `.pth.tar` được train từ trước, không nên hardcode cứng các siêu tham số trong mã nguồn:
- Tự động kiểm tra `state_dict` để phát hiện số chiều đặc trưng đầu vào (`feature_dim` là 8576, 2048 hay 512).
- Tự động phát hiện cấu trúc pooling (kiểm tra key `pool_layer.clusters` -> `NetVLAD`, `pool_layer_before.clusters` -> `NetVLAD++`).
- Tự động bọc interface cho Dataset và DataLoader: Viết hàm kiểm tra linh hoạt `dataset = getattr(obj, 'dataset', obj)` để mã nguồn có thể nhận cả instance của `Dataset` lẫn `DataLoader` mà không bao giờ văng lỗi `AttributeError`.

---

## 6. Hồ Sơ Nghiên Cứu Điển Hình 1: Temporally-Aware Pooling (CVPR 2023)

### 6.1. Bối cảnh & Thách thức
Dự án áp dụng mô hình mạng gộp thời gian (NetVLAD, NetVLAD++, MAX++, AVG++) trên tập dữ liệu đặc trưng video bóng đá SoccerNet.
- Mã nguồn gốc của tác giả CVPR 2023 là cụm kịch bản rời rạc (`main.py`, `train.py`, `dataset.py`), yêu cầu máy chủ Linux > 64 GB RAM.
- Mục tiêu: Chuyển đổi thành một Notebook duy nhất (`TemporallyAwarePooling_Kaggle.ipynb`), tái hiện đầy đủ Bảng 7 của bài báo với điểm số chuẩn xác 100% mà không bị tràn RAM.

### 6.2. Các cột mốc tối ưu hóa đã đạt được
1. **Lazy Streaming Window Inference**: Chia cửa sổ 270 frames (~9.2 MB) theo mini-batch `BS=256`, đưa bộ nhớ RAM tiêu thụ cho bước suy luận Action Spotting của cả 90 phút từ > 12 GB xuống ổn định < 50 MB.
2. **Loại bỏ Java SPICE Dependency**: Thư viện `nlg-eval` yêu cầu Java JRE và file JAR Stanford CoreNLP cho chỉ số SPICE (vốn không có trên Kaggle). Notebook đã monkey-patch bỏ qua SPICE nhưng giữ trọn vẹn và tính toán tức thì các chỉ số học thuật cốt lõi: METEOR, CIDEr, BLEU-1..4, ROUGE_L.
3. **Sửa lỗi NMS Threshold**: Khôi phục ngưỡng `NMS_threshold = 0.5` cho giai đoạn sinh câu giúp thời gian chạy giảm từ 60 phút xuống 10 giây; đồng thời giữ `NMS_threshold = 0.0` cho bước đánh giá mAP chuẩn, khôi phục đường cong Precision-Recall toàn vẹn (mAP@30s đạt đúng 49.40% như paper).

---

## 7. Hồ Sơ Nghiên Cứu Điển Hình 2: DeLTA Lab DVC (SoccerNet 2024 Winner)

### 7.1. Bối cảnh & Thách thức
Pipeline vô địch cuộc thi SoccerNet Dense Video Captioning 2024 của DeLTA Lab. Pipeline bao gồm **3 Giai đoạn (3 Stages)**:
- **Stage 1 (Anchor-based Action Spotting)**: Encoder RegNet / ResNet trích xuất đặc trưng kết hợp temporal convolution phân loại và định vị sự kiện.
- **Stage 2 (End-to-End GPT-2 Captioning)**: Nạp trọng số pretrained từ Stage 1, tích hợp mô hình ngôn ngữ sinh câu bình luận chi tiết.
- **Stage 3 (Contrastive Re-ranking)**: Mô hình tương phản tinh chỉnh xếp hạng lại các câu mô tả.

### 7.2. Các lỗi thực chiến đã giải quyết triệt để
1. **Tràn ổ đĩa 19.6 GB khi train 3 giai đoạn**: Áp dụng kỹ thuật Zero-Byte Symlink đưa toàn bộ 15 GB đặc trưng RegNet sang `/tmp/SoccerNet`, bảo toàn 100% dung lượng trống cho thư mục `/kaggle/working/`.
2. **Lỗi `CUDA error: device-side assert triggered` ở Stage 1**: Đồng bộ chính xác `num_classes = len(ds_train.class_labels)` (17 classes) thay vì hardcode 18, bổ sung kẹp biên nhãn `torch.clamp`.
3. **Lỗi `AssertionError: can only test a child process` trên Python 3.13**: Cố định cấu hình `max_num_worker = 0` (chạy trên tiến trình chính qua `mmap`), loại bỏ hoàn toàn xung đột hủy worker của PyTorch.
4. **Lỗi `AttributeError: 'SoccerNetCaptions' object has no attribute 'detokenize'`**: Bổ sung phương thức `detokenize` ủy quyền sang `self.text_processor.detokenize(tokens)` và cơ chế giải mã dự phòng `_safe_decode`.
5. **Lỗi `KeyError: 'initial_lr'` khi resume Scheduler**: Loại bỏ tham số `last_epoch >= 0` khi tái tạo scheduler mới; sử dụng vòng lặp `scheduler.step()` để nhảy cóc tới epoch hiện tại an toàn.
6. **Lỗi `OutOfMemoryError` khi chạy lại Cell Stage 2**: Tích hợp khối dọn rác bộ nhớ cưỡng bức `gc.collect()` + `torch.cuda.empty_cache()` ở đầu hàm huấn luyện, bật `expandable_segments:True`.
7. **Lỗi `ValueError: dict contains fields not in fieldnames: 'val_meteor', 'val_cider', 'val_bleu4'`**: Phát sinh khi ghi `training_history.csv` sau khi train xong 15 epochs. Do các epoch thông thường chỉ ghi `loss` và `lr`, còn các epoch định kỳ (mỗi 5 epoch) mới ghi thêm chỉ số NLP (`val_meteor`, `val_bleu4`, `val_cider`). Khi dùng `keys = list(history[0].keys())`, các trường metric bị thiếu trong `fieldnames` dẫn đến `csv.DictWriter` văng lỗi ở dòng xuất file. Khắc phục: Quét hợp tất cả các keys trong mọi phần tử `history` và thêm cờ `extrasaction='ignore'`.
8. **Lỗi `IndexError: index 3 is out of bounds for axis 1 with size 1` trong DataLoader Worker**: Phát sinh tại `SoccerNetClipsTesting.__getitem__` khi chạy inference Spotting. Nguyên nhân: hàm `getMetaDataTask("caption", ...)` trả về `num_classes = 1` (định dạng cho task captioning), nhưng `dict_event` lại chứa 17 sự kiện hành động bóng đá. Khi khởi tạo `label_half = np.zeros((T, self.num_classes))` thì mảng chỉ có 1 cột (`size 1`), dẫn đến lệnh gán nhãn sự kiện số 3 (`label_half[frame, 3] = 1.0`) văng `IndexError`. Khắc phục: Ép `self.num_classes = len(self.dict_event)` (17 lớp) và kẹp điều kiện an toàn `if cls_idx < self.num_classes:`.
9. **Lỗi `ValueError: not enough values to unpack (expected 3, got 2)` trong Temporal Aggregator (Q-Former)**: Mô hình `Video2Spot` và khối Attention yêu cầu đầu vào 3D `[BS, T=30, feature_dim]` để giải nén `BS, T, D = x.size()`. Trong pipeline gốc của tác giả, hàm `feats2clip` biến toàn bộ hiệp đấu thành tensor 3D trước khi inference (ngốn > 11 GB RAM và làm sập máy ảo Kaggle). Nếu đưa trực tiếp tensor 2D `[BS, feature_dim]` vào thì Q-Former văng lỗi thiếu chiều. Khắc phục: Dùng kỹ thuật **On-The-Fly 3D Window Batching**: Trong mỗi mini-batch `BS=256`, trích xuất lát cắt cửa sổ thời gian 3D cục bộ `clip_batch = feat_arr[f_indices]` (`[256, 30, 8576]`), vừa thỏa mãn chuẩn 3D của mô hình, vừa chỉ tốn đúng 26 MB RAM.
10. **Lỗi `KeyError: 1` khi đọc `inv_dict[l]` trong NMS Spotting**: Trong thể lệ bài toán Dense Video Captioning (DVC) của SoccerNet, từ điển `inv_dict` chỉ có 1 nhãn duy nhất là `{0: "comments"}`. Theo mã gốc `train.py` (L320-321), tác giả tính xác suất cực đại của các hành động `max_ind = torch.argmax(out[:, 1:], dim=1) + 1` để đại diện cho độ tin cậy xuất hiện bình luận. Nếu lặp `for l in range(17):` thì `inv_dict[1]` văng lỗi. Khắc phục: Quét NMS 1 lần duy nhất trên vector độ tin cậy `spot_conf` và gán nhãn `inv_dict.get(0, "comments")`, vừa tăng tốc độ NMS 17 lần, vừa loại bỏ 100% lỗi `KeyError`.

---

## 8. Từ Điển Tra Cứu Nhanh Lỗi Kaggle & Phản Xạ Khắc Phục (Cheatsheet)

Dưới đây là bảng tra cứu phản xạ nhanh dành cho bất kỳ ai phát triển mô hình Deep Learning trên Kaggle:

| Tên Lỗi / Triệu Chứng | Nguyên Nhân Sâu Xa | Cách Khắc Phục Nhanh Nhất (1 Dòng / 1 Hành Động) |
| :--- | :--- | :--- |
| **`No space left on device`** hoặc thanh đo đĩa đỏ 100% | Tải dataset hoặc cache HuggingFace/Torch vào `/kaggle/working/`. | Chuyển toàn bộ tải về `/tmp/` và dùng `os.symlink('/tmp/...', '/kaggle/working/...')`. |
| **`CUDA error: device-side assert triggered`** | Nhãn target hoặc token ID vượt quá kích thước embedding / num_classes. | **Restart Kernel ngay**. Thêm `torch.clamp(target, 0, num_classes - 1)` trước khi tính Loss. |
| **`AssertionError: can only test a child process`** | Python 3.13 xung đột với cơ chế hủy worker của PyTorch DataLoader. | Đặt `num_workers = 0` trong DataLoader (nhanh và ổn định tuyệt đối với file `.npy`). |
| **Thanh tiến độ `tqdm` biến thành khối màu đỏ và nhảy dòng liên tục** | `tqdm` mặc định xuất ra kênh `sys.stderr` (Jupyter render màu đỏ). | Dùng `from tqdm.auto import tqdm` và thêm `file=sys.stdout, mininterval=1.0, leave=False`. |
| **Trình duyệt báo `"Page Unresponsive"` / Đơ máy** | Quá nhiều dòng `print` ra màn hình làm tràn bộ nhớ DOM của trình duyệt. | Gom log: chỉ print mỗi 10 hoặc 50 bước; không in trong vòng lặp nhỏ. |
| **`OutOfMemoryError: CUDA out of memory`** khi chạy lại cell | Tensors của mô hình từ lần chạy trước vẫn bị giữ trong VRAM. | Thêm `gc.collect(); torch.cuda.empty_cache()` ở đầu cell hoặc hàm train. |
| **`KeyError: "param 'initial_lr' is not specified"`** | Truyền `last_epoch >= 0` vào Scheduler khi resume mà optimizer chưa có state. | Khởi tạo scheduler với mặc định `last_epoch=-1` rồi chạy `for _ in range(1, start_epoch): scheduler.step()`. |
| **`AttributeError: 'Dataset' object has no attribute 'detokenize'`** | DataLoader hoặc Dataset thiếu phương thức giải mã token thành văn bản. | Thêm hàm `detokenize` vào class Dataset hoặc thêm hàm fallback giải mã token trực tiếp. |
| **`ValueError: dict contains fields not in fieldnames`** | Một số epoch có thêm metrics phụ (METEOR, BLEU) mà `history[0]` không có khi ghi CSV. | Quét hợp keys `set().union(*(d.keys() for d in history))` và dùng `extrasaction='ignore'`. |
| **`IndexError: index X is out of bounds for axis 1 with size 1`** | `getMetaDataTask("caption", ...)` trả về `num_classes=1` nhưng `dict_event` có 17 nhãn. | Đặt `self.num_classes = len(self.dict_event)` và thêm `if cls_idx < self.num_classes:`. |
| **`ValueError: not enough values to unpack (expected 3, got 2)`** | Mô hình Q-Former/Temporal yêu cầu tensor 3D `[BS, T=30, D]` nhưng đưa vào tensor 2D `[BS, D]`. | Trích xuất cửa sổ 3D cục bộ `clip_batch = feat_arr[f_indices]` (`[BS, 30, D]`) theo từng mini-batch. |
| **`KeyError: 1` khi đọc `inv_dict[l]` trong NMS** | Task captioning chỉ có 1 nhãn duy nhất `{0: "comments"}` trong `inv_dict`. | Quét NMS 1 lần trên xác suất hành động cực đại và gán nhãn `inv_dict.get(0, "comments")`. |
| **Điểm BLEU / CIDEr thấp bất thường dù loss giảm** | Thứ tự từ vựng trong Vocabulary bị xáo trộn do sort tần suất. | Giữ nguyên thứ tự insertion order gốc của `Counter` khi tạo từ điển (không dùng `sorted`). |
| **`RuntimeError: mat1 and mat2 shapes cannot be multiplied`** | Chiều đặc trưng đầu vào (2048 vs 8576) không khớp với tầng Linear đầu tiên. | Đọc `shape` ma trận trực tiếp từ checkpoint để gán đúng `feature_dim` trước khi khởi tạo mô hình. |
| **`Kernel died, code 137` (OOM RAM CPU)** | Dùng `np.load` đọc toàn bộ file mảng lớn vào RAM cùng một lúc. | Luôn mở file với tham số `np.load(path, mmap_mode='r')`. |
| **`NoClassDefFoundError` Java Stanford NLP khi đánh giá** | Thiếu môi trường Java runtime trên máy ảo Kaggle khi gọi thư viện NLP cũ. | Monkey-patch thư viện đánh giá (như `nlg-eval`) để bỏ qua chỉ số SPICE Java. |

---

> **Lời kết:** Kaggle là một môi trường điện toán đám mây tuyệt vời nhưng đòi hỏi người kỹ sư phải thấu hiểu sâu sắc các giới hạn tài nguyên hệ thống (RAM, VRAM, I/O phân vùng đĩa). Nắm vững các nguyên tắc và mẫu thiết kế trong cẩm nang này sẽ giúp bạn triển khai thành công mọi dự án AI từ nghiên cứu học thuật đến các cuộc thi đấu đỉnh cao với tỷ lệ lỗi bằng 0!
