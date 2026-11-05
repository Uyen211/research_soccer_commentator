**Trả lời ngắn gọn:**
**Không tự động.** Với tài khoản free, Kaggle mặc định là CPU. Muốn dùng GPU (T4/P100), bạn bắt buộc phải cấu hình `"enable_gpu": "true"` trong file `kernel-metadata.json` trước khi push (và bạn có 30 giờ GPU free mỗi tuần).

---

### Tổng hợp các câu lệnh làm việc giữa VS Code và Kaggle CLI

#### 1. Cài đặt và cấu hình ban đầu

```bash
# Cài đặt Kaggle CLI
pip install kaggle

# Kiểm tra kết nối sau khi đã copy kaggle.json vào ~/.kaggle/ (hoặc C:\Users\<User>\.kaggle\)
kaggle competitions list

```

---

#### 2. Quản lý Kernel / Code (Chạy code & GPU)

* **Tạo file cấu hình metadata cho thư mục hiện tại:**
```bash
kaggle kernels init -p .

```


*(Lệnh này sinh ra file `kernel-metadata.json`. Hãy mở file này trên VS Code và sửa: `"enable_gpu": "true"`, `"enable_internet": "true"`, thêm dataset vào `"dataset_sources": [...]`)*.
* **Đẩy code lên Kaggle và chạy ngầm (Commit & Run):**
```bash
kaggle kernels push -p .

```


* **Kiểm tra trạng thái chạy (queued, running, complete, error):**
```bash
kaggle kernels status <username>/<kernel-slug>

```


* **Tải toàn bộ file output (weights, log, checkpoint) về thư mục `./output`:**
```bash
kaggle kernels output <username>/<kernel-slug> -p ./output

```


* **Pull một notebook có sẵn trên Kaggle về máy để code tiếp:**
```bash
kaggle kernels pull <username>/<kernel-slug> -p . -m

```


*(Thêm cờ `-m` để kéo kèm cả file metadata)*.

---

#### 3. Quản lý Dataset (Dữ liệu)

* **Tải một dataset từ Kaggle về máy:**
```bash
kaggle datasets download -d <owner>/<dataset-slug> --unzip -p ./data

```


* **Tạo mới một Kaggle Dataset từ thư mục local:**
```bash
# 1. Sinh file cấu hình dataset-metadata.json
kaggle datasets init -p ./my_data_folder

# 2. Upload tạo dataset mới lên Kaggle
kaggle datasets create -p ./my_data_folder

```


* **Cập nhật phiên bản mới cho dataset đã có trên Kaggle:**
```bash
kaggle datasets version -p ./my_data_folder -m "Cap nhat du lieu moi"

```



---

#### 4. Quy trình (Workflow) tóm tắt trong Terminal của VS Code

1. Sửa code trong `train.py`.
2. Kiểm tra `kernel-metadata.json` (đảm bảo `"enable_gpu": "true"`).
3. `kaggle kernels push -p .` $\rightarrow$ đẩy lên chạy.
4. `kaggle kernels status <username>/<kernel-slug>` $\rightarrow$ chờ báo `complete`.
5. `kaggle kernels output <username>/<kernel-slug> -p ./output` $\rightarrow$ kéo model về máy.