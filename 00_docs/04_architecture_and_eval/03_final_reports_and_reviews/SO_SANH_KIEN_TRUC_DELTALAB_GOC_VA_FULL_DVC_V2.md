# SO SÁNH KIẾN TRÚC: DELTALAB GỐC VS. FULL DVC V2

## 1. Tổng quan Đầu vào (Số Frame & Đặc trưng)

| Thành phần | DeLTA Lab Baidu gốc | DeLTA Lab E2E gốc (`B0_full`) | Full DVC V2 (`v2_full_dvc`) |
| :--- | :--- | :--- | :--- |
| **Đặc trưng & FPS** | Baidu `8576d` @ `2.0 FPS` | E2E-Spot `736d` @ `~2.08 FPS` (`25/12`) | E2E-Spot `736d` @ `~2.08 FPS` (`25/12`) |
| **Cửa sổ Nhánh A (cho 1 dự đoán)** | **`15s`** (`30 frames`) → 1 nhãn | **`15s`** (`31 frames`) → 1 nhãn | **`~4.3s`** (`9 frames` đặc trưng E2E-Spot, `±2.16s`) → 1 nhãn *(chạy song song theo đoạn `~123s` khi train / `~492s` khi test)* |
| **Cửa sổ Nhánh B (cho 1 câu)** | **`30s`** (`60 frames`) → 1 câu | **`30s`** (`62 frames`) → 1 câu | **`30s`** (`62 frames`, `[-15s, +15s]`) → 1 câu |

---

## 2. Nhánh A — Action Spotting

| Thành phần | DeLTA Lab gốc (`Baidu` & `B0_full`) | Full DVC V2 |
| :--- | :--- | :--- |
| **Cửa sổ nhìn → Đầu ra** | **`15s`** (`30–31 frames`) → **1 nhãn** cho frame tâm | **`~4.3s`** (`9 frames` qua Conv1D `k=9`) → **1 nhãn** tại frame tâm *(xử lý song song cả đoạn dài để tăng tốc)* |
| **Chiếu chiều đặc trưng** | Linear `8576→768` (hoặc `736→768`) | LayerNorm `736` → Linear `736→256` |
| **Bộ trích xuất thời gian** | Q-Former (`8` query tokens, `4` layers, `8` heads) + Average Pooling | Residual Conv1D (`kernel_size=9`, `256→256`, GELU, Dropout `0.2`) |
| **Đầu phân loại** | LayerNorm → MLP (`768→32→ReLU→14`) + Sigmoid | Linear (`256→14`) |
| **Hàm Loss** | Binary Cross-Entropy | Weighted Cross-Entropy (`Background = 1.0`, các sự kiện = `10.0`) |
| **NMS & Hậu xử lý** | NMS cố định (`th=0.70` Baidu; `0.55` B0, `W=30s`) | Chọn `th=0.25, W=30s` trên Valid + Chặn còi `25s` đầu H1 + Event Gating từng lớp |

---

## 3. Nhánh B — Video Captioning (Stage 1 & Stage 2)

| Thành phần | DeLTA Lab gốc (`Baidu` & `B0_full`) | Full DVC V2 |
| :--- | :--- | :--- |
| **Visual Adapter** | 1 lớp `Linear` chiếu thẳng sang `768d` | `LayerNorm(736)` rồi cộng 2 nhánh: nhánh thẳng `Linear(736→768)` + nhánh `MLP 2 lớp (736→768→768)` |
| **Mã hóa vị trí (PE)** | Sinusoidal theo **chỉ số frame (`0..T-1`)** cho cả video & query | Sinusoidal theo **thời gian thực tương đối (`-15s..+15s`)** cho video |
| **Q-Former Pooling** | **`8` query tokens**, `4` layers, `8` heads (`d=768`) | **`16` query tokens**, `4` layers, `8` heads (`d=768`) |
| **Stage 1 Pretrain** | Phân loại đơn nhiệm `13` lớp (Cross-Entropy) | Đa nhiệm: `0.5` Contrastive (khớp vector MiniLM `384d` của caption) + `0.5` phân loại `13` lớp |
| **Stage 2 & Prompt** | `8` visual tokens + **prompt rỗng `":"` (`C1`)** → GPT-2 | Linear `768→768` cho `16` visual tokens + **prompt có nhãn `"[<label>]:"` (`C2`)**, Dropout nhãn `0.35` → GPT-2 |
| **Chọn Best & Decode** | Chọn theo `ValLoss` thấp nhất; decode `Greedy` | Chọn theo `Val Oracle Greedy CIDEr` (với `Distinct-2 >= 0.015`); decode `Greedy` (`C2_gated`) |

---

## 4. Gap-Fill V2 (Chỉ có ở Full DVC V2)

| Thành phần | DeLTA Lab gốc | Full DVC V2 |
| :--- | :--- | :--- |
| **Bình luận lấp khoảng trống** | Không có | Giữ nguyên 100% câu sự kiện chính; chèn câu bổ sung (`"[open-play]:"`) vào các khoảng trống `> 4.5s` |
| **Kiểm soát chất lượng** | Không có | Lọc câu hoàn chỉnh (`>= 5` từ), chặn lỗi hiệp H1/H2, khử lặp (`Jaccard < 0.50` & `MiniLM < 0.85` trong `300s`) |

---

## 5. Độ trễ (Latency) của Full DVC V2

| Kịch bản đo | Nhánh A | Nhánh B (Major) | Gap-Fill V2 | Tổng / trận |
| :--- | :---: | :---: | :---: | :---: |
| **96 trận Test DVC** (batch `2× T4`, không Gap-Fill) | `56.16 ms` / trận | `41.67 ms` / câu | — | **`3.71 s`** |
| **1 trận Full Streaming** (`1× T4`, *Man Utd 1-1 Arsenal*, `95.7 phút`) | `0.047 s` / trận | `371.01 ms` / câu | `423.14 ms` / bước | **`3.45 phút`** (`207.03 s`) |
