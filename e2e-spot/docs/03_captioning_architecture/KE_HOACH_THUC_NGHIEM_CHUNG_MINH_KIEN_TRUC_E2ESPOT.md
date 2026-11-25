# 🧪 KẾ HOẠCH THỰC NGHIỆM CHỨNG MINH TOÀN DIỆN (TỐI ƯU SÀNG LỌC 2 TẦNG)

> **Tài liệu gốc đi kèm:** [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md).
>
> **Nguyên tắc cân bằng Tốc độ & Độ tin cậy 100%:**
> 1. **Bao phủ 100% phương án:** Mọi phương án ở Nhánh A và Nhánh B đều xuất hiện tường minh trong bảng thực nghiệm, không bỏ sót.
> 2. **Sàng lọc 2 tầng (giữ Top-3 / Top-4 đa dạng):** Không chạy dàn trải 40 + 48 tổ hợp mù quáng, nhưng vẫn bắt trọn tương tác chéo giữa các trục phụ thuộc.
> 3. **Quy chuẩn Dataset & Early Stopping an toàn:**
>    * **Nhánh A:** Luôn chạy trên **100% Train/Val** (vì chỉ chạy trên `736d`, không có GPT-2).
>    * **Nhánh B (Vòng sàng lọc 2B.1):** Dùng **40%–50% tập Train (phân tầng theo trận — Match-level, giữ nguyên tỷ lệ 15 nhãn)** + **100% tập Val** (`max_epochs = 10–12`), **BẮT BUỘC xác nhận lại Top ứng viên trên 100% Train/Val** (`max_epochs = 15–20`).
>    * **Early Stopping chuẩn:** `patience = 3` (theo `Val mAP / F1@5s` cho Nhánh A; theo `Val Oracle CIDEr / METEOR` chấm mỗi 1–2 epochs cho Nhánh B, không chỉ nhìn `Val Loss`).

---

## I. BẢNG PHÂN LOẠI TOÀN BỘ 11 ĐIỂM PHÂN VÂN (LOẠI 1 VS. LOẠI 2)

| STT | Điểm phân vân | Toàn bộ phương án cần thử | Nhánh | Loại | Lý do xếp loại |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | Đầu phân loại & Ngữ cảnh cục bộ | `A1 (Linear)`, `A2 (MLP)`, `A3-k3`, `A3-k5`, `A3-k7` | Nhánh A | **Loại 2** | Chạy độc lập trên `736d` (không GPT-2), phải chốt kiến trúc trước pipeline cuối. |
| **2** | Chuẩn hóa đầu vào Spotting | `N1 (LayerNorm 736d)`, `N2 (Split 368+368)` | Nhánh A | **Loại 2** | Gắn trực tiếp vào trọng số đầu vào Nhánh A, cần kiểm tra chéo cùng `A1–A3`. |
| **3** | Hàm mất mát & Bán kính nhãn | `L1 (Weighted CE)`, `L2 (Focal Loss)` × `R0 (0 frame)`, `R1 (±1 frame)` | Nhánh A | **Loại 2** | Quyết định đường hội tụ khi train Nhánh A, tương tác mạnh với độ rộng `A3`. |
| **4** | Cửa sổ ngữ cảnh đầu vào (`T_sec`) | `10s (21f)`, `16s (35f)`, `20s (43f)`, `30s (63f)` | Nhánh B | **Loại 2** | Thay đổi dữ liệu đầu vào Q-Former; tương tác trực tiếp với `M` và `Adapter`. |
| **5** | Kiến trúc Visual Adapter | `V1 (Linear)`, `V2 (MLP phi tuyến)`, `V3 (Split 368+368 + MLP)` | Nhánh B | **Loại 2** | Cầu nối thị giác cốt lõi vào không gian GPT-2, cần chốt trước train cuối. |
| **6** | Số lượng Visual Tokens (`M`) | `M = 4`, `M = 8`, `M = 12`, `M = 16` | Nhánh B | **Loại 2** | Quy định kích thước nút cổ chai thông tin sang GPT-2, tương tác chặt với `T_sec`, `V`. |
| **7** | Tiền huấn luyện Q-Former | `P1 (Bỏ classifying)`, `P2 (Classifying 15 lớp)`, `P3 (+ Soft Alignment)` | Nhánh B | **Loại 2** | Quyết định số chặng của pipeline huấn luyện cuối, tương tác mạnh với `G1/G2`. |
| **8** | Tinh chỉnh GPT-2 & Learning Rate | `G1 (1-pha Unfrozen)`, `G2 (2-pha Frozen Warmup -> Joint)` × `LR Sweep` | Nhánh B | **Loại 2** | Chiến lược tối ưu trọng số LLM để chống Mode Collapse khi train pipeline cuối. |
| **9** | Tham số Actionness Greedy NMS | `W_nms ∈ {10s, 15s, 20s, 30s}` × `thresh ∈ [0.10, 0.90]` | Nhánh A | **Loại 1** | Hậu xử lý trên xác suất đầu ra sau khi đã train xong Nhánh A, quét trên Val. |
| **10** | Prompt điều kiện khi ghép End-to-End | `C1 (Prompt rỗng ":")`, `C2 (Event-Conditioned Prompt)` | Nhánh B+A | **Loại 1** | Độ an toàn của `C2` chỉ đo đúng khi chạy với nhãn dự đoán có sai số thật của Nhánh A trên Val. |
| **11** | Bộ giải mã văn bản (Decoding) | `D1 (Greedy top_k=1)`, `D2 (Beam k=3 + chống lặp)` | Nhánh B | **Loại 1** | Chỉ đổi cách giải mã khi suy luận trên checkpoint cuối cùng trên tập Val, không train lại. |

---

## II. KẾ HOẠCH THỰC NGHIỆM NHÓM LOẠI 2 (CHỨNG MINH TRƯỚC PIPELINE CUỐI)

### 1. Bảng 2A — Sàng lọc 2 Tầng Nhánh A: Action Spotting (`30 runs` trên 100% Train/Val)

Thay vì chạy dàn trải 40 + 12 = 52 runs, Nhánh A chạy **3 đợt tuần tự trên 100% Train/Val** (`Early Stopping patience = 3` theo `Val mAP`):

| Đợt chạy | Phạm vi thử nghiệm & Tổ hợp | Số runs | Trọng tâm kiểm chứng | Đầu ra chuyển tiếp |
| :--- | :--- | :---: | :--- | :--- |
| **Đợt 2A.1** *(Kiến trúc × Chuẩn hóa)* | Cố định `L1 (Weighted CE) + R0 (0 frame)`, chạy đủ:<br>`{A1 (Linear), A2 (MLP), A3-k3, A3-k5, A3-k7}` × `{N1 (736d), N2 (Split 368+368)}` | **10** | So sánh công bằng toàn bộ 5 kiến trúc và 2 cách chuẩn hóa trên cùng 1 hàm mất mát nền. | Giữ **Top-3 cặp `(Kiến trúc, Chuẩn hóa)`** *(đủ rộng để không sót cấu hình cần Focal Loss)*. |
| **Đợt 2A.2** *(Top-3 × Loss × Bán kính)* | Lấy **Top-3** từ Đợt 2A.1 chạy chéo đầy đủ:<br>`Top-3` × `{L1 (Weighted CE), L2 (Focal Loss)}` × `{R0 (0 frame), R1 (±1 frame)}` | **12** | Kiểm tra tương tác giữa độ rộng `Conv1D` với `R1` và tác động của `Focal Loss` lên lớp hiếm. | Chọn **Top-2 cấu hình** có `Val mAP` và `F1@5s` cao nhất. |
| **Đợt 2A.3** *(Quét LR)* | Lấy **Top-2** từ Đợt 2A.2 × Quét `LR ∈ {1e-4, 3e-4, 5e-4, 1e-3}` | **8** | Đảm bảo thứ hạng không bị lệch do 1 LR mặc định ban đầu. | **Chốt 1 kiến trúc Nhánh A** thắng tuyệt đối. |

---

### 2. Kế hoạch Thực nghiệm Nhánh B: Video Captioning ở chế độ Oracle

Mọi thí nghiệm Loại 2 của Nhánh B chạy ở **chế độ Oracle** (dùng mốc Ground Truth $t^*$, prompt rỗng `":"`, giải mã thống nhất `Greedy top_k=1`).

#### a) Bảng 2B.1 — Sàng lọc 2 Tầng Biểu diễn Thị giác (`24 runs` Subset 40–50% + `3–4 runs` Xác nhận 100%)
* **Khung cố định để so sánh công bằng:** Dùng `P1 + G2` (khóa GPT-2 warmup → mở khóa phân tầng), `Early Stopping (patience = 3)` theo `Val CIDEr / METEOR`.
* **Quy chuẩn Dataset:** Đợt 1 & Đợt 2 chạy trên **40%–50% số trận Train (phân tầng theo giải đấu & giữ nguyên tỷ lệ 15 nhãn, Match-level)** + **100% tập Val** (`max_epochs = 10–12`); Đợt 3 xác nhận lại trên **100% Train/Val** (`max_epochs = 15–20`).

| Đợt chạy | Tổ hợp thử nghiệm đầy đủ | Số runs | Quy mô dữ liệu | Đầu ra chuyển tiếp |
| :--- | :--- | :---: | :---: | :--- |
| **Đợt 2B.1a** *(Quét `T_sec × M`)* | Chọn `V2 (MLP)` làm Adapter đại diện, chạy đủ:<br>`T_sec ∈ {10s, 16s, 20s, 30s}` × `M ∈ {4, 8, 12, 16}` | **16** | 40–50% Train (phân tầng) + 100% Val | Giữ **Top-4 cặp `(T_sec, M)`** dẫn đầu *(ưu tiên phủ đa dạng các mốc `T_sec` khác nhau)*. |
| **Đợt 2B.1b** *(Kiểm tra chéo với Adapter)* | Lấy **Top-4 cặp `(T_sec, M)`** chạy tiếp với 2 Adapter còn lại:<br>`Top-4` × `{V1 (Linear), V3 (Split 368+368 + MLP)}` | **8** | 40–50% Train (phân tầng) + 100% Val | Chọn **Top-3–4 cấu hình `(T_sec, M, Adapter)`** có điểm cao nhất để xác nhận trên 100% data. |
| **Đợt 2B.1c** *(Xác nhận 100%)* | Chạy lại **Top-3–4 cấu hình** từ 2B.1b trên dữ liệu đầy đủ | **3–4** | **100% Train + 100% Val** | **Chốt Top-3 `(T_sec, M, Adapter)`** chuẩn xác để đưa sang Bảng 2B.2. |

#### b) Bảng 2B.2 — Ma trận Tiền huấn luyện × Tinh chỉnh GPT-2 (`3 × 3 × 2 = 18 runs` trên 100% Train/Val)
* **Mục đích:** Bắt trọn tương tác giữa `Pretrain (P)` và `GPT-2 Schedule (G)` trên **100% Train & Validation** (`max_epochs = 15–20`, `Early Stopping patience = 3` theo `Val CIDEr / METEOR` + theo dõi `Distinct-2`).

| Ứng viên thị giác | Tiền huấn luyện (`P1, P2, P3`) | Chiến lược GPT-2 (`G1, G2`) | Mã tổ hợp | Tương tác trọng tâm cần chứng minh |
| :--- | :---: | :---: | :---: | :--- |
| **Top-1** từ 2B.1c | `P1` (Bỏ classifying) | `G1` (1-pha Unfrozen), `G2` (2-pha Frozen -> Joint) | `T1-P1-G1`, `T1-P1-G2` | Chứng minh `P1` đi với `G1` có bị Mode Collapse không và `G2` cải thiện thế nào. |
| **Top-1** từ 2B.1c | `P2` (Classifying 15 lớp, không BG) | `G1` (1-pha Unfrozen), `G2` (2-pha Frozen -> Joint) | `T1-P2-G1`, `T1-P2-G2` | Chứng minh gradient đầu của `G1` có phá hỏng `P2` không; so `P2` vs `P1` trên `62,69%` nhãn `""`. |
| **Top-1** từ 2B.1c | `P3` (`Classifying` + Soft Alignment) | `G1` (1-pha Unfrozen), `G2` (2-pha Frozen -> Joint) | `T1-P3-G1`, `T1-P3-G2` | Chứng minh Soft Alignment theo câu văn bản có tách các pha bóng sống `""` tốt hơn `P2` không. |
| **Top-2** từ 2B.1c | `P1, P2, P3` | `G1, G2` *(đủ 6 cặp tương tự Top-1)* | `T2-P{1..3}-G{1..2}` | Kiểm tra xem thứ hạng Top-1 và Top-2 có đảo chiều khi đổi `P` và `G` không. |
| **Top-3** từ 2B.1c | `P1, P2, P3` | `G1, G2` *(đủ 6 cặp tương tự Top-1)* | `T3-P{1..3}-G{1..2}` | Đảm bảo kết luận về `P*` và `G*` ổn định trên nhiều cấu hình thị giác. |

#### c) Bảng 2B.3 — Bảng Quét Learning Rate cho Top-2 tổ hợp thắng từ Bảng 2B.2 (`100% Train/Val`)

| Nhóm đối tượng quét LR | Các giá trị `lr_visual` | Các giá trị `lr_gpt2` | Số runs / tổ hợp | Thước đo chốt cuối Loại 2 |
| :--- | :--- | :--- | :---: | :--- |
| Nếu tổ hợp thắng dùng **`G1` (1-pha)** | `{2e-5, 5e-5, 1e-4}` | `{2e-5, 5e-5}` | **4–6** | `Oracle BLEU-4`, `METEOR`, `CIDEr`, `Distinct-1/2`, `Val Loss` |
| Nếu tổ hợp thắng dùng **`G2` (2-pha)** | Pha A: `{5e-5, 1e-4, 2e-4}`<br>Pha B: `{5e-5, 1e-4}` | Pha A: `0` (khóa)<br>Pha B: `{1e-5, 2e-5, 5e-5}` | **6** | `Oracle BLEU-4`, `METEOR`, `CIDEr`, `Distinct-1/2`, `Val Loss` |

---

## III. KẾ HOẠCH THỰC NGHIỆM NHÓM LOẠI 1 (CHỨNG MINH TRÊN TẬP VAL KHI TRIỂN KHAI)

Chỉ thực hiện **sau khi** đã chốt xong Nhánh A (từ Bảng 2A) và mô hình Nhánh B tốt nhất (từ Bảng 2B.1–2B.3).

### 1. Bảng 3A — Grid Search Tham số Actionness Greedy NMS (trên xác suất Val đã lưu)

| Trục tham số | Tập giá trị quét đầy đủ | Chi phí | Thước đo quyết định |
| :--- | :--- | :---: | :--- |
| **Cửa sổ xóa vùng lân cận (`W_nms`)** | `10s`, `15s`, `20s`, `30s` | Hậu xử lý CPU trên file xác suất Val đã lưu | • `Spotting F1@5s`, `F1@30s`, `Precision`, `Recall`<br>• Số sự kiện dự đoán/trận (~35–45 sự kiện/trận)<br>• Giữ **Top-2 cặp `(W_nms, thresh)`** tốt nhất sang Bảng 3B |
| **Ngưỡng tin cậy (`thresh`)** | Từ `0.10` đến `0.90` (bước nhảy `0.05` = 17 mốc) | Tổng `4 × 17 = 68` phép lọc | — |

### 2. Bảng 3B — Ma trận Ghép End-to-End DVC (`Top-2 NMS × Prompt C1/C2 × Decoding D1/D2 = 8 cấu hình`)

*Lưu ý:* Huấn luyện thêm 1 biến thể `C2` (có tên sự kiện + Prompt Dropout) trên đúng kiến trúc thắng cuộc của Loại 2 để đối chiếu công bằng với `C1` (prompt `":"`) trên dự đoán thực tế có nhiễu của Nhánh A.

| Cấu hình NMS (từ 3A) | Prompting (`C1` vs `C2`) | Decoding (`D1` vs `D2`) | Mã chạy End-to-End | Tiêu chí kiểm chứng trên Full Val (chốt cuối trên 98 trận Test) |
| :--- | :--- | :--- | :---: | :--- |
| **NMS Top-1** | `C1` (Prompt rỗng `":"`) | `D1` (Greedy `top_k=1`, `min_new_tokens=1`) | `E2E-01` | `BLEU-1..4@30`, `METEOR@30`, `ROUGE-L@30`, `CIDEr@30`, `SODA_c`, `Distinct-1/2` |
| **NMS Top-1** | `C1` (Prompt rỗng `":"`) | `D2` (Beam `k=3` + `rep_penalty` + `no_repeat_3gram`, `min_new_tokens=1`) | `E2E-02` | So trực tiếp với `E2E-01` để chốt `D1` vs `D2` |
| **NMS Top-1** | `C2` (Event Prompt từ Nhánh A) | `D1`, `D2` | `E2E-03`, `E2E-04` | Đo mức tăng/giảm khi Nhánh A đoán sai nhãn so với `C1` (`E2E-01/02`) |
| **NMS Top-2** | `C1`, `C2` | `D1`, `D2` | `E2E-05` .. `E2E-08` | Xác nhận cặp NMS nào cho **SODA_c & CIDEr@30** toàn hệ thống cao nhất |
