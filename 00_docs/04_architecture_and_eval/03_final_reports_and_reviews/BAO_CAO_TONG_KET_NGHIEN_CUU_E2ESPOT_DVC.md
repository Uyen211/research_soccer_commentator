# BÁO CÁO TỔNG KẾT: THAY THẾ ĐẶC TRƯNG BAIDU BẰNG E2E-SPOT CHO DENSE VIDEO CAPTIONING BÓNG ĐÁ

## 1. Trích xuất E2E-Spot (736-d) và đối chứng với Baidu (8,576-d)

* **Trích xuất đặc trưng:** Video thô `SoccerNet-Caption` được trích xuất bằng **E2E-Spot** (`RegNet-Y 200MF + GSM + Bi-GRU 1 tầng`) thành vector **`736` chiều tại `25/12 FPS` (`~2.08 Hz`)**, nhẹ hơn **`91.4%`** so với **Baidu (`8,576` chiều)**.
* **Phát hiện chính:** E2E-Spot có mật độ thông tin hữu hiệu (**Effective Rank Ratio**) gấp `4` lần Baidu (`58.59%` vs. `14.65%`); `Linear CKA` (độ trùng khớp cấu trúc sắp xếp giữa các tình huống) chỉ đạt `0.3510`, nhưng hồi quy tuyến tính `RidgeCV` vẫn tái dựng được hướng vector Baidu với `Cosine = 0.8576` — chứng minh thông tin nền vẫn nằm sẵn trong `736` chiều, chỉ cần bộ chuyển đổi phi tuyến sang `GPT-2`.

| Tiêu chí đối chiếu | Baidu (`8,576-d`) | E2E-Spot (`736-d`) |
| :--- | :---: | :---: |
| **Mật độ thông tin (`Effective Rank Ratio`)** | `14.65%` | **`58.59%`** |
| **Tương đồng cấu trúc sự kiện (`Linear CKA`)** | Tham chiếu | `0.3510` |
| **Khả năng tái dựng tuyến tính (`RidgeCV Cosine`)** | Tham chiếu | `0.8576` |
| **Phân loại `3` nhóm hành động sân cỏ (`±1.5s`) / `4` nhóm có bối cảnh (`Anchor`)** | `0.5246` / `0.4311` | **`0.6522` / `0.5072`** |

---

## 2. Thử nghiệm và lựa chọn kiến trúc hai nhánh (98 trận Test)

### 2.1. Nhánh A — Phát hiện sự kiện (Ground Truth = `79.86` sự kiện/trận)

| Biến thể kiến trúc cốt lõi | `Test a_mAP` | `Test F1@30s` | Mật độ / trận |
| :--- | :---: | :---: | :---: |
| **Bộ nén truy vấn chéo `30s` kiểu DeLTA Lab gốc** (BCE, nhãn `1` khung hình) | `0.1648` | `0.5177` | `112.8` |
| **Linear đơn khung hình** (`736→16`, Weighted CE, nhãn `±0.48s`) | `0.1890` | `0.5156` | `116.2` |
| **MLP đơn khung hình** (`736→256→16`, Weighted CE, nhãn `±0.48s`) | `0.1877` | `0.5228` | `108.4` |
| **Mạng tích chập 1D trượt `9` khung hình (`~4.3s`) + Weighted CE, nhãn `±0.48s`** **[Chốt]** | `0.2011` | **`0.5320`** | **`95.4`** |
| Mạng tích chập 1D trượt `9` khung hình + **Focal Loss**, nhãn `±0.48s` | **`0.2201`** | `0.4851` | `127.5` |

* **Lý do chọn `Weighted CE` thay vì `Focal Loss`:** `Focal Loss` xếp hạng điểm cao hơn (`a_mAP = 0.2201`) nhưng tạo quá nhiều điểm vượt ngưỡng (`127.5`/trận), làm giảm `F1@30s` xuống `0.4851`. Bản chốt `13` lớp chuẩn SDK nâng tiếp lên **`Test a_mAP = 0.2059`**, **`a_mAP_tight = 0.0372`** (`87.8` sự kiện/trận).

### 2.2. Nhánh B — Sinh lời bình sự kiện (Oracle Event Captioning)

| Biến thể kiến trúc và cửa sổ đầu vào | `Bleu-4` | `METEOR` | `CIDEr` | `Distinct-2` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Chiếu tuyến tính + Q-Former (`30s`, `8` queries) + Tiền huấn luyện phân loại** *(DeLTA E2E gốc)* | `0.0618` | `0.2357` | `0.3122` | `0.0074` | Lặp câu nặng |
| **Adapter phi tuyến + Q-Former (`30s`, `8` queries)** *(không tiền huấn luyện)* | `0.0803` | `0.2435` | `0.3575` | `0.0084` | Sập đa dạng từ vựng |
| **Adapter phi tuyến + Q-Former (`16s` / `20s` / `24s`, `8` queries) + Tiền huấn luyện đối lập** | `0.080 / 0.076 / 0.079` | `0.241 / 0.242 / 0.241` | `0.375 / 0.339 / 0.370` | `0.014 / 0.013 / 0.017` | `16s`, `20s` rớt sàn đa dạng |
| **Adapter phi tuyến + Q-Former (`30s`, `16` queries) + Tiền huấn luyện đối lập**, prompt `":"` | `0.0813` | `0.2405` | `0.3642` | `0.0169` | Hết lặp (`Max_Rep = 4.73%`) |
| **Adapter phi tuyến + Q-Former (`30s`, `16` queries) + Tiền huấn luyện đối lập + Prompt tên sự kiện** **[Chốt]** | **`0.0997`** | **`0.2607`** | **`0.5110`** | **`0.0174`** | Bản hoàn chỉnh: `0.5019` / `0.0200` |

---

## 3. Đối chiếu kiến trúc và kết quả 3 mô hình (98 trận Test)

![Sơ đồ kiến trúc DeLTA Lab gốc](./deltalab_original_architecture.png)

![Sơ đồ kiến trúc Full DVC V2](./full_dvc_v2_architecture.png)

| Chỉ số đánh giá | DeLTA Lab Baidu gốc | DeLTA Lab E2E gốc | Full DVC V2 (Đề xuất) |
| :--- | :---: | :---: | :---: |
| **Spotting — Số điểm dự đoán / trận** *(GT = `79.86`)* | `17.36` | `112.76` | **`87.82`** |
| **Spotting — `mAP@30` / `a_mAP@30`** | `0.1591` | `0.1701` | **`0.2198`** |
| **Captioning (Oracle GT) — `CIDEr` / `METEOR`** | `0.2970` / `0.2333` | `0.3122` / `0.2357` | **`0.5019`** / **`0.2577`** |
| **DVC Full — `CIDEr@30` / `METEOR@30` / `ROUGE_L@30`** | **`0.3775`** / **`0.2566`** / **`0.3802`** | `0.3074` / `0.2335` / `0.3281` | `0.3758` / `0.2402` / `0.3351` |
| **Độ trễ (`1× T4` Streaming + Gap-Fill)** | — | — | **`3.45 phút`/trận** |

* **Spotting:** Định vị chặt tăng gấp đôi (`a_mAP_tight = 0.0372`) với mật độ sát thực tế (`87.8`/trận), nhưng chỉ ổn định ở ba lớp rõ nét (`whistle 63.4%`, `y-card 58.1%`, `substitution 48.7%`) và còn `~40%` báo động giả.
* **Captioning:** Hết lặp toàn cục (`Oracle CIDEr = 0.5019`, `Distinct-2 = 0.0200`), song thiếu trí nhớ trận đấu nên đôi khi đọc sai tỉ số hoặc nhầm `70` lần còi hết trận Hiệp 2 thành hết Hiệp 1.
* **DVC tổng thể:** Chạy nhanh gấp `27.8×` thời gian thực (`3.45` phút/trận trên `1` T4) và đạt `CIDEr@30 = 0.3758` (tiệm cận Baidu `0.3775` dù phủ sự kiện gấp `5.06×`), nhưng sai số Nhánh A vẫn lan truyền sang Nhánh B.

---

## 4. Hạn chế của Gap-Fill gây cảm giác lệch trên video

* **Cửa sổ `30s` lấn sang sự kiện lân cận:** Khoảng lặng gần bàn thắng cắt trúng hình ảnh ghi bàn, khiến câu lấp trống đọc nhầm tỉ số `1:0` / `0:1` (`~103` lần).
* **Lỗi lọc trùng một chiều (`ts <= t_c`):** Các khe chạy sau không thấy câu đã sinh ở khe phía sau, để lọt `2,468` câu lặp trong `300s` (`8.81%`).
* **Ảo giác chấn thương:** Khi câu bóng sống quen thuộc bị chặn lặp, Beam Search dồn sang mẫu `injury scare` (`9.92%` tổng câu lấp trống).
* **Loãng sự kiện thật:** Chèn `28,007` câu lấp trống (`76.5%` tổng số câu) làm dòng phụ đề tràn ngập mô tả chung chung, gây cảm giác lệch khỏi diễn biến chính.
