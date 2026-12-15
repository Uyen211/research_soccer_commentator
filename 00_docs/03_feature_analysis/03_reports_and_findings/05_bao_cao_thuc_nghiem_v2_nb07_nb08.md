# 🔬 BÁO CÁO GIẢI PHẪU FEATURE & CỬA SỔ THỜI GIAN (V2 CORRECTED): E2E-SPOT (736D) VS BAIDU (8576D)

> **Tài liệu thực nghiệm V2 (Đã sửa toàn bộ lỗi thống kê của bản cũ):**
> - **Notebook 07 v2 (Giải phẫu Feature):** [`feature_autopsy_full_report.json`](../../../03_experiments_and_results/02_feature_autopsy_v2/feature_autopsy_full_report.json), [`stage2_variance_redundancy.csv`](../../../03_experiments_and_results/02_feature_autopsy_v2/data/stage2_variance_redundancy.csv), [`stage5_linear_probing.csv`](../../../03_experiments_and_results/02_feature_autopsy_v2/data/stage5_linear_probing.csv), [`sampled_events_v2.csv`](../../../03_experiments_and_results/02_feature_autopsy_v2/data/sampled_events_v2.csv)
> - **Biểu đồ Notebook 07 v2:** [`stage2_pca_redundancy.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage2_pca_redundancy.png), [`stage3_similarity_reconstruction.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage3_similarity_reconstruction.png), [`stage4_temporal_dynamics.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage4_temporal_dynamics.png)
> - **Notebook 08 v2 (Cửa sổ Thời gian Tối ưu):** [`optimal_temporal_window_report.json`](../../../03_experiments_and_results/03_optimal_context_window_v2/optimal_temporal_window_report.json), [`optimal_window_sweep_v2.csv`](../../../03_experiments_and_results/03_optimal_context_window_v2/data/optimal_window_sweep_v2.csv)
> - **Biểu đồ Notebook 08 v2:** [`01_temporal_velocity_profile.png`](../../../03_experiments_and_results/03_optimal_context_window_v2/plots/01_temporal_velocity_profile.png), [`02_saturation_and_context_probing.png`](../../../03_experiments_and_results/03_optimal_context_window_v2/plots/02_saturation_and_context_probing.png)

---

## 📑 MỤC LỤC
1. [Bối Cảnh Thực Nghiệm & Thiết Lập Dữ Liệu V2](#1-bối-cảnh-thực-nghiệm--thiết-lập-dữ-liệu-v2)
2. [Phần A (Notebook 07 v2): Giải Phẫu Đặc Trưng E2E-Spot vs Baidu](#2-phần-a-notebook-07-v2-giải-phẫu-đặc-trưng-e2e-spot-vs-baidu)
   - [2.1. Giai đoạn 2: Độ cô đặc, Effective Rank & Trùng lặp (PCA & FRI)](#21-giai-đoạn-2-độ-cô-đặc-effective-rank--trùng-lặp-pca--fri)
   - [2.2. Giai đoạn 3: Tương đồng hình học (Linear CKA) & Tái dựng (RidgeCV)](#22-giai-đoạn-3-tương-đồng-hình-học-linear-cka--tái-dựng-ridgecv)
   - [2.3. Giai đoạn 4: Động lực học thời gian (Autocorrelation, Delta(t), PBR)](#23-giai-đoạn-4-động-lực-học-thời-gian-autocorrelation-deltat-pbr)
   - [2.4. Giai đoạn 5: Linear Probing Công bằng trên Nhãn SoccerNet-Caption](#24-giai-đoạn-5-linear-probing-công-bằng-trên-nhãn-soccernet-caption)
3. [Phần B (Notebook 08 v2): Khảo Sát Cửa Sổ Thời Gian Tối Ưu Cho E2E-Spot](#3-phần-b-notebook-08-v2-khảo-sát-cửa-sổ-thời-gian-tối-ưu-cho-e2e-spot)
   - [3.1. Trục 1: Đường cong Vận tốc Vượt Nền & Connected FWHM](#31-trục-1-đường-cong-vận-tốc-vượt-nền--connected-fwhm)
   - [3.2. Trục 2: Năng lượng Biến động Tích lũy (Match-Demeaned & Excess Energy)](#32-trục-2-năng-lượng-biến-động-tích-lũy-match-demeaned--excess-energy)
   - [3.3. Trục 3: Match-Demeaned Trajectory CKA (Chống rò rỉ đặc trưng trận đấu)](#33-trục-3-match-demeaned-trajectory-cka-chống-rò-rỉ-đặc-trưng-trận-đấu)
   - [3.4. Trục 3B: Direct Context-Window Probing (5-Fold Match GroupKFold)](#34-trục-3b-direct-context-window-probing-5-fold-match-groupkfold)
   - [3.5. Trục 4: Bất đối xứng Pre-Event vs Post-Event (Alpha)](#35-trục-4-bất-đối-xứng-pre-event-vs-post-event-alpha)
4. [Đối Chiếu Từ Bài Báo Gốc & Chiến Lược Thiết Kế Kiến Trúc Captioning](#4-đối-chiếu-từ-bài-báo-gốc--chiến-lược-thiết-kế-kiến-trúc-captioning)

---

## 1. BỐI CẢNH THỰC NGHIỆM & THIẾT LẬP DỮ LIỆU V2

Nghiên cứu đối chiếu hai bộ đặc trưng video trên bài toán **SoccerNet-Caption**:
1. **Baidu Soccer Embeddings ($8576\text{D}$, $1.0\text{ FPS}$):** Đặc trưng đa kênh tổng hợp từ 5 mạng thị giác quy mô lớn (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`), được tiền huấn luyện trên kho ngữ nghĩa hành động lớn và tinh chỉnh trên tác vụ phân loại hành động bóng đá.
2. **E2E-Spot Action Embeddings ($736\text{D}$, $2.0833\text{ FPS}$):** Đặc trưng trích từ mô hình E2E-Spot (ECCV 2022: `RegNet-Y 200MF + GSM` kết hợp `Bi-GRU` $368$ chiều thuận nghịch), nhẹ hơn Baidu **$91.4\%$** dung lượng mỗi frame nhưng có mật độ khung hình dày hơn gấp đôi (`~0.48s/frame`).

### Thiết lập kiểm định chuẩn xác (V2):
- **Tập mẫu sự kiện:** **`395` sự kiện có caption** lấy từ **`37` trận đấu** (sau khi lọc bỏ 5 mẫu chạm biên ở ngưỡng `time_sec <= 2660s` để cửa sổ `[-15s, +15s]` không phải lặp frame biên), phân bổ thành 4 nhóm:
  - `open_play`: **`149`** mẫu (pha bóng sống, không có nhãn đặc biệt).
  - `high_impact`: **`99`** mẫu (`soccer-ball`, `soccer-ball-own`, `penalty`, `penalty-missed`, `y-card`, `r-card`, `yr-card`).
  - `set_piece`: **`98`** mẫu (`corner`, `whistle`, `substitution`, `injury`, `time`).
  - `contextual`: **`49`** mẫu (bình luận ngoài hành động sân cỏ: thống kê, giới thiệu, khán giả...).
  - Khi đo riêng hành động sân cỏ, hệ thống tách nhóm **Action Events Only = `346` mẫu** (`149 + 99 + 98`).
- **Chia Train/Test cấp trận đấu (Match-Level Split):** **`255` mẫu Train / `140` mẫu Test** thuộc các trận đấu hoàn toàn tách biệt (không rò rỉ màu áo, góc máy, sân vận động giữa Train và Test).
- **Nền đối chứng thật (True Non-Event Background):**
  - **Notebook 07 v2:** **`395` mẫu Background thật** lấy tại các thời điểm cách mọi mốc caption $\ge 20\text{s}$ (và cách nhau $\ge 15\text{s}$), cùng **Full-Rank Frame Pool gồm `14,060` frame** ngẫu nhiên (`N > 8,576` để giải phóng hoàn toàn trần hạng ma trận).
  - **Notebook 08 v2:** **`200` chuỗi Background thật dài `30s`** cách mọi mốc nhãn $\ge 20\text{s}$.

---

## 2. PHẦN A (NOTEBOOK 07 V2): GIẢI PHẪU ĐẶC TRƯNG E2E-SPOT VS BAIDU

### 2.1. Giai đoạn 2: Độ cô đặc, Effective Rank & Trùng lặp (PCA & FRI)

- **Nó là gì?**
  - **PCA & Phổ phương sai tích lũy ($N_{80\%}, N_{95\%}$):** Kiểm tra xem trong `8,576` chiều của Baidu hay `736` chiều của E2E-Spot, thông tin biến thiên tập trung vào vài trục đầu hay trải đều trên toàn bộ vector. $N_{80\%}, N_{95\%}$ là số trục chính ít nhất cần giữ lại để bảo toàn $80\%$ và $95\%$ tổng phương sai.
  - **Effective Rank (Roy & Vetterli) & Eff Ratio (%):** Đếm số chiều *thực sự đang mang entropy thông tin* dựa trên phổ giá trị kỳ dị $s_i = \sqrt{\lambda_i}$. Tỷ lệ `Eff Ratio = Effective Rank / D` đo **mật độ thông tin hữu hiệu** trên mỗi chiều.
  - **FRI (Feature Redundancy Index):** Trung bình trị tuyệt đối hệ số tương quan $|\text{corr}(d_i, d_j)|$ giữa các cặp chiều ngẫu nhiên (`0` = độc lập hoàn toàn, `1` = sao chép nhau).
- **Được đo như nào?**
  - Tính **đầy đủ toàn bộ phổ trị riêng** (không cắt trần `100` chiều như bản cũ) bằng tích lũy ma trận hiệp phương sai trên **Full-Rank Pool ($N = 14,060 > 8,576$)** và đối chứng thêm trên **Event Anchors ($N = 395$)**.
- **Kết quả thực tế ([`stage2_variance_redundancy.csv`](../../../03_experiments_and_results/02_feature_autopsy_v2/data/stage2_variance_redundancy.csv), [`stage2_pca_redundancy.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage2_pca_redundancy.png)):**

| Phạm vi đo | Đặc trưng | Tổng chiều ($D$) | Effective Rank | Eff Ratio (%) | $N_{80\%}$ (80% Var) | $N_{95\%}$ (95% Var) | Redundancy (FRI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-Rank Pool ($N=14,060$)** | **Baidu** | `8576` | `1256.5` | **`14.65%`** | **`16`** | **`133`** | `0.1531` |
| **Full-Rank Pool ($N=14,060$)** | **E2E-Spot** | `736` | `431.2` | **`58.59%`** | **`50`** | **`245`** | `0.1470` |
| Event Anchors ($N=395$) | Baidu | `8576` | `186.0` | `2.17%` | `13` | `69` | `0.1573` |
| Event Anchors ($N=395$) | E2E-Spot | `736` | `233.2` | `31.68%` | `39` | `132` | `0.1512` |

- **Ý nghĩa:**
  - Khi đo đúng không bị trần hạng (`N = 14,060`), Baidu có `1256.5` chiều hữu hiệu, nhưng mật độ sử dụng chỉ đạt **`14.65%`**: **chỉ `16` chiều đầu đã gom `80%` phương sai** và `133` chiều (`1.55%` tổng dung lượng) đã gom `95%` phương sai — phần lớn trong `8,576` chiều còn lại mang biên độ biến thiên rất nhỏ.
  - E2E-Spot có **`Eff Ratio = 58.59%` (gấp `4` lần Baidu)** và cần tới `245/736` chiều (`33.3%`) để đạt `95%` phương sai. Điều này chứng minh E2E-Spot cực kỳ **cô đặc và cân bằng**: giảm `91.4%` kích thước lưu trữ mà không bị sụp đổ phương sai.

---

### 2.2. Giai đoạn 3: Tương đồng hình học (Linear CKA) & Tái dựng (RidgeCV)

- **Nó là gì?**
  - **Linear CKA (Centered Kernel Alignment, từ `0` đến `1`):** Đo xem hai không gian biểu diễn (`736d` và `8576d`) có sắp xếp quan hệ giống/khác giữa các sự kiện theo cùng một cấu trúc hình học hay không (bất biến với phép xoay và co giãn).
  - **RidgeCV Reconstruction (`736d -> 8576d`):** Kiểm tra xem một phép chiếu tuyến tính có phạt L2 học trên tập Train có đoán lại được vector Baidu từ vector E2E-Spot trên tập Test hay không.
- **Được đo như nào?**
  - Tính `Global CKA` và `Group CKA` (theo 4 nhóm hành động) tại tâm sự kiện $t^*$, `Temporal CKA` trên `30` bước đồng bộ `1 FPS` (`[-15s .. +14s]`), và khớp `RidgeCV` (`alphas = logspace(-2, 4, 13)`, chọn được `best alpha = 31.62`) trên `255` mẫu Train $\to$ đánh giá trên `140` mẫu Test.
- **Kết quả thực tế ([`stage3_similarity_reconstruction.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage3_similarity_reconstruction.png)):**
  - **`Global Linear CKA = 0.3510`** (~`35.1%`).
  - **`Group CKA`:** `contextual = 0.5680`, `open_play = 0.4390`, `set_piece = 0.4355`, nhưng riêng **`high_impact = 0.2936`** (thấp nhất).
  - **`Temporal CKA` (`[-15s .. +14s]`):** Dao động từ `0.280` đến `0.437`; quanh `t* = 0s` chỉ `0.351`, nhưng từ `+5s` đến `+9s` sau sự kiện vọt lên **`0.411 – 0.437`**.
  - **`RidgeCV Reconstruction`:** **`Mean Cosine = 0.8576`**, **`MSE = 0.00184`**.
- **Ý nghĩa & Giải phẫu toán học sự khác biệt giữa `Linear CKA = 0.3510` và `RidgeCV Cosine = 0.8576` ([`build_feature_autopsy_notebook.py#L719-L760`](../../../02_e2e_spot_dvc/scripts/01_feature_engineering/build_feature_autopsy_notebook.py#L719-L760)):**
  - **1. `Linear CKA` đo cấu trúc phân biệt giữa các sự kiện (đã trừ tâm):** Code trừ trung bình từng chiều ($\tilde{X} = X - \bar{X}, \tilde{Y} = Y - \bar{Y}$) rồi tính 2 ma trận Gram $395 \times 395$: $K_E = \tilde{X}_E \tilde{X}_E^\top$ và $K_B = \tilde{X}_B \tilde{X}_B^\top$, trong đó mỗi phần tử $(i, j)$ là độ giống/khác giữa cặp sự kiện thứ $i$ và thứ $j$. Sau khi bóc phần nền chung của mọi clip sân cỏ đi, `CKA = 0.3510` (và thấp nhất ở **`high_impact = 0.2936`**) nghĩa là **cách E2E-Spot sắp xếp sự khác biệt giữa các sự kiện chỉ trùng ~35.1% với Baidu** — vì Baidu gom cụm theo ngữ cảnh clip `5s` pretrain trên `K400/IG-65M/OmniSource`, còn E2E-Spot mã hóa động lực học chuyển động sát khung hình từ `ImageNet-1K + Bi-GRU`.
  - **2. Tại sao `RidgeCV` vẫn đạt `Mean Cosine = 0.8576`?** Có 2 nguyên nhân toán học trực tiếp:
    1. `RidgeCV` **được phép học ma trận trọng số $W \in \mathbb{R}^{736 \times 8576}$ + hệ số chệch `intercept` $b$** ($\hat{y} = x W + b$) trên `255` mẫu Train để khớp nhất với Baidu, trong khi `CKA` không học $W$ mà giữ nguyên tỷ lệ các trục gốc. Vì `80%–95%` phương sai Baidu tập trung ở `16–133` trục chính đầu tiên, hàm mất mát bình phương của `RidgeCV` dễ khớp tốt các trục biên độ lớn này.
    2. `RidgeCV Cosine` đo **không trừ tâm (uncentered)** nên `intercept` $b$ và các trục lớn dễ dàng khôi phục phần hướng nền chung của video bóng đá, kéo Cosine tổng thể lên `0.8576`.
  - **3. Kết luận cho thiết kế kiến trúc:** `RidgeCV = 0.8576` **có chứng minh** rằng thông tin để tái dựng hướng biểu diễn tổng thể của Baidu *là có nằm sẵn* bên trong `736d` của E2E-Spot. Tuy nhiên, `CKA = 0.3510` (`high_impact = 0.2936`) chỉ ra rằng cấu trúc phân biệt từng sự kiện đột biến sau khi trừ nền vẫn lệch hình học $\implies$ đây là cơ sở để đặt giả thuyết đối chứng thực nghiệm giữa phép chiếu tuyến tính (`V1`) và **Adapter phi tuyến (`V2`) + `Q-Former` + căn chỉnh đối lập `Stage 1 P3 (ITC)`** khi đưa vào GPT-2.

---

### 2.3. Giai đoạn 4: Động lực học thời gian (Autocorrelation, Delta(t), PBR)

- **Nó là gì?**
  - **Autocorrelation $R(\tau)$:** Độ tương đồng cosine trung bình giữa hai frame cách nhau $\tau = 1\text{..}14$ giây. Giảm nhanh nghĩa là vector phản ứng nhạy theo từng giây; giảm chậm nghĩa là vector mang tính "trì"/bối cảnh kéo dài.
  - **Vận tốc biến thiên $\Delta(t) = \|\hat{f}_t - \hat{f}_{t-1}\|_2$:** Tốc độ xoay hướng của vector đã chuẩn hóa L2 (`||f||_2 = 1`) giữa hai frame kế tiếp.
  - **PBR (Peak-to-Baseline Ratio) & Peak / Non-Event BG:** `PBR` đo tỷ lệ đỉnh $\Delta(t)$ trong vùng trung tâm `[-2s, +2s]` so với chính nền đầu đoạn `[-15s, -10s]`; còn `Peak / Non-Event BG` so đỉnh đó với tốc độ biến thiên trung bình của **395 đoạn Background thật** (`mean_delta_bg`: Baidu = `0.3118`, E2E = `0.2926`).
- **Được đo như nào?**
  - Đo trên **346 Action Events** (loại bỏ `contextual`) ở tần số gốc của từng mô hình (`Baidu 1.0 FPS`, `E2E-Spot 2.0833 FPS`), so với đường nền `Non-Event BG`.
- **Kết quả thực tế ([`stage4_temporal_dynamics.png`](../../../03_experiments_and_results/02_feature_autopsy_v2/plots/stage4_temporal_dynamics.png)):**
  - **$R(\tau)$:** E2E-Spot luôn nằm **dưới** Baidu và dốc hơn (`tau=1s`: `~0.90` vs `~0.94`; `tau=14s`: `~0.53` vs `~0.64`).
  - **`PBR` (`[-2,+2]/[-15,-10]`):** E2E = **`1.0542`** vs Baidu = **`1.0492`** (ngang nhau, chỉ vượt ~5%).
  - **`Peak / Non-Event BG`:** Baidu = **`1.1026`** (`+10.26%` so với nền BG) vs E2E = **`1.0598`** (`+5.98%`). Trên đồ thị, Baidu phồng rộng từ `-7.5s` đến `+1.5s`, còn E2E dao động **răng cưa liên tục** theo nhịp `0.48s` quanh `t*` rồi rơi xuống vùng âm (`-5%..-6%`) sau `+2.5s`.
- **Ý nghĩa:**
  - E2E-Spot **thay đổi trạng thái nhanh theo từng giây** ($R(\tau)$ tụt nhanh) và dao động nhịp `0.48s`, còn Baidu giữ trí nhớ bối cảnh mượt và lâu hơn.
  - Do mốc thời gian của SoccerNet-Caption là lúc **BLV nói** (có độ trễ/dao động tự nhiên vài giây so với động tác sút/va chạm), không thể chỉ trích 1 frame đơn lẻ tại `t*` cho E2E-Spot mà cần gom một cửa sổ chuỗi frame bằng cơ chế pooling/attention phù hợp.

---

### 2.4. Giai đoạn 5: Linear Probing Công bằng trên Nhãn SoccerNet-Caption

- **Nó là gì & Được đo như nào?**
  - Huấn luyện bộ phân loại tuyến tính đơn giản (`StandardScaler` + PyTorch GPU `LBFGS` với `class_weight="balanced"`, chọn `C` bằng 3-fold CV) trên **`255` mẫu Train**, rồi kiểm tra trên **`140` mẫu Test độc lập theo trận**. Vì bộ phân loại tuyến tính không thể tự trích xuất đặc trưng sâu mới, điểm **`Macro-F1`** đo trực tiếp độ sạch và khả năng tách lớp sẵn có bên trong vector gốc.
  - Kiểm tra cả vector đơn điểm tại `t*` (`Anchor`) lẫn vector gộp trung bình `±1.5s Pool` và vector ghép thô `[E2E; Baidu]` (`9312d`).
- **Kết quả thực tế ([`stage5_linear_probing.csv`](../../../03_experiments_and_results/02_feature_autopsy_v2/data/stage5_linear_probing.csv)):**

| Bài toán (Match-Level Test) | Baidu (`8576d` Anchor) | E2E-Spot (`736d` Anchor) | Ghép `[E2E; Baidu]` (`9312d`) | Baidu (`±1.5s`) | E2E-Spot (`±1.5s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1A. Mọi Caption vs True BG** (`Macro-F1`) | `0.6424` | **`0.7031`** | `0.6708` | `0.6784` | **`0.7064`** |
| **1B. Action Events vs True BG** (`Macro-F1` / `AUC`) | `0.6518` / `0.7511` | **`0.7267`** / `0.7991` | — | `0.7132` / `0.7649` | `0.7119` / **`0.8005`** |
| **2A. 3 Nhóm Hành động** (`Macro-F1`) | `0.5053` | **`0.6336`** | `0.5917` | `0.5246` | **`0.6522`** |
| **2B. Đủ 4 Nhóm (+ `contextual`)** (`Macro-F1`) | `0.4311` | **`0.5072`** | `0.4667` | — | — |

- **Ý nghĩa:**
  1. **E2E-Spot (`736d`) vượt trội Baidu (`8576d`) trên toàn bộ 4 tác vụ** (`+6.1%` đến **`+12.83%` Macro-F1** ở phân loại 3 nhóm hành động). Điều này bác bỏ hoàn toàn giả thuyết rằng E2E-Spot thiếu thông tin hành động.
  2. **Ghép thẳng `[E2E; Baidu]` (`9312d`) làm giảm F1** so với dùng mình E2E (`0.5917 < 0.6336` ở 2A; `0.6708 < 0.7031` ở 1A) do `8,576` chiều dư của Baidu gây nhiễu quá khớp ở cỡ mẫu Train vừa phải.
  3. Điểm yếu trước đây khi đưa E2E-Spot vào GPT-2 nằm ở **khoảng cách biểu diễn sang không gian ngôn ngữ** (`CKA = 0.351`), chứ không phải E2E-Spot thiếu tín hiệu nhận diện pha bóng.

---

## 3. PHẦN B (NOTEBOOK 08 V2): KHẢO SÁT CỬA SỔ THỜI GIAN TỐI ƯU CHO E2E-SPOT

DeLTA-Lab mặc định cắt đoạn **`30 giây` (`[-15s, +15s]`)** cho Baidu. Notebook 08 v2 kiểm tra xem với E2E-Spot (`2.0833 FPS`), lấy cửa sổ bao nhiêu giây quanh `t*` là tốt nhất — vừa đủ ngữ cảnh, vừa không bị loãng nhiễu bởi các pha bóng kế cận.

### 3.1. Trục 1: Đường cong Vận tốc Vượt Nền & Connected FWHM

- **Nó là gì?**
  - **Đường cong % vượt nền (`Excess Velocity %`):** Biểu diễn xem tại mỗi thời điểm lệch so với $t^*$ (`-15s` đến `+15s`), vector đặc trưng của hành động đang biến thiên nhanh hơn bao nhiêu % so với lúc trận đấu không có sự kiện.
  - **Connected FWHM (Full Width at Half Maximum):** Khoảng thời gian *liên tục* bao quanh đỉnh cao nhất mà cường độ vượt nền vẫn giữ được ít nhất `50%` giá trị đỉnh — giúp đo xem xung động tác diễn ra trong một dải rộng hay chỉ chớp nháy.
- **Được đo như nào?**
  - Lấy **346 Action Events** làm chuẩn, tính $\Delta(t) = \|\hat{f}_t - \hat{f}_{t-1}\|_2$ trên chuỗi đã chuẩn hóa L2, rồi quy đổi sang `% vượt nền` theo công thức $(\Delta_{\text{act}}(t) / \Delta_{\text{bg}} - 1) \times 100\%$ với $\Delta_{\text{bg}}$ là trung bình của **200 chuỗi True Background**; đồng thời vẽ riêng từng nhóm (`open_play`, `high_impact`, `set_piece`, `contextual`).
- **Kết quả thực tế ([`01_temporal_velocity_profile.png`](../../../03_experiments_and_results/03_optimal_context_window_v2/plots/01_temporal_velocity_profile.png)):**
  - **Baidu:** Đỉnh vượt nền đạt **`+12.27%`**, vùng Connected FWHM nằm trước $t^*$ từ **`-7.5s` đến `-3.5s`** (độ rộng **`4.0s`**), kèm một đỉnh phụ `+11.9%` quanh `0s..+1s`.
  - **E2E-Spot:** Đỉnh vượt nền đạt **`+6.46%` tại `t = -0.24s`**, nhưng **`Connected FWHM = 0.0s`** (`[-0.24s, -0.24s]`) do đường biến thiên có dạng **răng cưa nhọn** ở tần số `2.0833 FPS` (`0.48s/frame`). Vùng duy trì giá trị dương tập trung từ **`-7s` đến `+2.5s`**, sau `+2.5s` phần lớn rơi xuống dưới nền `0%` (`-5%..-6%`).
  - **Theo nhóm nhãn:** `open_play` (`n=149`) duy trì dương rộng từ `-8s` đến `+2s` (`+5%..+14%`); `high_impact` (`n=99`) chủ yếu âm (`-5%..-15%`, chỉ nháy lên ở `0s..+1s` và `+5s`) vì sau bàn thắng/thẻ phạt là khoảng dừng ăn mừng/xếp đá phạt; `set_piece` (`n=98`) vọt trước `-9s` và tăng lại sau `+6s..+12s` khi đá bóng vào cuộc; `contextual` (`n=49`) dao động ngẫu nhiên.
- **Ý nghĩa:**
  - Không thể cắt 1–2 frame quanh `t*` cho E2E-Spot vì tín hiệu `0.48s` bị răng cưa mạnh — cần một bộ gom thời gian (`Q-Former` / pooling nhiều frame) để làm mượt và tích hợp toàn bộ dải `[-7s, +2.5s]` trở ra.
  - Đặc trưng hành động sân cỏ có xu hướng **bắt đầu từ trước `t*`** (nhất là `open_play`), còn sau `+2.5s` nhiều pha bóng bắt đầu lắng xuống hoặc chuyển cảnh.

---

### 3.2. Trục 2: Năng lượng Biến động Tích lũy (Match-Demeaned & Excess Energy)

- **Nó là gì?**
  - **Match-Demeaned Deviation Energy (%):** Đo xem một cửa sổ dài $T$ giây quanh $t^*$ giữ được bao nhiêu % tổng độ lệch biến động của cả đoạn `30s`, **sau khi đã trừ đi đặc trưng tĩnh của trận đấu đó** (màu áo, mặt sân).
  - **Excess Velocity Energy (%):** Đo xem cửa sổ $T$ giây gom được bao nhiêu % tổng năng lượng chuyển động *thực sự vượt trên nền Background* ($\sum \max(0, \Delta(t) - \Delta_{\text{bg}})$) của cả `30s`.
- **Được đo như nào?**
  - Quét đối xứng 9 mốc độ dài $T \in \{1, 2, 4, 6, 8, 10, 16, 20, 30\}\text{s}$ (tương ứng `3` đến `63` frames E2E-Spot) trên 346 Action Events; quy chuẩn mốc `30s = 100%`.
- **Kết quả thực tế ([`optimal_window_sweep_v2.csv`](../../../03_experiments_and_results/03_optimal_context_window_v2/data/optimal_window_sweep_v2.csv)):**

| Cửa sổ $T$ | Frames E2E | Match-Demeaned Energy (E2E) | Excess Velocity Energy (E2E) | Match-Demeaned Energy (Baidu) | Excess Velocity Energy (Baidu) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | `3` | `4.86%` | `3.46%` | `3.35%` | `3.96%` |
| **4s** | `9` | `14.51%` | `13.75%` | `16.82%` | `15.76%` |
| **8s** | `17` | `27.28%` | `26.32%` | `30.92%` | `29.51%` |
| **16s** | `35` | `55.88%` | `56.69%` | `57.79%` | `58.18%` |
| **20s** | `43` | **`68.46%`** | **`69.43%`** | `70.77%` | `70.36%` |
| **30s** | `63` | `100.00%` | `100.00%` | `100.00%` | `100.00%` |

- **Ý nghĩa:**
  - Cả hai đường năng lượng cơ học đều tăng **gần như tuyến tính** theo số giây (`~3.4%/giây`), chứng tỏ trong bóng đá các pha di chuyển và chuyển động khung hình trải đều khắp 30 giây chứ không dồn cục tại 1 giây tâm.
  - Vì năng lượng tăng thẳng băng không có "điểm gập", **không thể chỉ dựa vào tích lũy năng lượng để chọn $T^*$** — bắt buộc phải đối chiếu với Trục 3 (bão hòa cấu trúc thông tin CKA) và Trục 3B (năng lực phân loại thực tế).

---

### 3.3. Trục 3: Match-Demeaned Trajectory CKA (Chống rò rỉ đặc trưng trận đấu)

- **Nó là gì?**
  - Đo xem quỹ đạo `T` giây của E2E-Spot bảo toàn được bao nhiêu % **cấu trúc phân biệt giữa các tình huống** so với:
    1. **`Self-Trajectory CKA`:** chính chuỗi đầy đủ `30s` của E2E-Spot.
    2. **`Relative Cross-CKA vs Baidu 30s (%)`:** chuỗi `30s` của Baidu (so với mức trần tại `30s`).
  - *Điểm nâng cấp của V2:* Toàn bộ vector được **trừ trung bình trận đấu (`Match-Demeaning`)** trước khi tính CKA để loại bỏ hoàn toàn việc điểm CKA bị thổi phồng giả nhờ nhận diện cùng trận đấu.
- **Được đo như nào?**
  - Trải phẳng chuỗi residual `sub_e_res` (`[N_act, L_T * 736]`) và tính Dual-Gram Linear CKA với `X_e_30s_res_flat` và `X_b_30s_res_flat` ở từng mốc $T \in \{1..30\}\text{s}$.
- **Kết quả thực tế ([`optimal_window_sweep_v2.csv`](../../../03_experiments_and_results/03_optimal_context_window_v2/data/optimal_window_sweep_v2.csv), [`02_saturation_and_context_probing.png`](../../../03_experiments_and_results/03_optimal_context_window_v2/plots/02_saturation_and_context_probing.png)):**
  - **`T = 1s` (`3` frames):** `Self-CKA = 0.7839` (`78.39%`), `Rel Cross-CKA = 76.46%`.
  - **`T = 8s` (`17` frames):** `Self-CKA = 0.8512` (đạt ngưỡng **`>= 0.85`**), `Rel Cross-CKA = 83.65%`.
  - **`T = 16s` (`35` frames):** `Self-CKA = 0.9316` (đạt ngưỡng **`>= 0.90`**), `Rel Cross-CKA = 92.22%` (vượt **`>= 90%`** trần Baidu 30s).
  - **`T = 20s` (`43` frames):** `Self-CKA = 0.9642` (**`96.42%`**), `Rel Cross-CKA = 95.72%` (**`95.72%`**).
- **Ý nghĩa:**
  - Khác hẳn với đường năng lượng tăng đều, cấu trúc thông tin phân biệt tình huống (`Match-Demeaned CKA`) **bão hòa rất nhanh**: tại **`16s–20s`**, E2E-Spot đã bảo toàn **`93.2%–96.4%`** cấu trúc thông tin của cả `30s` và đạt **`92.2%–95.7%`** trần tương đồng với Baidu `30s`. Lấy dài hơn `20s` chỉ mang thêm rất ít thông tin mới (`< 4%`) trong khi làm tăng chi phí tính toán và nguy cơ nhiễu rìa.

---

### 3.4. Trục 3B: Direct Context-Window Probing (5-Fold Match GroupKFold)

- **Nó là gì?**
  - Thước đo thực chứng trực tiếp nhất: thay vì chỉ đo hình học, ta kiểm tra xem **cửa sổ dài bao nhiêu giây thì phân loại đúng 3 nhóm hành động (`open_play`, `high_impact`, `set_piece`) cao nhất**, đồng thời so sánh 3 cách đặt vị trí cửa sổ: **Đối xứng (`[-T/2, +T/2]`)**, **Thiên quá khứ (`70% trước / 30% sau`)**, và **Thiên tương lai (`30% trước / 70% sau`)**.
- **Được đo như nào?**
  - Tại mỗi độ dài $T$ và mỗi kiểu đặt cửa sổ trên 346 Action Events, gộp `[Mean Pool; Max Pool]` (`1472d`), chạy kiểm chứng chéo **5-Fold `GroupKFold` theo trận đấu** (`StandardScaler` + Logistic Regression cân bằng lớp) và ghi nhận `Macro-F1`.
- **Kết quả thực tế ([`optimal_window_sweep_v2.csv`](../../../03_experiments_and_results/03_optimal_context_window_v2/data/optimal_window_sweep_v2.csv), [`02_saturation_and_context_probing.png`](../../../03_experiments_and_results/03_optimal_context_window_v2/plots/02_saturation_and_context_probing.png)):**

| Độ dài $T$ | Frames E2E | Symmetric `Macro-F1` | Pre-biased (`70/30`) | Post-biased (`30/70`) | Nhận xét |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1s** | `3` | `0.7019` | `0.7059` | `0.7019` | Bám lõi tại tâm `t*` |
| **2s – 6s** | `5 – 13` | `0.6876 – 0.6897` | `0.6724 – 0.6973` | `0.6809 – 0.6965` | Thiếu ngữ cảnh diễn biến |
| **8s – 10s** | `17 – 21` | `0.6846 – 0.6927` | **`0.7062 – 0.7095`** | `0.6688 – 0.6884` | `Pre-biased` vượt rõ `Post-biased` |
| **16s** | `35` | `0.7072` | `0.7121` | `0.7000` | Tăng tốc mạnh |
| **20s (`T*`)** | **`43`** | **`0.7363`** *(Đỉnh)* | `0.7216` | `0.7149` | **Đỉnh tuyệt đối (`Bal_Acc = 0.7393`)** |
| **30s** | `63` | `0.7022` | `0.7022` | `0.7022` | **Tụt `-3.41%` F1 do loãng nhiễu rìa!** |

- **Ý nghĩa (Quyết định chốt thiết kế cửa sổ):**
  1. **Tại sao `30s` lại thua `20s` tới `3.41%` Macro-F1 (`0.7022` vs `0.7363`)?** Vì trong đoạn `10s` ngoài cùng (`[-15,-10]` và `[+10,+15]`), video thường bắt đầu dính sang pha bóng khác hoặc cảnh quay chậm/khán đài không liên quan, làm bộ gộp bị **loãng nhiễu**.
  2. **Tại sao vùng `8s–10s` `Pre-biased` luôn thắng `Post-biased`?** Vì nguyên nhân hành động (pha lên bóng, sút, phạm lỗi) xảy ra **trước** khi BLV hoàn tất lời bình luận tại `t*`; nhìn nhiều về phía sau `t*` lại dễ dính đoạn bóng chết hoặc ăn mừng.
  3. **`T* = 20s` (`43` frames, `[-10s, +10s]`) là điểm ngọt tối ưu nhất:** Đạt **`Macro-F1 = 0.7363`** cao nhất toàn bộ khảo sát, đồng thời giữ `96.4%` cấu trúc trajectory 30s (`Self-CKA = 0.9642`) và giảm `31.7%` số frame đầu vào so với `30s` (`43` vs `63` frames).

---

### 3.5. Trục 4: Bất đối xứng Pre-Event vs Post-Event (Alpha)

- **Nó là gì & Được đo như nào?**
  - Chỉ số $\alpha = \frac{\mu_{\text{pre}} - \mu_{\text{post}}}{\mu_{\text{pre}} + \mu_{\text{post}}}$ so sánh tổng lượng vận tốc vượt nền ở nửa trước `[-15s, 0s)` ($\mu_{\text{pre}}$) với nửa sau `(0s, +15s]` ($\mu_{\text{post}}$).
  - Quy ước: $\alpha > +0.02$ là **thiên Pre (buildup)**, $\alpha < -0.02$ là **thiên Post (reaction)**, trong khoảng `[-0.02, +0.02]` là **cân bằng**.
- **Kết quả thực tế ([`optimal_temporal_window_report.json`](../../../03_experiments_and_results/03_optimal_context_window_v2/optimal_temporal_window_report.json)):**
  - `open_play`: **`+0.0711`** $\to$ **Thiên rõ về Pre-Event (buildup)**.
  - `high_impact`: **`+0.0178`** $\to$ Cân bằng (hơi thiên nhẹ Pre).
  - `set_piece`: **`+0.0197`** $\to$ Cân bằng (hơi thiên nhẹ Pre).
  - `contextual`: **`-0.0021`** $\to$ Không có hướng thời gian.
- **Ý nghĩa:**
  - Nhất quán hoàn toàn với Trục 3B: các pha `open_play` (chiếm tỷ trọng lớn nhất trong SoccerNet-Caption) tích tụ chuyển động ở **phía trước `t*`**, còn `high_impact` và `set_piece` có cả pha dẫn nhập trước `t*` lẫn phản ứng/đá phạt sau `t*`. Do đó cửa sổ đối xứng **`20s` (`[-10s, +10s]`)** (hoặc hơi dịch quá khứ **`[-12s, +8s]`**) bao phủ tốt nhất cả hai cơ chế này.

---

## 4. ĐỐI CHIẾU TỪ BÀI BÁO GỐC & CHIẾN LƯỢC THIẾT KẾ KIẾN TRÚC CAPTIONING

Tổng hợp cả bằng chứng giải phẫu V2 lẫn bản chất hai bài báo gốc ([`2106.14447v1.md`](../../02_literature_review/papers_foundation/paper-md/Nhom_2_Action_Spotting_PES/2106.14447v1.md), [`2207.10213v1.md`](../../02_literature_review/papers_foundation/paper-md/Nhom_2_Action_Spotting_PES/2207.10213v1.md)):

1. **Tài nguyên thông tin của E2E-Spot (`736d`) đã đủ mạnh cho hành động bóng đá:**
   - Nhẹ hơn Baidu **`91.4%`**, mật độ thông tin hữu hiệu gấp **`4` lần** (`58.59%` vs `14.65%`), và thắng Baidu **`+6.1%` đến `+12.8%` Macro-F1** khi phân biệt sự kiện với nền và phân loại hành động ngay trên nhãn SoccerNet-Caption.
2. **Nút thắt thực sự nằm ở "cầu nối ngữ nghĩa", không phải thiếu thông tin hành động:**
   - Baidu được tiền huấn luyện trên kho ngữ nghĩa hành động lớn (Kinetics-400, IG-65M, OmniSource) nên vector nằm gần không gian ngôn ngữ của GPT-2. E2E-Spot chỉ pretrain ImageNet-1K và tối ưu cho Action Spotting nên `Linear CKA` với Baidu chỉ đạt `0.3510` (`0.2936` ở `high_impact`).
   - Vì vậy kiến trúc phải tập trung vào **Adapter + Q-Former** (cộng bước căn chỉnh Video–Text / warmup đóng băng GPT-2 trước khi joint finetuning) để chuyển đặc trưng hành động động học `736d` sang không gian embedding ngôn ngữ `768d` của GPT-2.
3. **Thông số cửa sổ thời gian khuyến nghị cho E2E-Spot:**
   - Sử dụng **`T* = 20s` (`43 frames` tại `2.0833 FPS`, tức `[-10s, +10s]` hoặc thử nghiệm ablation thêm `[-12s, +8s]`)** làm đầu vào cho Q-Former thay vì mặc định `30s` (`63 frames`) của Baidu — vừa đạt đỉnh phân loại hành động (`Macro-F1 = 0.7363` vs `0.7022` ở `30s`), vừa giữ `96.4%` cấu trúc trajectory, vừa giảm `31.7%` số frame dư thừa.
