# 📝 Q&A ÔN TẬP KIẾN THỨC: ĐẶC TRƯNG E2E-SPOT VS. BAIDU & LÝ DO THIẾT KẾ KIẾN TRÚC CUỐI CÙNG

> **Nguồn đối chiếu chính:** [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](../03_feature_analysis/01_theory_and_reasoning/02_so_sanh_2_paper_baidu_vs_e2espot.md), [`01_ke_hoach_trich_xuat_e2espot.md`](../03_feature_analysis/02_experiment_and_code_plans/01_ke_hoach_trich_xuat_e2espot.md), [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](../03_feature_analysis/03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md), [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](../04_architecture_and_eval/03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md).

---

## Câu hỏi 1: Đặc trưng và sự khác biệt giữa E2E-Spot và Baidu

> **Hỏi:** *Bắt đầu nhắc lại kiến thức cho đỡ quên, đầu tiên là trình bày đặc trưng và sự khác biệt giữa E2E-Spot và Baidu.*

### 1. Khác biệt từ gốc: Cách tạo ra 2 bộ vector

| Tiêu chí | Baidu (`2106.14447v1`) | E2E-Spot (`2207.10213v1`) |
| :--- | :--- | :--- |
| **Triết lý & Kiến trúc** | **Ghép 5 mạng video 3D/ViT lớn** (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`), chuẩn hóa L2 rồi nối phẳng. | **1 mạng nhẹ ~4.5M params:** `RegNet-Y 200MF` (2D CNN) + **`GSM` gắn tại `conv1`** (dịch `1/4` kênh sang frame $t-1, t+1$) + **`1-layer Bi-GRU`** (`368` thuận + `368` nghịch). |
| **Tiền huấn luyện (Pretrain)** | Kho ngữ nghĩa video khổng lồ (`Kinetics-400`, `IG-65M`, `OmniSource`) $\to$ fine-tune 18 lớp *SoccerNet-v2*. | Chỉ pretrain ảnh tĩnh **`ImageNet-1K`** $\to$ train end-to-end cho Action Spotting *SoccerNet-v2* (`Tight mAP = 66.73%` vs Baidu `49.56%`). |
| **Cách trích xuất & Tần số** | Trượt cửa sổ **5 giây**, `stride = 1s` $\implies$ **`1.0 FPS`**. | Lấy frame `224×224` với `stride = 12` trên video `25 FPS` $\implies$ **`25/12 ≈ 2.0833 FPS`** (`0.48s/frame`), clip `100f` gối đầu `50%`. |
| **Kích thước vector** | **`8,576` chiều** (rất nặng). | **`736` chiều** (nhẹ hơn **`91.4%`**). |

### 2. Khác biệt bản chất đã chứng minh bằng thực nghiệm (`NB07 v2` & `NB08 v2`)

1. **Mật độ thông tin (`Effective Rank`):**
   * Baidu phình to `8,576` chiều nhưng **`80%` phương sai dồn vào chỉ `16` trục** (`95%` vào `133` trục) $\implies$ **`Eff Ratio = 14.65%`**.
   * E2E-Spot cô đặc gấp **4 lần**: **`Eff Ratio = 58.59%`** (`245/736` trục mang `95%` phương sai). Giảm 91% dung lượng nhưng không bị sụp đổ thông tin.
2. **Năng lực phân biệt hành động (`Linear Probing`):**
   * Trên cùng bộ nhãn *SoccerNet-Caption*, E2E-Spot **thắng Baidu ở cả 4 bài kiểm tra tuyến tính** (`3-Action Macro-F1 = 0.6336` / `±1.5s Pool = 0.6522` vs Baidu `0.5053` / `0.5246`).
   * $\implies$ **E2E-Spot không hề thiếu thông tin hành động**, thậm chí tách pha bóng sạch hơn Baidu.
3. **Cấu trúc hình học (`RidgeCV` vs `Linear CKA`):**
   * `RidgeCV` tái dựng Baidu đạt `Cosine = 0.8576` (chứng minh thông tin hướng tổng thể của Baidu *có tồn tại* trong `736d`), **nhưng** `Linear CKA` sau khi trừ nền chung chỉ đạt **`0.3510`** (riêng `high_impact = 0.2936`).
   * $\implies$ Hai mô hình sắp xếp các sự kiện theo **2 bản đồ hình học khác nhau**: Baidu gom theo *ngữ cảnh cảnh quay 5s*, E2E-Spot gom theo *động lực học chuyển động từng frame*.
4. **Động lực học thời gian (`R(tau)`, $\Delta(t)$, `FWHM`, $\alpha$):**
   * **Baidu:** Do trộn snippet `5s`, vector biến đổi mượt và "trì" ($R(\tau)$ giảm chậm `0.94 → 0.64`, `FWHM = 4.0s`).
   * **E2E-Spot:** Nhạy ngắn hạn từng `0.48s` ($R(\tau)$ tụt nhanh `0.90 → 0.53`), đồ thị vận tốc **dao động răng cưa (`FWHM = 0.0s`)**, vùng tín hiệu dương tập trung `[-7s, +2.5s]`, và các pha `open_play` thiên rõ về **Pre-Event ($\alpha = +0.0711$)** (xảy ra trước khi BLV dứt câu).

**Chốt 1 câu để nhớ lâu:**
* **Baidu (`8576d @ 1 FPS`)**: Mượt, giàu ngữ nghĩa sẵn từ `K400/IG-65M` (gần ngôn ngữ GPT-2), nhưng nặng và mờ chi tiết vi mô.
* **E2E-Spot (`736d @ 2.0833 FPS`)**: Siêu nhẹ, nhạy từng `0.48s`, tách hành động **giỏi hơn** Baidu, nhưng chỉ học từ `ImageNet-1K + Spotting` nên **lệch hệ quy chiếu ngữ nghĩa** so với GPT-2 (`CKA = 0.3510`) và bị răng cưa ngắn hạn.

---

## Câu hỏi 2: Tại sao lại thiết kế kiến trúc cuối cùng cho E2E-Spot DVC như vậy?

> **Hỏi:** *Tại sao mình lại thiết kế kiến trúc model cuối cùng cho E2E DVC như vậy? Lý do chia làm 2 phần: Phần 1 là kết quả thực nghiệm so sánh với các kiến trúc khác (kẻ bảng); Phần 2 là lý do về mặt logic vì sao đối với đặc tính của E2E-Spot thì kiến trúc này lại phù hợp.*

Kiến trúc cuối cùng được chọn cho **E2E-Spot DVC** gồm 2 nhánh:
* **Nhánh A (Action Spotting):** `1A1_A3k9_conv1d_L1_R1` (`LayerNorm(736) → Linear(736→256) + Conv1d(k=9, pad=4) → GELU → Dropout(0.2) + Residual → Linear(256→16)`), loss `WeightedSequenceCELoss (fg_weight=10.0)`, bán kính nhãn `R1 (±1 frame)`, hậu xử lý `actionness Greedy NMS (W=30s, th=0.20)`.
* **Nhánh B (Captioning):** `2B2_V2_P3_G1_T30_M16` (`Adapter V2` + `Q-Former 4 tầng, T=30s, M=16, Relative Time PE` + `Stage 1 P3 (15-cls + ITC)` + `Stage 2 G1 Unfrozen GPT-2 lr=5e-5`, giải mã `Beam Search D2 k=3, rep_penalty=1.2`; kèm biến thể Event Prompt `C2`).

### PHẦN 1: Bằng chứng thực nghiệm so sánh với các kiến trúc khác

#### 1.1. Nhánh A — Action Spotting (`step0` & `step1_branch_a_spotting`, 98 trận Test)

| Mô hình | Kiến trúc / Loss / Bán kính | `Val a_mAP` | `Test a_mAP` | `Test a_mAP_30` | `Test F1@30s` | `Test F1@5s` | `Spots/trận` | Nhận xét chọn/loại |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `A0_B0_full` | `QFormer_30s` / `CE` / `R0` | — | `0.1648` | `0.1701` | `0.5177` | `0.1285` | `112.8` | Mốc gốc DeLTA Lab; `30s` làm mờ đỉnh |
| `1A1_A1_linear_L1_R1` | `Frame Linear (1f)` / `WCE` / `R1` | `0.2018` | `0.1890` | `0.2077` | `0.5156` | `0.1579` | `116.2` | Nhìn 1 frame `0.48s` bị nhiễu răng cưa |
| `1A1_A2_mlp_L1_R1` | `Frame MLP (1f)` / `WCE` / `R1` | `0.2076` | `0.1877` | `0.1974` | `0.5228` | `0.1568` | `108.4` | Nhìn 1 frame vẫn thua Conv1D |
| `1A1_A3k5_conv1d_L1_R1` | `Conv1D k=5 (±0.96s)` / `WCE` / `R1` | `0.2177` | `0.1843` | `0.1969` | `0.5290` | `0.1611` | `93.5` | Top-3; hẹp hơn `k=9` |
| **`1A1_A3k9_conv1d_L1_R1`** | **`Conv1D k=9 (±1.92s)` / `WCE` / `R1`** | **`0.2314`** | `0.2011` | `0.2145` | **`0.5320`** | **`0.1637`** | **`95.4`** | **CHỌN (`A_top1`):** Cân bằng nhất `a_mAP` + `F1@30s` + mật độ sát GT (`79.9`) |
| `1A2_A3_k9_L2_R1` | `Conv1D k=9` / `Focal` / `R1` | `0.2135` | **`0.2201`** | **`0.2349`** | `0.4851` | `0.1371` | `127.5` | `a_mAP` cao nhất nhưng tụt mạnh `F1@30s` & quá dày |
| `1A2_A3_k9_L1_R0` | `Conv1D k=9` / `WCE` / `R0 (1f)` | `0.1987` | `0.1771` | `0.1905` | `0.5304` | `0.1506` | `99.7` | Ép 1 frame tâm làm rớt `a_mAP` rõ rệt |
| `1A3_A3_k9_lr1e3_wd1e3` | `Conv1D k=9` (`lr=1e-3, wd=1e-3`) | `0.2197` | `0.1964` | `0.2076` | `0.5282` | `0.1632` | `120.1` | Top-2; mật độ spots cao hơn `A_top1` |

#### 1.2. Nhánh B — Captioning Oracle GT (`step0` & `step2_branch_b_captioning`, 98 trận Test)

| Mô hình | `V` / `P` / `G` | `T` / `M` | `Val CIDEr` | `Test CIDEr` | `Test METEOR` | `Test Dist_2` | `Max_Rep` | Nhận xét chọn/loại |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0_full` | `V1 / P2 / G1` | `30s / 8` | — | `0.3122` | `0.2357` | `0.0074` | `0.0857` | Mode Collapse nặng |
| `2B1_1_V1_P2_G2` | `V1 / P2 / G2` | `30s / 8` | `0.3064` | `0.3479` | `0.2394` | `0.0196` | `0.0579` | Adapter tuyến tính `V1` thua `V2` |
| `2B1_2_V2_P2_G1` | `V2 / P2 / G1` | `30s / 8` | `0.3438` | `0.3572` | `0.2414` | `0.0154` | `0.0858` | Top-2; `P2` kém hơn `P3` |
| `2B1_4_V2_P1_G1` | `V2 / P1 (None) / G1` | `30s / 8` | `0.3209` | `0.3575` | `0.2435` | `0.0084` | `0.1284` | **Bỏ Stage 1 $\to$ sập Mode Collapse** |
| `2B1_5_V2_P3_G1` | `V2 / P3 / G1` | `30s / 8` | `0.3656` | `0.3722` | `0.2434` | `0.0133` | `0.0738` | `P3` tăng `CIDEr` rõ rệt |
| `2B1_6_V2_P3_G2` | `V2 / P3 / G2` | `30s / 8` | `0.3411` | `0.3719` | `0.2420` | `0.0178` | `0.0705` | Top-3 (`1,207` unique captions) |
| `2B2_V2_P3_G1_T16_M8` | `V2 / P3 / G1` | `16s / 8` | `0.3411` | `0.3750` | `0.2406` | `0.0135` | `0.0721` | `Test Dist_2 < 0.015` |
| `2B2_V2_P3_G1_T20_M8` | `V2 / P3 / G1` | `20s / 8` | `0.3220` | `0.3387` | `0.2422` | `0.0133` | `0.0718` | Thấp nhất trong đợt `2B2` |
| `2B2_V2_P3_G1_T24_M8` | `V2 / P3 / G1` | `24s / 8` | `0.3373` | `0.3698` | `0.2411` | `0.0170` | `0.0567` | Top-4 |
| `2B2_V2_P3_G1_T30_M4` | `V2 / P3 / G1` | `30s / 4` | `0.3743` | `0.3575` | `0.2411` | `0.0129` | `0.0681` | `M=4` quá ít token $\to$ tụt `Dist_2` |
| **`2B2_V2_P3_G1_T30_M16`** | **`V2 / P3 / G1`** | **`30s / 16`** | **`0.3769`** | `0.3642` | `0.2405` | **`0.0169`** | **`0.0473`** | **CHỌN (`B_top1`):** Đỉnh `Val CIDEr`, lặp thấp nhất |
| `2B3` (4 models `HP1/HP2`) | `V2 / P3 / G1` (tăng LR + LS) | `30s / 4,16` | `0.3286–0.3948` | `0.3244–0.3813` | `0.2354–0.2392` | `0.0109–0.0115` | `0.0623–0.0797` | **Loại cả 4:** `Dist_2 < 0.015` |
| `B_top1_C2` (`step3`) | `V2 / P3 / G1` + Prompt `C2` | `30s / 16` | **`0.4691`** | **`0.5110`** | **`0.2607`** | `0.0174` | `0.0624` | Đột phá khi có nhãn chuẩn |

#### 1.3. End-to-End DVC (`step3_cross_dvc_3x3` & Đối chiếu DeLTA Lab Baidu)

| Hệ thống End-to-End | `CIDEr@30` | `METEOR@30` | `Bleu_4@30` | `Distinct_2` | `Max_Rep` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeLTA Lab Gốc (Baidu, `1,701` spots) | `0.3775` | **`0.2566`** | **`0.2506`** | **`0.0236`** | — |
| `B0_full` (DeLTA port E2E, `11,050` spots) | `0.3074` | `0.2335` | `0.2489` | `0.0050` | `0.0972` |
| `A_top1 × B_top1 (C1, D1 Greedy)` | `0.3658` | `0.2416` | `0.2406` | `0.0131` | `0.0513` |
| **`A_top1 × B_top1 (C1, D2 Beam k=3)`** | **`0.3818`** | `0.2384` | `0.2334` | **`0.0157`** | **`0.0355`** |

### PHẦN 2: Lý do logic — Vì sao kiến trúc này phù hợp với đặc tính của E2E-Spot?

1. **Tần số `FPS_eff = 25.0 / 12.0` (`float`) + `int(round(...))`:** E2E-Spot trích tại `stride = 12` trên video `25 FPS` (`0.48s/frame`); dùng số thực `25/12` triệt tiêu hoàn toàn sai số trôi `108` giây ở cuối hiệp khi làm tròn về `2.0 FPS`.
2. **Nhánh A `A3_k9` (`Conv1D k=9 = ±1.92s`) + `R1 (±0.48s)` + `WCE (fg=10)`:**
   * Làm mượt dao động răng cưa `0.48s` (`FWHM = 0.0s`) quanh vùng `±1.5s Pool` mà không hòa tan đỉnh như `Q-Former 30s` (`A0`).
   * `R1` bù sai số lượng tử hóa `1s` của nhãn `MM:SS`.
3. **Nhánh B `Visual Adapter V2` (Skip + nhánh phi tuyến `GELU`):** Gỡ rối `736d` mật độ cao gấp **4×** Baidu (`Eff Ratio = 58.59%`, `245/736` chiều mang `95%` phương sai, trạng thái ẩn `Bi-GRU` đan xen phi tuyến).
4. **Tiền huấn luyện `Stage 1 P3 (15-cls + ITC)`:**
   * Giải quyết lệch hình học `CKA = 0.3510` (`high_impact = 0.2936`) do E2E-Spot chỉ pretrain `ImageNet-1K`.
   * Giải quyết `62.69%` nhãn `""` dùng chung 1 lớp bằng `ITC` kéo visual tokens về embedding câu bình luận thật (`all-MiniLM-L6-v2`).
5. **`Q-Former` (`4` tầng, `T=30s`, `M=16`, `Relative Time PE` chỉ cho video `X`):** Khác với `Mean+Max Pool` (`NB08 v2`) bị loãng ở `30s`, Cross-Attention tự chọn lọc frame trọng tâm nên lấy trọn cả dẫn nhập lẫn dư chấn `+5s..+9s`; `M=16` đủ dung lượng tóm tắt `63` frames dày mà vẫn giữ đa dạng từ vựng.
6. **`Stage 2 G1` + `Beam Search D2 (k=3, rep_penalty=1.2)`:** `P3` đã căn chỉnh ngữ nghĩa xong ở Stage 1 nên mở khóa `G1` khớp mượt hơn; `Beam D2` hạ `Max_Rep_Rate` xuống `3.55%` và đưa `CIDEr@30` lên **`0.3818`**.
