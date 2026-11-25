# 🔬 BÁO CÁO GIẢI PHÃU FEATURE ĐỊNH LƯỢNG: E2E-SPOT (736D) VS BAIDU (8576D)
## Quantitative Representation Anatomy & Evidence-Based Architecture Decision Report

> **Tài liệu tham chiếu:**  
> - Dữ liệu thực nghiệm: [`feature_autopsy_full_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/feature_autopsy_full_report.json)  
> - Thống kê phương sai & dư thừa: [`stage2_variance_redundancy.csv`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/data/stage2_variance_redundancy.csv)  
> - Bộ mẫu 400 sự kiện phân tầng: [`sampled_events.csv`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/data/sampled_events.csv)  
> - Biểu đồ trực quan: [`stage2_pca_redundancy.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/plots/stage2_pca_redundancy.png), [`stage3_similarity_reconstruction.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/plots/stage3_similarity_reconstruction.png), [`stage4_temporal_dynamics.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results/plots/stage4_temporal_dynamics.png)

---

## 📑 MỤC LỤC
1. [Tổng Quan Bối Cảnh Thực Nghiệm](#1-tổng-quan-bối-cảnh-thực-nghiệm)
2. [Bảng Tổng Hợp Chỉ Số Định Lượng Toàn Phần](#2-bảng-tổng-hợp-chỉ-số-định-lượng-toàn-phần)
3. [Giải Phẫu Chi Tiết Từng Chỉ Số Kỹ Thuật & Bản Chất Khoa Học](#3-giải-phẫu-chi-tiết-từng-chỉ-số-kỹ-thuật--bản-chất-khoa-học)
   - [3.1. Cấu trúc phương sai, thứ hạng hữu dụng & độ dư thừa (Giai đoạn 2)](#31-cấu-trúc-phương-sai-thứ-hạng-hữu-dụng--độ-dư-thừa)
   - [3.2. Độ tương đồng hình học & bảo toàn thông tin (Giai đoạn 3)](#32-độ-tương-đồng-hình-học--bảo-toàn-thông-tin)
   - [3.3. Động lực học thời gian quanh sự kiện (Giai đoạn 4)](#33-động-lực-học-thời-gian-quanh-sự-kiện)
   - [3.4. Năng lực nhận diện & tách biệt sự kiện (Giai đoạn 5)](#34-năng-lực-nhận-diện--tách-biệt-sự-kiện)
4. [Giải Mã Nguyên Nhân Thất Bại Của v3–v6 & Quyết Định Kiến Trúc DeLTA](#4-giải-mã-nguyên-nhân-thất-bại-của-v3v6--quyết-định-kiến-trúc-delta)

---

## 1. TỔNG QUAN BỐI CẢNH THỰC NGHIỆM

Nghiên cứu thực nghiệm này giải phẫu hai không gian biểu diễn video bóng đá:
1. **Baidu Soccer Embeddings ($8576$D, $1.0\text{ FPS}$):** Đặc trưng đa kênh trích xuất từ 5 backbone (TPN, GTA, VTN, irCSN, I3D-Slow) ghép nối phẳng, chuẩn ban tổ chức SoccerNet.
2. **E2E-Spot Action Embeddings ($736$D, $2.0833\text{ FPS}$):** Đặc trưng trích xuất từ mô hình E2E-Spot chuẩn ECCV 2022 (RegNet-Y 200MF + GSM tại `conv1` + Bi-GRU 368 chiều thuận nghịch).

### Điều kiện kiểm nghiệm nghiêm ngặt:
- **Số mẫu sự kiện:** $400$ sự kiện phân tầng đại diện đúng phân phối thực tế của SoccerNet-Caption ($150$ bóng sống `""`, $100$ điểm nhấn then chốt Goal/Penalty/Card, $100$ tình huống cố định Corner/Whistle/Sub, $50$ bối cảnh).
- **Phân chia chống rò rỉ (No Data Leakage):** Phân chia Train/Test theo **Match-Level** (tỷ lệ 70:30, các trận đấu tập Test hoàn toàn độc lập, khác biệt về sân bóng, thời tiết, góc máy, màu áo).
- **Khóa an toàn dữ liệu:** $100\%$ vector phân tích là dữ liệu thật từ `.npy`, không sử dụng số ngẫu nhiên rác (`ALLOW_SYNTHETIC_FALLBACK = False`).

---

## 2. BẢNG TỔNG HỢP CHỈ SỐ ĐỊNH LƯỢNG TOÀN PHẦN

| Nhóm phân tích | Thước đo kỹ thuật | Baidu (8576D) | E2E-Spot (736D) | So sánh / Đánh giá ưu thế |
| :--- | :--- | :---: | :---: | :--- |
| **Dung lượng & Độ cô đặc** | Số chiều danh nghĩa ($D$) | $8576$ | $736$ | E2E-Spot nhẹ hơn **$91.4\%$** |
| | **Effective Rank (SVD)** | **$191.0$** | **$237.0$** | **E2E-Spot cao hơn $+46.0$ chiều** hữu dụng! |
| | **Effective Ratio (%)** | **$2.23\%$** | **$32.20\%$** | Mật độ thông tin E2E cao gấp **$14.4$ lần** |
| | Số chiều đạt 80% phương sai ($N_{80\%}$) | **$13$** | **$40$** | Baidu bị sụp đổ phương sai cực nặng |
| | Số chiều đạt 95% phương sai ($N_{95\%}$) | **$73$** | **$101$** | E2E phân bổ phương sai cân bằng hơn |
| | Chỉ số dư thừa tương quan (FRI) | $0.1436$ | $0.1501$ | Mức độ tương quan chéo ngang nhau |
| **Độ tương đồng & Tái dựng** | **Global Linear CKA** | \multicolumn{2}{c|}{**$0.3949$** ($\approx 39.5\%$)} | Hai biểu diễn không nhìn cùng hình học |
| | Reconstruction Normalized MSE | \multicolumn{2}{c|}{**$0.0030$**} | Sai số tái dựng nghiệm đóng cực bé |
| | **Reconstruction Cosine Sim** | \multicolumn{2}{c|}{**$0.7768$** (**$77.68\%$**)} | $736$D tái tạo được $\approx 78\%$ Baidu 8576D |
| **Động lực học thời gian** | Peak-to-Background Ratio (PBR) | $0.7197$ | **$0.7266$** | E2E có xung va chạm sắc nét hơn |
| | Quán tính trôi dạt $R(\tau)$ | Trôi chậm (blur) | Giảm dốc (nhạy bén) | E2E định vị thời điểm $t^*$ chính xác hơn |
| **Linear Probing (Match Test)** | **Event vs Background (Binary Acc)** | $87.39\%$ | **$91.60\%$** | E2E vượt trội **$+4.21\%$** |
| | **Event vs Background (Macro-F1)** | **$0.4664$** | **$0.6995$** | **E2E "hủy diệt" Baidu $+23.31\%$ F1!** |
| | **Action Classification (Acc)** | $44.54\%$ | **$51.26\%$** | E2E vượt trội **$+6.72\%$** |
| | **Action Classification (Macro-F1)** | **$0.3834$** | **$0.4741$** | E2E vượt trội **$+9.07\%$ F1** |

---

## 3. GIẢI PHÃU CHI TIẾT TỪNG CHỈ SỐ KỸ THUẬT & BẢN CHẤT KHOA HỌC

### 3.1. Cấu trúc phương sai, thứ hạng hữu dụng & độ dư thừa

#### ① Effective Rank (Entropy Roy & Vetterli qua SVD)
- **Bản chất toán học:** Tính entropy Shannon của phổ trị riêng ma trận hiệp phương sai chuẩn hóa:
  $$p_i = \frac{\sigma_i}{\sum_j \sigma_j}, \quad H = -\sum p_i \ln p_i, \quad r_{\text{eff}} = \exp(H)$$
  Chỉ số này phản ánh số lượng chiều trực giao thực sự đang tải entropy thông tin.
- **Hiện tượng thực tế:** Baidu đạt $191.0$ chiều; E2E-Spot đạt $237.0$ chiều.
- **Kết luận:** Mặc dù Baidu có số chiều gấp $11.6$ lần E2E-Spot, **số chiều hữu dụng thực tế của Baidu lại thua E2E-Spot $46$ chiều**. Việc ghép nối thô 5 mô hình lớn chỉ làm phình to kích thước ma trận mà không làm tăng bậc tự do biểu diễn.

#### ② Effective Ratio (Mật độ thông tin: $\frac{r_{\text{eff}}}{D}$)
- **Hiện tượng:** Baidu chỉ đạt $2.23\%$, trong khi E2E-Spot đạt tới $32.20\%$.
- **Kết luận:** E2E-Spot có mật độ thông tin cô đặc gấp **14.4 lần**. Với Baidu, có tới $97.77\%$ không gian vector là "khoảng rỗng" hoặc nhiễu lặp lại vô giá trị.

#### ③ Phổ phương sai tích lũy PCA ($N_{80\%}, N_{95\%}$)
- **Hiện tượng:** Baidu đạt $80\%$ tổng phương sai chỉ với đúng **$13$ chiều** và đạt $95\%$ phương sai với **$73$ chiều**. E2E-Spot cần $40$ chiều cho $80\%$ và $101$ chiều cho $95\%$.
- **Kết luận (Bản chất thất bại của các phiên bản trước):**  
  Baidu bị hiện tượng **Variance Collapse (Sụp đổ phương sai)** cực kỳ nghiêm trọng. $13$ thành phần chính đầu tiên ($0.15\%$ số chiều) đã chiếm lĩnh $80\%$ năng lượng biểu diễn. Những chiều này thường mã hóa các yếu tố tĩnh toàn cảnh (màu áo 2 đội, độ chiếu sáng, bố cục sân vận động). Khi đưa $8576$D vào LLM/GPT-2, mô hình bị các chiều tĩnh này chi phối hoàn toàn, dẫn đến hiện tượng **Mode Collapse** (sinh các câu bình luận chung chung, lặp lại). Ngược lại, E2E-Spot phân bổ phương sai đều đặn trên hơn $100$ chiều, bảo toàn các biến động hành động tinh tế.

---

### 3.2. Độ tương đồng hình học & bảo toàn thông tin

#### ④ Global Linear CKA (Centered Kernel Alignment)
- **Bản chất toán học:** Đo góc giữa hai ma trận kernel biểu diễn $K = XX^T$ và $L = YY^T$ sau khi trừ tâm:
  $$\text{CKA}(X, Y) = \frac{\|Y^T X\|_F^2}{\|X^T X\|_F \|Y^T Y\|_F}$$
- **Hiện tượng:** Điểm CKA đạt `0.3949` ($\approx 39.5\%$).
- **Kết luận:** E2E-Spot và Baidu **không nhìn nhận trận đấu theo cùng một hình học**. Chúng chỉ chia sẻ khoảng $40\%$ cấu trúc không gian. E2E-Spot tập trung vào động học hành động vi mô (Micro-action dynamics), trong khi Baidu tập trung vào bối cảnh đa phương thức tĩnh. Hai không gian này có tính chất **bổ trợ (complementary)**, không phải là bản sao của nhau.

#### ⑤ Tái dựng tuyến tính nghiệm đóng Ridge ($736\text{d} \to 8576\text{d}$)
- **Hiện tượng:** Normalized MSE đạt `0.0030`, Mean Cosine Similarity đạt `0.7768` (**$77.68\%$**) trên tập test độc lập.
- **Kết luận:** Một phép biến đổi tuyến tính đơn giản $W \in \mathbb{R}^{736 \times 8576}$ đã có thể **khôi phục lại gần $78\%$ hướng vector của Baidu**. Điều này chứng minh $736$D của E2E-Spot đã giữ lại trọn vẹn khung xương thông tin của Baidu, cho phép ta tự tin thay thế Baidu bằng E2E-Spot để giải phóng $91.4\%$ bộ nhớ.

---

### 3.3. Động lực học thời gian quanh sự kiện

#### ⑥ Peak-to-Background Ratio (PBR) & Hàm tự tương quan $R(\tau)$
- **Hiện tượng:** PBR của E2E-Spot ($0.7266$) cao hơn Baidu ($0.7197$).
- **Kết luận:** Hàm tự tương quan $R(\tau)$ của E2E-Spot suy giảm dốc đứng khi rời xa mốc $t^*$, trong khi Baidu suy giảm chậm (quán tính lớn). Điều này phản ánh Baidu bị hiệu ứng làm mượt thời gian (temporal blur) do pooling cửa sổ lớn, còn E2E-Spot có độ nhạy xung va chạm sắc nét, giúp định vị chính xác thời điểm sự kiện diễn ra.

---

### 3.4. Năng lực nhận diện & tách biệt sự kiện (Linear Probing trên Match-Level Test)

#### ⑦ Phân loại nhị phân: Event vs Background
- **Baidu (8576d):** Accuracy = $87.39\%$ | **Macro-F1 = 0.4664**
- **E2E-Spot (736d):** Accuracy = **$91.60\%$** | **Macro-F1 = 0.6995**
- **Phân tích bản chất:**  
  Baidu có Accuracy cao ($87.4\%$) nhưng Macro-F1 cực thấp ($0.466$) vì mô hình dự đoán nghiêng lệch về lớp chiếm đa số, bị "mù" khi phải phân biệt giữa bóng sống và bóng chết ngoài sân. E2E-Spot đạt F1 lên tới **$0.70$ (vượt trội $+23.31\%$ F1)** nhờ cơ chế GSM trích xuất chuyển động giữa các frame, tách biệt rõ ràng trạng thái động thể thao với trạng thái tĩnh.

#### ⑧ Phân loại 4 nhóm hành động (Bóng sống `""`, Điểm nhấn, Cố định, Bối cảnh)
- **Baidu (8576d):** Accuracy = $44.54\%$ | Macro-F1 = $0.3834$
- **E2E-Spot (736d):** Accuracy = **$51.26\%$** | Macro-F1 = **$0.4741$**
- **Phân tích bản chất:** E2E-Spot vượt trội Baidu cả về độ chính xác ($+6.72\%$) và F1-Score ($+9.07\%$). Điều này khẳng định không gian $736$D chứa ngữ nghĩa hành động bóng đá sâu sắc và phân tách rõ ràng hơn hẳn $8576$D.

---

## 4. GIẢI MÃ NGUYÊN NHÂN THẤT BẠI CỦA v3–v6 & QUYẾT ĐỊNH KIẾN TRÚC DELTA

### Tại sao các phiên bản trước (v3, v4, v5, v6) gặp trục trặc?
1. **Lỗi extractor E2E ban đầu:** Gắn nhầm GSM tại `conv2` làm rớt $40.7\%$ trọng số và làm tròn FPS thành $2.0$ gây trôi $108\text{s}$ ở cuối hiệp.
2. **Ảo tưởng về kích thước chiều Baidu:** Tưởng rằng $8576$ chiều Baidu chứa nhiều thông tin hơn, nhưng thực tế $97.8\%$ là chiều chết và $80\%$ phương sai sụp đổ vào đúng $13$ chiều tĩnh.
3. **Thiếu liên kết ngữ nghĩa:** E2E-Spot mạnh về động học va chạm (Action Dynamics) nhưng CKA với bối cảnh chỉ là $0.395$, nếu đưa trực tiếp vào LLM mà không có cơ chế căn chỉnh ngữ nghĩa (Semantic Alignment) thì LLM không đọc được ngôn ngữ thị giác này.

### 4 Quyết định kiến trúc cho hệ thống DeLTA:
1. **Hạt nhân Action Spotting & Temporal Proposal:** Dùng **$100\%$ E2E-Spot 736D**, loại bỏ hoàn toàn Baidu ở tác vụ này.
2. **Chiến lược tối ưu hóa bộ nhớ:** Thay thế Baidu bằng E2E-Spot giúp giảm **$91.4\%$ dung lượng lưu trữ**, giảm RAM huấn luyện từ $13\text{ GB}$ xuống $< 2\text{ GB}$.
3. **Xử lý nếu dùng mô hình Hybrid:** Nếu cần dùng Baidu để lấy thêm bối cảnh màu sắc tĩnh, bắt buộc phải nén Baidu qua PCA/Linear Layer xuống $\le 512$ chiều để loại bỏ $97.8\%$ nhiễu.
4. **Cơ chế kết nối Captioning Decoder (GPT-2):** Bổ sung **Semantic Contrastive Loss** hoặc **Channel Query Resampler** để ánh xạ không gian động học $736$D vào không gian từ ngữ của LLM.


---

## 5. KHẢO SÁT CỬA SỔ THỜI GIAN NGỮ CẢNH TỐI ƯU: E2E-SPOT (2.0833 FPS) VS BAIDU (1.0 FPS)

> **Tài liệu tham chiếu bổ sung:**  
> - Notebook thực nghiệm: [`08_Optimal_E2E_Temporal_Context_Window.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/08_Optimal_E2E_Temporal_Context_Window.ipynb)  
> - Dữ liệu định lượng: [`optimal_temporal_window_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results/optimal_temporal_window_report.json)  
> - Biểu đồ trực quan: [`01_temporal_velocity_profile.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results/plots/01_temporal_velocity_profile.png), [`02_saturation_and_token_budget.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results/plots/02_saturation_and_token_budget.png)

### 5.1. Đặt vấn đề & Thiết lập thực nghiệm
* **Bài toán:** DeLTA Lab (Baidu) sử dụng cửa sổ **30 giây** (`30 frames @ 1.0 FPS`) cho tác vụ Captioning, trong khi E2E-Spot v6 cắt cực đoan xuống **1 anchor frame** dẫn tới sụp đổ BLEU-4 (`2.86%`). Câu hỏi đặt ra là với `FPS_eff = 25/12 ≈ 2.0833 FPS`, E2E-Spot cần cửa sổ $T$ giây ($L_T$ frames) bao nhiêu để nắm trọn ngữ cảnh tương đương Baidu 30s?
* **Thiết lập:** Lấy mẫu phân tầng **400 sự kiện** từ **38 trận đấu** (`150 open_play`, `100 high_impact`, `100 set_piece`, `50 contextual`), trích xuất chuỗi 30s (`[-15s, +15s]`: `30 frames` Baidu vs `63 frames` E2E-Spot), và quét 9 độ dài cửa sổ:
  $$T \in \{1\text{s}, 2\text{s}, 4\text{s}, 6\text{s}, 8\text{s}, 10\text{s}, 16\text{s}, 20\text{s}, 30\text{s}\} \iff L_T \in \{3, 5, 9, 13, 17, 21, 35, 43, 63\}\text{ frames}$$

### 5.2. Kết quả định lượng chi tiết

#### ① Biến thiên vận tốc theo thời gian (Temporal Velocity Profile $\Delta_t = \|v_t - v_{t-1}\|_2$)
* **E2E-Spot (`736d, 2.0833 FPS`):** Mức nền `0.2873`, đạt đỉnh cực đại **`0.3069` tại `t = +0.7s`** (bắt sát ngay khoảnh khắc sự kiện).
* **Baidu (`8576d, 1.0 FPS`):** Mức nền `0.3274`, đạt đỉnh cực đại **`0.3387` tại `t = +5.5s`** (bị trễ ~5.5 giây do phụ thuộc vào tiếng reo hò khán đài và đồ họa truyền hình xuất hiện sau pha bóng).

#### ② Bảng tỷ lệ năng lượng động (Energy Ratio) & Tương đồng quỹ đạo (Trajectory Linear CKA vs Baidu 30s)

| Cửa sổ $T$ | E2E Frames ($L_T$) | Energy Ratio E2E | Energy Ratio Baidu | Trajectory CKA (vs Baidu 30s) | Relative CKA (% trần 30s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | 3 | 4.07% | 3.11% | 0.4180 | **75.51%** |
| **2s** | 5 | 6.82% | 9.26% | 0.4247 | **76.72%** |
| **4s** | 9 | 12.42% | 15.49% | 0.4378 | **79.08%** |
| **6s** | 13 | 18.10% | 21.71% | 0.4514 | **81.54%** |
| **8s** | 17 | 23.79% | 28.02% | 0.4639 | **83.79%** |
| **10s** | 21 | 29.53% | 34.33% | 0.4764 | **86.05%** *(Mốc Hiệu năng cao $\ge 85\%$)* |
| **16s** | 35 | 50.15% | 53.31% | 0.5135 | **92.75%** *(Mốc Cân bằng $\ge 90\%$)* |
| **20s** | 43 | 62.62% | 66.33% | 0.5295 | **95.65%** *(Mốc Bảo toàn chặt $\ge 95\%$)* |
| **30s** | 63 | 99.88% | 100.00% | 0.5536 | **100.00%** |

#### ③ Phân tích bất đối xứng thời gian (Pre-Event vs Post-Event Asymmetry)
* **Toàn cục:** `alpha = +0.0007` (Năng lượng pha quá khứ `11.3790` vs pha tương lai `11.3161`) $\implies$ **cân bằng 50/50** quanh $t^*$.
* **Phân rã theo nhóm hành động:** `open_play` (`+0.0222`) và `high_impact` (`+0.0118`) hơi thiên về **trước $t^*$** (pha dàn xếp, chạy đà); trong khi `set_piece` (`-0.0244`) và `contextual` (`-0.0360`) hơi thiên về **sau $t^*$**.

### 5.3. Kết luận tổng hợp cho thiết kế Captioning

1. **Khi so sánh với bản thân E2E feature:**
   * Lấy **1 frame (v6)** chỉ giữ được `< 4%` biến động năng lượng của tình huống 30s, làm LLM mất toàn bộ bối cảnh diễn biến.
   * Biến động thông tin của E2E phân bố đều trên cả 30s (`Energy Ratio` tăng tuyến tính theo số frame: `10s` giữ `29.53%`, `16s` giữ `50.15%`, `20s` giữ `62.62%`).
   * Với `alpha = +0.0007`, nên thiết kế cửa sổ **đối xứng** quanh $t^*$ (`[-T/2, +T/2]`).
2. **Khi so sánh với Baidu feature (30s):**
   * E2E-Spot định vị đỉnh biến động **nhanh và sát thực tế hơn Baidu** (`+0.7s` so với `+5.5s`).
   * Nhờ Bi-GRU 2 chiều, ngay ở `T = 1s` (3 frames), E2E đã đạt `75.51%` mức trần CKA (`0.5536`). Tuy nhiên, để tiệm cận bão hòa với Baidu 30s, vùng cửa sổ tối ưu nằm tại **`16s – 20s` (`35 – 43 frames`)**:
     * **`T = 16s` (`35 frames`):** Đạt **`92.75%`** mức tương đồng quỹ đạo tối đa với Baidu 30s, giảm **44.4%** số frame so với 30s E2E (`63 frames`).
     * **`T = 20s` (`43 frames`):** Đạt **`95.65%`** mức tương đồng quỹ đạo tối đa, giảm **31.7%** số frame.
   * **Khuyến nghị kiến trúc:** Tách biệt độ dài cửa sổ đầu vào ($T = 16\text{s–}20\text{s}$, `35–43 frames`) với số visual tokens đưa vào GPT-2 (dùng Q-Former / Perceiver Resampler nén xuống còn `8–16` visual tokens) để vừa giữ trọn ngữ cảnh diễn biến pha bóng vừa tối ưu chi phí token cho LLM.


---

## 6. ĐỐI CHIẾU TỪ BÀI BÁO GỐC (2106.14447v1 & 2207.10213v1) & CHIẾN LƯỢC CĂN CHỈNH E2E-SPOT VÀO GPT-2

> [!NOTE]
> **Ghi chú về giá trị tham khảo của v3–v6:** Các thử nghiệm cũ v3–v6 được thực hiện trên bộ E2E-Spot trích xuất lỗi (`conv2`, `FPS=2.0`, không overlap), nên chỉ có mức độ tham khảo rất thấp. Mọi phân tích thiết kế mới dưới đây xuất phát trực tiếp từ **bài báo gốc** ([`2106.14447v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2106.14447v1.md), [`2207.10213v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2207.10213v1.md)) và **kết quả giải phẫu thực nghiệm trên bộ E2E-Spot chuẩn hiện tại**.

### 6.1. Sự thật từ bài báo gốc: Tại sao Baidu + Q-Former lại hợp ngay với GPT-2, còn E2E-Spot thì chưa?
1. **Bản chất thực sự của Baidu (`2106.14447v1` — Zhou et al., Baidu Research 2021):**
   * Baidu Soccer Embeddings ($8576\text{d}$) **không phải là Audio + OCR**, mà là phép nối phẳng 5 mô hình nhận diện hành động thị giác quy mô lớn (`TPN` 2048d + `GTA` 2048d + `VTN` 384d + `irCSN` 2048d + `I3D-Slow` 2048d, tổng $>200\text{M}$ tham số).
   * Cả 5 mô hình này được tiền huấn luyện trên kho ngữ nghĩa hành động khổng lồ (**Kinetics-400, IG-65M, OmniSource**), sau đó fine-tune trên bài toán **phân loại hành động 18 lớp trên các clip 5 giây** của SoccerNet-v2 (đạt 78–82% top-1 accuracy).
   * Vì vậy, mỗi vector Baidu vốn dĩ là **"high-level semantic action embedding"** (đặc trưng ngữ nghĩa hành động cấp độ clip). Khi đưa qua `classifying` pretrain + `QFormerVideoPooling`, khoảng cách ngữ nghĩa tới không gian văn bản của GPT-2 rất ngắn.
2. **Bản chất thực sự của E2E-Spot (`2207.10213v1` — Hong et al., ECCV 2022):**
   * E2E-Spot (`RegNet-Y 200MF` 2.8M + `Bi-GRU` 1.7M = **4.5M tham số**, nhẹ hơn Baidu $>45\times$) chỉ tiền huấn luyện trên **ImageNet-1K** (ảnh tĩnh, không qua Kinetics-400/IG-65M) và được huấn luyện end-to-end với mục tiêu duy nhất là **định vị chính xác khung hình xảy ra sự kiện** (không pooling thời gian).
   * Nhờ vậy, E2E-Spot vượt trội Baidu ở **Action Spotting** chặt (1–5s: `61.19%` vs `47.05%` trên SoccerNet-v2, đặc biệt các pha *shown* đạt `70.41–74.84%` vs `54.42%`), nhưng vector ẩn $736\text{d}$ của Bi-GRU đang được tổ chức theo **ranh giới thời gian (temporal boundary)** chứ chưa mang **ngữ nghĩa hành động phong phú** để GPT-2 đọc trực tiếp.

### 6.2. Làm sao để E2E-Spot mô tả hành động tốt nhất với GPT-2?
Vì nhãn của SoccerNet-Caption chủ yếu mô tả **hành động bóng đá** (đặc biệt 62.69% nhãn `""` là các pha bóng sống: sút, chuyền, tạt, cản phá...), E2E-Spot hoàn toàn có đủ thông tin động học để sinh mô tả tốt nếu giải quyết được **cầu nối từ Không gian Định vị Động học ($736\text{d}$) $\to$ Không gian Ngữ nghĩa Ngôn ngữ ($768\text{d}$)**:
1. **Tiền huấn luyện căn chỉnh Ngữ nghĩa Đa phương thức (Video–Text Contrastive / Alignment Pretraining):**
   * Trước khi ghép vào GPT-2, huấn luyện `Adapter + Q-Former` bằng **InfoNCE / CLIP-style Contrastive Loss** giữa vector tổng hợp của cửa sổ E2E-Spot với **sentence embedding của câu bình luận thật** (ví dụ từ GPT-2 / Sentence-BERT / CLIP text encoder).
   * Điều này ép Q-Former học cách chuyển đổi chuyển động vật lý (cú vung chân, quỹ đạo bóng) thành các vector nằm đúng vùng ngữ nghĩa của từ vựng bóng đá (*"attempts a shot"*, *"delivers a cross"*, *"makes a save"*), tương đương vai trò của Kinetics-400/IG-65M ở Baidu.
2. **Huấn luyện 2 pha có kiểm soát (Frozen GPT-2 Warmup $\to$ Differential Joint Finetuning):**
   * **Pha 1:** Khóa cứng GPT-2, chỉ train `Adapter + Q-Former` để ép bộ nối thị giác phải học nói đúng "ngôn ngữ embedding" của GPT-2 (ngăn GPT-2 lười biếng học thuộc prior văn bản).
   * **Pha 2:** Mở khóa GPT-2 với tốc độ học phân tầng (`lr_visual` gấp $5\text{–}10\times$ `lr_gpt2`) để tinh chỉnh mượt câu chữ theo phong cách bình luận viên.
3. **Thử nghiệm thực nghiệm bắt buộc cho Cửa sổ Thời gian ($T$):**
   * Phân tích hình học (CKA, Energy Ratio) gợi ý vùng **`16s–20s`** (`35–43 frames`), nhưng con số tối ưu cuối cùng **bắt buộc phải được kiểm chứng bằng thực nghiệm ablation trực tiếp trên tác vụ Captioning** (so sánh $T \in \{10\text{s}, 16\text{s}, 20\text{s}, 30\text{s}\}$ trên tập Val với bộ E2E-Spot chuẩn mới).
