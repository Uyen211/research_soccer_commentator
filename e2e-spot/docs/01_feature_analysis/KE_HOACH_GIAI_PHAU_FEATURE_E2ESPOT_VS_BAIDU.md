# 🔬 KẾ HOẠCH TOÀN DIỆN: PHÂN TÍCH GIẢI PHÃU FEATURE E2E-SPOT (736D) & BAIDU (8576D)
## (Feature Autopsy: Representation Anatomy, Probing & Architecture Decision Matrix)

> **Mục tiêu cốt lõi:** Xác định bản chất thông tin được mã hóa trong hai loại representation (**E2E-Spot 736D** và **Baidu Soccer Embeddings 8576D**), từ đó đưa ra quyết định cải tiến kiến trúc Dense Captioning cho hệ thống **DeLTA** dựa trên bằng chứng thực nghiệm rõ ràng, thay vì thử nghiệm mô hình theo cảm tính.

---

## 📑 MỤC LỤC
1. [Mục Tiêu & Câu Hỏi Nghiên Cứu Cốt Tử](#1-mục-tiêu--câu-hỏi-nghiên-cứu-cốt-tử)
2. [Đặc Tả Nguồn Dữ Liệu & Cơ Chế Tự Động Hóa 100% (Zero-Manual Upload)](#2-đặc-tả-nguồn-dữ-liệu--cơ-chế-tự-động-hóa-100-zero-manual-upload)
3. [Nguyên Tắc Khoa Học & Chuẩn Mực Thực Nghiệm](#3-nguyên-tắc-khoa-học--chuẩn-mực-thực-nghiệm)
4. [Kế Hoạch Thực Hiện Chi Tiết 6 Giai Đoạn](#4-kế-hoạch-thực-hiện-chi-tiết-6-giai-đoạn)
   - [Giai đoạn 1: Xây dựng bộ dữ liệu phân tích có kiểm soát (Controlled Dataset Bundle)](#giai-đoạn-1--xây-dựng-bộ-dữ-liệu-phân-tích-có-kiểm-soát)
   - [Giai đoạn 2: Phân tích cấu trúc và phân bố representation (SVD, PCA, FRI)](#giai-đoạn-2--phân-tích-cấu-trúc-và-phân-bố-representation)
   - [Giai đoạn 3: Phân tích tương quan & bảo toàn thông tin (Linear CKA & Ridge)](#giai-đoạn-3--phân-tích-tương-quan--bảo-toàn-thông-tin)
   - [Giai đoạn 4: Phân tích động lực học thời gian quanh sự kiện (Dynamics, R(tau), PBR)](#giai-đoạn-4--phân-tích-động-lực-học-thời-gian-quanh-sự-kiện)
   - [Giai đoạn 5: Đánh giá năng lực nhận diện sự kiện (Linear Probing Match-Level)](#giai-đoạn-5--đánh-giá-năng-lực-nhận-diện-sự-kiện)
   - [Giai đoạn 6: Ma trận quyết định kiến trúc cho DeLTA & Đóng gói báo cáo](#giai-đoạn-6--ma-trận-quyết-định-kiến-trúc-cho-delta)
5. [Thiết Kế Cấu Trúc Cell-by-Cell Cho Notebook Kaggle](#5-thiết-kế-cấu-trúc-cell-by-cell-cho-notebook-kaggle)

---

## 1. MỤC TIÊU & CÂU HỎI NGHIÊN CỨU CỐT TỬ

Nghiên cứu này giải phẫu hai không gian vector nhằm trả lời 5 câu hỏi kiến trúc mang tính sống còn cho DeLTA:

1. **Về Dung lượng & Độ cô đặc (Information Density):**
   * *Câu hỏi:* Vector $736$D của E2E-Spot có chứa lượng thông tin tương đương hay bị nghèo nàn hơn so với $8576$D của Baidu?
   * *Đo lường:* So sánh **Effective Rank (SVD)** và **Phổ phương sai tích lũy PCA** ($N_{80\%}, N_{95\%}$).
2. **Về Mức độ Trùng lặp & Dư thừa (Redundancy):**
   * *Câu hỏi:* Không gian $8576$D có thực sự dư thừa thông tin (spurious correlation) hay không? Tỷ lệ kênh độc lập trong $736$D là bao nhiêu?
   * *Đo lường:* **Chỉ số tương quan chéo liên chiều (Feature Redundancy Index - FRI)**.
3. **Về Độ tương đồng Hình học & Khả năng Bảo toàn (Geometric Alignment & Preservation):**
   * *Câu hỏi:* E2E-Spot và Baidu có "nhìn thấy" cấu trúc trận đấu giống nhau không? Có thể tái dựng lại thông tin thị giác của Baidu từ E2E-Spot không?
   * *Đo lường:* **Linear Centered Kernel Alignment (Linear CKA)** và **Hồi quy Ridge nghiệm đóng ($736\text{d} \to 8576\text{d}$)**.
4. **Về Độ nhạy Thời gian & Độ tương phản Xung va chạm (Temporal Dynamics & Peak Contrast):**
   * *Câu hỏi:* Khi có sự kiện xảy ra (bàn thắng, sút bóng, thẻ phạt), vector nào tạo ra xung động biến thiên ($\Delta t$) sắc nét hơn? Vector nào ít bị quán tính trôi dạt (temporal blur)?
   * *Đo lường:* **Hàm tự tương quan trễ $R(\tau)$** và **Tỷ số đỉnh-trên-nền Peak-to-Background Ratio (PBR)**.
5. **Về Khả năng Phân biệt Ngữ nghĩa (Semantic Discriminability):**
   * *Câu hỏi:* Tại sao mô hình decoder GPT-2 ở các bản trước bị Mode Collapse? Do đặc trưng thiếu khả năng tách biệt các hành động bóng đá hay do bộ giải mã?
   * *Đo lường:* **Linear Probing** trên tập kiểm chứng độc lập theo cấp độ trận đấu (**Match-Level Split**).

---

## 2. ĐẶC TẢ NGUỒN DỮ LIỆU & CƠ CHẾ TỰ ĐỘNG HÓA 100% (ZERO-MANUAL UPLOAD)

Hệ thống được thiết kế chạy **hoàn toàn tự động** trên môi trường Kaggle mà **người dùng KHÔNG cần tải lên (upload) thủ công bất kỳ file nhãn hay feature nào**:

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                    KIẾN TRÚC TỰ ĐỘNG NẠP DỮ LIỆU ĐA NGUỒN (ZERO-MANUAL-UPLOAD)              │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. NHÃN GROUND TRUTH (Labels-caption.json):                                                 │
│    • Nguồn: Thư viện chính thức SoccerNet (SoccerNetDownloader) hoặc Hugging Face Hub       │
│      repo 'SoccerNet/SN-Labels'.                                                            │
│    • Vị trí lưu tạm: /tmp/SoccerNet/ (Zero-Disk footprint tại /kaggle/working/).            │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. BAIDU SOCCER EMBEDDINGS (8576D, 1.0 FPS):                                               │
│    • Nguồn: Thư viện chính thức SoccerNet (SoccerNetDownloader) tải trực tiếp file          │
│      '{half}_baidu_soccer_embeddings.npy' cho task 'caption' (hoặc từ 'SoccerNet/SN-Features│
│      revision 'baidu-soccer-embeddings').                                                  │
│    • Đặc tính: Mảng 2D float32 [T, 8576], T ~ 2700s cho một hiệp 45 phút.                   │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. E2E-SPOT FEATURES (736D, 2.083 FPS):                                                     │
│    • Nguồn: Private Dataset Hugging Face 'Elysia211/SoccerNet-Caption-E2ESpot-Features'     │
│      (được đồng bộ chuẩn hóa từ kịch bản E2E_Spot_Feature_Extractor_Kaggle).                │
│    • Xác thực: Tự động nạp HF_TOKEN từ Kaggle Secrets (UserSecretsClient).                  │
│    • Cấu trúc file: '{league}/{season}/{match}/{half}_e2espot.npy' & '{half}_meta.json'.    │
│    • Đặc tính: Mảng 2D float16 [T, 736], trích xuất với stride=12, src_fps=25.0             │
│      -> FPS_eff = 25.0 / 12 = 2.0833333333333335 frames/sec.                               │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. TẢI CÓ CHỌN LỌC THEO NHU CẦU (ON-DEMAND SELECTIVE DOWNLOAD):                             │
│    • Không tải toàn bộ 471 trận (hàng trăm GB). Sau khi chọn ra 300–400 sự kiện kiểm soát,   │
│      pipeline chỉ tải đúng ~30–50 trận liên quan về /tmp/ -> hoàn tất trong 1–2 phút!        │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Quy chuẩn Ánh Xạ Thời Gian (Temporal Alignment) Bắt Buộc:
Theo đúng cẩm nang tại Section 7 của [`E2E_SPOT_FEATURE_EXTRACTION_PLAN.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/E2E_SPOT_FEATURE_EXTRACTION_PLAN.md):
- **Baidu (1.0 FPS):** $\text{idx}_{\text{baidu}} = \text{int}(\text{time\_sec})$
- **E2E-Spot (2.0833 FPS):** 
  $$\text{idx}_{\text{e2e}} = \text{int}\left(\text{round}\left(\text{time\_sec} \times \frac{25.0}{12.0}\right)\right)$$

---

## 3. NGUYÊN TẮC KHOA HỌC & CHUẨN MỰC THỰC NGHIỆM

1. **Nguyên tắc Đối Chiếu Toàn Thể (Unified Whole-Representation Comparison):**
   * File vector `baidu_soccer_embeddings.npy` được lưu dưới dạng mảng phẳng $8576$ chiều mà **không có bất kỳ siêu dữ liệu (metadata) nào chỉ định ranh giới hay thứ tự ghép nối của 5 mô hình backbone** (TPN, GTA, VTN, irCSN, I3D-Slow).
   * Do đó, việc tự ý cắt lát `0:2048` hay gán nhãn cho các khoảng chiều là thiếu cơ sở khoa học. Toàn bộ nghiên cứu khảo sát **trực diện hai vector nguyên khối: E2E-Spot (736D) vs Baidu (8576D)**.
2. **Nguyên tắc Toán Học Nghiệm Đóng (Closed-Form Analytical Solutions):**
   * Tránh huấn luyện các mạng nơ-ron sâu phức tạp chỉ để so sánh feature, vì trọng số ngẫu nhiên và epoch hội tụ sẽ làm sai lệch bản chất biểu diễn.
   * Toàn bộ các chỉ số đo lường (**Linear CKA, Effective Rank SVD, Closed-form Ridge Regression**) đều được giải bằng giải tích ma trận thuần túy trong vài giây, đảm bảo tính tất định (deterministic) và có thể tái lập 100%.
3. **Nguyên tắc Phân Chia Tập Độc Lập Theo Cấp Độ Trận Đấu (Match-Level Split):**
   * Tuyệt đối không chia ngẫu nhiên từng dòng sự kiện (Row-level Split) vì các sự kiện trong cùng một trận đấu có sự tương quan mạnh về bối cảnh (màu áo, góc máy, nhịp độ).
   * Toàn bộ các kiểm định Probing và Ridge Reconstruction được chia theo **Match-Level** (ví dụ: các trận đấu tập Test hoàn toàn không xuất hiện ở tập Train) để triệt tiêu hiện tượng rò rỉ dữ liệu (data leakage).
4. **Nguyên tắc Tối Ưu Tài Nguyên & Bộ Nhớ (Zero-Crash Kaggle Execution):**
   * Nạp vector qua cơ chế **Memory Mapping (`mmap_mode='r'`)** kết hợp ép kiểu `float16` cho E2E-Spot, tiêu thụ RAM luôn duy trì $< 500\text{ MB}$.
   * Thư mục làm việc `/kaggle/working/` giữ mức **0 MB**, toàn bộ dữ liệu đệm được lưu tại `/tmp/` (> 73 GB NVMe).

---

## 4. KẾ HOẠCH THỰC HIỆN CHI TIẾT 6 GIAI ĐOẠN

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               GIAI ĐOẠN 1: BỘ MẪU KIỂM SOÁT (CONTROLLED DATASET BUNDLE)                │
│  • 300–400 sự kiện phân tầng đại diện cho 15 nhãn thực tế (bao gồm 62.7% bóng sống "")│
│  • Cửa sổ chuỗi 30s: X_baidu_seq [N, 30, 8576]  &  X_e2e_seq [N, 30, 736]             │
│  • Vector anchor tại t*: X_baidu_anc [N, 8576]   &  X_e2e_anc [N, 736]                │
│  • Phân chia Train/Test theo Match-Level độc lập chống rò rỉ                           │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         ▼                                 ▼                                 ▼
┌──────────────────┐             ┌──────────────────┐             ┌──────────────────┐
│   GIAI ĐOẠN 2    │             │   GIAI ĐOẠN 3    │             │   GIAI ĐOẠN 4    │
│ Cấu trúc SVD/PCA │             │ Linear CKA &     │             │ Động thái Delta  │
│ Effective Rank & │             │ Tái dựng Ridge   │             │ Autocorr R(tau)  │
│ Redundancy Index │             │ Bảo toàn nén     │             │ PBR xung va chạm │
│ (Dùng X_*_anc)   │             │ (Dùng X_*_anc)   │             │ (Dùng X_*_seq)   │
└────────┬─────────┘             └────────┬─────────┘             └────────┬─────────┘
         │                                │                                │
         └────────────────────────────────┼────────────────────────────────┘
                                          │
                                          ▼
                                ┌──────────────────┐
                                │   GIAI ĐOẠN 5    │
                                │  Event Probing   │
                                │  (Train/Test     │
                                │   Match Split)   │
                                └────────┬─────────┘
                                          │
                                          ▼
                                ┌──────────────────┐
                                │   GIAI ĐOẠN 6    │
                                │ Ma trận quyết    │
                                │ định kiến trúc   │
                                └──────────────────┘
```

---

### GIAI ĐOẠN 1 — XÂY DỰNG BỘ DỮ LIỆU PHÂN TÍCH CÓ KIỂM SOÁT
**Mục tiêu:** Tạo bộ mẫu dữ liệu chuẩn hóa, phản ánh đúng phân phối thực tế của SoccerNet-Caption, làm cơ sở dữ liệu duy nhất cho 5 giai đoạn tiếp theo.

1. **Thu thập Nhãn Tự Động:**
   * Dùng thư viện `SoccerNetDownloader` tải `Labels-caption.json` về `/tmp/SoccerNet/`.
   * Chuẩn hóa đường dẫn theo quy tắc Canonical 3 cấp độ: `f"{league}/{season}/{match}"`.
2. **Lấy Mẫu Phân Tầng (Stratified Sampling) 300–400 Sự Kiện:**
   * Nhãn trong SoccerNet-Caption có đặc thù **$62.7\%$ là chuỗi rỗng `""`** (diễn tả các pha bóng sống gay cấn: sút xa, chọc khe, rê dắt, cản phá...).
   * Chia thành 4 nhóm phân tầng đại diện:
     * **Nhóm 1 (Bóng sống nguy hiểm `""`):** 150 mẫu.
     * **Nhóm 2 (Điểm nhấn trận đấu: Goal, Penalty, Thẻ vàng/đỏ):** 100 mẫu.
     * **Nhóm 3 (Tình huống cố định: Phạt góc, Còi, Thay người, Chấn thương):** 100 mẫu.
     * **Nhóm 4 (Bối cảnh: Khán giả, Bàn thắng hụt, Funfact):** 50 mẫu.
3. **Tải Chọn Lọc Feature (On-demand Download):**
   * Lọc ra ~30–50 trận độc nhất có trong mẫu.
   * Dùng `SoccerNetDownloader` tải các file `1_baidu_soccer_embeddings.npy` và `2_baidu_soccer_embeddings.npy`.
   * Dùng `hf_hub_download` tải `{half}_e2espot.npy` từ `Elysia211/SoccerNet-Caption-E2ESpot-Features` với token `HF_TOKEN`.
4. **Trích Xuất 2 Dạng Biểu Diễn Đồng Bộ:**
   * **Dạng Anchor Vector tại $t^*$:** Ma trận $X_{\text{baidu}}^{\text{anc}} \in \mathbb{R}^{N \times 8576}$ và $X_{\text{e2e}}^{\text{anc}} \in \mathbb{R}^{N \times 736}$.
   * **Dạng Chuỗi Thời Gian 30s quanh sự kiện ($[-15\text{s}, +15\text{s}]$):** Tensor $X_{\text{baidu}}^{\text{seq}} \in \mathbb{R}^{N \times 30 \times 8576}$ và $X_{\text{e2e}}^{\text{seq}} \in \mathbb{R}^{N \times 30 \times 736}$ (đã lấy mẫu đều về 1 FPS qua bước nhảy $2.0833$).
5. **Kiểm Toán Toàn Vẹn Dữ Liệu Thực (Strict Integrity Audit):**
   * Đếm chính xác số lượng vector thực nạp được ($X/400$).
   * Thiết lập khóa an toàn `ALLOW_SYNTHETIC_FALLBACK = False`. Nếu thiếu dù chỉ 1 vector thực tế, hệ thống dừng lại và cảnh báo thay vì chạy trên số rác ngẫu nhiên.
6. **Chia Tập Match-Level Split:** Chia tập Train/Test theo mã trận đấu (tỷ lệ 70:30) phục vụ Giai đoạn 3 và Giai đoạn 5.

---

### GIAI ĐOẠN 2 — PHÂN TÍCH CẤU TRÚC VÀ PHÂN BỐ REPRESENTATION
**Mục tiêu:** Đo lường dung lượng thông tin thực tế, mức độ tập trung phương sai và mức độ dư thừa chiều của hai không gian.

1. **Thứ Hạng Hiệu Dụng (Effective Rank qua SVD):**
   * Sử dụng định nghĩa entropy của Roy & Vetterli (2007) trên ma trận hiệp phương sai:
     $$p_i = \frac{\sigma_i}{\sum_{j} \sigma_j}, \quad H = -\sum p_i \ln p_i, \quad r_{\text{eff}} = \exp(H)$$
   * So sánh $r_{\text{eff}}$ của Baidu (trên trần 8576 chiều) so với E2E-Spot (trên trần 736 chiều). Xác định tỷ lệ khai thác chiều thực tế $\frac{r_{\text{eff}}}{D}$.
2. **Phổ Phương Sai Tích Lũy PCA:**
   * Tính số thành phần chính ($N_{80\%}, N_{90\%}, N_{95\%}, N_{99\%}$) cần thiết để giải thích phương sai dữ liệu.
   * Nếu E2E-Spot đạt $95\%$ phương sai với ít thành phần hơn tỉ lệ kích thước, điều đó chứng minh E2E-Spot đã được cô đặc thông tin hiệu quả nhờ GSM và Bi-GRU.
3. **Chỉ Số Dư Thừa Thông Tin (Feature Redundancy Index - FRI):**
   * Tính giá trị trung bình trị tuyệt đối hệ số tương quan chéo giữa các cặp chiều khác nhau ($i \neq j$):
     $$\text{FRI} = \frac{1}{D(D-1)} \sum_{i \neq j} |r_{ij}|$$
   * Chỉ số FRI càng cao thể hiện nhiều chiều mang thông tin trùng lặp, gợi ý khả năng nén hoặc pruning.

---

### GIAI ĐOẠN 3 — PHÂN TÍCH TƯƠNG QUAN & BẢO TOÀN THÔNG TIN
**Mục tiêu:** Khảo sát mức độ đồng nhất về mặt hình học không gian giữa hai biểu diễn và đánh giá thông tin của Baidu có thể tái dựng từ E2E-Spot hay không.

1. **Linear Centered Kernel Alignment (Linear CKA):**
   * Đo độ tương đồng biểu diễn nơ-ron chuẩn mực theo Kornblith et al. (2019):
     $$\text{CKA}(X, Y) = \frac{\|Y^T X\|_F^2}{\|X^T X\|_F \|Y^T Y\|_F}$$
   * Đo **Toàn cục** trên toàn bộ 400 anchor vectors.
   * Đo **Cục bộ (Segment CKA)** theo từng nhóm hành động (Bóng sống vs Điểm nhấn) để xác định xem ở loại pha bóng nào thì hai biểu diễn đồng thuận cao nhất.
2. **Tái Dựng Tuyến Tính Nghiệm Đóng Ridge ($736\text{d} \to 8576\text{d}$):**
   * Sử dụng công thức nghiệm đóng hồi quy Ridge:
     $$W^* = (X_{\text{train}}^T X_{\text{train}} + \lambda I)^{-1} X_{\text{train}}^T Y_{\text{train}}$$
   * Đánh giá trên tập kiểm chứng **Match-Level Test Split** (các trận độc lập chưa từng gặp):
     * Đo Sai số toàn phương trung bình chuẩn hóa (Normalized MSE).
     * Đo Độ tương đồng Cosine trung bình (Mean Cosine Similarity).
   * *Ý nghĩa:* Nếu phép chiếu tuyến tính đơn giản tái dựng được $\ge 80\%$ cấu trúc của Baidu, chứng minh $736$D của E2E-Spot đã bảo toàn trọn vẹn ngữ nghĩa cốt lõi của $8576$D.

---

### GIAI ĐOẠN 4 — PHÂN TÍCH ĐỘNG LỰC HỌC THỜI GIAN QUANH SỰ KIỆN
**Mục tiêu:** Đo lường phản ứng của vector đặc trưng đối với sự thay đổi của thời gian và độ sắc nét tại thời điểm diễn ra sự kiện ($t^*$).

1. **Biến Thiên Vector Theo Thời Gian ($\Delta t$):**
   * Đo khoảng cách bước nhảy Euclidean giữa hai frame liên tiếp trong cửa sổ $[-15\text{s}, +15\text{s}]$:
     $$\Delta(t) = \|f_t - f_{t-1}\|_2$$
   * Vẽ biểu đồ trung bình biến thiên quanh điểm $t=0$ để quan sát xung năng lượng (Energy Spike).
2. **Hàm Tự Tương Quan Trễ (Autocorrelation $R(\tau)$):**
   * Đo mức độ phụ thuộc giữa vector tại thời điểm $t$ và thời điểm $t + \tau$ ($\tau \in [0, 10\text{s}]$):
     $$R(\tau) = \frac{1}{T-\tau} \sum_t \cos(f_t, f_{t+\tau})$$
   * Nếu $R(\tau)$ của Baidu giảm chậm (quán tính lớn), chứng tỏ Baidu bị hiệu ứng làm mịn thời gian (temporal blur) từ temporal pooling. Nếu $R(\tau)$ của E2E-Spot dốc đứng, chứng tỏ mô hình rất nhạy với các biến cố vi mô.
3. **Tỷ Số Đỉnh-Trên-Nền (Peak-to-Background Ratio - PBR):**
   * Đo tỷ lệ giữa độ lớn biến động tại thời điểm va chạm ($t^* \in [-2\text{s}, +2\text{s}]$) so với nhiễu nền bóng chết tĩnh ($t \in [-15\text{s}, -10\text{s}]$):
     $$\text{PBR} = \frac{\max_{t \in [-2, 2]} \Delta(t)}{\text{mean}_{t \in [-15, -10]} \Delta(t)}$$
   * PBR cao là điều kiện tiên quyết giúp mô hình nhận diện chính xác thời điểm xảy ra sự kiện (Event Spotting).

---

### GIAI ĐOẠN 5 — ĐÁNH GIÁ NĂNG LỰC NHẬN DIỆN SỰ KIỆN (LINEAR PROBING)
**Mục tiêu:** Thử nghiệm giải mã ngữ nghĩa trực tiếp từ vector để tìm ra nguyên nhân gốc rễ khiến các kiến trúc Dense Captioning trước đây bị lỗi.

1. **Thiết Lập Thí Nghiệm Probing (Hồi quy Logistic / Tuyến tính đơn tầng):**
   * Huấn luyện mô hình tuyến tính đơn giản trên $X_{\text{train}}$ và đánh giá trên $X_{\text{test}}$ (chia độc lập theo Match-Level).
2. **Nhiệm Vụ 1 — Event vs Background Detection (Phân loại Nhị phân):**
   * Đánh giá khả năng phân biệt khoảnh khắc diễn ra sự kiện với các đoạn bóng tĩnh, bóng ngoài sân (Background).
   * Thước đo: Macro-F1, ROC-AUC.
3. **Nhiệm Vụ 2 — Action Group Classification (Phân loại 4 Nhóm Hành Động):**
   * Đánh giá độ tách biệt giữa: (1) Bóng sống `""`, (2) Điểm nhấn (Goal/Card), (3) Tình huống cố định (Corner/Foul), (4) Bối cảnh.
   * Thước đo: Accuracy, Balanced-Accuracy, Confusion Matrix.
4. **Đối Chiếu E2E-Spot vs Baidu vs Nối Kết Hợp ($[E2E; Baidu]$):**
   * So sánh xem vector nào mang lại độ chính xác cao hơn.
   * Kiểm tra xem việc nối kết hợp (Concatenation $736 + 8576 = 9312$D) có tạo ra bước nhảy vọt về hiệu năng hay chỉ làm tăng số chiều vô ích.

---

### GIAI ĐOẠN 6 — MA TRẬN QUYẾT ĐỊNH KIẾN TRÚC CHO DELTA & ĐÓNG GÓI BÁO CÁO
**Mục tiêu:** Chuyển hóa toàn bộ kết quả định lượng thành cơ sở khoa học để thiết kế kiến trúc Dense Captioning hoàn thiện cho hệ thống DeLTA.

1. **Bảng Tổng Hợp Tiêu Chí Định Lượng (Quantitative Scorecard):**
   * So sánh tổng hợp: Effective Rank, $N_{95\%}$, FRI, CKA, PBR, Probing Macro-F1, Tốc độ suy luận, Dung lượng RAM.
2. **Ma Trận Quyết Định Kiến Trúc (Architecture Decision Rules):**
   * *Nếu E2E-Spot Probing $\ge$ Baidu & PBR vượt trội:* E2E-Spot được chọn làm **Backbone thị giác chính**; loại bỏ hoàn toàn Baidu để giảm $91.4\%$ dung lượng lưu trữ và tăng tốc huấn luyện.
   * *Nếu Baidu vượt trội ở Bối cảnh và E2E vượt trội ở Sự kiện hành động:* Thiết kế **Kiến trúc Hybrid 2 luồng (Dual-Stream Cross-Attention)** với bộ nén Projection Layer cho Baidu.
   * *Nếu CKA $\ge 0.85$ và Ridge Reconstruction MSE $< 0.15$:* Khẳng định E2E-Spot thay thế hoàn toàn được Baidu mà không mất mát thông tin.
3. **Đóng Gói Báo Cáo Tự Động:**
   * Lưu toàn bộ bảng tổng hợp CSV, đồ thị phân giải cao (PNG 300 DPI) và báo cáo JSON vào file `feature_autopsy_results.zip` tại `/kaggle/working/` (< 10 MB).
   * Tạo nút download trực tiếp bằng HTML trên notebook.

---

## 5. THIẾT KẾ CẤU TRÚC CELL-BY-CELL CHO NOTEBOOK KAGGLE

Notebook được thiết kế tối giản, sạch sẽ gồm **8 Cells** tương thích tuyệt đối với Kaggle Dual T4 GPU:

```text
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│               SƠ ĐỒ 8 CELLS: KAGGLE FEATURE AUTOPSY NOTEBOOK (ZERO-MANUAL-UPLOAD)             │
├───────────────────────────────────────────────────────────────────────────────────────────────┤
│ [Cell 1] Markdown - Tiêu Đề, Bối Cảnh Nghiên Cứu, 5 Câu Hỏi Cốt Tử & Thiết Kế Đối Chiếu       │
│ [Cell 2] Code     - Cài Đặt Thư Viện (SoccerNet, huggingface_hub), Nạp HF_TOKEN & Khởi Tạo GPU│
│ [Cell 3] Code     - [GIAI ĐOẠN 1] Tải Nhãn SoccerNetDownloader, Lấy Mẫu Phân Tầng 400 Sự Kiện │
│ [Cell 4] Code     - [GIAI ĐOẠN 1] Tải Feature Chọn Lọc (Baidu + E2E), Kiểm Toán & Nạp mmap    │
│ [Cell 5] Code     - [GIAI ĐOẠN 2] Phổ Phương Sai PCA, Effective Rank (SVD) & Redundancy Index │
│ [Cell 6] Code     - [GIAI ĐOẠN 3] Linear CKA Toàn Cục/Phân Đoạn & Tái Dựng Nghiệm Đóng Ridge  │
│ [Cell 7] Code     - [GIAI ĐOẠN 4] Động Lực Học Delta(t), Tự Tương Quan R(tau) & PBR Xung Đỉnh │
│ [Cell 8] Code     - [GIAI ĐOẠN 5 & 6] Fast Event Probing, Ma Trận Quyết Định DeLTA & Xuất Zip │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

---
*Tài liệu này là đặc tả thiết kế chính thức, là căn cứ để sinh mã nguồn trong [`e2e-spot/scripts/build_feature_autopsy_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_feature_autopsy_notebook.py) và biên dịch ra notebook [`07_Feature_Autopsy_E2ESpot_vs_Baidu.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/07_Feature_Autopsy_E2ESpot_vs_Baidu.ipynb).*
