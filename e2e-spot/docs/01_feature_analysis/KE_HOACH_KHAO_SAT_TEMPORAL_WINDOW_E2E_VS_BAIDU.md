# ⏱️ KẾ HOẠCH KHẢO SÁT CỬA SỔ THỜI GIAN NGỮ CẢNH TỐI ƯU (E2E-SPOT VS BAIDU)
## Determining Optimal E2E-Spot Temporal Duration for Dense Video Captioning

* **Ngày tạo:** 24/11/2026
* **Tác giả:** AI Assistant & DelTA Research Team
* **Notebook thực thi:** [`e2e-spot/notebooks/08_Optimal_E2E_Temporal_Context_Window.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/08_Optimal_E2E_Temporal_Context_Window.ipynb)
* **Script tự động sinh:** [`e2e-spot/scripts/build_optimal_context_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_optimal_context_notebook.py)

---

### 1. Đặt Bài Toán & Bối Cảnh Thực Nghiệm
Trong quá trình phát triển hệ thống sinh bình luận bóng đá (Soccer Dense Video Captioning - Module 2):
1. **Baidu Baseline (DeLTA Lab):** Sử dụng cửa sổ cố định **30 giây** ($[-15\text{s}, +15\text{s}]$ tại $1.0\text{ FPS} = 30\text{ frames} \times 8576\text{d}$), đưa qua Q-Former nén thành 32 visual tokens để sinh caption GPT-2, đạt BLEU-4 $\approx 25\%$.
2. **E2E-Spot v3 – v5:** Lấy trọn vẹn 30 giây E2E-Spot ($63\text{ frames} \times 736\text{d}$), gặp hiện tượng loãng thông tin và tăng chi phí token lên gấp đôi.
3. **E2E-Spot v6:** Cắt gọt cực đoan về duy nhất **1 anchor frame tại $t^*$** ($1 \times 736\text{d}$), dẫn đến sụp đổ thảm họa BLEU-4 còn **2.86%** vì mất toàn bộ ngữ cảnh động lực học (pha bóng trước đó, tranh chấp, bóng vào lưới, ăn mừng).

> 🎯 **CÂU HỎI KHOA HỌC THEN CHỐT:**
> **Baidu cần 30 giây (30 frames), vậy E2E-Spot ($FPS_{\text{eff}} \approx 2.0833$) thực sự cần bao nhiêu giây ($T$) và bao nhiêu frame liên tục ($L_T$) để nắm trọn vẹn ngữ cảnh hành động mà không bị loãng nhiễu?**

---

### 2. Thiết Lập Tham Số & Dữ Liệu Thực Nghiệm
* **Số mẫu thử nghiệm:** Đúng **400 sự kiện** (Stratified theo 17 action classes, chia thành 4 nhóm: `open_play`, `high_impact`, `set_piece`, `contextual`) lấy từ `sampled_events.csv`.
* **Đặc tính temporal sampling:**
  * **Baidu:** $\text{FPS} = 1.0 \implies 30\text{s} = 30\text{ frames} \times 8576\text{d}$.
  * **E2E-Spot:** $\text{FPS}_{\text{eff}} = \frac{25}{12} \approx 2.0833 \implies T\text{ giây} = \text{round}(T \times 2.0833)\text{ frames} \times 736\text{d}$.
* **Dải quét thời gian $T$ (giây):**
  $$T \in \{1\text{s}, 2\text{s}, 4\text{s}, 6\text{s}, 8\text{s}, 10\text{s}, 16\text{s}, 20\text{s}, 30\text{s}\}$$
  $$\implies L_T \in \{2, 4, 8, 12, 17, 21, 33, 42, 63\}\text{ frames liên tục (không ngắt quãng)}$$

---

### 3. 5 Trục Đo Lường & Phương Pháp Luận
Do Linear CKA toàn cục giữa Baidu và E2E-Spot vốn ở mức vừa phải (~0.395), thí nghiệm không dựa đơn lẻ vào CKA mà phối hợp 5 trục đo định lượng:
1. **Bảng biến thiên vận tốc theo thời gian (Temporal Velocity Profile $\Delta_t = \|v_t - v_{t-1}\|_2$):**
   * Xác định tốc độ biến thiên chuyển động quanh mốc $t^*$.
   * Chỉ ra vùng hành động tích cực $[t_{\text{start}}, t_{\text{end}}]$ khi năng lượng vượt ngưỡng nhiễu nền tĩnh.
2. **Tỷ lệ năng lượng động tích lũy (Cumulative Dynamic Energy Saturation):**
   * $\text{Energy}(T) = \sum_{k \in W(T)} \|v_k - \bar{v}_{30s}\|^2$.
   * $\text{Ratio}(T) = \frac{\text{Energy}(T)}{\text{Energy}(30\text{s})} \times 100\%$.
   * Xác định các mốc đạt 80%, 90%, 95% tổng thông tin biến thiên.
3. **Độ tương đồng quỹ đạo hình học (Temporal Trajectory Linear CKA):**
   * $\text{CKA}(B_{30s}, E_{Ts})$ giữa chuỗi tham chiếu Baidu 30s ($30 \times 8576\text{d}$) và chuỗi E2E $T$s ($L_T \times 736\text{d}$).
4. **Phân tích bất đối xứng thời gian (Pre-Event vs Post-Event Asymmetry):**
   * Tính chỉ số $\alpha = \frac{E_{\text{pre}} - E_{\text{post}}}{E_{\text{pre}} + E_{\text{post}}}$ để xác định pha dàn xếp (buildup) hay pha hậu quả (reaction) quan trọng hơn.
5. **Điểm uốn bão hòa (Elbow Point) & Đánh đổi Token Budget:**
   * Vẽ đồ thị 2 trục: % Thông tin nắm giữ vs Số lượng frame đưa vào Language Decoder (GPT-2).
   * Khuyến nghị cửa sổ tối ưu $T^*$ và $L_T^*$ cho kiến trúc v7 Module 2.

---

### 4. Cấu Trúc Chi Tiết Notebook (9 Cells)
| Cell | Loại | Tiêu đề | Nội dung & Đầu ra chính |
| :---: | :---: | :--- | :--- |
| **Cell 1** | Markdown | Nghiên Cứu & Đặt Bài Toán Khoa Học | Khung 5 trục đo lường, bối cảnh v1–v6, công thức toán học |
| **Cell 2** | Code | Thiết Lập Môi Trường & Dependencies | Cài đặt thư viện, nạp HF_TOKEN, định nghĩa FPS & Random Seeds |
| **Cell 3** | Code | Tải / Đọc Mẫu 400 Sự Kiện Stratified | Nạp `sampled_events.csv` (150 open-play, 100 high-impact, 100 set-piece, 50 contextual) |
| **Cell 4** | Code | Trích Xuất Chuỗi Liên Tục 30s | Nạp Baidu 30 frames ($[400, 30, 8576]$) & E2E 63 frames ($[400, 63, 736]$), kiểm toán 100% |
| **Cell 5** | Code | Bảng Biến Thiên Vận Tốc ($\Delta_t$) | Tính $\Delta_t$, vẽ Figure 1: Global Velocity Profile & Phân rã theo nhóm hành động |
| **Cell 6** | Code | Năng Lượng Động Tích Lũy | Quét $T \in [1..30]\text{s}$, tìm mốc bão hòa 80% & 90% năng lượng E2E |
| **Cell 7** | Code | Trajectory CKA & Asymmetry $\alpha$ | Đo Linear CKA chuỗi uncompressed, phân tích độ lệch pha quá khứ/tương lai |
| **Cell 8** | Code | Elbow Curve & Token Budget | Vẽ Figure 2: Dual-axis Saturation vs Token Budget, xuất JSON & ZIP |
| **Cell 9** | Markdown | Kết Luận Khoa Học & Thiết Kế V7 | Hướng dẫn cấu hình cửa sổ $T^*$ cho DataLoader & Module 2 Captioning |

---

### 5. Hướng Dẫn Chạy Trên Kaggle
1. Mở Kaggle Notebook mới với GPU T4 hoặc CPU (toàn bộ code chạy ma trận vectorized chỉ mất **~30-60 giây**).
2. Upload file [`08_Optimal_E2E_Temporal_Context_Window.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/08_Optimal_E2E_Temporal_Context_Window.ipynb).
3. Đảm bảo Kaggle Secret `HF_TOKEN` đã được bật để tải E2E-Spot features từ `Elysia211/SoccerNet-Caption-E2ESpot-Features`.
4. Bấm "Run All". Kết quả và đồ thị sẽ tự động hiển thị và đóng gói thành file `optimal_context_window_results.zip` tại `/kaggle/working/`.
