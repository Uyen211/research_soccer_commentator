# 🧭 HƯỚNG DẪN ĐỌC & TÌM HIỂU DỰ ÁN (DÀNH CHO NGƯỜI MỚI)
## SoccerCommentator — Đặc biệt tập trung vào phân hệ E2E-Spot

Tài liệu này giúp một người mới hoàn toàn nắm bắt nhanh bản chất bài toán, cấu trúc thư mục và **thứ tự đọc tài liệu chuẩn xác nhất** để hiểu đúng dự án — tránh bị lạc vào các thử nghiệm cũ hoặc hiểu nhầm nguyên nhân thất bại trước đây.

---

## 🗺️ Sơ Đồ Tổng Quan Các Thư Mục Trong Dự Án

```text
SoccerCommentator/
├── README.md                      # Tổng quan toàn bộ 5 phân hệ của dự án
├── HUONG_DAN_DOC_DU_AN.md         # File này — Lộ trình đọc cho người mới
├── model-nghien-cuu/              # Kho bài báo gốc (PDF/Markdown), phân tích dữ liệu (EDA)
├── Temporally_Aware_Pooling/      # Baseline CVPR 2023 (NetVLAD++ + LSTM)
├── deltalab/                      # Baseline mạnh nhất: Quán quân SoccerNet 2024 (Baidu + Q-Former + GPT-2)
├── benchmark_comparison/          # Đối chiếu chéo kết quả 98 trận Test giữa Baseline & DeLTA Lab
└── e2e-spot/                      # ⭐ TRỌNG TÂM HIỆN TẠI: Thay thế Baidu bằng E2E-Spot thời gian thực
    ├── docs/
    │   ├── README.md                  # Mục lục phân loại tài liệu E2E-Spot
    │   ├── 01_feature_analysis/       # Trích xuất chuẩn, Giải phẫu Feature & Temporal Window
    │   ├── 02_deltalab_baseline/      # Giải mã nhãn SoccerNet-Caption & code gốc DeLTA Lab
    │   ├── 03_captioning_architecture/# ⭐ Thiết kế kiến trúc logic Captioning mới nhất cho E2E-Spot
    │   ├── 04_activity_logs/          # Nhật ký làm việc, rà soát lỗi & tiến độ thực nghiệm
    │   └── archive_v3_v6/             # Lưu trữ thử nghiệm cũ (chỉ tham khảo hạn chế)
    ├── notebooks/                     # Các Jupyter Notebook thực nghiệm (trích xuất, phân tích...)
    ├── scripts/                       # Script Python tự động sinh & kiểm tra cú pháp Notebook
    ├── spot/                          # Mã nguồn kiến trúc gốc E2E-Spot (RegNet-Y + GSM + Bi-GRU)
    └── result_comparison/             # Kết quả định lượng (Autopsy, Optimal Context Window...)
```

---

## 📚 LỘ TRÌNH ĐỌC 5 CHẶNG (TỪ TỔNG QUAN ĐẾN CHUYÊN SÂU)

### Chặng 1: Nắm bức tranh toàn cảnh (10 phút)
Bắt đầu từ tài liệu gốc của repo để hiểu dự án giải quyết bài toán gì (**Action Spotting** + **Dense Video Captioning** trên bộ dữ liệu bóng đá **SoccerNet-Caption**) và vai trò của từng phân hệ:
1. Đọc [`README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/README.md) ở thư mục gốc.
2. Đọc [`e2e-spot/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/README.md) và [`e2e-spot/docs/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/README.md) để nắm cấu trúc riêng của phân hệ E2E-Spot.

---

### Chặng 2: Hiểu 2 bài báo gốc & Baseline DeLTA Lab (30 phút)
Trước khi xem code cải tiến, cần hiểu **Baidu feature** và **E2E-Spot feature** được tạo ra như thế nào ở cấp độ bài báo khoa học, đồng thời hiểu cách DeLTA Lab (Quán quân 2024) giải bài toán:
1. **Bài báo gốc Baidu (`2106.14447v1`):** [`2106.14447v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2106.14447v1.md)  
   * *Điểm cần nắm:* Baidu (8.576 chiều, 1 FPS) thực chất là ghép nối 5 mô hình nhận diện hành động thị giác cỡ lớn (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`) tiền huấn luyện trên Kinetics-400/IG-65M/OmniSource và tinh chỉnh trên clip 5 giây.
2. **Bài báo gốc E2E-Spot (`2207.10213v1`):** [`2207.10213v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2207.10213v1.md)  
   * *Điểm cần nắm:* E2E-Spot (`RegNet-Y 200MF + GSM + 1-layer Bi-GRU`, chỉ ~4,5M tham số) bỏ hoàn toàn gộp thời gian để định vị chính xác từng khung hình.
3. **Hiểu Baseline DeLTA Lab & Nhãn SoccerNet-Caption:**
   * [`deltalab/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/README.md) — Kiến trúc Q-Former + GPT-2 và 12 chỉ số đánh giá.
   * [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md) — Giải thích vì sao 62,69% nhãn rỗng `""` là **bóng sống** (không được phép xóa!) và cơ chế Class-wise NMS.
   * [`GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md) — Chi tiết mã nguồn gốc [`main.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/main.py), [`model_gpt.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/model_gpt.py), [`netvlad.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/netvlad.py) và [`gpt.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/gpt.py).

---

### Chặng 3: Đi sâu vào E2E-Spot — Trích xuất chuẩn, Giải phẫu V2 & Đối chiếu Kiến trúc (30 phút)
Đây là phần chứng minh **chất lượng thực sự** của đặc trưng E2E-Spot sau khi đã khắc phục toàn bộ lỗi trích xuất cũ và sửa toàn bộ phương pháp thống kê (V2):
1. **Quy trình trích xuất chuẩn tác giả & Zero-Disk trên Kaggle:**  
   Đọc [`01_ke_hoach_trich_xuat_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/01_ke_hoach_trich_xuat_e2espot.md) (và xem [`E2E_Spot_Feature_Extractor_Kaggle.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/E2E_Spot_Feature_Extractor_Kaggle.ipynb)).  
   * *Điểm sống còn:* Gắn GSM đúng tại `conv1` (khớp `415/415` tensors), giữ tần số thực tế **`25/12 ≈ 2.0833 FPS`** (`stride = 12`), và dùng cửa sổ trượt gối đầu 50%.
2. **So sánh lý thuyết 2 bài báo gốc (`2106.14447v1` vs `2207.10213v1`):**  
   Đọc [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/02_so_sanh_2_paper_baidu_vs_e2espot.md).
3. **Giải phẫu định lượng & Khảo sát cửa sổ thời gian tối ưu (V2 — Notebook 07 & 08):**  
   Đọc [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md) (kế hoạch chi tiết tại [`03_ke_hoach_giai_phau_feature_nb07.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/03_ke_hoach_giai_phau_feature_nb07.md) và [`04_ke_hoach_cua_so_thoi_gian_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/04_ke_hoach_cua_so_thoi_gian_nb08.md); số liệu gốc tại [`feature_autopsy_full_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results_v2/feature_autopsy_full_report.json) và [`optimal_temporal_window_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results_v2/optimal_temporal_window_report.json)).  
   * *Điểm cần nắm:* Trên Full-Rank Pool (`N=14,060`), E2E-Spot có mật độ thông tin hữu hiệu gấp **4 lần** Baidu (`Eff Ratio = 58.59%` vs `14.65%`), thắng Baidu trên cả 4 bài Linear Probing (`3-Action Macro-F1 = 0.6336` / `±1.5s Pool`: `0.6522` vs `0.5053` / `0.5246`), nhưng khác cấu trúc hình học (`CKA = 0.3510`, `high_impact = 0.2936`). Cửa sổ tối ưu cho E2E-Spot là **`T* = 20s` (`43 frames`, `[-10s, +10s]`)** đạt đỉnh `Context Probing Macro-F1 = 0.7363` (so với `0.7022` ở `30s`) và giữ `96.42%` `Match-Demeaned Self-CKA`.
4. **Đối chiếu từng thành phần kiến trúc DeLTA Lab (Baidu) vs Đổi mới cho E2E-Spot:**  
   Đọc [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md) — giải thích chi tiết *vì sao* bản chất của Baidu hợp với kiến trúc gốc DeLTA Lab, và *vì sao* bản chất của E2E-Spot buộc phải sửa `framerate` (`2.0833`), cửa sổ (`20s`), Adapter phi tuyến, Q-Former căn chỉnh ngữ nghĩa, nhánh Spotting và warmup 2 pha cho GPT-2. *(Tài liệu cũ trước khi trích lại feature được lưu tại [`07_luu_tru_phan_tich_cu_v4.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/07_luu_tru_phan_tich_cu_v4.md)).*

---

### Chặng 4: Đọc Luồng Suy Luận, Kết Quả Final 50-Ep & Pipeline Điền Khoảng Trống (25 phút)
Sau khi hiểu hết dữ liệu và bài toán, đây là các **tài liệu trọng tâm hiện tại** từ thiết kế kiến trúc, đánh giá bản train chính thức `50` epochs đến giải pháp điền khoảng trống bình luận:
* Đọc [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md) & [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md) — Kẻ bảng đối chiếu mã nguồn gốc DeLTA Lab với E2E-Spot, phân tích thực nghiệm NB09–NB10 và chốt kiến trúc `A3_k9` + `V2 + QFormer(M=16, P3) + GPT-2`.
* Đọc [`NHAN_XET_FULL_DVC_E2E_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/NHAN_XET_FULL_DVC_E2E_V1.md) — Phân tích chi tiết kết quả chính thức `final-full-50ep` (`Final_A` & `Final_A × branch_b_c2 × D2`), đối chiếu với DeLTA Lab gốc & Ground Truth, phân tích lỗi mode collapse và learning rate.
* Đọc [`BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md) — Thống kê khoảng trống thời gian giữa các bình luận (GT & 98 trận Test) và so sánh 10 bài báo khoa học về điền khoảng trống.
* Đọc [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md) & [`KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md) — Thiết kế cơ chế **Pause-Aware (padding 2 phía `2.14s`)** không cần train lại (`SPEAK_RATE_WPS = 3.0`) và kế hoạch dựng video demo `.mp4` có phụ đề + TTS.

---

### Chặng 5: Thư mục lưu trữ cũ (`archive_v3_v6/`) — Đọc có chọn lọc
> [!WARNING]
> Toàn bộ các phiên bản **v3 đến v6** trong [`e2e-spot/docs/archive_v3_v6/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6) được thực nghiệm trên **bộ E2E-Spot feature cũ bị trích xuất sai** (rớt 40,7% trọng số do gắn nhầm `conv2`, lệch 108 giây cuối hiệp do làm tròn `FPS = 2.0`) **và chứa nhiều lỗi code/logic nghiêm trọng**:
> - **v3:** Ánh xạ sai tên nhãn (`"y-card"`, `"soccer-ball"` bị drop âm thầm), mất >80% mẫu dương.
> - **v4:** Dùng `max_pool1d` thay Greedy NMS gây bùng nổ 152 events/trận + Mode Collapse 96.7%.
> - **v5:** Q-Former 30s làm mờ xung va chạm gây "vách đá NMS" (Recall sập 53 lần ở $\tau=0.50$) + Mode Collapse 76.8%.
> - **v6:** Single-frame gây Vocabulary Collapse (`Distinct-2 = 1.46%`) và đo CIDEr bằng TF-IDF `* 10.0` tự chế (không phải `pycocoevalcap`/`nlg-eval`).

* Chỉ nên đọc lướt [`TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) để tránh lặp lại các lỗi trên, **tuyệt đối không tái sử dụng code hay dùng điểm số của v3–v6 để đánh giá năng lực của bộ E2E-Spot chuẩn hiện tại**.


---

### Chặng 6: Chạy Thực Nghiệm & Theo Dõi Kết Quả (Notebooks 00, 09–12 & GitHub Sync)
Để chạy lại hoặc tiếp tục huấn luyện toàn bộ pipeline E2E-Spot trên **Kaggle 2x Tesla T4** (hoặc Colab):

1. **Chuẩn bị Secret:** Gắn `GITHUB_TOKEN` (Personal Access Token có quyền `repo`) và `HF_TOKEN` vào Kaggle/Colab Secrets để đồng bộ tự động với `Uyen211/SoccerNet-DeLTA-E2ESpot-Models` (xem chi tiết tại Mục 5 của [`KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md)).
2. **Thứ tự chạy Notebooks:**
   - [`00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb): Chạy mốc đối chứng `B0_full` (đã hoàn tất và lưu tại `step0_b0_full`).
   - [`09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb): Huấn luyện 9 mô hình Nhánh A (Action Spotting), quét lưới NMS trên 92 trận Valid và xuất bản `Top-3 Proposals`.
   - [`10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb): Huấn luyện 15 mô hình Nhánh B (Captioning) + `B_top1_C2` và đánh giá ghép chéo **3×3 End-to-End DVC**.
   - [`11_Final_Full_50Ep_E2ESpot_DVC.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/11_Final_Full_50Ep_E2ESpot_DVC.ipynb): Huấn luyện chính thức `50` epochs cho cấu hình tốt nhất (`Final_A_A3k9` + `Stage1_P3` + `Final_B_C1/C2`), chấm DVC & đo độ trễ trên 98 trận Test (Release `final-full-50ep`).
   - [`12_GapFill_Baseline_Test_and_VideoDemo.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/12_GapFill_Baseline_Test_and_VideoDemo.ipynb): Tái sử dụng kết quả `final-full-50ep` để điền khoảng trống trên toàn bộ 98 trận Test (`Cross-Game Wave-Batched`) và dựng Video Demo `.mp4` có giọng đọc `edge-tts` + phụ đề phân biệt `[EVENT - <LABEL>]` vs `[BO SUNG]` (Release `gap-fill-baseline-v1`).
3. **Build lại Notebook sau khi sửa code:** Không sửa trực tiếp file `.ipynb`; hãy sửa trong các script tương ứng như [`build_final_full_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_final_full_notebook.py) hoặc [`build_gap_fill_baseline_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_gap_fill_baseline_notebook.py) rồi chạy lại script để tự động sinh `.ipynb` và kiểm tra AST.
4. **Nhật ký cập nhật mới nhất:** Xem tại [`e2e-spot/docs/04_activity_logs/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs) để nắm các lần sửa lỗi, tối ưu và thay đổi gần nhất.
