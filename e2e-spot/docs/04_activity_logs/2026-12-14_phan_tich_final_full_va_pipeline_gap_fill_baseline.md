# 📝 NHẬT KÝ HOẠT ĐỘNG: PHÂN TÍCH KẾT QUẢ FINAL FULL 50-EP, NGHIÊN CỨU & TRIỂN KHAI GAP-FILL BASELINE V1 + VIDEO DEMO (14/12/2026)

* **Thời gian:** `2026-12-14`
* **Phạm vi:** Đánh giá kết quả chính thức `final-full-50ep`, thống kê & nghiên cứu 10 bài báo điền khoảng trống bình luận, thiết kế kiến trúc Baseline Zero-Retrain, biên dịch & tối ưu Notebook 12 chạy trên Kaggle `2× Tesla T4` (sinh 98 trận Test + Video Demo `.mp4` có phụ đề & giọng đọc TTS).

---

## 1. Phân tích kết quả chính thức `final-full-50ep` & Chẩn đoán nguyên nhân

* **Tài liệu mới:** [`NHAN_XET_FULL_DVC_E2E_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/NHAN_XET_FULL_DVC_E2E_V1.md)
* **Nội dung đã thực hiện:**
  1. Pull & giải nén kết quả `branch_a__results_spotting_test.zip` và `dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip` từ GitHub Release `final-full-50ep` (`98` trận Test, `9,921` câu dự đoán).
  2. Đối chiếu trực tiếp với DeLTA Lab gốc (`deltalab/result2/deltalab_gpt2/results_dense_captioning_test`) và đối chiếu nhãn Ground Truth.
  3. Phân tích sâu nguyên nhân Spotting & Captioning còn thấp (bối cảnh `224p` vs Baidu `8576d`, hiện tượng mode collapse / lặp câu kề `5.21%`, tác động của learning rate & scheduler, và xác nhận cấu hình **Event Prompt `C2` + `prompt_dropout=0.2`** vẫn vượt trội so với prompt rỗng `C1`).

---

## 2. Thống kê khoảng trống, Khảo cứu 10 bài báo & Thiết kế Gap-Fill Baseline V1

* **Báo cáo so sánh 10 bài báo:** [`BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md)
  * Thống kê chính xác phân bố khoảng lặng giữa các bình luận trên toàn bộ 471 trận GT (`Labels-caption.json`) và 98 trận Test (`DeLTA Lab gốc`, `B0_full`, `Final E2E`).
  * Kiểm chứng và lập bảng so sánh 10 bài báo từ [`tongquat.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/tongquat.md) về mức độ khả thi, hiệu quả và chi phí thay đổi kiến trúc hiện tại.
* **Thiết kế Pipeline Baseline Zero-Retrain:** [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md)
  * Đo độ dài thực tế trên `9,921` câu `Final E2E` (`open-play n=6,164`: `mean=23.13` từ, `p95=37` từ) và đo tốc độ đọc TTS thực tế (~3.27–3.33 từ/s), chốt mức dự phòng bảo thủ **`SPEAK_RATE_WPS = 3.0`** từ/giây.
  * Xây dựng vòng lặp tuần tự **Pause-Aware (padding 2 phía `2.14s`)**: `captioning trước + padding` và `padding + captioning sau`, xử lý trọn vẹn đầu hiệp, giữa hai câu, cuối hiệp; cắt `63 frames` quanh mốc `t`, truyền prompt an toàn `"[open-play]:"` vào `branch_b_c2`, lọc độ dài tròn câu + lọc trùng nhẹ (`Jaccard 2-gram < 0.50`, `all-MiniLM-L6-v2 cosine < 0.85`).

---

## 3. Lập kế hoạch, Biên dịch & Tối ưu Notebook 12 (`Gap-Fill + Video Demo`)

* **Kế hoạch triển khai:** [`KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md)
* **Script biên dịch & Notebook:** [`build_gap_fill_baseline_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_gap_fill_baseline_notebook.py) $\to$ [`12_GapFill_Baseline_Test_and_VideoDemo.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/12_GapFill_Baseline_Test_and_VideoDemo.ipynb) (`9` cells, AST 100% PASS).
* **Các tối ưu & bản vá thực chiến đã hoàn thiện:**
  1. **Tái sử dụng 100% kết quả cũ + Zero-Disk `/tmp/`:** Đọc trực tiếp `dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip` (`98` trận Test) và `branch_b_c2__best.pth.tar` (`weights_only=False`), chỉ tải feature của 98 trận Test từ Hugging Face.
  2. **Tăng tốc suy luận Cross-Game Wave-Batched (`BEAM_BATCH_PER_GPU = 48`):** Khắc phục tình trạng `bs = 1` và nghẽn GIL Python của `no_repeat_ngram_size=3` (`~231s/trận`) bằng cách gom toàn bộ khoảng trống của 49 trận/GPU thành các Wave (`num_beams=2, num_return=2`, `MAX_NEW_TOKENS=64`) và chạy `all-MiniLM-L6-v2` riêng trên từng GPU với cache embedding.
  3. **Sửa hiển thị `tqdm` trên Kaggle:** Chuyển `clean_tqdm` sang `leave=True, ncols=90, ascii=True` và dùng `GAME_PBAR` chung có `threading.Lock()` cho cả 2 GPU.
  4. **Dựng Video Demo `.mkv → .mp4` chuẩn đồng bộ:**
     * Tải trực tiếp `{DEMO_HALF}_224p.mkv` từ `SoccerNet/SoccerNet_raw_HQ` (`videos-224p`), giữ nguyên `.mkv` làm input `ffmpeg`.
     * Tổng hợp giọng `edge-tts` (`en-GB-RyanNeural`, chỉ đọc text thuần), chống đè tuyệt đối (dùng `atempo <= 1.25x` hoặc bỏ `filler` tràn; giữ nguyên mốc câu `major` với `atempo <= 1.45x` + fade-out nếu quá sát), ghép thành 1 file `commentary_track.wav` trong Python.
     * Xuất phụ đề `.ass` phân biệt rõ **`[EVENT - <LABEL>]`** (vàng đậm) vs **`[BO SUNG]`** (xanh ngọc, font `DejaVu Sans`) kèm `.srt`; đồng nhất `aformat=sample_rates=44100:channel_layouts=stereo` cho `sidechaincompress`; tối ưu render nhanh `854:480 bilinear + libx264 -preset veryfast -crf 24 -threads 0`.
  5. **Bảo vệ GitHub Release `gap-fill-baseline-v1`:** Bổ sung `(".mp4", ".mkv", ".wav", ".mp3")` vào `CloudSyncManager.HEAVY_EXTS` để file ZIP 98 trận và `demo_match_filled.mp4` tự động đẩy lên GitHub Release, còn JSON/SRT/ASS lên nhánh `main`.
