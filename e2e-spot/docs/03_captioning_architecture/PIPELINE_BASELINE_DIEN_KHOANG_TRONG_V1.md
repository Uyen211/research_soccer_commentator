# 🛠️ KẾ HOẠCH BASELINE ĐIỀN KHOẢNG TRỐNG BÌNH LUẬN (KHÔNG HUẤN LUYỆN LẠI — V1)

> **Mục tiêu:** Bổ sung bình luận vào các khoảng trống thời gian dài (như các đoạn `60s–250s` giữa 2 sự kiện) bằng cách **tái sử dụng 100% mô hình đã huấn luyện (`Final_A` + `branch_b_c2`)**, chỉ bổ sung logic suy luận & điều phối nối tiếp (`Pause-Aware Sequential Filling`), hoàn toàn **không huấn luyện lại**.
>
> **Tài liệu nền tảng tham chiếu:**
> * Phân tích V1 (`Final_A × branch_b_c2 × D2`): [`NHAN_XET_FULL_DVC_E2E_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/NHAN_XET_FULL_DVC_E2E_V1.md)
> * Mã nguồn suy luận hiện tại: [`build_final_full_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_final_full_notebook.py)
> * Định hướng EXP-02 & Pause-Aware: [`tongquat.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/tongquat.md) và [`04_Pause_Aware_Game_Commentary_LREC2026_2603.02655.pdf`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/papers/04_Pause_Aware_Game_Commentary_LREC2026_2603.02655.pdf)

---

## I. TỔNG QUAN LUỒNG XỬ LÝ

Thay vì phụ thuộc vào xác suất Spotting của `Final_A` trong các vùng không có sự kiện, bản Baseline tách rạch ròi 2 phần:
* **Bình luận sự kiện chính:** giữ nguyên 100% đầu ra của `Final_A` (`results_spotting.json`) $\to$ `branch_b_c2` (`D2`), **không dịch/lùi mốc thời gian sự kiện**.
* **Bình luận bồi thêm khoảng trống:** chạy vòng lặp cuốn chiếu từ trái sang phải trong phần thời gian rảnh giữa 2 câu sự kiện liên tiếp (và đầu/cuối hiệp); vừa nói xong câu này + hết nhịp nghỉ thì kiểm tra xem **còn đủ khoảng trống** không để tự động bồi tiếp câu thứ 2, thứ 3...

```text
[1] Chạy pipeline gốc: Final_A (NMS W=30s, th=0.30) -> branch_b_c2 (D2)
    ──► Ra danh sách câu sự kiện chính (mốc cố định theo results_spotting.json)
        │
        ▼
[2] Tính thời lượng đọc của từng câu chính (TTS thật hoặc số_từ / r)
    ──► Xác định thời điểm dứt câu của câu trước và thời điểm bắt đầu câu kế tiếp
        │
        ▼
[3] Vòng lặp cuốn chiếu điền từng khoảng trống (từ đầu hiệp -> hết hiệp):
    ├─ Đặt mốc thử t = thời_điểm_dứt_câu_trước + nhịp_nghỉ
    ├─ Kiểm tra quỹ thời gian còn lại trước câu sự kiện kế tiếp (đã trừ nhịp nghỉ cuối)
    │    └─ Nếu nhỏ hơn ngưỡng tối thiểu -> Dừng, chuyển sang khoảng trống tiếp theo
    ├─ Cắt đúng 63 frames ([-15s, +15s]) quanh t, gán prompt cố định "[open-play]:"
    ├─ Chạy branch_b_c2 với Beam k=3 lấy top-2 ứng viên (MAX_NEW_TOKENS = 100)
    ├─ Lọc độ dài (<= quỹ thời gian) & lọc trùng nhẹ nhàng với 2 câu gần nhất + câu kế tiếp
    │    ├─ Đạt -> Chèn câu này, cộng thời lượng đọc để cập nhật đuôi câu vừa phát -> Lặp lại Bước 3 (bồi tiếp câu 2, 3...)
    │    └─ Loại cả 2 ứng viên -> Không phát câu trùng, trượt t thêm +8s..10s để thoát vùng cảnh cũ và thử lại
        │
        ▼
[4] Xuất tách 2 file: results_dense_captioning.json (gốc) & results_dense_captioning_filled.json (đã bồi thêm)
```

---

## II. CÁC THAM SỐ THỰC NGHIỆM & QUY TẮC CHI TIẾT

### 1. Căn cứ số đo tốc độ nói, khoảng nghỉ & độ dài GPT-2
* **Độ dài thật của GPT-2 (`branch_b_c2` trên 98 trận Test):** Giữ nguyên `CFG.MAX_NEW_TOKENS = 100` để câu không bị cắt cụt giữa chừng. Riêng **`6,164` câu `open-play` (`label=""`)** có độ dài: `Min = 5` từ, `Median = 21` từ, `Mean = 23.13` từ, **`P95 = 37` từ**, `Max = 71` từ.
* **Tốc độ nói đo trực tiếp bằng TTS (`Microsoft Zira Desktop en-US` trên 40 câu thật từ `Final E2E`):**
  * Nhịp bình luận (`Rate = +2`): **`r = 3.266 từ/giây`** (`~196 từ/phút`, trung bình `6.09s/câu` — khớp chuẩn `200 từ/phút = 3.33 từ/s` của Mori et al., ACL 2025).
  * Nhịp chậm mặc định (`Rate = 0`): **`r = 2.556 từ/giây`** (trung bình `7.79s/câu`).
  * *(Khi nối TTS thật vào pipeline thì đo trực tiếp độ dài file audio `.wav` thay cho phép chia `số_từ / r`.)*
* **Khoảng nghỉ chuẩn giữa 2 câu:** **`τ_pause = 2.14 giây`** (số đo trung bình trên 338,034 câu bình luận thật trong Mori et al., ACL 2025). Có thể đặt tham số chờ giữa các câu filler `WAIT_SEC >= 2.14s` (ví dụ `2.14s–5.0s` tùy mật độ nói mong muốn).

### 2. Quy tắc Padding 2 phía (`captioning trước + padding` và `padding + captioning sau`), khoảng trống tối thiểu & bồi thêm nhiều câu

Mọi câu bình luận bồi thêm đều phải bảo đảm **không nói đè** lên cả câu đứng trước lẫn câu đứng sau bằng **2 khoảng padding (`τ_pause = 2.14s`)**:

```text
[Câu trước] ──(padding trước >= WAIT_SEC)──► [Câu bồi thêm] ──(padding sau >= 2.14s)──► [Câu sau]
t_cur_end                                    t ──► t + d_new                             t_start(next)
```

1. **Tái sử dụng kết quả có sẵn (không cần chạy lại `Final_A` hay sinh lại câu chính):**
   * Dùng trực tiếp các câu sự kiện chính của 98 trận Test đã có sẵn trong [`dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep/dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip).
   * Chỉ cần nạp **duy nhất checkpoint `branch_b_c2/best.pth.tar`** để sinh thêm các câu bồi vào khoảng trống rồi gộp lại.
2. **Đặt mốc từ đuôi câu trước (`captioning trước + padding`):**
   * Tính thời điểm kết thúc của câu đứng trước: `t_cur_end = t_start(prev) + d_prev`.
   * Đặt mốc bắt đầu câu bồi thêm tại: **`t = t_cur_end + WAIT_SEC`** (với `WAIT_SEC >= 2.14s`).
3. **Tính quỹ thời gian có chừa đuôi (`padding + captioning sau`):**
   * Trước khi câu sự kiện `next` bắt đầu phát tại `t_start(next)`, bắt buộc phải chừa lại **`2.14s` padding sau** câu bồi thêm:
     $$\text{t\_remain} = t_{\text{start}}(\text{next}) - t - 2.14$$
   * Như vậy, tổng khoảng trống từ đuôi câu trước đến đầu câu sau phải chứa đủ **3 phần**: `[padding trước (WAIT_SEC)] + [thời lượng đọc filler (t_remain)] + [padding sau (2.14s)]`.
4. **Ngưỡng tối thiểu để thử chèn (`T_speak_min`):**
   * **Mức an toàn 95% không cụt câu (`P95 = 37` từ):** `T_speak_min = 37 / 3.266 = 11.33s` (với `Rate = +2`), tức tổng khe rảnh từ đuôi câu trước đến đầu câu sau phải đạt tối thiểu `WAIT_SEC + 11.33 + 2.14` (`15.61s` nếu `WAIT_SEC = 2.14s`).
   * **Mức trung bình (`Mean = 23.13` từ):** `T_speak_min = 23.13 / 3.266 = 7.08s`, vì ở bước lọc ứng viên vẫn kiểm tra cứng số từ thực tế `N_words <= floor(t_remain * r)`.
5. **Các trường hợp biên bắt buộc phải xử lý:**
   * **Đầu hiệp (`00:00` $\to$ câu chính đầu tiên):** Chưa có câu trước, chỉ chừa đệm khai cuộc `t = 2.14s` và vẫn bắt buộc trừ `padding sau 2.14s` trước câu chính đầu tiên (`t_remain = t_start(first) - t - 2.14`).
   * **Cuối hiệp (`câu chính cuối` $\to$ `hết hiệp T_half`):** Vẫn bắt buộc có `captioning trước + padding` (`t = t_cur_end + WAIT_SEC`), còn phía sau chỉ cần đọc xong trước hết hiệp `2.14s` (`t_remain = T_half - t - 2.14`).
   * **Hai câu chính ban đầu quá sát nhau (`t_end(prev) + 2.14 >= t_start(next)`):** Lúc này `t_remain < 0` $\implies$ **không chèn filler**. Ngoài ra, khi ghép âm thanh TTS thật cho video demo, nếu phát hiện câu chính `prev` đọc dài lấn sang `t_spot(next)`, chỉ đẩy nhẹ thời điểm phát audio của `next` sang `t_end(prev) + 1.0s` để không bị 2 giọng nói đè nhau.
6. **Khi nào có 2, 3... câu bồi thêm?**
   Sau khi câu bồi thêm thứ 1 được chấp nhận với thời lượng đọc thật $d_1$, ta cập nhật `t_cur_end = t + d_1` và **chạy lại đúng quy tắc `captioning trước + padding` và `padding + captioning sau`** (`t_remain >= T_speak_min`). Nếu vẫn đủ chỗ thì tự động bồi tiếp câu thứ 2, thứ 3... cho đến khi hết khoảng trống.

### 3. Đầu vào `30s` (`63 frames`), Prompt cố định & Lọc trùng nhẹ nhàng
* **Đầu vào:** Tại `t`, giữ nguyên hàm `FEAT_POOL.get_symmetric_slice(game, half_idx, center_f, 63)` lấy đủ `63 frames` (`[-15s, +15s]`) như lúc huấn luyện `branch_b_c2` (trượt biên tự động đệm `edge` khi ở gần `00:00` hoặc cuối hiệp).
* **Prompt cố định cho 100% câu bồi thêm:** Truyền **`"[open-play]:"`** (`label = ""`, `prompt_mode = "C2"` — chiếm `~50.15%` tập train của `branch_b_c2`). Không dùng nhãn `argmax` của `Final_A` ở khoảng trống để tránh mồi sai.
* **Giải mã & Lọc ứng viên (`num_beams = 3`, `num_return_sequences = 2`, `max_new_tokens = 100`):**
  1. **Kiểm tra độ dài:** Câu phải kết thúc trọn vẹn (`.` hoặc `!`) và có số từ `5 <= N_words <= floor(t_remain * r)` để không đọc lấn vào câu `next`. **Không lọc bỏ từ khóa sự kiện** (vì `"[open-play]:"` có thể nhắc tự nhiên tới *"corner"*, *"save to deny a goal"*...).
  2. **Chống trùng hợp lý (nới lỏng về ngữ nghĩa):**
     * Trong cùng một đoạn video `30s` gối đầu, các câu mô tả cùng một pha bóng đương nhiên sẽ gần nghĩa nhau; nếu đặt ngưỡng `MiniLM cosine` quá chặt sẽ loại nhầm phần lớn câu hợp lệ.
     * Chỉ loại ứng viên 1 để chuyển sang ứng viên 2 khi có dấu hiệu lặp rõ rệt với **2 câu gần nhất hoặc câu `next` phía sau**:
       * Trùng nguyên văn / trùng `2-gram Jaccard >= 0.50`, **HOẶC**
       * `MiniLM cosine >= 0.85` (ngưỡng cao để tỷ lệ bị loại vì ý trùng giữ ở mức thấp, chỉ bắt câu gần như y hệt ý).
  3. **Xử lý khi cả 2 ứng viên đều bị loại (do quá dài hoặc trùng cả câu trước):** Không phát tại `t`; nếu vẫn còn đủ quỹ thời gian (`t_remain` sau khi trượt vẫn `>= T_speak_min`), trượt mốc thử tiếp theo lên **`t = t + 8.0s`** (hoặc `+10.0s`) để cửa sổ `30s` thoát ra khỏi vùng cảnh vừa gây trùng rồi thử lại.

---

## III. XUẤT KẾT QUẢ & CHỈ SỐ ĐÁNH GIÁ BASELINE

Xuất tách biệt 2 file để không làm sai lệch bảng điểm DVC gốc:
1. [`results_dense_captioning.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep): chỉ chứa các câu sự kiện chính (giữ nguyên điểm `CIDEr@30`, `METEOR@30`, `SODA_c` trên `Labels-caption.json`).
2. `results_dense_captioning_filled.json`: chứa toàn bộ câu sự kiện chính + câu bồi thêm (kèm cờ `is_filler`, `t_start`, `t_end`), đánh giá bằng 5 chỉ số:
   * **Mật độ & Khoảng trống:** `Mean / P95 / Max` khoảng im lặng $\Delta t_{\text{free}}$ và tỷ lệ khoảng trống `> 30s`, `> 60s` (đối chiếu với mốc `29.82%` `> 60s` của `Final E2E` gốc).
   * **An toàn âm thanh (`overlap_rate`):** Tỷ lệ câu bị nói đè lên nhau (`= 0.00%`).
   * **Đa dạng & Chống lặp:** `Distinct-2` toàn cục & tỷ lệ lặp câu liền kề (đối chiếu mốc `5.21%` của `Final E2E`).
   * **Tỷ lệ bỏ qua (`skip_rate`):** Tỷ lệ bước thử bị loại do trùng/quá dài, để đánh giá độ đa dạng thực tế của `branch_b_c2` khi làm baseline trước khi quyết định có cần lọc dữ liệu `SoccerNet-Echoes` ở pha sau hay không.
