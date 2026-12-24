# 📊 KIỂM TOÁN HẠN CHẾ: FULL DVC (`final_full_50ep`) & GAP-FILL BASELINE V1

> **Ghi chú:** Báo cáo này kiểm tra trực tiếp trên các file kết quả thô của **98 trận Test** (`7,734` câu Ground Truth Hiệp 1 + Hiệp 2, tổng `7,826` câu cả hiệp phụ), đồng thời đối chiếu lại các nhận xét trong [`NHAN_XET_CHAT_LUONG_BINH_LUAN_VA_GAP_FILL_V1.md`](./NHAN_XET_CHAT_LUONG_BINH_LUAN_VA_GAP_FILL_V1.md).
> * **Tài liệu giải pháp đi kèm:** [`KE_HOACH_GIAI_PHAP_TOI_UU_E2ESPOT_DVC_V2.md`](../01_reasoning_and_logic_plans/KE_HOACH_GIAI_PHAP_TOI_UU_E2ESPOT_DVC_V2.md).
> * **Nguồn dữ liệu kiểm chứng:** [`soccernet_caption_all_annotations/`](../../../03_experiments_and_results/01_eda/soccernet_caption/soccernet_caption_all_annotations), `branch_a__results_spotting_test.zip`, `dvc_eval__Final_A__branch_b_c2__D2_results_dense_captioning_test.zip`, [`results_dense_captioning_filled_test.zip`](../../../03_experiments_and_results/05_models_and_dvc_evals/gap_fill_baseline_v1/results_dense_captioning_filled_test.zip), [`final_dvc_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/final_full_50ep/dvc_eval/final_dvc_summary.json), [`nms_valid_grid.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/final_full_50ep/branch_a/nms_valid_grid.json), [`step0_b0_full/`](../../../03_experiments_and_results/05_models_and_dvc_evals/step0_b0_full), [`step1_branch_a_spotting/`](../../../03_experiments_and_results/05_models_and_dvc_evals/step1_branch_a_spotting), [`step3_cross_dvc_3x3/`](../../../03_experiments_and_results/05_models_and_dvc_evals/step3_cross_dvc_3x3), và [`official_evaluation_results.json`](../../../01_baselines/02_deltalab_baidu/result2/deltalab_gpt2/official_evaluation_results.json).

---

## TÓM TẮT NHANH 4 ĐIỂM CỐT LÕI

1. **Nhánh A (`Final_A`) đoán dư rất nhiều sự kiện lớn:** Có tới **`58.7%`** số lần báo `soccer-ball` không phải bàn thắng thật (`257/448`), khiến GPT-2 hô *"Goal! / 1:0"* khống **`116` lần**. Tương tự, `61.1%` lần báo `substitution` và `63.7%` lần báo `corner` là sai.
2. **`20.21%` toàn bộ báo nhầm của `Final_A` (`901 / 4,458` FP) rơi vào 10 phút đầu Hiệp 1 (`1 - 00:00..10:00`)**, nơi GT gần như không có nhãn (`1` câu trên cả 98 trận). Vì không biết đang ở Hiệp 1 hay Hiệp 2, mô hình hô *"bắt đầu hiệp 2"* **`80` lần** ngay ở đầu Hiệp 1.
3. **Nhánh B (`branch_b_c2`) thực ra viết câu tốt hơn Baidu khi đúng nhãn (`Token-F1 = 0.3750` vs `0.3573`),** nhưng bị 3 lỗi kéo tụt xuống `CIDEr@30 = 0.3485`: (a) truyền nhãn sai từ `Final_A` vào `C2` làm rớt `-33.2%` độ khớp; (b) các lớp đóng bị lặp mẫu (`62%` `substitution`, `60%` `y-card`); (c) `Beam=3` hiện tại thiếu `no_repeat_ngram_size=3` và không chặn lặp nội trận (`33.93%` câu trong cùng 1 trận bị lặp y hệt).
4. **Gap-Fill V1 hết khoảng lặng dài nhưng bị lỗi code `recent_before[-2:]`:** Chỉ nhớ 2 câu gần nhất nên **trung bình `66.52%` câu bồi trong cùng 1 trận bị lặp lại y hệt** và tạo **`437` vòng lặp `A → B → A`**. Cộng với `WAIT_SEC = 2.14s` quá dày (`5.8` câu/phút) và `num_beams = 2`, máy liên tục sinh mẫu `foul` (`14.62%`), `injury_scare` (`5.64%`), `corner` (`4.46%`) ngay cả khi sân bóng bình yên hoặc ngay sau thay người/bàn thắng.

---

## 1. HẠN CHẾ CỦA NHÁNH ACTION SPOTTING (`Final_A`)

### 1.1. Sụt giảm từ bản thử nghiệm `A_top1` (`step1`) sang `Final_A` (`50ep`)

| Mô hình (98 trận Test) | `Spots/trận` | `a_mAP` (`5..60s`) | `a_mAP@30` | `a_mAP_tight` (`1..5s`) | `F1@30s` | `F1@5s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeLTA Baidu` (`th=0.70`) | `17.36` | — | `0.1591` | — | — | — |
| `B0_full` (`act th=0.55`) | `112.76` | `0.1648` | `0.1701` | `0.0162` | `0.5177` | `0.1285` |
| `A_top1` (`step1`, `act th=0.20`) | `95.42` | **`0.2011`** | **`0.2145`** | **`0.0317`** | **`0.5320`** | **`0.1637`** |
| `Final_A` (`50ep`, `fg_act th=0.30`) | `101.23` | `0.1791` | `0.1926` | `0.0189` | `0.5283` | `0.1556` |

Nguyên nhân trực tiếp từ file log và code:
* **Scheduler `ReduceLROnPlateau`:** Giữ nguyên `LR = 3e-4` suốt **16 epochs (Ep 2 → Ep 17)** nên mô hình overfit sớm (`Val a_mAP` đỉnh chỉ `0.2131` ở Ep 13, thua `0.2314` của `A_top1` dùng `CosineAnnealingLR`).
* **Chọn NMS theo `fg_actionness` và tắt `compute_amap`:** Trên cùng checkpoint Epoch 13, `actionness (th=0.25)` cho `Val a_mAP = 0.2131`, `Val a_mAP_tight = 0.0491`. Khi chọn sang `fg_actionness (th=0.30)` để ăn thêm `+0.0075` `Val F1@30s` (`0.5300 → 0.5375`), **`Val a_mAP_tight` rớt 59.3% xuống còn `0.0200`**. Lý do: `fg_actionness` lấy tổng xác suất `1 - P(BG) >= 0.30` rồi mới `argmax`, nên nhiều khung hình mà mô hình không chắc chắn lớp nào (ví dụ mỗi lớp 10–14%) vẫn vượt ngưỡng 0.30 và nổ dự đoán sai.

### 1.2. Tỷ lệ đoán đúng / đoán khống từng lớp (khớp trong `±30s` trên 98 trận Test)

Tổng cộng `Final_A` xuất `9,921` spots, khớp đúng thời điểm `@30s` với `5,463 / 7,734` GT (`TP = 5,463`, `FP = 4,458`, `FN = 2,271`):

| Lớp | Số GT | Số Pred | Nhớ được bao nhiêu GT (`Loc Recall`) | Đoán đúng cả thời điểm & nhãn (`Exact`) | **`Exact Precision` (tỷ lệ đoán trúng thật)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `<open-play>` (`""`) | `4,872` | `6,164` | `68.9%` | `2,809` | `45.6%` |
| `corner` | `946` | `1,347` | `78.3%` | `489` | **`36.3%`** (`858` lần sai/FP) |
| `substitution` | `566` | `932` | `81.6%` | `363` | **`38.9%`** (`569` lần sai/FP) |
| `y-card` | `410` | `535` | `85.1%` | `235` | **`43.9%`** (`300` lần sai/FP) |
| `soccer-ball` | `284` | `448` | `87.3%` | `185` | **`41.3%`** (`263` lần sai/FP) |
| `whistle` | `294` | `336` | `36.7%` | `87` | **`25.9%`** |
| `injury` | `108` | `108` | `66.7%` | `23` | **`21.3%`** (`56.5%` No-GT) |
| `penalty` | `38` | `28` | `76.3%` | `6` | **`21.4%`** |
| Lớp phi thị giác (`time`, `funfact`, `attendance`) | `174` | `0` | — | `0` | `0.0%` |

* **Các con số cần chú ý:**
  * Trọng số phạt `fg_weight = 10.0` + ngưỡng `0.30` làm số lượng dự đoán phình to (`corner +42%`, `substitution +65%`, `soccer-ball +58%`).
  * Độ tự tin (`confidence`) của **TP** (`median = 0.471`) và **FP** (`median = 0.430`) gần như dính vào nhau, nên một ngưỡng chung `0.30` cho cả 15 lớp không thể lọc sạch FP.
  * **Lỗi 10 phút đầu Hiệp 1:** `Labels-caption.json` chỉ có `1` câu trong `1 - 00:00..10:00`, còn `Final_A` báo tới `906` điểm (`901` bị tính FP = **`20.21%` toàn bộ FP**).
  * **Hình học Greedy NMS `W = 30s`:** Triệt tiêu `±14.88s` quanh đỉnh nên bỏ mất các chuỗi sự kiện dồn dập `< 15s`, nhưng lại cho phép 2 đỉnh cùng sự kiện đứng cách `15–29s` (**`44.31%`** cặp spot cách nhau `< 30s`, nhỏ nhất `14.88s`), khiến Nhánh B cắt 2 cửa sổ gối đầu >50% và sinh 2 câu giống hệt nhau.

---

## 2. HẠN CHẾ CHẤT LƯỢNG BÌNH LUẬN FULL DVC (`Final_A × branch_b_c2 × D2`)

| Hệ thống (98 trận Test) | Số câu | `CIDEr@30` | `METEOR@30` | `Token-F1` (khớp GT) | `Distinct-2` | `Unique` (%) | **Lặp trong cùng trận** | **Lặp 2 câu liền kề** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeLTA Baidu` | `1,701` | `0.3775` | **`0.2566`** | `0.3573` | **`0.0236`** | `114` (`6.70%`) | `32.81%` | `7.04%` |
| `B0_full` | `11,050` | `0.3074` | `0.2335` | `0.3345` | `0.0050` | `124` (`1.12%`) | `68.30%` | `17.11%` |
| `step3` (`A_top1 × B_top1 C1 D2`) | `9,351` | **`0.3818`** | `0.2384` | — | `0.0157` | **`723`** (`7.73%`) | — | — |
| `Final E2E` (`50ep C2 D2`) | `9,921` | `0.3485` | `0.2344` | `0.3750` *(đúng nhãn)* / `0.2506` *(sai nhãn)* | `0.0163` | `653` (`6.58%`) | `33.93%` | `5.26%` |

5 vấn đề chính của phần sinh câu:
1. **Prompt `C2` bị lệ thuộc nhãn dự đoán:** Khi `Final_A` đoán đúng nhãn (`4,200` cặp), `branch_b_c2` đạt `Token-F1 = 0.3750` (hơn Baidu). Nhưng khi đoán sai nhãn (`1,263` cặp), `Token-F1` rơi xuống `0.2506` (`-33.2%`). Ví dụ ở *Man City 3-0 Chelsea* (`2 - 02:27`, GT là `y-card`), mô hình thấy pha phạm lỗi nặng nhưng vì nhận prompt `"[open-play]:"` nên chỉ dám viết *"bị cảnh cáo sẽ nhận thẻ vàng nếu tái phạm"* chứ không rút thẻ. Trong khi đó `branch_b_c1` ở bản `50ep` bị dừng ở Ep 1 nên chưa kiểm chứng được `C1` vs `C2` trên cùng `Final_A`.
2. **Bán-collapse theo lớp & Lặp nội trận `33.93%`:** `open-play` đa dạng tốt (`475` câu khác nhau, Top-1 `5.0%`), nhưng các lớp đóng bị dồn về vài câu mẫu: `substitution` (`22` câu / `932` lần, **Top-1 `62.0%`**), `y-card` (`26/535`, **Top-1 `60.4%`**), `injury` (`6/108`, **Top-1 `58.3%`**), `whistle` (`14/336`, **Top-1 `47.6%`**). Trung bình 1 trận có **1/3 số câu chính lặp nguyên văn** với một câu khác trong chính trận đó.
3. **Mù hiệp đấu (`184` câu sai hiệp):** `85` lần nói `"second half"`/`"final whistle"` trong Hiệp 1 (`80` lần ngay phút `00:00`), `99` lần nói `"first half"`/`"half-time"` trong Hiệp 2, và `14` lần nói `"half-time"` trước phút `40:00` ở Hiệp 1.
4. **Cách dùng `Beam=3` (`D2`) chưa ổn:** Trong [`build_final_full_notebook.py`](../../../02_e2e_spot_dvc/scripts/03_production_50ep/build_final_full_notebook.py#L1064-L1069), `D2` chỉ bật `num_beams=3, repetition_penalty=1.2`, **không bật `no_repeat_ngram_size=3`** và không loại câu đã nói trước đó trong trận. Do đó so với `D1` (Greedy), `D2` ở `50ep` làm **tăng `Max_Rep_Rate` (`4.69% → 5.83%`)** và **giảm `METEOR` (`0.2352 → 0.2344`), `Bleu_4` (`0.2368 → 0.2317`), `ROUGE_L` (`0.3263 → 0.3188`), `SODA_c` (`0.1120 → 0.1115`)**.
5. **Thiệt hại lúc train Stage 1 & Stage 2:** `ReduceLROnPlateau` giữ LR phẳng (8 ep ở Stage 1, 17 ep ở Stage 2), `lr_gpt` bị giảm một nửa (`2.5e-5`), và chọn checkpoint Stage 2 theo `Val Loss` thay vì chất lượng câu sinh, làm `Oracle CIDEr` tụt từ `0.5110` (`step3`) xuống `0.4551`.

---

## 3. KIỂM TOÁN `GAP-FILL BASELINE V1` & ĐỐI CHIẾU NHẬN XÉT CŨ

### 3.1. Đối chiếu số liệu với [`NHAN_XET_CHAT_LUONG_BINH_LUAN_VA_GAP_FILL_V1.md`](./NHAN_XET_CHAT_LUONG_BINH_LUAN_VA_GAP_FILL_V1.md)
* **Các số liệu khớp:** `52,920` câu (`9,921` Major + `42,999` Filler); khoảng lặng liên câu (`n=9,725 → 52,724`) giảm `47.87s → 3.84s` (nếu tính cả 2 biên đầu/cuối hiệp như trong `gap_fill_summary.json` là `46.03s → 3.81s`); `0.01%` overlap (`3/52,724`), `0` cụt câu; `Distinct-2` Filler = `0.0043`; `Top-20` Filler chiếm `46.93%`.
* **Điểm cần chỉnh / bổ sung so với nhận xét cũ:**
  1. **Bỏ sót tỷ lệ lặp trong cùng trận = `66.52%`:** Trong trung bình ~439 câu bồi/trận, gần **292 câu là bản sao y hệt** một câu bồi khác trong cùng trận đó!
  2. **Rò rỉ `goal` (`0.42%` cũ) & `whistle_half` (`9.97%` cũ) bị gộp chưa chuẩn:** Thực tế chỉ có **`21` (`0.05%`)** câu filler tuyên bố ghi bàn/tỉ số (trong đó `3` câu tự mâu thuẫn: *"thủ môn cản phá... tỉ số là 1:0"*); còn `4,584` câu chứa `"whistle"` là còi bắt lỗi/việt vị hợp lệ, chỉ **`79` (`0.18%`)** mới là lỗi nhắc *"hiệp 2 / giờ nghỉ"*.
  3. **Phát hiện thêm `12` câu lỗi cú pháp placeholder:** `"...[PLAYER] ([TEAM]) comes on the pitch for ."` (bị thiếu tên sau chữ `"for"`).

### 3.2. Các lỗi thực tế của Gap-Fill V1
1. **Bug code `recent_before[-2:]` trong [`build_gap_fill_baseline_notebook.py`](../../../02_e2e_spot_dvc/scripts/04_gap_fill_and_demo/build_gap_fill_baseline_notebook.py#L831-L997):**
   * Code chỉ kiểm tra trùng với **2 câu ngay trước đó** trong cùng 1 khoảng trống (và không truyền câu bồi cuối qua ranh giới sự kiện `Major`), nên gây ra **`66.52%` lặp nội trận** và **`437` vòng lặp `A → B → A`**.
2. **Mật độ quá dày (`5.8` câu/phút) + `num_beams = 2` đẩy mô hình về khuôn mẫu:**
   * Vì `WAIT_SEC = 2.14s` quá ngắn, 2 cửa sổ `30s` kề nhau gối đầu ~75–80% frame; kết hợp `num_beams = 2` (lại thiếu `no_repeat_ngram_size=3`), GPT-2 luôn đẩy ra 2 câu xác suất cao nhất: phạm lỗi (`14.62%`), tạt/sút hỏng (`14.58%`), chuyền hỏng (`9.19%`), chấn thương nhẹ (`5.64%`), việt vị (`6.05%`), phạt góc (`4.46%`) — trong khi câu kiểm soát bóng/nhịp trận đấu chỉ có `5.55%`.
3. **Vô lý khi nối tiếp `Major → Filler` & nhồi đầu Hiệp 1:**
   * Khi một câu thay người (`substitution`) hoặc bàn thắng (`soccer-ball`) vừa kết thúc, chỉ `5–8s` sau mô hình bồi tiếp *"không bị chấn thương nghiêm trọng, đã trở lại sân"* (do video lúc đó cầu thủ đi bộ chậm).
   * Kiểm chứng trên trận `Man City 3-0 Chelsea` (H2 `00:00–05:00`) cho thấy với **6 sự kiện GT thật**, V1 nhồi tới **24 câu bồi + 5 câu chính = 29 câu**, bịa thêm 2 phạt góc, 4 pha phạm lỗi và 1 ca chấn thương; đồng thời cả 98 trận bị nhồi **`5,180` fillers (`52.9` câu/trận)** ngay trong 10 phút đầu Hiệp 1.
