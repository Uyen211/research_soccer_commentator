# 📊 ĐÁNH GIÁ CHI TIẾT: FULL DVC V2 (`v2_full_dvc`) & GAP-FILL V2 TRÊN 98 TRẬN TEST

> **Nguồn dữ liệu kiểm toán trực tiếp:**
> * Submodule `main` & GitHub Release `v2-full-dvc` tại [`03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/):
>   * Spotting: [`branch_a_v2_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/branch_a/branch_a_v2_summary.json), [`history.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/branch_a/history.json), [`nms_valid_grid.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/branch_a/nms_valid_grid.json), và `98` file `results_spotting.json` giải nén từ `branch_a__results_spotting_test.zip`.
>   * Captioning & DVC: [`oracle_eval_v2_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/branch_b_v2/oracle_eval_v2_summary.json), [`dvc_v2_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/dvc_eval/dvc_v2_summary.json), và `98` file `results_dense_captioning.json` giải nén từ `dvc_eval__A_V2__B_V2__C2_gated__D1_results_dense_captioning_test.zip`.
>   * Gap-Fill V2 & Latency: [`gap_fill_v2_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/gap_fill_v2/gap_fill_v2_summary.json), `98` file `results_dense_captioning.json` từ `gap_fill_v2__results_dense_captioning_filled_v2_test.zip`, [`latency_98_games_v2.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/dvc_eval/latency_98_games_v2.json), [`latency_1game_major_plus_gapfill.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/dvc_eval/latency_1game_major_plus_gapfill.json).
> * **Hệ đối chiếu:** DeLTA Lab Baidu gốc ([`official_evaluation_results.json`](../../../01_baselines/02_deltalab_baidu/result2/deltalab_gpt2/official_evaluation_results.json)), `B0_full` ([`b0_full_evaluation_results.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/step0_b0_full/b0_full_evaluation_results.json)), `step3` ([`A_top1__x__B_top1__C1__D2`](../../../03_experiments_and_results/05_models_and_dvc_evals/step3_cross_dvc_3x3/combinations/A_top1__x__B_top1__C1__D2/dvc_metrics.json) & [`B_top1_C2`](../../../03_experiments_and_results/05_models_and_dvc_evals/step3_cross_dvc_3x3/B_top1_C2/oracle_eval_summary.json)), `final_full_50ep` ([`final_dvc_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/final_full_50ep/dvc_eval/final_dvc_summary.json)), và `Gap-Fill Baseline V1` ([`gap_fill_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/gap_fill_baseline_v1/gap_fill_summary.json)).

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

1. **V2 đã đảo chiều thành công sự sụt giảm của bản `50ep` V1 trên cả 3 tác vụ:**
   * **Action Spotting (`A3_k9 V2`):** Đạt đỉnh mới về độ chính xác định vị chặt lẫn trung bình: **`Test a_mAP = 0.2059`** (vs `0.1791` V1, `0.2011` `step1`, `0.1648` `B0_full`), **`a_mAP@30 = 0.2198`** (vs `0.1926` V1, `0.1591` DeLTA Baidu), **`a_mAP_tight (1..5s) = 0.0372`** (**gấp `1.97×`** V1 `0.0189`). Triệt tiêu **`100%`** còi đầu Hiệp 1 (`<= 25s`), kéo giảm `FP H1 0..10m` xuống `714` (`-20.8%`), và nâng `Exact Precision@30s` trên hầu hết lớp lớn (`whistle` `25.9% → 63.4%`, `y-card` `43.9% → 58.1%`, `corner` `36.3% → 49.5%`, `substitution` `38.9% → 48.7%`).
   * **Oracle Captioning (`B_V2_C2`, Ep 13):** Đạt **`Oracle Test CIDEr = 0.5019`**, **`METEOR = 0.2577`**, **`Bleu_4 = 0.0946`**, **`Distinct_2 = 0.0200`** — phục hồi sát mức đỉnh `step3` (`0.5110`), vượt xa `50ep` (`0.4551`) và DeLTA Baidu Oracle (`0.2970`). Ngay cả khi ép prompt rỗng `C1`, V2 vẫn đạt `0.4071` (vượt `0.3642` của `step3 B_top1`).
   * **End-to-End DVC (`A_V2 × B_V2 × C2_gated × D1`):** Đạt **`CIDEr@30 = 0.3758`** (`+0.0273` so với `50ep` `0.3485`), **`METEOR@30 = 0.2402`**, **`Bleu_4@30 = 0.2413`**, **`ROUGE_L@30 = 0.3351`**, và **`SODA_c = 0.1125`** (cao nhất toàn bộ dự án, tiệm cận `0.3775` của DeLTA Baidu dù phủ **`8,606`** spots gấp **`5.06×`** Baidu `1,701` spots).
2. **Cơ chế `C2_gated` chứng minh giá trị thực chiến:** Trong `8,606` spots Test, chỉ **`531` (`6.17%`)** đủ tin cậy để giữ nhãn (`substitution: 297`, `whistle: 186`, `y-card: 48`), còn **`8,075` (`93.83%`)** rơi về prompt `":"`. Nhờ vậy, `C2_gated` giữ được **`Token-F1 = 0.4011`** ở nhóm qua cổng và **`0.3695`** ở nhóm fallback (không bị sập về `0.2506` do mồi nhầm nhãn như V1).
3. **Gap-Fill V2 & Tốc độ Real-Time:** Tổng câu giảm `30.8%` từ `52,920` xuống **`36,613`** (`8,606` Major + `28,007` Filler), giãn khoảng lặng trung vị từ `2.14s → 4.50s` (`Mean = 8.41s`), tăng gấp đôi `Distinct_2` của Filler (`0.0043 → 0.0084`), giảm Ping-Pong `A→B→A` xuống `155` (`-65.2%`), và xóa sạch lỗi lặp liền kề ở Filler (`0 / 28,007`). Trên `1` GPU `Tesla T4` (`cuda:0`), pipeline chạy full `Major + Gap-Fill` cho cả trận `95.7` phút (`Man Utd 1 - 1 Arsenal`) hết **`207.03s`** (**`RTF = 0.0360`**, nhanh gấp **`27.8×`** thời gian thực).
4. **3 điểm tồn đọng còn lại của V2 cần lưu ý cho V3:**
   * **Bug cửa sổ một chiều trong Wave-Batched Gap-Fill V2:** Bộ lọc dùng `(t_c - 300) <= ts <= t_c` thay vì `abs(t_c - ts) <= 300`, khiến các khe trống chạy sau trong wave gặp câu đã sinh ở khe tương lai (`ts > t_c`) và vẫn tạo **`2,468 / 28,007` (`8.81%`)** lặp trong vòng `300s`.
   * **Ảo giác `injury scare` & rò rỉ bàn thắng ở Filler:** Top-2 câu Filler chiếm `8.96%` đều là mẫu chấn thương (`injury` tăng từ `6.33% → 9.92%`), và vẫn còn ~`103` câu Filler hô tỉ số `1:0` / `0:1` khi cắt trúng vùng `30s` cạnh bàn thắng.
   * **Lặp nội trận DVC chính (`37.20%`) & `72` lỗi `"half-time"` ở Hiệp 2:** Do `D1` (Greedy) được chọn trên Valid thay vì `D2` (`Beam=2, no_repeat_ngram=3` cho `Dup = 28.20%` nhưng `CIDEr@30 = 0.3579`), và Nhánh B vẫn chưa có đặc trưng chỉ báo Hiệp 1/Hiệp 2 (`72` lần nhắc `"half-time"` trong Hiệp 2 ở lớp `whistle` / `substitution`).

---

## I. ĐÁNH GIÁ NHÁNH A — ACTION SPOTTING (`A3_k9 V2`)

### 1.1. Hiệu quả Scheduler `LambdaLR` & Lưới NMS `compute_amap=True`
* Nhờ thay `ReduceLROnPlateau` bằng `LambdaLR` (Warmup `2` ep + Cosine `T_max=22`, sàn `0.05`), Nhánh A đạt đỉnh **`Val a_mAP = 0.2229`** tại **Epoch 13** (dừng sớm ở Epoch 23), cao hơn `Final_A` (`0.2131`).
* Bỏ `fg_actionness` và quét lưới `actionness` với `compute_amap=True` trên `92` trận Valid (`60 <= SPG <= 100`) đã chọn **`W_nms = 30s, thresh = 0.25`** (`Val SPG = 85.53`).

### 1.2. Bảng So Sánh Task 1 (98 Trận Test)

| Mô hình | Chế độ NMS | `Spots` (`SPG`) | `a_mAP` (`5..60s`) | `a_mAP@30` / `mAP@30` | `mAP@5` | `mAP@60` | `a_mAP_tight` (`1..5s`) | `F1@30s` | `F1@5s` | `FP H1 0-10m` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Baidu** | `th=0.70, W=30` | `1,701` (`17.36`) | — | `0.1591` | **`0.0909`** | `0.1695` | — | — | — | — |
| **`B0_full` (E2E)** | `act th=0.55, W=30` | `11,050` (`112.76`) | `0.1648` | `0.1701` | — | — | `0.0162` | `0.5177` | `0.1285` | — |
| **`1A1_A3k9` (`step1`)** | `act th=0.20, W=30` | `9,351` (`95.42`) | `0.2011` | `0.2145` | — | — | `0.0317` | **`0.5320`** | **`0.1637`** | — |
| **`Final_A` (`50ep`)** | `fg_act th=0.30, W=30` | `9,921` (`101.23`) | `0.1791` | `0.1926` | — | — | `0.0189` | `0.5283` | `0.1556` | `901` |
| **`A3_k9 V2` (`v2_full_dvc`)** | **`act th=0.25, W=30`** | **`8,606` (`87.82`)** | **`0.2059`** | **`0.2198`** | `0.0453` | **`0.3060`** | **`0.0372`** | `0.5255` | `0.1539` | **`714`** |

* **Phân tích định vị & mật độ:**
  * Chồng lấn khoảng cách `< 30s` giữa 2 spots liên tiếp giảm từ `44.31%` (`Final_A`) xuống **`36.50%`** (`3,070 / 8,410`, min `14.88s`).
  * Đối chiếu trên toàn bộ `15` nhãn GT thô (gồm cả extra time nếu có): `V2` khớp `@30s` được **`4,271`** điểm (mean $|\Delta t| = 5.78\text{s}$, median $5.00\text{s}$), và `@5s` được **`1,225`** điểm (median $|\Delta t| = 1.16\text{s}$).

### 1.3. Exact Precision@30s Từng Lớp & Hiệu Chuẩn Event Gating (`C2_gated`)

| Lớp sự kiện | GT (Test) | Pred V1 (`50ep`) | `Exact Prec` V1 | Pred V2 | `Exact TP` V2 | **`Exact Prec` V2** | Gating $\tau_c$ (Valid) | Số spots V2 qua cổng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<open-play>` (`""`) | `4,872` | `6,164` | `45.6%` | `5,577` | `2,462` | `44.15%` | `1.00` (Fallback `:`) | `0` |
| `corner` | `946` | `1,347` | `36.3%` | `1,126` | `557` | **`49.47%`** (`+13.2%`) | `1.00` (Fallback `:`) | `0` |
| `substitution` | `566` | `932` | `38.9%` | `776` | `378` | **`48.71%`** (`+9.8%`) | **`0.50`** | **`297`** |
| `y-card` | `410` | `535` | `43.9%` | `427` | `248` | **`58.08%`** (`+14.2%`) | **`0.60`** | **`48`** |
| `soccer-ball` | `284` | `448` | `41.3%` | `434` | `201` | **`46.31%`** (`+5.0%`) | `1.00` (Fallback `:`) | `0` |
| `whistle` | `294` | `336` | `25.9%` | `186` | `118` | **`63.44%`** (`+37.5%`) | **`0.25`** | **`186`** |
| `injury` | `108` | `108` | `21.3%` | `59` | `18` | **`30.51%`** (`+9.2%`) | `1.00` (Fallback `:`) | `0` |
| `penalty` | `38` | `28` | `21.4%` | `15` | `5` | **`33.33%`** (`+11.9%`) | `1.00` (Fallback `:`) | `0` |
| `penalty-missed` | `10` | — | — | `5` | `4` | **`80.00%`** | `1.00` (Fallback `:`) | `0` |

* **Nhận xét về Event Gating:** Chỉ `3` lớp có đặc trưng thị giác/âm thanh rõ ràng (`whistle`, `substitution`, `y-card`) đạt mục tiêu `Valid Exact Precision@30s >= 0.65`. Các lớp có tỷ lệ đoán khống cao (`soccer-ball`, `corner`, `injury`, `penalty`) bị đẩy về `":"` (`8,075 / 8,606 = 93.83%`). Dù an toàn hơn `C2_raw`, việc `tau = 1.0` ở `soccer-ball` làm một số pha ghi bàn có thật bị fallback về `":"` và đôi khi sinh nhầm sang `booked` (như tại `1 - 30:28` trận *Man Utd 1-1 Arsenal*).

---

## II. ĐÁNH GIÁ NHÁNH B (ORACLE GT) & END-TO-END DVC V2

### 2.1. Quá trình Huấn luyện & Kết quả Oracle GT (Task 2)
* **Stage 1 (`P3`, `bs=128`):** Đạt đáy `ValLoss = 3.2179` tại Epoch 5, dừng sớm Epoch 11.
* **Stage 2 (`B_V2_C2`, `lr=5e-5`, `dropout=0.35`):** `ValLoss` chạm đáy `0.3149` ở Epoch 10, nhưng nhờ chọn `best.pth.tar` theo **`Val Oracle Greedy CIDEr`** (cổng `Distinct_2 >= 0.015`), mô hình chọn **Epoch 13** (`Val CIDEr = 0.4635`, `Val Distinct_2 = 0.0202`) — tránh bị suy giảm đa dạng ở các epoch đầu (`Distinct_2` ở Ep 6 chỉ là `0.0084`).

| Mô hình Oracle GT (`98` Test) | Prompt | `Bleu_1` | `Bleu_4` | `METEOR` | `ROUGE_L` | `CIDEr` | `Distinct_2` | `Unique` | `Within_Match_Dup` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Baidu** | `C1` | `0.2331` | `0.0609` | `0.2333` | `0.2358` | `0.2970` | — | — | — |
| **`B0_full` (E2E)** | `C1` | `0.2496` | `0.0618` | `0.2357` | `0.2399` | `0.3122` | `0.0074` | — | — |
| **`B_top1` (`step2`, C1)** | `C1` | — | — | `0.2405` | — | `0.3642` | `0.0169` | — | — |
| **`B_top1_C2` (`step3`)** | `C2` | **`0.3167`** | **`0.0997`** | **`0.2607`** | **`0.2821`** | **`0.5110`** | `0.0174` | `588` | — |
| **`branch_b_c2` (`50ep`)** | `C2` | `0.3012` | `0.0915` | `0.2552` | `0.2706` | `0.4551` | `0.0186` | `588` | — |
| **`B_V2_C2` (V2 — Test `C1`)** | `C1` | `0.2845` | `0.0812` | `0.2402` | `0.2583` | `0.4071` | `0.0187` | `492` | `39.14%` |
| **`B_V2_C2` (V2 — Test `C2`)** | **`C2`** | `0.2992` | `0.0946` | `0.2577` | `0.2783` | **`0.5019`** | **`0.0200`** | `537` | **`35.36%`** |

### 2.2. Đối chứng trên Valid (`92` trận) & Kết quả End-to-End DVC Test (`98` trận)

Trên `92` trận Valid (`7,869` spots), `C2_gated__D1` thắng cả `C1_always__D1` (`0.3723`) lẫn `C2_raw__D1` (`0.3754`) với **`CIDEr@30 = 0.3805`**, trong khi `C2_gated__D2` (`Beam=2, no_repeat_ngram=3`) tăng `Distinct_2` lên `0.0200` và hạ `Within_Match_Dup` xuống `28.20%` nhưng tụt `CIDEr@30` xuống `0.3579`. Vì vậy hệ thống chốt `A_V2__B_V2__C2_gated__D1` chấm trên Test:

| Hệ thống DVC (`98` Test) | `n_caps` | `CIDEr@30` | `METEOR@30` | `Bleu_4@30` | `ROUGE_L@30` | `CIDEr@5` | `METEOR@5` | `SODA_c` | `Distinct_2` | `Unique` | `WithinDup` | `HalfErr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Baidu** | `1,701` | `0.3775` | **`0.2566`** | **`0.2506`** | **`0.3802`** | — | — | `null` | **`0.0236`** | `114` (`6.7%`) | `32.81%` | **`0`** |
| **`B0_full` (E2E)** | `11,050` | `0.3074` | `0.2335` | `0.2489` | `0.3281` | — | — | `0.1047` | `0.0050` | `124` (`1.1%`) | `68.30%` | — |
| **`step3` (`C1+D2`)** | `9,351` | **`0.3818`** | `0.2384` | `0.2334` | `0.3274` | — | — | `null` | `0.0157` | **`723`** (`7.7%`) | — | — |
| **`50ep` (`C2+D2`)** | `9,921` | `0.3485` | `0.2344` | `0.2317` | `0.3188` | — | — | `0.1115` | `0.0163` | `653` (`6.6%`) | `33.93%` | `198` |
| **`V2` (`C2_gated+D1`)** | **`8,606`** | **`0.3758`** | **`0.2402`** | **`0.2413`** | **`0.3351`** | `0.2662` | `0.1579` | **`0.1125`** | `0.0157` | `542` (`6.3%`) | `37.20%` | `79` |

*(Bổ sung V2 tại `@5s`: `Bleu_1=0.1257`, `Bleu_4=0.0792`, `ROUGE_L=0.1080`, `Prec=0.2311`, `Rec=0.2752`; và `SODA`: `SODA_Bleu_4_f1=0.1092`, `SODA_ROUGE_L_f1=0.1764`.)*

* **Điểm sáng định tính:**
  * Lỗi `"second half"` / `"final whistle"` ở Hiệp 1 giảm từ **`85` lần (V1) xuống `0` lần (V2)** nhờ lọc còi đầu H1.
  * `Token-F1 @30s` trên `4,271` cặp khớp GT đạt `0.3721`: nhóm đúng nhãn (`3,550`) đạt **`0.3873`** (vượt V1 `0.3750` và Baidu `0.3573`), nhóm qua Event Gating (`346`) đạt **`0.4011`**, và nhóm fallback `":"` (`3,925`) vẫn giữ mức **`0.3695`**.
* **Hạn chế còn tồn tại ở DVC V2:**
  * Do dùng `D1` (Greedy), **bán-collapse cục bộ** ở một số lớp tăng nhẹ về `Top-1`: `corner` (`56.5%` Top-1, `116` unique), `injury` (`81.4%` Top-1, `7` unique), `Within_Match_Dup = 37.20%`.
  * Vẫn còn `79` lỗi bối cảnh hiệp đấu, trong đó **`70` lần** là câu *"The referee blows his whistle for half-time, bringing to a close the first 45 minutes of the match."* xuất hiện ở **Hiệp 2** (`2 - 45:00+` khi hết giờ) do GPT-2 nhầm tiếng còi mãn cuộc thành còi nghỉ giữa hiệp.

---

## III. ĐÁNH GIÁ GAP-FILL V2 (`4.5s`, `300s` DEDUP) VS. GAP-FILL V1

### 3.1. Bảng Đối Chiếu Định Lượng Trên 98 Trận Test

| Chỉ số | Gap-Fill V1 (`WAIT=2.14s`) | Gap-Fill V2 (`WAIT=4.5s`) | Đánh giá thay đổi |
| :--- | :---: | :---: | :--- |
| **Tổng câu (`Major + Filler`)** | `52,920` (`9,921 + 42,999`) | **`36,613`** (`8,606 + 28,007`) | Giảm `30.8%`, nhịp thở tự nhiên hơn |
| **Khoảng lặng sau điền (`Mean / Med / P95`)** | `3.84s / 2.14s / 11.20s` | **`8.41s / 4.50s / 20.50s`** | Bám sát ngưỡng nghỉ `4.5s` (`>60s = 0.11%`) |
| **Filler `Unique / Total` (`%`)** | `1,038 / 42,999` (`2.41%`) | **`1,074 / 28,007` (`3.83%`)** | Tăng `1.59×` tỷ lệ câu độc nhất |
| **Filler `Vocab` / `Distinct-2`** | `1,032` / `0.0043` | **`1,190` / `0.0084`** | **`Distinct-2` tăng gấp đôi (`1.95×`)** |
| **Filler `Top-1 / Top-5 / Top-20`** | `4.98% / 19.44% / 46.93%` | **`4.61% / 17.82% / 42.07%`** | Giảm tập trung mẫu lặp |
| **Lặp liền kề ở Filler (`Fil→Fil / Maj↔Fil`)** | `199` | **`0`** *(toàn bộ `314` lặp liền kề là `Maj→Maj`)* | Sạch tuyệt đối ở nhánh Filler |
| **Vòng lặp Ping-Pong `A → B → A`** | `445` | **`155`** | Giảm **`-65.2%`** |
| **Lặp trong cửa sổ `300s`** | `12,854 / 42,999` (`29.89%`) | **`2,468 / 28,007` (`8.81%`)** | Giảm mạnh nhưng **vẫn còn lọt `8.81%`** |
| **Lỗi cú pháp cụt (`"for ."`)** | `12` | **`1`** | Giảm `91.7%` |
| **Rò rỉ `foul` / `corner` / `whistle_half`** | `20.06% / 4.46% / 10.85%` | **`11.14% / 3.15% / 7.74%`** | Giảm rõ rệt ảo giác phạm lỗi & phạt góc |
| **Rò rỉ `injury` / `goal_score`** | `6.33% / 0.43%` | `9.92% / 0.76%` | `injury` tăng (Top-1/2 là `injury scare`); `goal` có ~`103` câu tỉ số `1:0/0:1` |

### 3.2. Kiểm chứng Case Study & Chẩn đoán 2 Lỗ Hổng Kỹ Thuật của Gap-Fill V2
1. **Cải thiện thực tế trên *Man City 3-0 Chelsea* (`H2 00:00–05:00`):** Giảm từ `29` câu (`V1`) xuống `23` câu (`4` Major + `19` Filler); câu mở hiệp `2 - 00:01` đúng chuẩn *"The referee blows his whistle to signal the start of the second half."* và `2 - 04:24` bắt trúng pha việt vị từ chối bàn thắng của GT (`2 - 04:33`).
2. **Nguyên nhân `2,468` ca lặp trong `300s`:** Trong [`build_v2_full_dvc_notebook.py#L2415`](../../../02_e2e_spot_dvc/scripts/05_v2_clean_dvc/build_v2_full_dvc_notebook.py#L2415), `refs` lọc `(t_c - CFG.DEDUP_WIN_SEC) <= ts <= t_c`. Vì kiến trúc **Wave-Batched** chạy song song nhiều khe trống cùng một hiệp, các khe đứng trước (chạy tiếp ở Wave 2, 3...) không nhìn thấy các câu Filler mà khe đứng sau đã đặt tại `ts > t_c` ở Wave 1. Chỉ cần đổi điều kiện thành `abs(t_c - ts) <= CFG.DEDUP_WIN_SEC` sẽ triệt tiêu 100% lỗi này.
3. **Nguyên nhân `103` ca rò rỉ bàn thắng & `2,778` ca `injury scare` trong Filler:**
   * Khi khoảng trống nằm sát bàn thắng thật (như *Man Utd 1-1 Arsenal* tại `1 - 30:04`, ngay sau bàn thắng `1 - 29:51`), cửa sổ `30s` vẫn bao trùm khoảnh khắc ghi bàn nên `"[open-play]:"` sinh tiếp *"beats the goalkeeper... 1:0"*.
   * `passes_filler_filter` chưa chặn từ khóa `goal / score / 1:0 / 0:1 / injury scare`, đồng thời `num_beams=2` kết hợp cửa sổ `300s` khi chặn các câu `foul` quen thuộc đã đẩy beam thứ 2 về 2 câu mẫu `injury scare` (`1,291 + 1,219 = 2,510` lần).

---

## IV. ĐÁNH GIÁ ĐỘ TRỄ (LATENCY) & KHẢ NĂNG REAL-TIME

| Benchmark | Phần cứng | `T_BranchA` | `T_Major` / caption | `T_GapFill` / step | `T_Total` / trận | **Real-Time Factor (`RTF`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`50ep` D1 (`96` trận DVC)** | `2× Tesla T4` | `60.87 ms` | `58.97 ms` | — | `6,011.9 ms` (`6.01s`) | — |
| **`50ep` D2 (`96` trận DVC)** | `2× Tesla T4` | `60.87 ms` | `99.23 ms` | — | `10,053.5 ms` (`10.05s`) | — |
| **`V2` D1 (`96` trận DVC)** | **`2× Tesla T4`** | **`56.16 ms`** | **`41.67 ms`** | — | **`3,705.1 ms` (`3.71s`)** | — |
| **`V2` Full Streaming (`Man Utd 1-1 Arsenal`, `5,743.2s`)** | **`1× Tesla T4` (`cuda:0`)** | **`0.047 s`** | **`371.01 ms`** (`n=80`) | **`423.14 ms`** (`n=419`) | **`207.033 s`** (`3.45 phút`) | **`0.0360`** (**`27.8×` real-time**) |

* **Kết luận tốc độ:** Toàn bộ hệ thống V2 chạy **End-to-End Streaming** (từ raw `736d` features qua Nhánh A $\to$ 80 sự kiện chính $\to$ 419 bước Gap-Fill V2 kèm MiniLM dedup) trên **duy nhất 1 card Tesla T4** chỉ mất `3.45 phút` cho cả trận đấu `95.7 phút` (`RTF = 0.0360`), độ trễ trung vị mỗi câu chỉ `356 ms` (Major) và `405 ms` (Gap-Fill) — hoàn toàn đáp ứng triển khai bình luận bóng đá thời gian thực.

---

## 6. Kiểm toán toàn trận chỉ với `[EVENT]` (không Gap-Fill) — `Man Utd 1 - 1 Arsenal`

Để tách riêng năng lực thực sự của mô hình khỏi nhiễu của Gap-Fill, toàn bộ 1 trận đấu Test (`england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`) được đối chiếu trực tiếp giữa **V2 Major (`A_V2__B_V2__C2_gated__D1`)** và **Ground Truth (`Labels-caption.json`)**:

* **Số lượng câu:** GT = `100` (`H1 = 38`, `H2 = 62`) | V2 Major = `80` (`H1 = 33`, `H2 = 47`) | DeLTA Lab Baidu gốc = `10`.
* **Khớp thời gian `@30s` (`±15s`):** `TP = 48`, `FP = 32`, `FN = 52` $\implies$ `Prec = 0.600`, `Rec = 0.480`, `F1 = 0.533`.
* **Khớp thời gian chặt `@5s` (`±2.5s`):** `TP = 4` $\implies$ `Prec = 0.050`, `Rec = 0.040`.
* **Độ lệch thời gian (`dt = pred - gt`):** `mean = -3.53s` | `abs mean = 7.91s` | `abs median = 8.44s` (V2 thường bắn **sớm hơn** GT `3.5–8.5s`, tức đúng lúc pha bóng diễn ra trước khi BLV Flashscore gõ xong).
* **Đúng nhãn trên TP (`@30s`):** `42 / 48` (**`87.5%`**).
* **Chất lượng ngữ nghĩa trên TP:** `Mean Token-F1 = 0.337` (`18 / 48` câu đạt `Token-F1 >= 0.35`).

### Điểm làm tốt (TP tiêu biểu)
* `1 - 29:51` (`dt = +0.4s`, `TokF1 = 0.48`): Bắt trúng bàn thắng `1:0` (`[soccer-ball] Goal! [PLAYER] ([TEAM]) fires the rebound inside the right post... The score is 1:0.`).
* `2 - 00:01` (`dt = -0.0s`, `TokF1 = 0.46`): Khai cuộc H2 (`[whistle] The game restarts for the second half.`).
* Các pha bóng nổi bật khác: sút xa cứu thua (`2 - 08:34`, `dt = -13.9s`, `TokF1 = 0.45`), tắc bóng phạm lỗi (`1 - 35:35`, `dt = -8.4s`, `TokF1 = 0.67`), việt vị (`2 - 29:55`, `dt = -14.8s`, `TokF1 = 0.59`), sút sạt cột (`2 - 38:49`, `dt = -7.6s`, `TokF1 = 0.54`), thay người (`2 - 15:49`), thẻ vàng (`2 - 50:08`).

### 3 nguyên nhân gốc gây cảm giác "lệch" khi xem thực tế
1. **32 False Positives (`40%`):** 10 phút đầu H1 GT không có sự kiện nhưng V2 bắn `5` câu (`03:50`, `05:42`, `08:48`, `09:28`, `09:47`); hoặc bắn trùng quanh cùng 1 tình huống lớn (`1 - 29:35` và `1 - 30:28` kẹp hai bên bàn thắng `29:51`; `2 - 50:42` lặp sau còi `50:24`).
2. **52 False Negatives (`52%`):** Cửa sổ `W_nms = 30s` nuốt các cụm sự kiện dồn dập (ví dụ H2 `26:50–28:58` có `1` `injury` + `4` `substitution` liên tiếp đều bị bỏ sót), và sót còi hết H1 (`1 - 46:24`).
3. **Thiếu trí nhớ trận đấu & nhầm chi tiết dừng bóng:** Bóng chạm tay (`1 - 11:32`) $\to$ việt vị; đá phạt bị thủ môn đẩy (`1 - 14:48`) $\to$ trúng hàng rào; phản lưới nhà `1:1` (`2 - 36:58`) $\to$ đọc tỷ số `1:0`; còi mãn cuộc (`2 - 50:30`) $\to$ đọc thành hết H1; hoặc khi `substitution` rơi vào fallback `:` (`2 - 44:48`) $\to$ sinh câu bịa chấn thương.
