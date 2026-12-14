# 📝 NHẬN XÉT & PHÂN TÍCH CHUYÊN SÂU: FULL DVC E2E-SPOT V1 (`final_full_50ep`)

> **Phạm vi đánh giá:** Toàn bộ kết quả huấn luyện và đánh giá End-to-End 50 epochs từ GitHub Release [`final-full-50ep`](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models/releases/tag/final-full-50ep) (lưu tại [`e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep)), đối chiếu với:
> * **Thử nghiệm tuyển chọn (`step1` / `step2` / `step3`)** trong cùng repo.
> * **Mốc đối chứng `B0_full`** tại [`step0_b0_full/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/step0_b0_full).
> * **DeLTA Lab Gốc (Baidu 8576d)** tại [`deltalab/result2/deltalab_gpt2/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/deltalab_gpt2).

---

## I. TỔNG HỢP CHỈ SỐ ĐÁNH GIÁ (98 TRẬN TEST)

### 1. Nhánh A — Action Spotting

| Mô hình / Phiên bản | Tổng Spots | Spots / trận | Số nhãn phủ | `a_mAP` | `a_mAP@30` | `a_mAP_tight` | `F1@30s` | `F1@5s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Gốc (Baidu, `th=0.70`)** | `1,701` | `17.36` | `3` | — | `0.1591` | — | — | — |
| **`B0_full` (DeLTA port E2E, `th=0.55`)** | `11,050` | `112.76` | `9` | `0.1648` | `0.1701` | `0.0162` | `0.5177` | `0.1285` |
| **`1A1_A3k9` (`step1`, `act th=0.20`)** | `~9,351` | `95.42` | — | **`0.2011`** | **`0.2145`** | **`0.0317`** | **`0.5320`** | **`0.1637`** |
| **`Final_A` (50ep, `fg_act th=0.30`)** | `9,921` | `101.23` | **`12`** | `0.1791` | `0.1926` | `0.0189` | `0.5283` | `0.1556` |

### 2. Nhánh B (Oracle GT) & End-to-End DVC

| Hệ thống | Mode | `n_caps` | `Oracle CIDEr` (GT) | `CIDEr@30` | `METEOR@30` | `Bleu_4@30` | `ROUGE_L@30` | `SODA_c` | `Distinct-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Gốc (Baidu)** | C1, `top_k=1` | `1,701` | `0.2970` | `0.3775` | **`0.2566`** | **`0.2506`** | **`0.3802`** | `null` | `0.0236` |
| **`B0_full` (E2E Baseline)** | C1, `top_k=1` | `11,050` | `0.3122` | `0.3074` | `0.2335` | `0.2489` | `0.3281` | `0.1047` | `0.0050` |
| **`A_top1 × B_top1` (`step3`)** | C1, Beam `k=3` | `9,351` | `0.3642` | **`0.3818`** | `0.2384` | `0.2334` | `0.3274` | — | `0.0157` |
| **`B_top1_C2` (`step3`, Oracle GT)** | C2, `top_k=1` | — | **`0.5110`** | — | — | — | — | — | `0.0174` |
| **`Final_A × branch_b_c2 × D1`** | C2, Greedy | `9,921` | `0.4551` | `0.3340` | `0.2352` | `0.2368` | `0.3263` | **`0.1120`** | `0.0145` |
| **`Final_A × branch_b_c2 × D2`** | C2, Beam `k=3` | `9,921` | `0.4551` | `0.3485` | `0.2344` | `0.2317` | `0.3188` | `0.1115` | **`0.0163`** |

*(Lưu ý: `branch_b_c1` ở bản `50ep` mới dừng ở Epoch 1 nên `final_dvc_summary.json` ghi `null`.)*

---

## II. PHÂN TÍCH CHI TIẾT NGUYÊN NHÂN SPOTTING & CAPTIONING BỊ THẤP

### 1. Vấn đề nghiêm trọng về Learning Rate & Scheduler (`ReduceLROnPlateau` vs `CosineAnnealingLR`)

Đây là một trong những nguyên nhân kỹ thuật trực tiếp làm cả 3 chặng huấn luyện của `final_full_50ep` (`NB11`) cho kết quả thấp hơn các thử nghiệm `step1`/`step3` (`NB09`/`NB10`):

1. **Nhánh A (`Final_A` — [`branch_a/history.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep/branch_a/history.json)):**
   * Ở `step1` (`1A1_A3k9`), lịch trình **Warmup + `CosineAnnealingLR`** giảm LR mượt liên tục ngay từ đầu, giúp mô hình đạt đỉnh sớm ở Epoch 7 (`Val a_mAP = 0.2314`, `Test a_mAP = 0.2011`).
   * Ở `50ep`, chuyển sang **`ReduceLROnPlateau(mode="max", factor=0.5, patience=4)`** với `SPOT_LR = 3e-4`. Do `Val a_mAP` dao động lên xuống nhẹ ở các epoch đầu (`0.2019` ở Ep 6, `0.2047` ở Ep 9, `0.2131` ở Ep 13), bộ đếm `bad_epochs` liên tục bị reset. Hệ quả là **`lr` bị giữ phẳng ở `3e-4` suốt 16 epochs liên tiếp (Ep 2 → Ep 17)**, đẩy `train_loss` tụt sâu về `0.3828` trước khi LR kịp giảm lần đầu ở Ep 18 (`1.5e-4`), dẫn tới overfit và đỉnh `Val a_mAP` chỉ đạt `0.2131`.
2. **Nhánh B Stage 1 (`P3` — [`branch_b_stage1/history.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep/branch_b_stage1/history.json)):**
   * `ReduceLROnPlateau(patience=3)` giữ cứng **`lr = 1e-4` suốt 8 epochs đầu** trong khi `Val Stage1 Loss` đã đạt đáy `2.6138` ngay tại **Epoch 5**. Đến **Epoch 9**, LR mới giảm xuống `5e-5` thì mô hình đã overfit nặng (`train_loss` giảm từ `2.236` xuống `1.736`, còn `val_loss` vọt từ `2.614` lên `2.724` và `2.839` ở Ep 11).
3. **Nhánh B Stage 2 (`branch_b_c2` — [`branch_b_c2/history.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/final_full_50ep/branch_b_c2/history.json)):**
   * Ở `step3` (`B_top1_C2`, đạt **`Test Oracle CIDEr = 0.5110`**), `lr_vis = 5e-5` và **`lr_gpt = 5e-5`** chạy **Warmup 5% steps + `CosineAnnealingLR` từng step** trên `15` epochs: `val_loss` giảm nhanh ngay từ Epoch 1 (`0.9175`) và chạm đáy `0.3316` ở Epoch 11.
   * Ở `50ep`, vừa hạ **`lr_gpt` xuống một nửa (`2.5e-5`)**, vừa đổi sang **`ReduceLROnPlateau(patience=4)`**:
     * GPT-2 thích nghi chậm hơn ở giai đoạn đầu (`Ep 1 val_loss = 1.1057` vs `0.9175`).
     * Do `val_loss` vẫn giảm chậm đều tới Ep 13 (`0.3324`), **`lr_vis = 5e-5` và `lr_gpt = 2.5e-5` đứng yên suốt 17 epochs đầu (Ep 1 → Ep 17)** không hề được giảm mịn ở vùng hội tụ. Đến **Ep 18** LR mới hạ (`2.5e-5 / 1.25e-5`) thì `val_loss` đã bật tăng từ `0.3324` lên `0.3615` (và `0.4492` ở Ep 23).

---

### 2. Các nguyên nhân khác khiến Spotting (`Final_A`) bị thấp

1. **Lỗi chọn cấu hình NMS trên Valid (`compute_amap=False`, chỉ tối ưu `F1_30s`):**
   * Trong [`build_final_full_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_final_full_notebook.py#L1526-L1532), lưới NMS trên Valid không tính `a_mAP` mà chọn theo `F1_30s`, nên đã chọn **`fg_actionness (th=0.30)`** (`Val F1@30s = 0.5375`) thay vì `actionness (th=0.25)` (`0.5300`).
   * Vì `fg_actionness` gán `confidence = 1 - P(BG)` rồi mới gán nhãn `argmax`, thứ hạng xác suất theo từng lớp bị nhiễu, làm **`Val a_mAP` tụt từ `0.2131` xuống `0.1950`** và **`Test a_mAP` tụt xuống `0.1791`** (`a_mAP_tight = 0.0189`).
2. **Chồng lấn cửa sổ `W=30s`:** Greedy NMS chỉ triệt tiêu $\pm 15\text{s}$, nên **44.31%** cặp spot liên tiếp cùng hiệp vẫn cách nhau `< 30s` (nhỏ nhất `14.88s`), làm tăng False Positives (`Prec@30s = 46.55%`).
3. **Bản chất dữ liệu & kiến trúc đóng băng:** Nhãn `Labels-caption.json` gắn theo thời điểm bình luận viên nói (trễ tự nhiên so với động tác, lượng tử hóa theo giây `MM:SS`), mất cân bằng lớp cực đoan (`62.69%` nhãn `""`, nền `48:1`), và `A3_k9` không fine-tune ngược lại backbone `E2E-Spot`.

---

### 3. Các nguyên nhân khác khiến Captioning & End-to-End DVC bị thấp

1. **Early Stopping chọn theo `Val Loss` thay vì `Oracle Composite`:**
   * `branch_b_c2` dừng và chọn Epoch 13 theo `Val Loss` (`0.3324`), không kiểm chứng chỉ số sinh câu (`CIDEr / METEOR / Distinct-2`) cuối mỗi epoch như `step3`, làm `Test Oracle CIDEr` tụt từ **`0.5110` xuống `0.4551`**.
2. **Lan truyền lỗi (Error Propagation) từ `Final_A` vào Event Prompt `C2`:**
   * Trên GT chuẩn, `branch_b_c2` đạt `CIDEr = 0.4551`, nhưng khi nhận spot và nhãn dự đoán từ `Final_A` (`Prec@30s = 46.55%`, tức hơn nửa spot bị lệch hoặc sai nhãn), `CIDEr@30` rớt mạnh `-0.1066` xuống **`0.3485`** (thấp hơn cả bản không dùng prompt nhãn `A_top1 × B_top1 C1+D2` ở `step3` đạt `0.3818`).
3. **Khác biệt mật độ spot với DeLTA Lab Baidu & giới hạn pretrain của E2E-Spot:**
   * DeLTA Lab gốc (`CIDEr@30 = 0.3775`, `METEOR@30 = 0.2566`) lọc ngưỡng `0.70` chỉ giữ **1,701 spots (`17.36/trận`)** siêu chắc chắn nhưng bỏ sót ~80% câu bình luận; còn `Final_A` phủ **9,921 spots (`101.23/trận`, `Recall@30 = 79.50%`)**.
   * `E2E-Spot` chỉ pretrain ImageNet-1K (`CKA = 0.3510` với Baidu) thay vì kho ngữ nghĩa video lớn (K400/IG-65M/OmniSource) như Baidu.
4. **Thiếu ngữ cảnh hiệp đấu & chồng lấn 30s:** Nhánh B không nhận biết `half=1/2` (gây lỗi sinh `"start of the second half"` ở Hiệp 1 `1 - 00:01`), và `44.31%` spot cách nhau `< 30s` khiến 2 spot kề nhau cắt trùng vùng video và sinh lặp câu.

---

## III. PHÂN TÍCH MODE COLLAPSE SO VỚI `B0_full` VÀ DELTALAB GỐC

| Chỉ số Đa dạng (98 trận Test) | DeLTA Lab Gốc (`1,701` câu) | `B0_full` (`11,050` câu) | `Final_A × branch_b_c2 × D2` (`9,921` câu) |
| :--- | :---: | :---: | :---: |
| **Unique Captions / Total** | `114 / 1,701` (`6.70%`) | `124 / 11,050` (`1.12%`) | **`653 / 9,921` (`6.58%`)** |
| **Vocab Size (từ vựng)** | `394` | `449` | **`1,055`** *(gấp 2.68× Baidu)* |
| **Global `Distinct-2`** | `0.0236` | `0.0050` | **`0.0163`** *(gấp 3.27× `B0_full`)* |
| **Per-match `Distinct-2` (TB)** | `0.4938` *(17.4 câu/trận)* | `0.1928` *(112.8 câu/trận)* | **`0.4015`** *(101.2 câu/trận)* |
| **Top-1 / Top-5 / Top-20 câu (%)** | `14.46%` / `48.21%` / **`81.54%`** | `9.72%` / `41.64%` / **`78.15%`** | **`5.83%` / `17.57%` / `39.10%`** |
| **Lặp y hệt 2 câu liền kề** | `7.05%` | `16.96%` | **`5.21%`** |

* **Kết luận về Mode Collapse:** Bản `Final_A × branch_b_c2 × D2` **đã giải quyết triệt để Mode Collapse toàn cục** của `B0_full` và vượt trội DeLTA Lab gốc về độ giàu từ vựng (`1,055` từ vs `394` từ, giảm độ tập trung Top-20 câu từ `81.54%` xuống `39.10%`, lớp bóng sống `""` đạt `475` câu độc nhất với Top-1 chỉ `5.0%`). Tuy nhiên vẫn còn **bán-collapse cục bộ** trên các lớp ít biến thể (`substitution` 62.0%, `y-card` 60.4%, `injury` 58.3%, `whistle` 47.6% rơi vào câu Top-1).

---

## IV. ĐỀ XUẤT KHẮC PHỤC CHO V2
1. **Khôi phục `CosineAnnealingLR` (hoặc Cosine + Warmup theo step) + `lr_gpt = 5e-5`**, tránh dùng `ReduceLROnPlateau` giữ phẳng LR trong 8–17 epochs đầu rồi giảm quá muộn khi đã overfit.
2. **Sửa tiêu chí chọn NMS trên Valid:** Bắt buộc bật `compute_amap=True` (ít nhất cho Top ứng viên theo `F1_30s`) và ưu tiên `actionness` khi chọn ngưỡng để không đánh đổi `a_mAP` (`0.2131 -> 0.1791`).
3. **Chọn checkpoint Stage 2 theo `Oracle Composite`** (tại 5–8 mốc epoch cuối) thay vì chỉ nhìn `Val Loss`.
4. **Bổ sung ngữ cảnh `half` vào prompt `whistle`** (hoặc lọc hậu xử lý half-aware) và kiểm tra `W_nms` / dedup để giảm 5.21% lặp câu liền kề.
5. **Hoàn tất chạy `branch_b_c1` (không phụ thuộc nhãn Nhánh A)** để đối chiếu sòng phẳng `C1` vs `C2` trên End-to-End DVC khi Nhánh A còn sai số nhãn.

---

## V. ĐỐI CHIẾU TRỰC TIẾP VỚI GROUND TRUTH (`Labels-caption.json`) & ĐÁNH GIÁ `C2` VS `C1`

### 1. Làm rõ câu hỏi: `Event Prompt (C2 + dropout 0.2)` có thực sự tốt hơn Prompt rỗng (`C1`) không?
* **Trên bài chấm Oracle GT (mốc thời gian & nhãn thật 100%): CÓ, `C2` vượt trội hoàn toàn `C1`.**
  * Trong `step2`/`step3`: `B_top1` dùng `C1` (`":"`) đạt `Test Oracle CIDEr = 0.3642` (`METEOR = 0.2405`), trong khi `B_top1_C2` (`C2` + `prompt_dropout = 0.2`) vọt lên **`0.5110`** (`+0.1468` CIDEr, `METEOR = 0.2607`). Ngay cả ở bản `50ep` (chọn theo `Val Loss`), `branch_b_c2` vẫn đạt `Test Oracle CIDEr = 0.4551` (`METEOR = 0.2552`), cao hơn hẳn `C1`.
* **Nhưng trên End-to-End DVC thật: `step3` chưa từng chạy `B_top1_C2` End-to-End.**
  * Ở [`step3_cross_dvc_3x3/combinations/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/SoccerNet-DeLTA-E2ESpot-Models/step3_cross_dvc_3x3/combinations), 3 tổ hợp đã chạy (`A_top1 × B_top1 × C1 × D1/D2` đạt `CIDEr@30 = 0.3658 / 0.3818`) đều dùng **`C1`**.
  * **`final_full_50ep` là lần đầu tiên `C2` được ghép End-to-End thật với Nhánh A (`Final_A`)** — và thực tế cho thấy `C2` bị nhạy cảm mạnh trước **sai số phân loại nhãn của Nhánh A** (kéo `CIDEr` từ `0.4551` Oracle xuống `0.3485` End-to-End). Đồng thời vì `branch_b_c1` ở bản `50ep` mới dừng ở Epoch 1, hiện vẫn chưa có phép so ngang `C1` vs `C2` trên cùng `Final_A`.

---

### 2. Đối chiếu Khớp Thời Gian & Độ Chính Xác Nhãn trên 98 trận Test (`7,826` câu GT)

| Hệ thống | Số câu | Khớp GT `@30s` (`TP`) | `Prec` / `Rec` / `F1` (`@30s`) | Sai lệch `|Δt|` (Mean / Med) | `Unique` (%) | `Vocab` | `Distinct-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth** | `7,826` | — | — | — | `3,513` (`44.89%`) | `2,637` | `0.0729` |
| **DeLTA Lab Gốc** | `1,701` | `1,447` | `0.8507` / `0.1849` / `0.3038` | `8.42s` / `7.00s` | `114` (`6.70%`) | `394` | `0.0236` |
| **`B0_full`** | `11,050` | `5,648` | `0.5111` / `0.7217` / `0.5984` | `7.96s` / `6.20s` | `124` (`1.12%`) | `449` | `0.0050` |
| **`Final E2E (C2+D2)`** | `9,921` | `5,463` | `0.5507` / `0.6981` / **`0.6157`** | **`7.89s` / `5.80s`** | **`653` (`6.58%`)** | **`1,055`** | **`0.0163`** |

*(Tại ngưỡng chặt `@5s`, `Final E2E` khớp `2,444 / 7,826` sự kiện GT: `Prec = 0.2463`, `Rec = 0.3123`, `F1 = 0.2754`, trung vị `|Δt| = 2.28s`.)*

#### Độ chính xác dự đoán nhãn (`Label Accuracy`) của `Final_A` trên `5,463` cặp khớp GT `@30s`:
* Tổng hợp: Đúng nhãn **`4,200 / 5,463` (`76.88%`)** ở `@30s`, và **`1,986 / 2,444` (`81.26%`)** ở `@5s`.

| Nhãn GT (`Labels-caption.json`) | Tổng GT | Khớp `@30s` (`Recall`) | Đúng nhãn (`ExactLbl`) | Lỗi nhầm nhãn phổ biến nhất |
| :--- | :---: | :---: | :---: | :--- |
| **`""` (`open-play`)** | `4,874` | `3,357` (`68.9%`) | **`83.7%`** (`2,809`) | Nhầm sang `corner` (`295`), `substitution` (`82`) |
| **`corner`** | `946` | `741` (`78.3%`) | `66.0%` (`489`) | Rớt về `open-play` (`213`) |
| **`substitution`** | `566` | `462` (`81.6%`) | **`78.6%`** (`363`) | Rớt về `open-play` (`56`), `whistle` (`18`) |
| **`y-card`** | `410` | `349` (`85.1%`) | `67.3%` (`235`) | Rớt về `open-play` (`80`) |
| **`whistle`** | `294` | `108` (`36.7%`) | **`80.6%`** (`87`) | Rớt về `open-play` (`14`) |
| **`soccer-ball`** | `284` | `248` (`87.3%`) | **`74.6%`** (`185`) | Rớt về `open-play` (`29`), `corner` (`17`) |
| **`injury`** | `108` | `72` (`66.7%`) | `31.9%` (`23`) | Nhầm sang `open-play` (`20`), `substitution` (`15`) |
| **`penalty`** | `38` | `29` (`76.3%`) | `20.7%` (`6`) | Rớt về `open-play` (`16`) |
| **Các lớp hiếm / phi thị giác** (`time` 158, `funfact` 58, `attendance` 48, `yr-card` 13, `soccer-ball-own` 10) | `287` | `79` (`27.5%`) | **`0.0%`** (`0`) | `time` $\to$ `whistle`; `funfact/attendance` $\to$ `open-play`; `yr-card` $\to$ `y-card`; `soccer-ball-own` $\to$ `soccer-ball` |

---

### 3. Quan sát thực tế câu sinh ra vs GT (Trận `Man Utd 1 - 1 Arsenal`)
1. **Đúng thời điểm + đúng nhãn:**
   * `1 - 29:51` (`soccer-ball`, $\Delta t = -6.4\text{s}$): GT mô tả bàn thắng mở tỉ số `1:0`; Pred sinh *"It's in the back of the net! [PLAYER] sprays a pass out to [PLAYER] ([TEAM]), and he has an easy job to slot the ball into an empty net. The score is 1:0."*
   * `1 - 14:48` (`open-play`, $\Delta t = -13.0\text{s}$): GT mô tả sút phạt bị thủ môn cản phá; Pred sinh *"[PLAYER] ([TEAM]) stands over the free kick and opts to take it himself, sending it towards the left post only for [PLAYER] to dive and make a save."*
2. **Đoán sai nhãn $\implies$ `C2` mồi nhầm câu:**
   * `2 - 00:01` ($\Delta t = +0.4\text{s}$): GT là `whistle` (*"The second half has just started."*), nhưng `Final_A` đoán nhầm `substitution` $\implies$ GPT-2 sinh *"[COACH] has decided to make a substitution during the half-time break..."*.
   * `2 - 27:56` ($\Delta t = +1.6\text{s}$): GT là `substitution`, `Final_A` đoán nhầm `open-play` $\implies$ GPT-2 sinh pha tạt bóng bị phá.
3. **Nhầm chi tiết trong cùng lớp `open-play` (`""`):** Vì `""` chiếm `62.28%` GT và gom chung mọi pha bóng sống, đôi lúc mô hình vẫn nhầm giữa các hành động gần nhau (`1 - 11:32` GT là *handball* $\to$ Pred sinh *offside*; `2 - 22:48` GT là *slide tackle foul* $\to$ Pred sinh *offside*).

