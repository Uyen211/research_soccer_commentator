# Kế hoạch Giải pháp V2 (Phương án B): Train 1 Mô Hình Full DVC E2E Sạch (`B_top1_C2`) + Sửa 4 Lỗi Cốt Lõi + Gap-Fill V2 & Đo Độ Trễ

> **Nguyên tắc thiết kế V2 (Phương án B — An toàn, kiểm chứng sạch):** Kế thừa nguyên vẹn kiến trúc đã chứng minh đạt **`Oracle Test CIDEr = 0.5110`** ở [`RESEARCH_ROADMAP.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/00_docs/00_onboarding/RESEARCH_ROADMAP.md) (`step1–step3`) và [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/00_docs/04_architecture_and_eval/03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md), **chưa gắn latent TBPTT memory** (vì đối chiếu các paper `MART / MA-LMM / StreamSoccer` cho thấy nén `16` Q-Former tokens của `E2E-Spot 736d` qua `mean()` xuống `4` vector dễ phá vỡ biểu diễn `Q-Former` khi chỉ train 1 lần). Thay vào đó, **chỉ huấn luyện duy nhất 1 bộ mô hình V2 thống nhất** (1 Nhánh A + 1 Stage 1 + 1 Stage 2 `B_top1_C2`) dùng chung cho cả **Event Captioning** lẫn **Gap-Fill V2**, tập trung sửa triệt để 4 lỗi gốc đã xác minh ở bản `50ep`, chạy song song toàn phần trên **`2× Tesla T4`**, có auto-resume đầy đủ qua **GitHub Repo + Release**.
>
> **Tài liệu liên kết:**
> - Kiểm toán 98 trận Test (`50ep` + `Gap-Fill V1`): [KIEM_TOAN_HAN_CHE_FULL_DVC_VA_GAP_FILL_V1.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/00_docs/04_architecture_and_eval/03_final_reports_and_reviews/KIEM_TOAN_HAN_CHE_FULL_DVC_VA_GAP_FILL_V1.md)
> - Nhận xét lỗi `50ep`: [NHAN_XET_FULL_DVC_E2E_V1.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/00_docs/04_architecture_and_eval/03_final_reports_and_reviews/NHAN_XET_FULL_DVC_E2E_V1.md)
> - Kế hoạch code Kaggle Cell-by-Cell V2: [KE_HOACH_NOTEBOOK_FULL_DVC_V2_MEMORY_GAPFILL_DEMO_KAGGLE.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/00_docs/04_architecture_and_eval/02_code_plans_kaggle/KE_HOACH_NOTEBOOK_FULL_DVC_V2_MEMORY_GAPFILL_DEMO_KAGGLE.md)

---

## Phần I. Nhìn Lại Gốc Rễ: Thành Quả `step1–step3` vs. 4 Nguyên Nhân Sụt Giảm Ở `50ep` & `Gap-Fill V1`

### 1. Bảng đối chiếu giữa DeLTA Lab Baidu gốc, `step1–step3`, và `Full 50ep`

| Thành phần | DeLTA Lab Baidu gốc (`train.py` / `main.py`) | Kết quả tốt `step1–step3` (`NB09–NB10`) | Bản `Full 50ep` (`NB11`) | Chốt phương án cho 1 Mô hình V2 (Phương án B) |
|---|---|---|---|---|
| **Scheduler & LR** | `AdamW` + **`CosineAnnealingLR`** (Spotting `5e-5`, Captioning `T_max=max_epochs`) | Warmup + **`CosineAnnealingLR`** (`A`: `3e-4`, `B Stage 2`: `lr_vis=5e-5, lr_gpt=5e-5`) | Đổi sang **`ReduceLROnPlateau`** (giữ phẳng LR 8–17 epochs) + hạ `lr_gpt=2.5e-5` | Dùng **1 scheduler `LambdaLR` (Warmup + Cosine `T_max` ngắn đúng nhịp `A=22, S1=15, S2=20`, kẹp sàn `min_ratio=0.05`)**, khôi phục `lr_gpt=5e-5`, `max_epochs` dày + Early Stopping |
| **Chọn checkpoint** | Lưu strictly khi `val_loss < best_loss` | Nhánh A theo `Val a_mAP`; Nhánh B theo **`val_loss`** (đạt Oracle `0.5110`) | Nhánh A theo `Val a_mAP`; Nhánh B theo `val_loss` (`0.4551` dù ngang loss `0.3324`) | Nhánh A theo `Val a_mAP`; Nhánh B từ Ep 6 chấm nhanh `Val Oracle Greedy (D1)` trên 92 trận Valid, chọn best theo **`Val CIDEr` (cổng `Distinct_2 >= 0.015`)** |
| **Chế độ NMS** | `train.py`: lấy `argmax` lớp `1..K` gộp thành **1 cột actionness** (`W=30s, th=0.70`) | **`actionness`** (`W=30s, th=0.20`), `Test a_mAP = 0.2011`, `a_mAP_tight = 0.0317` | Lưới Valid tắt `compute_amap`, chọn **`fg_actionness = 1-p_bg (th=0.30)`** → `a_mAP_tight = 0.0189` | Bỏ `fg_actionness`, dùng **`actionness`** + bật **`compute_amap=True`**; chọn `(W*, th*)` theo **`0.7 * a_mAP + 0.3 * F1@30s`** trong vùng `60 <= SPG <= 100` |
| **Truyền nhãn vào Prompt** | `C1` (`":"`) | `C2` (`"[<label>]:"` + `prompt_dropout=0.2`) đạt **`Oracle = 0.5110`** | Ép cứng mọi nhãn `Final_A` (dù sai) vào `C2` → tụt còn `0.3485` E2E | Train **`C2` (`prompt_dropout=0.35`)** để rèn cả fallback `":"`; so trực tiếp **`{C1_always, C2_raw, C2_gated}` trên 92 trận Valid** trước khi chấm Test |
| **Giải mã & Chống lặp** | `top_k=1` (Greedy), không có bộ nhớ | `D1 (Greedy)` / `D2 (beam=3)`, không có bộ nhớ | `D2 (beam=3)`, thiếu lọc lặp nội trận → `Within-Match Dup = 33.93%` (`66.52%` ở Gap-Fill) | Giữ nguyên `16` Q-Former tokens (không nén thêm), giải mã gọn `D1 (Greedy)` và `D2 (beam=2 + no_repeat_ngram=3)` + khử lặp cửa sổ `300s` ở Gap-Fill V2 |

### 2. Dữ liệu thực tế `SoccerNet-Caption` (471 trận GT / 98 trận Test) giải thích các lỗi vừa qua
1. **10 phút đầu Hiệp 1 gần như trống:** Trong 471 trận GT, **470/471 trận** có nhãn đầu tiên sau phút `10:00`; trên 98 trận Test đoạn `1 - 00:00..10:00` chỉ có **1 nhãn GT** và **0/471 trận** có `whistle` giao bóng ở `1 - 00:00..00:15`. `Final_A` sinh tới **906 spots** ở đoạn này (**20.21%** tổng FP), gồm **85 còi `whistle` giao bóng H1** khiến GPT-2 viết **80 câu `"start of the second half"` ngay đầu Hiệp 1**.
2. **Độ tin cậy từng lớp của `Final_A` không đồng đều:** `Exact Precision@30s` của `soccer-ball` chỉ đạt `41.3%` (`257` bàn thắng giả → `116` lần hô nhầm `"Goal!"`), `whistle 25.9%`, `injury 21.3%`, `penalty 21.4%`. Khi `Final_A` đúng nhãn (`5,463` TP), `Token-F1 = 0.3750` (vượt Baidu `0.3573`), nhưng khi sai nhãn (`1,472` mẫu), `Token-F1` rớt `-33.2%` xuống `0.2506`. *(Lưu ý: theo chuẩn `getMetaDataTask("caption", "SoccerNet", 2)` dùng chung với DeLTA Lab gốc, bộ từ điển spotting có **13 lớp** gồm `11` lớp sự kiện + `""` [idx `11`] + placeholder `'comments'` [idx `12`]; `3` nhãn phi thị giác trong `15` nhãn JSON thô là `time`, `funfact`, `attendance` bị lọc bỏ giống `dataset.py` gốc).*
3. **Lỗi kỹ thuật của `Gap-Fill V1`:** `WAIT_SEC = 2.14s` quá gấp (`42,999` fillers/98 trận), `recent_before[-2:]` chỉ so 2 câu trước tạo **437 chuỗi đảo A → B → A**, thiếu `no_repeat_ngram_size=3` sinh **12 câu cụt `"for ."`**, đẩy trùng lặp nội trận lên **`66.52%`**.

---

## Phần II. Thiết Kế Chi Tiết Hệ Thống 1 Mô Hình V2 (Phương án B)

### 1. Nhánh A (`A3_k9 V2`) — Train 1 Bản Chuẩn, Sửa NMS & Event Gating

#### 1.1. Kiến trúc, Loss & Scheduler chống lỗi Auto-Resume
* Giữ nguyên cấu hình đã chứng minh tối ưu ở `step1` (`1A1_A3k9`): **`LayerNorm(736) → Linear(736→256) + Conv1D(k=9, pad=4) → GELU → Dropout(0.2) → Linear(256→16)`**, nhãn bán kính **`R1` (`±0.48s`)**, hàm mất mát **`WeightedSequenceCELoss(fg_weight = 10.0)`**.
* **Epoch & Scheduler (`LambdaLR` Clamped Warmup+Cosine chuẩn `step1`):**
  - `max_epochs = 45`, `Warmup = 2 epochs`, giảm Cosine mượt theo **`T_max = 22` epochs** về sàn **`min_ratio = 0.05`** (`eta_min = 1.5e-5`) và **kẹp giữ nguyên `0.05`** cho các epoch sau để không bị giật LR hay giữ phẳng quá lâu ở vùng hội tụ Ep 7–13.
  - `Early Stopping patience = 10` theo **`Val a_mAP`** (tính `compute_amap=True` ở cuối mỗi epoch trên `2× T4`).

#### 1.2. Chuẩn hóa NMS & Chặn còi Giao bóng Hiệp 1
* **Bỏ `fg_actionness`**, chỉ dùng **`actionness = max(probs[:, 1:])`** (giống `train.py` gốc của DeLTA Lab).
* Sau khi train xong, quét lưới trên Valid (`92` trận) với **`W_nms ∈ {20, 25, 30}`** × **`thresh ∈ [0.15 .. 0.50]`** (bước `0.05`) và **`compute_amap = True`**. Chọn `(W*, th*)` tối đa hóa **`0.7 * a_mAP + 0.3 * F1@30s`** (ưu tiên `a_mAP` vì `a_mAP` phân biệt đúng 15 lớp thay vì mù nhãn như `F1@30s`) trong vùng mật độ **`60 <= spots_per_game <= 100`**.
* **Chặn còi giao bóng đầu Hiệp 1 tại gốc Nhánh A:** Do `0/471` trận GT có `whistle` lúc giao bóng Hiệp 1, lọc bỏ mọi spot có `half == 1`, `time_sec <= 25.0`, và `label == "whistle"`.

#### 1.3. High-Confidence Event Gating & Thử 3 Chế độ Prompt Trên Valid
* Train **1 mô hình `B_V2_C2`** với **`prompt_dropout = 0.35`** (65% học `"[<label>]:"`, 35% học `":"`) để cả hai đường đều được rèn đủ dày.
* Trên tập Valid (`92` trận), đối chiếu spot dự đoán với GT `@30s`, quét ngưỡng $\tau_c \in [\text{th}^*, 0.70]$ cho **cả 15 lớp** (yêu cầu `support >= 5` trên Valid). Chọn ngưỡng $\tau_c$ đạt **`Exact Precision@30s >= 0.65`** (nếu không đạt thì đặt $\tau_c = 1.0$, rơi về `":"`).
* Trước khi chốt cấu hình chấm Test, đối chứng cả 3 cách mồi prompt (`C1_always ":"`, `C2_raw`, `C2_gated`) ngay trên **92 trận Valid** để chọn đúng chiến lược mạnh nhất mà không rò rỉ Test.

---

### 2. Nhánh B Duy Nhất V2 (`Stage 1 P3` + `Stage 2 GPT-2` `B_top1_C2` Sạch)

#### 2.1. Giữ nguyên kiến trúc `Q-Former (M = 16)` + `VisualAdapterV2` đã đạt `0.5110` Oracle
* Giữ nguyên luồng **`E2E-Spot (63 frames × 736d, T=30s) → VisualAdapterV2 → QFormerVideoPooling (M=16 queries × 768d) → [Z_vis (16 tokens) ; Prompt_Emb ; Caption_Tokens] → GPT-2`**.
* **Lý do chọn Phương án B (chưa gắn thêm latent memory nén qua `mean(Z_t)`):**
  - Thí nghiệm `step2 2B2` của chính dự án đã chứng minh `M = 16` là mức tối thiểu giữ được đa dạng ngôn ngữ (`Val CIDEr 0.3769`), trong khi ép xuống `M = 4` làm `Distinct_2` tụt xuống `0.0129` (`< 0.015`).
  - Đối chiếu các paper (`MART`, `MA-LMM`, `StreamSoccer`, `Streaming DVC`) cho thấy chúng dựa trên backbone VLM/CLIP nhiều spatial patches hoặc nạp cả text token qua Cross-Attention, còn `E2E-Spot 736d` chỉ có `1` vector/frame từ Action Spotting. Giữ sạch `16` tokens giúp bảo toàn `100%` độ khớp đã đạt `0.5110` ở `step3`, loại bỏ hoàn toàn rủi ro `TBPTT` làm nhiễu alignment khi chỉ train 1 mô hình.

#### 2.2. Huấn luyện Song Song `2× Tesla T4` (`BalancedLossDataParallel` + `LambdaLR`)
* **Batching i.i.d. chuẩn trên `2× T4` (`BalancedLossDataParallel`):** Phân tán đều batch sự kiện lên `cuda:0` và `cuda:1` dưới `AMP FP16` (nhanh, ổn định, không bị pad lãng phí theo độ dài hiệp).
* **Lịch trình Stage 1 & Stage 2 (chỉ 1 lần train mỗi chặng, nâng max epochs + Early Stopping):**
  - **Stage 1 (`P3`):** `2× T4 BalancedLossDataParallel`, `max_epochs = 25`, `lr = 1e-4`, `LambdaLR` (Warmup `1` ep + Cosine clamped tới `22` ep về `eta_min = 1e-6`), `patience = 6` theo `val_loss`.
  - **Stage 2 (`B_V2_C2`):** Nạp `stage1_p3/best.pth.tar`, `max_epochs = 30`, khôi phục **`lr_vis = lr_gpt = 5e-5`** (thay vì `2.5e-5` và `ReduceLROnPlateau` của bản `50ep`), `LambdaLR` (Warmup `5%` bước + Cosine clamped tới `25` ep về `min_ratio = 0.02`), `patience = 7` theo `val_loss`, lưu `last.pth.tar` + `opt_resume.pt` mỗi **`2` epochs** và `best.pth.tar` ngay khi `val_loss` đạt đỉnh mới. Mỗi `5` epoch ghi thêm log `Oracle Sanity` trên `300` mẫu Valid cố định để quan sát (không ảnh hưởng Early Stopping).

---

### 3. Dùng Chung 1 Mô Hình Cho Gap-Fill V2, Đo Độ Trễ & Video Demo `.mp4`

1. **Tách bạch Major Events và Gap-Fill V2 (Không làm biến đổi kết quả DVC chính):**
   - **Bước DVC chính (Task 3):** Nhánh B sinh câu bình luận cho các Major Spots từ Nhánh A (`C2_raw` và `C2_gated`). Toàn bộ các câu chính được chốt cứng làm khung xương trận đấu.
   - **Bước Gap-Fill V2 (Task 4):** Khởi tạo bộ đệm khử lặp bằng các câu chính xung quanh rồi chỉ chèn câu bổ sung (`prompt = "[open-play]:"`) vào các khe trống đủ dài, **không sửa hay xóa câu sự kiện chính**.
2. **Gap-Fill V2 (`WAIT_SEC = 4.5s`, `SPEAK_RATE_WPS = 3.0`):**
   - Sinh filler bằng cùng mô hình Nhánh B với prompt `"[open-play]:"`, **`no_repeat_ngram_size=3`**, lọc câu hoàn chỉnh (`>= 5` từ, kết thúc bằng `. ! ?`), và sửa bug `recent_before[-2:]` thành kiểm tra trùng (`2-gram Jaccard < 0.50` & `MiniLM cosine < 0.85`) trên **cửa sổ `300s` (`5 phút`) gần nhất** cộng thêm câu chính kế tiếp.
3. **Đo Độ Trễ (98 trận DVC + 1 Trận Full Streaming `Event + Gap-Fill`):**
   - **Trên 98 trận Test DVC (`2× T4` song song, loại 2 trận warmup đầu):** Đo `T_A` (`io`, `forward`, `nms+gating`), `T_B` (`slice`, `visual`, `gpt_gen`), `T_pack`, `T_DVC_total`, `ms/caption` (`min, max, mean, median, p95`).
   - **Trên 1 trận Full End-to-End Streaming (`cuda:0`, chạy cả Hiệp 1 + Hiệp 2 từ raw features 736d):** Đo riêng toàn bộ chuỗi xử lý thật gồm Nhánh A → Major Event Captioning → Gap-Fill V2 (`300s` dedup), báo cáo `T_BranchA_s`, `T_Major_event_ms`, `T_GapFill_step_ms`, `T_Full_Match_s` và **Real-Time Factor (`RTF = T_Full_Match_s / Match_Duration_s`)**.
4. **Dựng Video Demo `.mp4` từ `.mkv` gốc (`SoccerNet/SoccerNet_raw_HQ`):**
   - Tải 1 hiệp `.mkv`, tổng hợp âm thanh thuần text qua `edge-tts` (`en-GB-RyanNeural`), chống đè tuyệt đối (giữ nguyên mốc câu Major; filler hơi dài chỉnh `atempo <= 1.25x` hoặc bỏ qua), ghép `commentary_track.wav` trong Python, tạo phụ đề `.srt` và `.ass` phân biệt `[EVENT - <LABEL>]` (vàng đậm) vs `[BO SUNG]` (xanh ngọc), trộn qua `ffmpeg sidechaincompress` → `demo_match_v2_filled.mp4` upload lên GitHub Release `v2-full-dvc`.

---

## Phần III. Bộ Chỉ Số Đánh Giá Đầy Đủ (Chuẩn DeLTA Lab Gốc + Mở rộng V2)

| Nhóm đánh giá | Chỉ số chuẩn DeLTA Lab Baidu gốc (Bắt buộc) | Chỉ số bổ sung V2 |
|---|---|---|
| **Task 1: Action Spotting** | `Spotting_mAP_at_5` (`mAP@5`), `Spotting_mAP_at_30` (`mAP@30`), `Spotting_mAP_at_60` (`mAP@60`), `a_mAP_tight` (`1..5s`), `a_mAP_medium` (`30s`), `a_mAP_loose` (`5..60s`) | `F1@30s`, `Precision@30s`, `Recall@30s`, `F1@5s`, `Spots/Game`, `Exact Precision@30s` từng lớp (`soccer-ball`, `corner`, `y-card`, `substitution`, `whistle`, `injury`, `penalty`), `FP ở H1 0–10m` |
| **Task 2: Oracle Captioning (GT)** | `Bleu_1`, `Bleu_2`, `Bleu_3`, `Bleu_4` (`Captioning_B_at_4_GT`), `METEOR` (`Captioning_M_GT`), `ROUGE_L` (`Captioning_R_GT`), `CIDEr` (`Captioning_C_GT`) | `Unique_Captions`, `Distinct_1`, `Distinct_2`, `Distinct_2_per_match`, `Max_Rep_Rate`, `Within-Match Dup (%)` |
| **Task 3: Dense Video Captioning (E2E)** | **Ở cả `window_size=30` (`@30s`) VÀ `window_size=5` (`@5s`):** `Bleu_1`, `Bleu_2`, `Bleu_3`, `Bleu_4`, `METEOR`, `ROUGE_L`, `CIDEr`, `Precision`, `Recall` <br>**Toàn trận (`SODA`):** `SODA_c`, `SODA_METEOR_{f1, precision, recall}`, `SODA_Bleu_1..4_f1`, `SODA_ROUGE_L_f1`, `SODA_CIDEr_f1` | `Unique_Captions`, `Distinct_1`, `Distinct_2`, `Within-Match Dup (%)`, `Adjacent Repeat (%)`, `Half Hallucinations`, `Token-F1 (TP exact vs TP wrong)` |
| **Task 4: Gap-Fill V2 & Độ trễ** | — | `Total Captions (Major + Filler)`, `Mean Gap (s)`, `Median Gap (s)`, `% Gap > 30s`, `% Gap > 60s`, `Within-Match Dup (%)`, `Ping-Pong A-B-A`, `Broken Syntax`, `H1 0–10m Fillers`, `Latency 98 Games (min/mean/median/p95/max)`, `Latency 1-Game Full (Major + GapFill) & RTF` |


---

## Ghi chú bổ sung về Kiến trúc Nhánh B (`VisualAdapterV2` & `Relative Timestamp PE`)

1. **Tại sao `VisualAdapterV2` dùng 2 nhánh (`Skip + MLP phi tuyến`) thay vì 1 lớp `Linear`:**
   - Baidu `8576d` thưa (`Eff Ratio = 14.65%`, `95%` phương sai dồn vào `133/8576` chiều) nên 1 lớp `Linear` lọc chiều thừa là đủ.
   - E2E-Spot `736d` cô đặc gấp **4×** (`Eff Ratio = 58.59%`, `245/736` chiều mang `95%` phương sai) và mang trạng thái ẩn `Bi-GRU` đan xen phi tuyến (`Global CKA = 0.3510`), nên thêm nhánh `GELU MLP` để gỡ rối phi tuyến và giữ nhánh `skip` để bảo toàn thông tin gốc.
2. **Tại sao dùng `Relative Timestamp PE` (`[-T/2 .. +T/2]`) (và lưu ý kỹ thuật):**
   - Xuất phát từ việc sửa 2 lỗi ở `netvlad.py#L36,L42-L44` của DeLTA Lab gốc: hardcode `max_len=60` (tràn khi sang `62–63` frames ở `25/12 FPS`) và cộng nhầm `pos_encoder` lên cả `query_tokens`.
   - *Lưu ý phản biện:* Nếu chỉ để sửa lỗi tràn `60` frames và bỏ PE khỏi `query_tokens`, thực tế **chỉ cần tăng `max_len`** (ví dụ `128`) là đủ. Việc đổi sang `Relative Timestamp PE` (`[-T/2 .. +T/2]`) là lựa chọn mở rộng thêm để giữ gốc `0s` ở tâm khi thử nghiệm nhiều kích thước cửa sổ (`16s / 20s / 24s / 30s`), chưa có ablation tách riêng chứng minh hơn hẳn `Absolute PE` đã tăng `max_len`.
