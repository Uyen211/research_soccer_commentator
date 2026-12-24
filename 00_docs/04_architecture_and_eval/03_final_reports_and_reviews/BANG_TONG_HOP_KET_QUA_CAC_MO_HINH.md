# 📊 BẢNG TỔNG HỢP KẾT QUẢ 3 PIPELINE CHÍNH (98 TRẬN TEST SOCCERNET-CAPTION)

Đối chiếu trực tiếp trên **98 trận Test** (`7,826` câu Ground Truth) giữa 3 pipeline chính:
1. **DeLTA Lab Baidu gốc** — [`official_evaluation_results.json`](../../../01_baselines/02_deltalab_baidu/result2/deltalab_gpt2/official_evaluation_results.json)
2. **DeLTA Lab E2E gốc (`B0_full`)** — [`b0_full_evaluation_results.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/step0_b0_full/b0_full_evaluation_results.json)
3. **Full DVC V2 (`v2_full_dvc`, `C2`)** — [`dvc_v2_summary.json`](../../../03_experiments_and_results/05_models_and_dvc_evals/v2_full_dvc/dvc_eval/dvc_v2_summary.json) & [`DANH_GIA_CHI_TIET_FULL_DVC_V2_VA_GAP_FILL_V2.md`](./DANH_GIA_CHI_TIET_FULL_DVC_V2_VA_GAP_FILL_V2.md)

---

## 1. Bảng 1 — Nhánh Action Spotting

> **Lưu ý về thước đo giữa 2 bộ code chấm:**
> * `official_evaluation_results.json` (DeLTA Lab Baidu gốc) lưu **`mAP@5`**, **`mAP@30`**, **`mAP@60`** (tính tại từng dung sai đơn lẻ `5s`, `30s`, `60s`).
> * `B0_full`, `final_full_50ep` và `v2_full_dvc` lưu **`a_mAP`** (trung bình dung sai lỏng `5s..60s`), **`a_mAP@30`** (dung sai `30s`), và **`a_mAP_tight`** (trung bình dung sai chặt **`1s..5s`** — khắt khe hơn `mAP@5` đơn lẻ rất nhiều). Không gộp chung `mAP@5` và `a_mAP_tight` vào một cột.

| Pipeline | NMS | `Spots` (`Spots/trận`) | `a_mAP` (`5..60s`) | `mAP@30` / `a_mAP@30` | `mAP@5` | `mAP@60` | `a_mAP_tight` (`1..5s`) | `F1@30s` | `F1@5s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (Test)** | — | `7,826` (`79.86`) | — | — | — | — | — | — | — |
| **DeLTA Lab Baidu gốc** | `th = 0.70`, `W = 30s` | `1,701` (`17.36`) | — | `0.1591` | **`0.0909`** | `0.1695` | — | — | — |
| **DeLTA Lab E2E gốc (`B0_full`)** | `act th = 0.55`, `W = 30s` | `11,050` (`112.76`) | `0.1648` | `0.1701` | — | — | `0.0162` | `0.5177` | `0.1285` |
| **Full DVC V2 (`A3_k9 V2`)** | `act th = 0.25`, `W = 30s` | **`8,606` (`87.82`)** | **`0.2059`** | **`0.2198`** | `0.0453` | **`0.3060`** | **`0.0372`** | **`0.5255`** | **`0.1539`** |

---

## 2. Bảng 2 — Nhánh Captioning (Oracle Ground Truth)

| Pipeline | Prompt | `Bleu-1` | `Bleu-4` | `METEOR` | `ROUGE_L` | `CIDEr` | `Distinct-2` | `Max_Rep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Baidu gốc** | `C1 ":"` | `0.2331` | `0.0609` | `0.2333` | `0.2358` | `0.2970` | — | — |
| **DeLTA Lab E2E gốc (`B0_full`)** | `C1 ":"` | `0.2496` | `0.0618` | `0.2357` | `0.2399` | `0.3122` | `0.0074` | `0.0857` |
| **Full DVC V2 (`B_V2_C2`, `C2` eval)** | `C2` | **`0.2992`** | **`0.0946`** | **`0.2577`** | **`0.2783`** | **`0.5019`** | **`0.0200`** | **`0.0612`** |

---

## 3. Bảng 3 — DVC Full (End-to-End Dense Video Captioning)

| Pipeline | Mode | `n_caps` | `CIDEr@30` | `METEOR@30` | `Bleu_4@30` | `ROUGE_L@30` | `SODA_c` | `Distinct-2` | `Max_Rep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeLTA Lab Baidu gốc** | `C1, Greedy` | `1,701` | **`0.3775`** | **`0.2566`** | **`0.2506`** | **`0.3802`** | `null` | **`0.0236`** | — |
| **DeLTA Lab E2E gốc (`B0_full`)** | `C1, Greedy` | `11,050` | `0.3074` | `0.2335` | `0.2489` | `0.3281` | `0.1047` | `0.0050` | `0.0972` |
| **Full DVC V2 (`v2_full_dvc`, `D1`)** | `C2_gated, Greedy` | `8,606` | **`0.3758`** | **`0.2402`** | **`0.2413`** | **`0.3351`** | **`0.1125`** | `0.0157` | **`0.0812`** |

> **Giải thích ký hiệu Prompt & Decoding:**
> * **`C1 ":"`:** Prompt rỗng chỉ có dấu hai chấm `":"`, mô hình tự đoán cả sự kiện lẫn câu bình luận từ đặc trưng hình ảnh.
> * **`C2` (`"[<label>]:"`):** Prompt có gắn tiền tố nhãn sự kiện (ví dụ `"[soccer-ball]:"`, `"[whistle]:"`) để ép GPT-2 sinh đúng loại tình huống. Ở chế độ **`C2_gated`**, nếu độ tự tin của nhãn từ Nhánh A thấp hơn ngưỡng `tau` đã hiệu chuẩn, prompt sẽ lùi về `":"` để tránh ép nhầm nhãn.
> * **`Greedy`:** Chọn duy nhất 1 token có xác suất cao nhất (`argmax`, tất định) tại mỗi bước sinh token (tương ứng `top_k=1` trong code DeLTA Lab gốc và `do_sample=False, num_beams=1` trong V2).


---

## 4. Bảng 4 — Độ trễ (Latency) của Full DVC V2

| Kịch bản đo | Nhánh A | Nhánh B (Major) | Gap-Fill V2 | Tổng / trận |
| :--- | :---: | :---: | :---: | :---: |
| **96 trận Test DVC** (batch `2× T4`, không Gap-Fill) | `56.16 ms` / trận | `41.67 ms` / câu | — | **`3.71 s`** |
| **1 trận Full Streaming** (`1× T4`, *Man Utd 1-1 Arsenal*, `95.7 phút`) | `0.047 s` / trận | `371.01 ms` / câu | `423.14 ms` / bước | **`3.45 phút`** (`207.03 s`) |
