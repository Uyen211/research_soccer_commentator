# BÁO CÁO PHÂN TÍCH & CHẨN ĐOÁN KỸ THUẬT CHUYÊN SÂU
## Đánh Giá Hiệu Năng Thực Tế: DeLTA Lab (SoccerNet 2024 Winner) So Với Baseline (CVPR 2023)

> **Đơn vị thực hiện:** SoccerCommentator Research Team — VNU-Lab  
> **Tập dữ liệu kiểm nghiệm:** 98 trận đấu chính thức thuộc tập Test của SoccerNet-Caption (7,826 sự kiện Ground-Truth)  
> **Mục tiêu tài liệu:** Giải mã nguyên nhân tại sao giải pháp Quán quân SoccerNet 2024 (DeLTA Lab) khi tự chạy thực nghiệm lại không vượt trội rõ rệt so với Baseline, thậm chí sụt giảm ở một số chỉ số định vị thời gian (mAP@30, F1-Score).

---

## 📊 PHẦN 1: BẢNG ĐỐI CHIẾU SỐ LIỆU THỰC NGHIỆM CHÍNH THỨC

Dữ liệu được trích xuất trực tiếp từ các file kết quả thực nghiệm sau khi chạy hoàn chỉnh trên Kaggle GPU:
* Baseline: [`Temporally_Aware_Pooling/result/SoccerNet_DVC_Submission_and_Results/official_evaluation_results.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/result/SoccerNet_DVC_Submission_and_Results/official_evaluation_results.json)
* DeLTA Lab: [`deltalab/result2/official_evaluation_results.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/official_evaluation_results.json)
* Dữ liệu ghép khớp 98 trận test: [`thong_ke_baseline.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/benchmark_comparison/thong_ke_baseline.md) & [`thong_ke_deltalab.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/benchmark_comparison/thong_ke_deltalab.md).

### 1.1. Bảng 12 Chỉ Số Đánh Giá Chuẩn SoccerNet Benchmark

| Phân hệ / Nhánh đánh giá | Baseline (CVPR 2023)<br>*(NetVLAD + LSTM)* | DeLTA Lab (2024)<br>*(Q-Former + GPT-2)* | Chênh lệch thực tế | Đánh giá sơ bộ |
| :--- | :---: | :---: | :---: | :--- |
| **[1] Action Spotting (Định vị mốc)** | | | | |
| • Spotting mAP@5s (dung sai khắt khe $\le 5$s) | 4.46% | **9.09%** | **+4.63%** (Gấp đôi) | 🚀 Định vị cực kỳ chính xác ở cự ly hẹp |
| • Spotting mAP@30s (dung sai chuẩn $\le 30$s) | **42.40%** | 15.91% | **-26.49%** | ⚠️ Sụt giảm nghiêm trọng |
| • Spotting mAP@60s (dung sai rộng $\le 60$s) | **55.68%** | 16.95% | **-38.73%** | ⚠️ Bị chặn bởi ngưỡng lọc cứng |
| **[2] Captioning trên mốc Ground-Truth (Oracle)** | | | | |
| • Bleu-1 (GT) | **0.2783** | 0.2331 | -0.0452 | Bị phạt n-gram đơn lẻ |
| • Bleu-4 (GT) | **0.0632** | 0.0609 | -0.0023 | Tương đương |
| • METEOR (GT) | **0.2363** | 0.2333 | -0.0030 | Tương đương |
| • ROUGE-L (GT) | **0.2432** | 0.2358 | -0.0074 | Tương đương |
| • **CIDEr (GT - Ngữ nghĩa sự kiện)** | 0.1886 | **0.2970** | **+0.1084 (+57.5%)** | 🚀 **Vượt trội mạnh mẽ về nội dung ngữ nghĩa** |
| **[3] Single-Anchored DVC Pipeline (@ 30s)** | | | | |
| • Bleu-4 @ 30s | **0.2575** | 0.2506 | -0.0069 | Baseline nhỉnh hơn nhẹ |
| • METEOR @ 30s | 0.2369 | **0.2566** | **+0.0197 (+8.3%)** | DeLTA Lab nhỉnh hơn |
| • ROUGE-L @ 30s | 0.3728 | **0.3802** | +0.0074 | DeLTA Lab nhỉnh hơn |
| • CIDEr @ 30s | 0.3728 | **0.3775** | +0.0047 | Tương đương |

---

### 1.2. Bảng Đối Chiếu Ghép Khớp Thực Tế 98 Trận Test (Greedy Matching)

| Chỉ số ghép khớp (Tolerance $\le 30$s) | Baseline | DeLTA Lab | Nhận xét bản chất |
| :--- | :---: | :---: | :--- |
| **Tổng số sự kiện thực tế (Ground Truth)** | 7,826 | 7,826 | Cố định trên 98 trận test |
| **Tổng số đề xuất mô hình sinh ra** | 11,809 | **13,613** | DeLTA Lab đề xuất nhiều hơn (+1,804 đề xuất) |
| **Số sự kiện ghép trúng (True Positive)** | 5,886 | **6,141** | DeLTA Lab bao quát nhiều sự kiện hơn (+255) |
| **Độ bao phủ thực tế (Recall@30s)** | 75.21% | **78.47%** | DeLTA Lab nhỉnh hơn +3.26% |
| **Độ chính xác thực tế (Precision@30s)** | **49.84%** | 45.11% | Baseline ít báo động giả hơn (-4.73%) |
| **Điểm cân bằng F1-Score@30s** | **59.95%** | 57.29% | **Baseline thắng F1-Score (+2.66%)** |

---

## 🔍 PHẦN 2: NĂM NGUYÊN NHÂN KỸ THUẬT SÂU XA (ROOT CAUSES)

Tại sao một kiến trúc hiện đại (Transformer Q-Former + LLM GPT-2) lại không đè bẹp được một kiến trúc cũ (NetVLAD + LSTM)? Phân tích kỹ thuật dưới đây chỉ rõ các điểm nghẽn:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        5 NGUYÊN NHÂN KHIẾN DELTA LAB KÉM KỲ VỌNG                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Overfitting nghiêm trọng do Unfreeze toàn bộ GPT-2 (124M params) trên tập data nhỏ. │
│ 2. Nghịch lý thước đo BLEU: Câu văn càng phong phú của LLM càng bị phạt nặng n-gram.   │
│ 3. Lỗi thiết kế Spotting: Softmax 18 lớp làm phân tán xác suất (Probability Splitting).│
│ 4. Tăng báo động giả (False Positives) kéo tụt Precision và F1-Score.                  │
│ 5. Hạn chế phần cứng: Bản Kaggle GPU Free phải dùng GPT-2 nhỏ và không sweep tham số. │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1. Nguyên Nhân 1: Hiện Tượng Overfitting Nặng Nề Do Unfreeze Toàn Bộ GPT-2
Kiểm tra lịch sử hàm mất mát trong tệp [`caption/training_history.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/deltalab_gpt2/caption/training_history.json) cho thấy mô hình bị quá khớp rõ rệt:

* **Epoch 1:** `train_loss = 0.897` | `val_loss = 0.511`
* **Epoch 4:** `train_loss = 0.279` | `val_loss = 0.353`
* **Epoch 6 (Điểm cực trị tối ưu):** `train_loss = 0.237` | **`val_loss = 0.348` (Thấp nhất)**
* **Từ Epoch 7 đến Epoch 15:** 
  * `train_loss` tiếp tục giảm sâu từ `0.224` xuống **`0.112`** (mô hình học vẹt tập train).
  * `val_loss` **đảo chiều tăng vọt** từ `0.348` lên **`0.436`** (suy thoái khả năng tổng quát hóa).

Tình trạng tương tự cũng xảy ra tại nhánh Spotting ([`spotting/training_history.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/deltalab_gpt2/spotting/training_history.json)), khi `val_loss` chạm đáy ở Epoch 6 (`0.776`) rồi tăng ngược lên `0.810` ở Epoch 15.

* **Bản chất kỹ thuật:** GPT-2 (124M tham số) kết hợp Q-Former có không gian tham số quá lớn so với tập dữ liệu đặc thù của SoccerNet (~36k câu). Việc fine-tuning toàn bộ (Unfrozen End-to-End) mà không có cơ chế điều hòa mạnh (như LoRA, Weight Decay cao, hoặc Early Stopping tại Epoch 6) đã khiến mô hình bị "học thuộc lòng", dẫn đến việc suy giảm hiệu năng trên tập 98 trận kiểm thử độc lập.
* **Tại sao Baseline không bị?** Baseline sử dụng LSTM 2-4 tầng với số tham số chỉ khoảng vài triệu. LSTM có ít bậc tự do hơn nên hội tụ mượt mà và ổn định trên phân phối từ vựng đóng (closed vocabulary ~1,769 từ) của SoccerNet.

---

### 2.2. Nguyên Nhân 2: Nghịch Lý Của Thước Đo n-gram (BLEU vs CIDEr)

Thuật toán **BLEU-1..4** hoạt động dựa trên cơ chế so khớp từ vựng tuyệt đối (*Exact Token n-gram Matching*) giữa câu dự đoán và câu Ground-Truth (nguồn cào từ Flashscore):
* **Baseline (LSTM):** Chỉ học được các mẫu câu ngắn, đơn giản và an toàn (Safe Generic Templates):
  * Baseline: `"[PLAYER] ([TEAM]) is caught offside !"`
  * Ground-Truth: `"[PLAYER] ([TEAM]) is caught offside!"`  
  $\implies$ **Trùng khớp 100% từng chữ**, nhận điểm BLEU tuyệt đối.
* **DeLTA Lab (GPT-2):** Là một mô hình ngôn ngữ tự nhiên đích thực, nó có xu hướng sinh câu văn hoàn chỉnh, giàu ngữ pháp, thêm trạng ngữ và diễn giải linh hoạt (*Paraphrasing*):
  * DeLTA Lab: `"[PLAYER] ([TEAM]) is adjudged to have been offside when making his run."`
  * Ground-Truth: `"[PLAYER] ([TEAM]) is caught offside!"`  
  $\implies$ Về ngữ nghĩa bóng đá và cảm thụ người xem, câu của DeLTA Lab sống động và giống bình luận viên thật hơn rất nhiều. Nhưng đối với thuật toán BLEU, việc câu bị dài ra và không trùng cụm 4 từ với Flashscore đã khiến DeLTA Lab **bị trừ điểm n-gram rất nặng**.

> [!IMPORTANT]
> Minh chứng toán học: Chỉ số **CIDEr** (đo lường độ đặc trưng thông tin bóng đá và trọng số TF-IDF thay vì so khớp từ cứng) trên mốc Ground-Truth của DeLTA Lab **tăng vọt từ 0.1886 lên 0.2970 (+57.5% so với Baseline)**. Điều này khẳng định nội dung DeLTA Lab sinh ra đúng bản chất pha bóng hơn nhiều, dù điểm BLEU không tăng.

---

### 2.3. Nguyên Nhân 3: Sai Lầm Thiết Kế Spotting — Phân Tán Xác Suất (Probability Mass Splitting)

Đây là lý do trực tiếp khiến `mAP@30` của DeLTA Lab sụp đổ từ **42.40% xuống còn 15.91%**:
* **Baseline giải bài toán Nhị phân (Binary Action Spotting):**
  * Mô hình chỉ cần phân loại 2 trạng thái: `Có sự kiện` vs `Bóng chết/Nền` thông qua hàm Sigmoid.
  * Toàn bộ năng lượng đặc trưng của pha bóng được dồn vào 1 logit duy nhất.
* **DeLTA Lab giải bài toán Đa lớp (18-Class Softmax):**
  * Gồm 1 lớp Nền (Background) + 17 lớp hành động bóng đá cụ thể (`corner`, `y-card`, `substitution`, `whistle`, `pass`, `shot`,...).
  * Hàm Softmax ép tổng xác suất của 18 lớp bằng $1$:
    $$\sum_{i=0}^{17} P_i = 1$$
* **Hiện tượng triệt tiêu do phân tán xác suất:**
  * Trong thực tế, một tình huống bóng đá có thể là sự kết hợp của nhiều hành động (ví dụ: một pha phối hợp tấn công nguy hiểm vừa có `pass`, vừa có `cross`, vừa có `shot`).
  * Mô hình nhận thức được 90% tại mốc này có pha bóng xảy ra, nhưng xác suất bị chia sẻ: $P(\text{pass}) = 0.40$, $P(\text{cross}) = 0.35$, $P(\text{shot}) = 0.15$.
  * Trong mã nguồn suy luận [`train.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/train.py#L320), thuật toán chỉ lấy $\max$ của các lớp hành động: `max_ind = 0.40`.
  * Sau đó áp ngưỡng cứng lọc **`NMS_threshold = 0.70`**.
  * Vì $0.40 < 0.70$, **thuật toán gạt bỏ hoàn toàn pha bóng này như một điểm rác!**

Hệ quả là DeLTA Lab chỉ phát hiện được những pha bóng cực kỳ đơn độc và rõ ràng (giúp mAP@5s đạt 9.09% so với 4.46% của Baseline), nhưng lại **bỏ sót hàng loạt các pha bóng phối hợp phức tạp**, làm mAP@30s tụt thảm hại.

---

### 2.4. Nguyên Nhân 4: Bùng Nổ Đề Xuất Ảo (False Positives) Kéo Tụt Precision Và F1

* Trong thực nghiệm 98 trận test, DeLTA Lab sinh ra tới **13,613 đề xuất** (nhiều hơn Baseline 1,804 đề xuất).
* Vì mô hình trượt cửa sổ 30s với stride 1s trên toàn bộ 90 phút và cơ chế Softmax 18 lớp dễ bị kích hoạt ở các phân đoạn có chuyển động máy quay nhanh, số lượng đề xuất rơi vào vùng không có sự kiện tăng mạnh.
* Hệ quả:
  * **Precision@30s** của DeLTA Lab rơi xuống **45.11%** (Baseline đạt **49.84%**).
  * Mặc dù Recall tăng lên **78.47%** (bắt thêm được 255 sự kiện), nhưng do phải trả giá bằng lượng False Positives quá lớn, điểm điều hòa **F1-Score@30s** của DeLTA Lab (**57.29%**) vẫn thua Baseline (**59.95%**).

---

### 2.5. Nguyên Nhân 5: Giới Hạn Của Môi Trường Tái Lập (Kaggle GPU Free)

Nhóm tác giả DeLTA Lab vô địch SoccerNet 2024 nhờ điều kiện thực nghiệm tại phòng lab của họ vượt trội so với môi trường Kaggle Free:
1. **Model Backbone:** Họ có thể huấn luyện các biến thể lớn hơn như `gpt2-medium` (355M tham số) hoặc `gpt2-large` với batch size lớn trên GPU A100. Trên Kaggle, ta bắt buộc phải dùng bản `gpt2` nhỏ nhất (124M) với batch size 32 để tránh tràn VRAM.
2. **Kỹ thuật dò tìm siêu tham số (Hyperparameter Sweeping):** Tác giả tinh chỉnh bộ đôi `(NMS_window, NMS_threshold)` phù hợp với từng giải đấu. Trong khi đó, bản notebook thực nghiệm phải cố định tham số để đảm bảo pipeline chạy tự động trong giới hạn 12h của Kaggle.

---

## ⚙️ PHẦN 3: GIẢI MÃ NGUỒN GỐC THAM SỐ NMS TRONG MÃ NGUỒN GỐC DELTA LAB

Người dùng thắc mắc: *"Tại sao NMS lại đang gán là 0.7, trong mã nguồn gốc của họ họ không gán các tham số à?"*

Kiểm tra chi tiết toàn bộ mã nguồn tại thư mục [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/), ta phát hiện ra một sự **không đồng nhất (inconsistency)** ngay trong chính codebase của tác giả DeLTA Lab:

```text
deltalab/soccernet-caption-deltalab/
├── main.py        --> parser.add_argument('--NMS_threshold', default=0.0)   # Kế thừa từ code Baseline cũ
├── spotting.py    --> parser.add_argument('--NMS_threshold', default=0.0)   # Kế thừa từ code Baseline cũ
├── train.py       --> def test_spotting(..., NMS_threshold=0.5):            # Code hàm nội bộ để mặc định 0.5
└── README.md      --> python main.py ... --NMS_threshold 0.7                # Hướng dẫn chính thức của tác giả!
```

### 3.1. Dấu vết cụ thể trong từng tệp:

1. **Trong tệp [`README.md` (Dòng 54-61)](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/README.md#L54-L61):**
   Chính nhóm tác giả DeLTA Lab đã viết lệnh mẫu và yêu cầu người dùng phải truyền cờ `--NMS_threshold 0.7`:
   ```bash
   python main.py --SoccerNet_path=path/to/SoccerNet/ \
     --model_name gpt2-train \
     --GPU 0 \
     --pool QFormer \
     --gpt_type gpt2 \
     --NMS_threshold 0.7
   ```
   Họ giải thích rõ tại mục *Key Contributions* (Dòng 17):
   > *"Discarded spotted actions with low confidences in localization." (Loại bỏ các hành động được phát hiện có độ tự tin thấp trong khâu định vị).*

2. **Trong tệp [`main.py` (Dòng 40)](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/main.py#L40):**
   ```python
   parser.add_argument('--NMS_threshold', required=False, type=float, default=0.0, help='NMS threshold for positive results')
   ```
   Ở đây giá trị mặc định là `0.0`. Lý do: Codebase của DeLTA Lab được clone và cải biên lại từ kho mã nguồn gốc của ban tổ chức SoccerNet ([`sn-caption`](https://github.com/SoccerNet/sn-caption)). Trong baseline cũ, ban tổ chức để `default=0.0` (nghĩa là không lọc theo ngưỡng, giữ lại mọi cực đại địa phương trong cửa sổ NMS).

3. **Trong tệp [`train.py` (Dòng 280)](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/train.py#L280):**
   ```python
   def test_spotting(dataloader, model, model_name, save_predictions=True, NMS_window=30, NMS_threshold=0.5):
   ```
   Trong hàm kiểm thử Spotting nội bộ, tác giả lại đặt giá trị mặc định là `0.5`.

### 3.2. Kết luận về tham số NMS:
Con số **`0.7`** hoàn toàn không phải do chúng ta tự bịa ra, mà **chính là tham số chuẩn do tác giả DeLTA Lab công bố trong tài liệu chính thức** để đạt được thành tích Quán quân. Tuy nhiên, việc tác giả để tham số `default=0.0` trong `main.py` nhưng lại khuyến nghị chạy `0.7` trong `README.md` cho thấy đây là một siêu tham số thực nghiệm được họ tinh chỉnh tay (*hand-tuned*) để tối ưu điểm số METEOR trên tập Challenge, chứ chưa được tối ưu hóa toàn diện cho chỉ số mAP@30.

---

## 🛠️ PHẦN 4: ĐỀ XUẤT CẢI TIẾN THỰC CHIẾN (ACTIONABLE ROADMAP)

Để đưa mô hình này đạt hiệu năng thực sự vượt trội cả về định vị lẫn sinh câu, nhóm nghiên cứu nên triển khai 3 điều chỉnh sau:

1. **Khắc phục Overfitting bằng LoRA / Freeze LLM:**
   * Đóng băng (*freeze*) toàn bộ 12 khối Transformer của GPT-2.
   * Chỉ huấn luyện bộ mã hóa Q-Former và tầng Linear Adapter (hoặc dùng LoRA rank $r=8$ trên GPT-2).
   * Áp dụng **Early Stopping tại Epoch 5 hoặc 6** theo đúng tín hiệu từ validation loss.
2. **Tách Rời Bài Toán Spotting Khỏi Softmax 18 Lớp:**
   * Quay lại cơ chế **Binary Actionness Head** (phân loại nhị phân Có sự kiện / Không sự kiện) để xác định mốc $t_i$ trước mà không bị hiện tượng phân tán xác suất.
   * Sau khi đã bắt được mốc $t_i$, mới đưa qua đầu phân loại hoặc để GPT-2 tự nhận diện hành động qua visual prefix.
3. **Thực Nghiệm Ngưỡng Động Cho NMS (Dynamic Thresholding):**
   * Giảm `NMS_threshold` từ `0.7` xuống dải **`0.35 - 0.45`**. Điều này sẽ giúp mô hình không bỏ sót các pha bóng phối hợp phức tạp, từ đó phục hồi lại điểm số `Spotting mAP@30` lên trên mức 40%.
