# KIẾN TRÚC MÔ HÌNH DELTA LAB (SOCCERNET DENSE VIDEO CAPTIONING 2024 WINNER)

Tài liệu này thuyết minh chi tiết kiến trúc mô hình của đội **DeLTA Lab** (Đội Quán quân thử thách SoccerNet 2024 Dense Video Captioning - bài báo `2409.10587v1.md`).

Cách tiếp cận và cách sử dụng thuật ngữ trong tài liệu tuân thủ chuẩn mực khoa học theo phong cách [`2304.md`](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/architectural_diagram/2304.md): **loại bỏ hoàn toàn các dòng mã nguồn vụn vặt, tập trung vào bản chất toán học, dòng chảy dữ liệu (tensor flow) và vai trò chức năng của từng khối**.

---

## 1. TỔNG QUAN KIẾN TRÚC HAI TẦNG (TWO-TIER ARCHITECTURE)

Hệ thống được chia thành hai phần độc lập và bổ trợ lẫn nhau:
1. **PHẦN A (Phía trên): QUY TRÌNH HUẤN LUYỆN ĐA GIAI ĐOẠN (MULTI-STAGE TRAINING PIPELINE)**
   - **Giai đoạn 01:** Tiền huấn luyện bộ mã hóa thị giác qua bài toán phân loại 17 hành động bóng đá để học biểu diễn không gian - thời gian tốt nhất.
   - **Giai đoạn 02:** Huấn luyện mô hình sinh câu bình luận dựa trên mốc chuẩn (Ground-Truth) bằng cơ chế tiền tố thị giác (Visual Prefix) và tinh chỉnh mô hình ngôn ngữ lớn GPT-2 toàn phần (End-to-End).
   - **Giai đoạn 03:** Huấn luyện mô hình định vị mốc sự kiện trên toàn trận đấu bằng bộ phân loại đa lớp (Multi-class Softmax) thay thế cho cách phân loại nhị phân truyền thống.
2. **PHẦN B (Phía dưới): LUỒNG THỰC NGHIỆM & SUY LUẬN ĐÁNH GIÁ (END-TO-END INFERENCE & BENCHMARK EVALUATION)**
   - Dòng chảy xuyên suốt từ lúc nạp một trận đấu kiểm thử nguyên bản 90 phút cho đến khi sinh ra bản tường thuật bóng đá hoàn chỉnh và đo đạc chỉ số chính thức trên bảng xếp hạng thế giới.

```
===================================================================================================
PHẦN A: QUY TRÌNH HUẤN LUYỆN ĐA GIAI ĐOẠN (TRAINING PIPELINE)
===================================================================================================
                      [Baidu Video Features · Untrimmed Matches · 8576-d]
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│ GIAI ĐOẠN 01: TIỀN HUẤN LUYỆN BỘ MÃ HÓA THỊ GIÁC (ACTION CLASSIFICATION PRE-TRAINING)           │
│ Video Clips ──> Linear Projection ──> Q-Former Aggregator ──> Pooling ──> Classification Head   │
│ Xuất trọng số tiền huấn luyện: Pretrained Encoder Weights W_enc                                 │
└──────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                    ┌──────────────────────────┴──────────────────────────┐
                    │ (Nạp weights W_enc - Nét đứt xanh)                  │ (Nạp weights W_enc - Nét đứt xanh)
                    ▼                                                     ▼
┌──────────────────────────────────────────────┐ ┌────────────────────────────────────────────────┐
│ GIAI ĐOẠN 02: HUẤN LUYỆN MÔ HÌNH SINH CÂU    │ │ GIAI ĐOẠN 03: HUẤN LUYỆN ĐỊNH VỊ MỐC SỰ KIỆN    │
│ ──────────────────────────────────────────── │ │ ────────────────────────────────────────────── │
│ • Dữ liệu: Ground-Truth Action Spots         │ │ • Dữ liệu: Match-wide Sliding Windows          │
│ • Visual Encoder (Khởi tạo từ W_enc)         │ │ • Visual Encoder (Khởi tạo từ W_enc)           │
│ • Linear Adapter (Khớp không gian GPT-2)     │ │ • Sequence Pooling & LayerNorm                 │
│ • nanoGPT Decoder (Visual Prefix 8 tokens)   │ │ • Spotting MLP Head (768 -> 32 -> 18 Classes)  │
│ • Xuất: Trained Captioning Model M_capt      │ │ • Xuất: Trained Spotting Model M_spot          │
└──────────────────────┬───────────────────────┘ └────────────────────────┬───────────────────────┘
                       │                                                  │
=======================│==================================================│========================
PHẦN B: LUỒNG THỰC NGHIỆM SUY LUẬN TRÊN TRẬN ĐẤU MỚI (INFERENCE & BENCHMARK EVALUATION)
=======================│==================================================│========================
                       │                                                  ▼ (Nạp mô hình M_spot)
                       │                  ┌───────────────────────────────────────────────────────┐
                       │                  │ [Bước 1: Trận đấu mới] ──> [Bước 2: Cửa sổ trượt 30s] │
                       │                  │                        │                              │
                       │                  │                        ▼                              │
                       │                  │ [Bước 3: Định vị sự kiện qua mô hình M_spot]          │
                       │                  │                        │                              │
                       │                  │                        ▼                              │
                       │                  │ [Bước 4: Lọc bỏ báo động giả qua NMS >= 0.7]          │
                       │                  │ &rArr; Tập hợp các mốc thời gian sự kiện: P = {t_i}   │
                       │                  └───────────────────────┬───────────────────────────────┘
                       ▼ (Nạp mô hình M_capt)                     │ (Mốc sự kiện {t_i})
┌─────────────────────────────────────────────────────────────────┴───────────────────────────────┐
│ [Bước 5: Cắt ngữ cảnh pha bóng 30s quanh từng mốc t_i]                                          │
│                                │                                                                │
│                                ▼                                                                │
│ [Bước 6: Tự động sinh câu bình luận qua mô hình M_capt] (8 Visual Prefix Tokens + nanoGPT)      │
│                                │                                                                │
│                                ▼                                                                │
│ [Bước 7: Xuất bản tường thuật bóng đá hoàn chỉnh] {(t_i, C_i)}                                  │
│                                │                                                                │
│                                ▼                                                                │
│ [Bước 8: Đánh giá thực nghiệm chính thức] &rArr; METEOR@30s = 27.08 (QUÁN QUÂN SOCCERNET 2024!) │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. CHI TIẾT CÁC KHỐI TRONG PHẦN A (QUY TRÌNH HUẤN LUYỆN)

### ĐẦU VÀO HUẤN LUYỆN
- **`TR_GLOBAL_FEAT` · Training Visual Features (Baidu Video Embeddings):**
  - Tập hợp các vector đặc trưng video được Baidu trích xuất sẵn từ video truyền hình bóng đá (tần suất 1 hình/giây - 1 fps, chiều vector $8576$).
  - DeLTA Lab loại bỏ hoàn toàn bước giải mã khung hình video thô để tập trung tài nguyên tối ưu các tầng mạng nơ-ron sâu.

---

### GIAI ĐOẠN 01: TIỀN HUẤN LUYỆN BỘ MÃ HÓA THỊ GIÁC (ACTION CLASSIFICATION PRE-TRAINING)

> **Mục tiêu:** Huấn luyện bộ mã hóa thị giác `Visual Encoder` nhận diện chính xác 17 loại hành động bóng đá (sút bóng, phạt góc, thẻ phạt, thay người,...), giúp các vector thị giác thấm nhuần ngữ cảnh trận đấu trước khi chuyển sang sinh câu.

1. **`TR_S1_CLIP` · Action-labeled Segments (Phân đoạn video có nhãn):**
   - Các đoạn video kéo dài 30 giây ($[B, 30, 8576]$) tương ứng với 17 loại hành động bóng đá đã được gán nhãn chính xác.
2. **`TR_S1_PROJ` · Linear Projection Layer (Tầng chiếu tuyến tính):**
   - Rút gọn số chiều đặc trưng từ 8576 chiều xuống **768 chiều** để tương thích hoàn hảo với kích thước không gian nhúng của Transformer/GPT-2 $\rightarrow$ Tensor $[B, 30, 768]$.
3. **`TR_S1_QFORM` · Q-Former Temporal Aggregator (Bộ gom tụ đặc trưng thời gian Q-Former):**
   - Khởi tạo **8 vector truy vấn tiềm ẩn có thể học (8 Learned Query Tokens)** $[B, 8, 768]$.
   - Đi qua 4 tầng `Transformer Decoder` (8 attention heads). Các truy vấn này thực hiện cơ chế **Cross-Attention** soi vào 30 khung hình của video để chắt lọc thông tin hành động quan trọng nhất thành đúng 8 visual tokens.
4. **`TR_S1_POOL` · Sequence Mean Pooling (Lấy trung bình chuỗi):**
   - Nén 8 visual tokens thành 1 vector duy nhất $[B, 768]$ đại diện toàn diện cho pha bóng 30 giây.
5. **`TR_S1_HEAD` · Action Classification Head (Đầu phân loại hành động):**
   - Tầng mạng tuyến tính ánh xạ từ 768 chiều sang 17 lớp hành động bóng đá, tối ưu bằng hàm mất mát `CrossEntropyLoss` trong 10 epochs.
6. **`TR_S1_WEIGHTS` · Pretrained Encoder Weights $\mathcal{W}_{\text{enc}}$ (Trọng số tiền huấn luyện):**
   - Lưu trữ toàn bộ trọng số của bộ mã hóa thị giác. 
   - **Đường nét đứt màu xanh (`e_param_s1_s2` & `e_param_s1_s3`):** Chuyển giao tri thức học được (*Transfer Learning*) sang làm điểm khởi đầu cho cả Giai đoạn 02 và Giai đoạn 03.

---

### GIAI ĐOẠN 02: HUẤN LUYỆN MÔ HÌNH SINH CÂU BÌNH LUẬN (CAPTIONING MODEL TRAINING)

> **Mục tiêu:** Huấn luyện mô hình sinh chữ bám sát diễn biến video dựa trên các mốc sự kiện thực tế (Ground-Truth Spots).

7. **`TR_S2_DATA` · Ground-Truth Action Spots (Dữ liệu mốc sự kiện chuẩn):**
   - Đoạn đặc trưng 30 giây bao quanh mốc thời gian thực tế $[t_{\text{GT}} - 15s, t_{\text{GT}} + 15s]$ kèm câu bình luận tiếng Anh chuẩn được mã hóa bằng thuật toán BPE (Byte-Pair Encoding).
8. **`TR_S2_ENC` · Visual Encoder (Bộ mã hóa khởi tạo từ $\mathcal{W}_{\text{enc}}$):**
   - Kế thừa trọng số từ Giai đoạn 01, chuyển đổi đoạn đặc trưng 30 giây thành **8 Visual Tokens** $[B, 8, 768]$.
9. **`TR_S2_ADAPT` · Linear Adapter Layer (Tầng chuyển đổi không gian):**
   - Tầng tuyến tính tinh chỉnh các visual tokens để hòa hợp tự nhiên vào không gian từ vựng của GPT-2.

#### Cụm `TR_S2_DEC_SWIM` · BỘ GIẢI MÃ TỰ HỒI QUY nanoGPT
Mô hình sinh câu ngôn ngữ lớn GPT-2 được fine-tune toàn bộ trọng số (End-to-End Fine-Tuning):
- **`TR_S2_PREFIX` · Visual Prefix Concatenation (Ghép tiền tố thị giác):**
  - **Kỹ thuật đột phá của DeLTA Lab:** Nối trực tiếp 8 visual tokens vào ngay trước chuỗi text tokens để đóng vai trò làm "tiền tố thị giác" (Visual Soft-Prompt) dẫn dắt bộ giải mã.
- **`TR_S2_POS` · Learned Positional Encoding (Nhúng vị trí chuỗi):**
  - Đánh số thứ tự vị trí cho toàn bộ chuỗi $[8 \text{ Visual Tokens} + T \text{ Text Tokens}]$.
- **`TR_S2_BLOCKS` · 12 Transformer Decoder Blocks (12 khối Transformer Decoder):**
  - Tầng chú ý tự hồi quy có mặt nạ (Causal Masked Self-Attention) bảo đảm từ ngữ được sinh tuần tự, từ đang sinh chỉ nhìn về quá khứ và nhìn vào tiền tố hình ảnh.
- **`TR_S2_HEAD` · Language Model Head (Đầu dự đoán từ vựng):**
  - Tính phân phối xác suất từ tiếp theo qua hàm Softmax. Loss chỉ tính trên phần text tokens.
- **`TR_S2_EVAL` · Validation & Checkpointing:**
  - Kiểm thử định kỳ trên tập xác thực và lưu lại phiên bản tối ưu nhất qua 15 epochs.
10. **`TR_S2_CKPT` · Trained Captioning Model $\mathcal{M}_{\text{capt}}$:**
    - Checkpoint mô hình sinh câu hoàn chỉnh.
    - **Mũi tên đỏ đậm (`e_train_capt_to_inf`):** Bắn thẳng xuống **Bước 6** của Luồng Thực Nghiệm.

---

### GIAI ĐOẠN 03: HUẤN LUYỆN MÔ HÌNH ĐỊNH VỊ MỐC SỰ KIỆN (ACTION SPOTTING TRAINING)

> **Mục tiêu:** Huấn luyện mô hình quét toàn bộ trận đấu để phát hiện chính xác thời điểm xảy ra sự kiện đáng bình luận.

11. **`TR_S3_CLIP` · Match-wide Sliding Windows (Cửa sổ trượt toàn trận):**
    - Quét toàn bộ trận đấu bằng cửa sổ trượt 30 giây với bước nhảy 1 giây ($[B, 30, 8576]$).
12. **`TR_S3_ENC` & `TR_S3_NORM` · Visual Encoder & LayerNorm:**
    - Kế thừa trọng số $\mathcal{W}_{\text{enc}}$, xuất 8 visual tokens, nén trung bình thành vector 768 chiều và chuẩn hóa qua LayerNorm.

#### Cụm `TR_S3_HEAD_BOX` · ĐẦU DÒ MỐC THỜI GIAN & PHÂN LOẠI ĐA LỚP
- **`TR_S3_MLP` · Hidden Projection MLP:**
  - Tầng ẩn thu hẹp số chiều từ 768 xuống 32 kết hợp hàm kích hoạt ReLU.
- **`TR_S3_MULTI` · Multi-Class Output Layer:**
  - Chiếu từ 32 chiều sang 18 lớp (gồm 17 lớp hành động bóng đá + 1 lớp phông nền).
- **`TR_S3_SOFTMAX` · Multi-Class Softmax Loss:**
  - **Đột phá then chốt:** Thay thế bài toán nhị phân cũ bằng bộ phân loại đa lớp Softmax giúp mô hình phân biệt sắc nét từng loại sự kiện, loại bỏ nhiễu nhầm lẫn giữa các pha bóng.
- **`TR_S3_EVAL` · Spotting Evaluation:**
  - Đo lường độ chính xác phát hiện mốc sự kiện bằng chỉ số mAP tại các dung sai thời gian 5s, 30s, 60s.
13. **`TR_S3_CKPT` · Trained Spotting Model $\mathcal{M}_{\text{spot}}$:**
    - Checkpoint mô hình dò mốc sự kiện hoàn chỉnh.
    - **Mũi tên đỏ đậm (`e_train_spot_to_inf`):** Bắn thẳng xuống **Bước 3** của Luồng Thực Nghiệm.

---

## 3. CHI TIẾT CÁC BƯỚC TRONG PHẦN B (LUỒNG THỰC NGHIỆM SUY LUẬN)

Đây là quy trình tự động khép kín khi nhận một **trận đấu bóng đá mới hoàn toàn** (tập Test hoặc Challenge) để sinh ra bản tường thuật chi tiết từ đầu đến cuối:

### `INF_INPUT` · Bước 1: Trận Đấu Kiểm Thử (Test Soccer Match)
- File vector Baidu 8576 chiều dài trọn vẹn 90 phút (1 fps) của trận đấu mới. Chưa hề có bất kỳ mốc thời gian hay nhãn dán nào.

### `INF_SLIDE` · Bước 2: Cửa Sổ Trượt Thời Gian (Temporal Sliding Windows)
- Cơ chế cửa sổ trượt 30 giây (bước nhảy 1 giây) quét liên tục dọc theo trục thời gian để bảo đảm bao phủ toàn bộ 90 phút không bỏ sót khoảnh khắc nào.

### `INF_SPOT` · Bước 3: Định Vị Mốc Sự Kiện (Action Spotting Inference)
- **Nạp mô hình Spotting đã huấn luyện $\mathcal{M}_{\text{spot}}$** từ Phần A.
- Đưa từng cửa sổ 30 giây qua mạng để tính toán phân phối xác suất đa lớp cho từng giây của trận đấu.

### `INF_NMS` · Bước 4: Lọc Bỏ Báo Động Giả (High-Confidence NMS Filter)
- **Chốt chặn chất lượng của DeLTA Lab:** **Xóa sạch toàn bộ những dự đoán có độ tin cậy $< 0.7$**.
- Áp dụng thuật toán triệt tiêu không cực đại (NMS) với cửa sổ 30 giây để gộp các dự đoán trùng lặp lân cận về một giây trung tâm duy nhất.
- **Kết quả:** Thu được tập hợp các mốc thời gian sự kiện chính xác tuyệt đối: $\mathcal{P} = \{t_0, t_1, \dots, t_n\}$.

### `INF_WINDOW` · Bước 5: Cắt Ngữ Cảnh Pha Bóng (Event Context Windowing)
- Tại mỗi mốc $t_i$ vừa tìm được ở Bước 4, trích xuất đoạn đặc trưng 30 giây xung quanh mốc: $[t_i - 15s, t_i + 15s]$ (gồm 15 giây chuẩn bị và 15 giây diễn tiến/kết thúc pha bóng).

### `INF_CAPT` · Bước 6: Tự Động Sinh Câu Bình Luận (Caption Generation Inference)
- **Nạp mô hình Captioning đã huấn luyện $\mathcal{M}_{\text{capt}}$** từ Phần A.
- Trích xuất 8 Visual Prefix Tokens từ đoạn ngữ cảnh 30 giây, nạp vào nanoGPT mồi bằng ký tự bắt đầu `":"`.
- **Greedy Autoregressive Sampling (top-k=1):** Dự đoán từ ngữ từng bước một (chọn từ có xác suất cao nhất) cho đến khi hoàn thiện câu văn bình luận.

### `INF_OUT` · Bước 7: Bản Bình Luận Hoàn Chỉnh (Generated Commentaries)
- Danh sách kết quả cuối cùng gồm các cặp thời gian và câu bình luận:
  - `00:14:22` $\rightarrow$ *"[PLAYER] ([TEAM]) strikes a powerful shot from outside the box..."*
  - `00:32:05` $\rightarrow$ *"A yellow card is shown to [PLAYER] for a reckless sliding tackle."*

### `INF_EVAL_CARD` & `WINNER_RIBBON` · Bước 8: Đánh Giá Thực Nghiệm & Kết Quả Vô Địch
- Bộ công cụ đánh giá chính thức `SoccerNet.Evaluation` đối chiếu kết quả sinh ra với bình luận thực tế tại dung sai 30 giây:
  - **METEOR@30s = 27.08** (Điểm số cao nhất bảng xếp hạng thế giới, vượt trội so với Baseline 19.17 và đội hạng nhì 21.25).
  - **BLEU-1 = 44.08** &nbsp;|&nbsp; **BLEU-2 = 25.13** &nbsp;|&nbsp; **CIDEr = 28.51**.
- Vinh danh giải pháp của **DeLTA Lab** đoạt giải **Quán quân thế giới (WINNER)** tại SoccerNet 2024 Challenge.
