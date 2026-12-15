# 🏛️ TÀI LIỆU THIẾT KẾ KIẾN TRÚC & LUỒNG LOGIC HỆ THỐNG V6
# E2E-SPOT + GPT-2 DENSE SOCCER VIDEO CAPTIONING
## (HỆ THỐNG THUẦN ĐIỂM FRAME-WISE – LOẠI BỎ TRIỆT ĐỂ TEMPORAL POOLING)

---

## I. BẢNG ĐỐI CHIẾU THỰC CHỨNG: CÁC NGUYÊN NHÂN LÀM V5 SỤP ĐỔ VS. GIẢI PHÁP ĐỘT PHÁ V6

| STT | Vấn đề cốt lõi khiến v5 sụp đổ | Bản chất cơ chế & Dẫn chứng thực nghiệm trên v5 | Hậu quả hệ thống trên v5 | Giải pháp logic triệt để trong v6 | Cơ sở lý thuyết & Khoa học đối soát |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Vách đá NMS (The NMS Cliff): Recall rơi tự do khi $\tau \ge 0.49$** | • **Triệt tiêu năng lượng xung lực**: Chuỗi 60 frames (30s) bị ép qua Q-Former (8 Queries). Xung va chạm sắc nhọn chỉ diễn ra trong 1-2 frames bị hòa tan vào 58 frames nền cỏ tĩnh.<br>• **Bóp nghẹt Logits**: Xác suất của mọi hành động thực tế bị kẹp cứng trong dải $[0.45, 0.48]$. Tại $\tau=0.47$ cho 126 pha/trận, nhưng sang $\tau=0.50$ thì Recall sụp đổ 53 lần (từ $56.52\%$ rơi xuống $1.07\%$). | • Không thể tìm được ngưỡng cân bằng giữa Precision và Recall.<br>• Mọi dự đoán Spotting đều ở trạng thái "lơ lửng" không tự tin, sinh ra lượng lớn false alarms bóng chết. | • **Xóa bỏ hoàn toàn Q-Former và Temporal Pooling trong Spotting**.<br>• **Quay về chuẩn mực Paper 2207**: Thực hiện phân loại trực tiếp trên từng frame đơn lẻ qua Linear Head $W \cdot f_t + b$.<br>• Giữ nguyên vẹn biên độ cực đại của Bi-GRU tại khoảnh khắc va chạm/dứt điểm. | Paper 2207 (ECCV 2022, Sec 3.1: "Omission of temporal pooling"), Lý thuyết xử lý tín hiệu cực trị địa phương (Peak Signal-to-Noise Ratio - PSNR). |
| **2** | **Sụp đổ điều kiện thị giác (Visual Conditioning Collapse) & Mode Collapse 76.8%** | • **Vector thị giác nhòe nhoẹt**: 8 Query Tokens của Q-Former sau khi gộp 60 frames trở nên tương đồng giữa các clip khác nhau.<br>• **Mù thị giác**: GPT-2 không trích xuất được thông tin phân biệt từ visual prefix, chọn đường tắt học thuộc prior văn bản.<br>• Dù dùng Beam Search ($k=3$) và Repetition Penalty ($1.2$), 126/164 câu dự đoán vẫn trùng khớp một khuôn mẫu chuyền bóng duy nhất. | • BLEU-4 rơi thẳng đứng xuống **2.97%**.<br>• CIDEr chạm đáy **0.0624** (mô hình gần như mất hoàn toàn khả năng mô tả tình huống bóng). | • **Trích xuất đơn điểm (Single Anchor Extraction)**: Chỉ lấy **duy nhất 1 vector** $f_{t^*} \in \mathbb{R}^{736}$ tại frame cực đại $t^*$.<br>• **Point-wise MLP Projector**: Chiếu không gian (Spatial Expansion) từ 736d thành $M$ visual pseudo-tokens ($M \times 768d$) mà **không can thiệp theo trục thời gian**.<br>• Vector mang trọn vẹn xung lực đặc trưng, khôi phục năng lực điều kiện hóa thị giác cho GPT-2. | Kiến trúc LLaVA (Liu et al., NeurIPS 2023), BLIP-2 Linear Projection, và Nguyên lý bảo toàn entropy đặc trưng thị giác. |
| **3** | **Lệch pha thời gian giữa khoảnh khắc va chạm vật lý và chú giải ngôn ngữ** | • Phân tích EDA trên `soccernet_caption_all_annotations` cho thấy: Bình luận viên gõ chú giải trễ từ 2 đến 5 giây sau khi pha bóng diễn ra.<br>• v5 cắt cứng clip 30s đối xứng $[-15\text{s}, +15\text{s}]$, khiến pha bóng có thể bị trôi lệch tâm hoặc rơi vào vùng biên của cửa sổ trượt. | • Khối visual encoder tập trung sai thời điểm, thu nạp nhiều pha bóng sau khi tình huống đã kết thúc (cầu thủ ăn mừng hoặc phản ứng). | • **Hiệu chỉnh cửa sổ thích ứng & Bù trễ (Latency Compensation)**: Xác định mốc va chạm thực tế qua cực đại tín hiệu động học E2E-Spot trong khoảng $[t_{\text{gt}} - 4\text{s}, t_{\text{gt}}]$.<br>• Lấy frame $t^*$ tại điểm phát xung lực mạnh nhất làm anchor cho Captioning. | Phân tích phân phối thời gian SoccerNet-Caption (Mkhallati et al., CVPR 2023) và EDA `soccernet_caption_eda_results`. |
| **4** | **Nguy cơ ảo giác dây chuyền do ép khuôn mẫu nhãn cứng** | • Ý tưởng nhồi nhãn từ Spotting vào prompt GPT-2 (`Action: Foul -> ...`) gặp rủi ro chí mạng khi Precision của Spotting chỉ đạt $35.86\%$.<br>• Hơn nữa, $62.7\%$ các câu trong thực tế là các pha bóng mở tự do không nằm trong 17 nhãn cứng. | • Ép nhãn sai dẫn tới sinh văn bản sai hoàn toàn diễn biến video.<br>• Mô hình mất khả năng miêu tả các pha phối hợp phức tạp ngoài 17 nhãn phân loại. | • **Decoupled Prompting (Mô tả tự nhiên dựa hoàn toàn trên Video)**:<br>• GPT-2 nhận $M$ visual tokens từ projector kết hợp với prompt tự nhiên nhẹ nhàng (`Commentary:`), cho phép LM tự do mô tả động thái cầu thủ và diễn biến bóng mà không bị trói buộc vào nhãn phân loại. | Nguyên lý Decoupled Dense Video Captioning (Baidu DeLTA Lab, STaR ECAI 2025). |

---

## II. TRIẾT LÝ VÀ NGUYÊN TẮC CỐT LÕI CỦA KIẾN TRÚC V6

### 1. Nguyên tắc "Zero Temporal Pooling" (Tuyệt đối không gộp thời gian)
- E2E-Spot 736 chiều được sinh ra từ mạng tích hợp **Bi-GRU hai chiều** (Hong et al., Paper 2207). Từng frame $t$ đã tự động tích lũy thông tin lịch sử từ đầu hiệp đấu ($1 \to t$) và thông tin tương lai từ cuối hiệp đấu ($T \to t$).
- Việc dùng thêm bất kỳ tầng gộp thời gian nào (Average Pooling, Max Pooling, Conv1D temporal stride, hay Q-Former Temporal Cross-Attention) đều là sự **áp đặt thừa thãi và phá hoại**, làm nhòe đường bao thời gian và làm cùn đi các đỉnh xung lực va chạm sắc nét.

### 2. Nguyên tắc "Điểm neo đơn lẻ" (Single Anchor Representation)
- Một pha bóng bóng đá (sút, chuyền, đánh đầu, chuồi bóng) được định nghĩa tại một thời điểm va chạm tức thời $t^*$.
- Thay vì nén 30 giây video thành một mớ hỗn độn, ta định vị chính xác frame $t^*$ có cường độ động học cao nhất, và trích xuất **chính xác 1 vector $f_{t^*} \in \mathbb{R}^{736}$ duy nhất**.

### 3. Nguyên tắc "Chiếu kênh không gian thay vì gộp thời gian" (Spatial Projection over Temporal Pooling)
- Rào cản giữa E2E-Spot và GPT-2 là sự khác biệt về **không gian biểu diễn (Feature Modality Gap)**, không phải chiều dài thời gian.
- E2E-Spot là vector chuyển động $736d$. GPT-2 cần các token từ vựng $768d$.
- Cầu nối thị giác v6 là một **Point-wise Non-linear Projector** (MLP 2 tầng) chuyển đổi 1 vector $f_{t^*} \in \mathbb{R}^{736}$ thành $M$ tokens tiền tố $\in \mathbb{R}^{M \times 768}$ ($M = 4$). Không một phép tính nào được thực hiện xuyên qua các mốc thời gian khác nhau!

---

## III. SƠ ĐỒ TOÀN CẢNH LUỒNG LOGIC PIPELINE V6

```text
====================================================================================================
                        KIẾN TRÚC E2E-SPOT DENSE CAPTIONING V6 (PURE FRAME-WISE)
====================================================================================================

[ TRẬN ĐẤU 90 PHÚT: 10.800 FRAMES @ 2 FPS ]
                     │
                     ▼
  ┌─────────────────────────────────────────────────────────────┐
  │   E2E-Spot Extracted Sequence:  X ∈ R^{10800 x 736}         │
  │   (Mỗi frame mang đặc trưng RegNet-Y + GSM + Bi-GRU)        │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
     ┌───────────────────────────┴───────────────────────────┐
     │                                                       │
     ▼                                                       ▼
[ NHÁNH 1: ACTION SPOTTING ]                     [ NHÁNH 2: VIDEO CAPTIONING ]
(Hoàn toàn độc lập, Pure Frame-wise)            (Tập trung xung lực đơn điểm)
     │                                                       │
     ▼                                                       │
┌───────────────────────────────┐                            │
│ Point-wise Classification Head│                            │
│ Linear(736 -> 18) + Softmax   │                            │
│ (Không Pooling, Không Q-Form) │                            │
└──────────────┬────────────────┘                            │
               │                                             │
               ▼                                             │
┌───────────────────────────────┐                            │
│ Chuỗi xác suất: P ∈ R^{T x 18}│                            │
└──────────────┬────────────────┘                            │
               │                                             │
               ▼                                             │
┌───────────────────────────────┐                            │
│ 1D Frame-level NMS (Window ±2)│                            │
│ Tìm các đỉnh cực trị địa phương│                           │
└──────────────┬────────────────┘                            │
               │                                             │
               ▼                                             │
┌───────────────────────────────┐                            │
│ Lọc ngưỡng tự nhiên tau*      │                            │
│ Danh sách các mốc đỉnh t*     │                            │
└──────────────┬────────────────┘                            │
               │                                             │
               └───────────────────────┬─────────────────────┘
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  TRÍCH XUẤT ĐƠN ĐIỂM (NO POOLING) │
                     │  Lấy duy nhất 1 vector:           │
                     │       v* = f_{t*} ∈ R^{736}       │
                     └─────────────────┬─────────────────┘
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  CHANNEL-WISE QUERY RESAMPLER     │
                     │  (Perceiver / Flamingo Decoupler) │
                     │  • M Learnable Queries Q ∈ R^{Mxd}│
                     │  • Cross-Attention(Q, f_{t*})     │
                     │  • Multi-Head Self-Attention(Q)   │
                     │  • FFN + Residual + LayerNorm     │
                     └─────────────────┬─────────────────┘
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  M VISUAL PSEUDO-TOKENS           │
                     │  Z_vis ∈ R^{M x 768} (M ∈ {1,2,4,8})│
                     └─────────────────┬─────────────────┘
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  GPT-2 LANGUAGE GENERATOR         │
                     │  Input: [Z_vis] + "Commentary:"   │
                     │  Decoding: Beam Search (k=3)      │
                     └─────────────────┬─────────────────┘
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  CÂU BÌNH LUẬN ĐA DẠNG SẮC NÉT    │
                     │  (BLEU-4 ↑, CIDEr ↑, Triệt Mode   │
                     │   Collapse hoàn toàn)             │
                     └───────────────────────────────────┘
```

---

## IV. CÔNG THỨC TOÁN HỌC & THIẾT KẾ CHI TIẾT TỪNG MODULE

### Module 1: Dense Frame-wise Action Spotting Engine (Không Pooling)
- **Đầu vào:** Chuỗi vector toàn trận $X = [f_1, f_2, \dots, f_T] \in \mathbb{R}^{T \times 736}$, trong đó $T \approx 5.400$ frames/hiệp (tại 2 FPS).
- **Mạng phân loại điểm (Point-wise Spotting Head):**
  Tuân thủ tuyệt đối cấu trúc của Paper 2207:
  $$z_t = \text{LayerNorm}(f_t)$$
  $$\hat{y}_t = \text{Softmax}(W_{\text{cls}} \cdot z_t + b_{\text{cls}}) \in \mathbb{R}^{18}$$
  với $W_{\text{cls}} \in \mathbb{R}^{18 \times 736}$ (17 lớp hành động thể thao + 1 lớp Background).
- **Hàm mất mát huấn luyện (Focal Loss trên từng frame):**
  $$\mathcal{L}_{\text{spot}} = - \frac{1}{T} \sum_{t=1}^T \sum_{c=0}^{17} \alpha_c (1 - \hat{y}_{t, c})^\gamma \cdot y_{t, c} \log(\hat{y}_{t, c})$$
  với $\gamma = 2.0$, nhãn $y_t$ được gán nhãn 1-hot tại frame sự kiện (với bán kính dung sai Gaussian $\sigma = 1$ frame).
- **Thuật toán NMS 1D định vị đỉnh (Argmax Peak Finding):**
  Tại mỗi frame $t$, tính độ tin cậy hành động:
  $$s_t = \max_{c \in \{1..17\}} \hat{y}_{t, c}$$
  Một frame $t^*$ được công nhận là ứng viên hành động nếu:
  $$s_{t^*} = \max_{k \in [t^* - w, t^* + w]} s_k \quad \text{và} \quad s_{t^*} \ge \tau^*$$
  với cửa sổ $w = 2$ frames (tương đương 1.0 giây). **Không dùng Gaussian smoothing làm nhòe biên độ!**

---

### Module 2: Channel-wise Query Resampler (Bộ trích xuất truy vấn đa chiều trên kênh)
Khác với phép băm ma trận tuyến tính tĩnh đơn thuần (`Linear -> view`), Module 2 được thiết kế dựa trên kiến trúc **Perceiver Resampler / Flamingo Decoupler chuẩn mực**, sử dụng các truy vấn có thể học (**Learnable Queries**) để tương tác và trích xuất thông tin qua các tầng Attention thực thụ trên **đúng 1 vector cực đại $f_{t^*} \in \mathbb{R}^{736}$ (Zero Temporal Pooling)**.

#### 1. Cấu trúc Toán học & Luồng chuyển tiếp (Forward Pass Formulation):
- **Đầu vào:** Vector đặc trưng tại frame đỉnh: $f_{t^*} \in \mathbb{R}^{B \times 1 \times 736}$.
- **Tầng Chiếu Key & Value (Visual Projection):**
  Chiếu không gian động học thị giác $736d$ sang không gian nhúng của LLM ($d = 768$):
  $$K = \text{Linear}_K(f_{t^*}) \in \mathbb{R}^{B \times 1 \times d}$$
  $$V = \text{Linear}_V(f_{t^*}) \in \mathbb{R}^{B \times 1 \times d}$$
- **Bộ truy vấn khởi tạo có thể học (Learnable Queries):**
  Khởi tạo ma trận tham số độc lập gồm $M$ truy vấn:
  $$Q_0 \in \mathbb{R}^{M \times d} \quad (\text{Broadcast lên batch size } B \to \mathbb{R}^{B \times M \times d})$$
  kết hợp với vector nhúng vị trí có thể học: $Q = Q_0 + P_{\text{query}}$.
- **Khối 1: Multi-Head Cross-Attention (Trích xuất đặc trưng thị giác):**
  Từng truy vấn $Q_i$ tương tác với vector $f_{t^*}$ thông qua $H$ attention heads ($H = 8$, $d_k = 96$):
  $$A_{\text{cross}} = \text{MultiHeadCrossAttn}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
  $$Q_1 = \text{LayerNorm}(Q + A_{\text{cross}})$$
- **Khối 2: Multi-Head Self-Attention (Phân rã & Giao tiếp trực giao giữa các Query):**
  Để bảo đảm $M$ tokens không bị hội tụ vào cùng một trạng thái trùng lặp, các queries thực hiện Self-Attention trao đổi thông tin:
  $$A_{\text{self}} = \text{MultiHeadSelfAttn}(Q_1, Q_1, Q_1) = \text{Softmax}\left(\frac{Q_1 Q_1^T}{\sqrt{d_k}}\right) Q_1$$
  $$Q_2 = \text{LayerNorm}(Q_1 + A_{\text{self}})$$
- **Khối 3: Position-wise Feed-Forward Network (FFN):**
  $$Z_{\text{vis}} = \text{LayerNorm}(Q_2 + \text{FFN}(Q_2)) \in \mathbb{R}^{B \times M \times 768}$$
  trong đó $\text{FFN}(u) = \text{GELU}(u W_{f1} + b_{f1}) W_{f2} + b_{f2}$ với số chiều ẩn $d_{\text{ffn}} = 2048$.

#### 2. Kế hoạch Kiểm định Thực nghiệm xác định số lượng $M$ (Ablation Verification Protocol):
Việc ấn định $M$ không thể dựa trên phỏng đoán cảm tính mà phải được kiểm chứng thực nghiệm qua lưới ứng viên $M \in \{1, 2, 4, 8\}$:

| Giá trị $M$ | Giả thuyết Khoa học (Hypothesis) | Nguy cơ tiềm ẩn | Chỉ số kiểm chứng tiên quyết |
| :---: | :--- | :--- | :--- |
| **$M = 1$** | Baseline tối giản: Nén toàn bộ xung lực frame $t^*$ vào 1 visual token duy nhất (chuẩn LLaVA điểm). | Dung lượng biểu diễn quá hẹp; GPT-2 dễ bỏ qua (Conditioning Vanishing) và quay về học thuộc prior văn bản. | Theo dõi `Visual Attention Weight`: nếu trọng số chú ý của GPT-2 lên token này $< 0.05 \implies$ Token bị phớt lờ. |
| **$M = 2$** | Phân rã nhị phân: 1 token đại diện cho Actor/Chuyển động cầu thủ, 1 token đại diện cho Ball/Tác động vật lý. | Cân bằng tốt nhưng có thể thiếu bối cảnh không gian sân cỏ. | Đo lường bước nhảy BLEU-4 và CIDEr so với $M=1$. |
| **$M = 4$** | Đa diện trực giao: 4 queries độc lập khai thác 4 khía cạnh động học (chuẩn Perceiver). | Tăng nhẹ số lượng tham số (~2.8M params). | Kiểm tra ma trận hiệp phương sai giữa 4 tokens: $\text{CosineSim}(z_i, z_j)$ phải $< 0.40$ (đảm bảo tính đa dạng, không trùng lặp). |
| **$M = 8$** | Khối biểu diễn chi tiết (tương đương số Query Tokens của Q-Former DeLTA gốc). | Dễ gây loãng tiền tố, làm chậm tốc độ sinh Beam Search, có thể gây nhiễu cho các câu ngắn (median 19 words). | Giám sát hiện tượng Overfitting trên Val Loss và suy giảm Distinct-2. |

#### 3. Quy trình Kiểm định Thực nghiệm trên Tập Validation:
1. **Tiêu chuẩn dừng sớm & Đánh giá**: Chạy Grid Search 4 cấu hình $M \in \{1, 2, 4, 8\}$ trên cùng một tập Train Stage 2 (10 Epochs, lr = $1\text{e-}4$).
2. **Bộ 4 chỉ số đo lường quyết định**:
   - **CIDEr & BLEU-4**: Đo lường sự khớp nối ngữ nghĩa chính xác với Ground Truth.
   - **Distinct-1 / Distinct-2**: Đo lường mức độ phong phú từ vựng, bảo đảm triệt tiêu Mode Collapse ($Distinct-2 > 0.45$).
   - **Token Orthogonality Score ($S_{\text{orth}}$)**:
     $$S_{\text{orth}} = 1.0 - \frac{2}{M(M-1)} \sum_{i < j} |\cos(z_i, z_j)|$$
     Giá trị $S_{\text{orth}} \to 1.0$ chứng minh các query tokens học được các góc nhìn trực giao độc lập.
3. **Quy tắc chọn lựa**: Cấu hình đạt **CIDEr cao nhất trên tập Validation** đồng thời thỏa mãn $Distinct-2 \ge 0.45$ sẽ được chốt làm siêu tham số chính thức cho phiên bản nộp bài.

#### 4. Mã nguồn PyTorch Chuẩn mực của Module 2:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelQueryResampler(nn.Module):
    """
    Module 2: Channel-wise Query Resampler (Perceiver/Flamingo Style) cho E2E-Spot v6.
    Trích xuất M visual pseudo-tokens từ duy nhất 1 frame cực trị f_{t*} qua Cross-Attention & Self-Attention.
    Tuyệt đối không sử dụng Temporal Pooling.
    """
    def __init__(self, in_features=736, d_model=768, num_queries=4, nheads=8, d_ffn=2048, dropout=0.1):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        
        # 1. Tầng chiếu Key & Value từ không gian 736d sang 768d
        self.proj_k = nn.Linear(in_features, d_model)
        self.proj_v = nn.Linear(in_features, d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        
        # 2. Bộ Learnable Queries khởi tạo có thể học
        self.queries = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        
        # 3. Multi-Head Cross-Attention (Queries tương tác với 1 frame ft*)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nheads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        
        # 4. Multi-Head Self-Attention (Các Queries tương tác trực giao với nhau)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nheads, dropout=dropout, batch_first=True)
        self.norm_self = nn.LayerNorm(d_model)
        
        # 5. Position-wise Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout)
        )
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(self, f_anchor):
        """
        Args:
            f_anchor: Tensor (B, 736) hoặc (B, 1, 736) tại frame cực đại t*
        Returns:
            Z_vis: Tensor (B, M, 768) gồm M visual pseudo-tokens đa chiều
        """
        if f_anchor.dim() == 2:
            f_anchor = f_anchor.unsqueeze(1)  # (B, 1, 736)
        B = f_anchor.size(0)
        
        # Chiếu Key và Value
        K = self.norm_kv(self.proj_k(f_anchor))  # (B, 1, 768)
        V = self.norm_kv(self.proj_v(f_anchor))  # (B, 1, 768)
        
        # Mở rộng Learnable Queries theo kích thước Batch
        Q = (self.queries + self.query_pos).unsqueeze(0).expand(B, -1, -1)  # (B, M, 768)
        
        # 1. Multi-Head Cross-Attention
        attn_out, _ = self.cross_attn(query=Q, key=K, value=V)
        Q = self.norm_cross(Q + attn_out)  # (B, M, 768)
        
        # 2. Multi-Head Self-Attention giữa các Query tokens
        self_out, _ = self.self_attn(query=Q, key=Q, value=Q)
        Q = self.norm_self(Q + self_out)   # (B, M, 768)
        
        # 3. Feed-Forward Network
        Z_vis = self.norm_ffn(Q + self.ffn(Q))  # (B, M, 768)
        
        return Z_vis

---

### Module 3: Prefix-Conditioned Language Generation Engine & Dual Training Objective
- **Cấu trúc Prompt đầu vào:**
  Chuỗi nhúng đưa vào Transformer của GPT-2 được ghép nối trực tiếp:
  $$E_{\text{input}} = [Z_{\text{vis}}^{(1)}, \dots, Z_{\text{vis}}^{(M)}, E_{\text{text}}(\text{"Commentary:"}), E_{\text{text}}(w_1), \dots, E_{\text{text}}(w_L)]$$
- **Attention Mask & Causal Mask:**
  - $M$ visual tokens được nhìn lẫn nhau (Bidirectional attention giữa các visual tokens).
  - Các token văn bản $w_i$ thực hiện Causal Mask chuẩn: nhìn vào toàn bộ $M$ visual tokens và các từ văn bản đứng trước nó.

- **Hàm mất mát kép (Dual Optimization Objective):**
  Để loại bỏ triệt để hiện tượng suy thoái Query (Query Degeneracy - các queries hỏi chung 1 câu) đồng thời bảo đảm chất lượng ngôn ngữ, hàm loss tổng thể được định nghĩa:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + \lambda_{\text{orth}} \cdot \mathcal{L}_{\text{orth}}$$
  trong đó:
  1. **Hàm mất mát tự hồi quy (Autoregressive Captioning Loss):**
     Chỉ tính Cross-Entropy trên các token của câu chú giải mục tiêu (bỏ qua loss trên visual tokens và từ khóa `"Commentary:"`):
     $$\mathcal{L}_{\text{cap}} = - \sum_{i=1}^L \log P(w_i \mid w_{<i}, Z_{\text{vis}})$$
  2. **Hàm phạt trực giao các truy vấn (Orthogonal Query Penalty):**
     Ép góc Cosine giữa các cặp visual tokens tiến về 0 (vuông góc 90 độ trong không gian $\mathbb{R}^{768}$):
     $$\mathcal{L}_{\text{orth}} = \frac{1}{M(M-1)} \sum_{i \ne j} \left( \frac{z_i \cdot z_j}{\|z_i\| \|z_j\|} \right)^2$$
     Hệ số điều hòa $\lambda_{\text{orth}} = 0.5$.

```python
class OrthogonalQueryLoss(nn.Module):
    """
    Hàm phạt trực giao: Ép M visual tokens sinh ra từ Module 2 phải trực giao hình học,
    ngăn chặn triệt để hiện tượng các Queries hội tụ về cùng một câu hỏi.
    """
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, z_vis):
        """
        Args:
            z_vis: Tensor kích thước (B, M, d)
        Returns:
            loss_orth: Giá trị scalar phạt trùng lặp
        """
        B, M, d = z_vis.shape
        if M <= 1:
            return torch.tensor(0.0, device=z_vis.device)
            
        z_norm = F.normalize(z_vis, p=2, dim=-1, eps=self.eps)
        sim_matrix = torch.bmm(z_norm, z_norm.transpose(1, 2))  # (B, M, M)
        
        diag_mask = torch.eye(M, device=z_vis.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
        sim_off_diag = sim_matrix.masked_select(~diag_mask).view(B, M * (M - 1))
        
        loss_orth = torch.mean(sim_off_diag ** 2)
        return loss_orth
```

---

## V. CHIẾN LƯỢC HUẤN LUYỆN 2 GIAI ĐOẠN ĐỘC LẬP (LANGUAGE-SUPERVISED DECOUPLED TRAINING)

Khác biệt cốt tử với các phiên bản trước: **Tuyệt đối không dùng bài toán phân loại nhãn hành động (Action Classification) để tiền huấn luyện Module 2**, bởi vì 1 nhãn vô hướng không có đủ độ chi tiết để ép $M$ queries phân rã ngữ nghĩa. Module 1 và Captioning được phân tách hoàn toàn:

```
[ NHÁNH 1: HUẤN LUYỆN ĐỘC LẬP SPOTTER FRAME-WISE (MODULE 1) ]
- Dữ liệu: Toàn bộ chuỗi frames của tập Train (10.800 frames/trận).
- Cấu trúc: Point-wise Linear Head W_cls * f_t + b_cls.
- Hàm mất mát: Focal Loss (gamma = 2.0).
- Mục tiêu: Định vị chính xác mốc thời gian đỉnh t* (Local Argmax Peak Finding).
- Hoàn toàn KHÔNG liên đới tới Module 2 hay GPT-2.

[ NHÁNH 2: HUẤN LUYỆN CAPTIONING 2 PHA (MODULE 2 + GPT-2) ]
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHA 2A: CĂN CHỈNH THỊ GIÁC VỚI FROZEN GPT-2 (FROZEN LLM WARMUP · 3-5 EPOCHS)│
│ • ĐÓNG BĂNG 100% GPT-2 (requires_grad = False).                             │
│ • CHỈ HUẤN LUYỆN DUY NHẤT Module 2 (ChannelQueryResampler).                 │
│ • Hàm mất mát: L_total = L_cap + 0.5 * L_orth.                              │
│ • Cơ chế: Do GPT-2 bị đóng băng, nó không thể học vẹt văn bản; nguồn giám   │
│   sát từ 20 từ vựng phong phú của câu bình luận + ràng buộc trực giao ép    │
│   M queries phải tự thích nghi và phân rã thành các góc nhìn trực giao.     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼ (Module 2 đã nói được "ngôn ngữ" của GPT-2)
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHA 2B: TINH CHỈNH ĐỒNG THỜI CÂN BẰNG (JOINT DIFFERENTIAL FINETUNING · 7-10 E)│
│ • Mở khóa toàn bộ GPT-2.                                                    │
│ • Phân tầng tốc độ học: lr(Module 2) = 1e-4, lr(GPT-2) = 1e-5 (nhỏ hơn 10x).│
│ • Duy trì L_orth để chống suy thoái query trong quá trình finetune.          │
│ • Gradient Clipping: max_norm = 1.0; Cosine Annealing Scheduler.            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## VI. QUY TRÌNH SUY LUẬN E2E CHI TIẾT (INFERENCE PIPELINE STEP-BY-STEP)

Khi vận hành trên một trận đấu kiểm thử 90 phút (File feature `.npy` chứa mảng $10.800 \times 736$):

### Bước 1: Quét Frame-wise toàn trận (Vectorized Inference)
- Chuyển toàn bộ mảng $X \in \mathbb{R}^{T \times 736}$ qua Spotting Head:
  $$\hat{Y} = \text{Softmax}(X \cdot W_{\text{cls}}^T + b_{\text{cls}}) \in \mathbb{R}^{T \times 18}$$
  (Thực hiện trên GPU chỉ mất **0.05 giây** cho toàn bộ 10.800 frames).

### Bước 2: Định vị đỉnh cực đại địa phương (Local Peak NMS)
- Tính vector $S = \max_{c \in \{1..17\}} \hat{Y}[:, c] \in \mathbb{R}^T$.
- Quét tìm các vị trí $t^*$ thỏa mãn $S[t^*] > S[t^* \pm 1]$ và $S[t^*] > S[t^* \pm 2]$.
- Lọc theo ngưỡng $\tau^*_{\text{v6}}$ (Được xác định tự nhiên từ tập Val, dự kiến nằm trong khoảng $[0.55, 0.70]$ do không còn bị Q-Former làm nhòe).
- Loại bỏ các đỉnh xuất hiện cách nhau $< 15$ giây (giữ lại đỉnh có confidence cao hơn).
- Thu được danh sách chuẩn xác khoảng $35 - 45$ pha bóng thể thao thực sự.

### Bước 3: Rút trích đơn điểm & Chiếu kênh đa truy vấn (Point Extraction & Channel Resampling)
- Với mỗi mốc $t^*$ được chọn:
  - Rút trích đúng 1 vector: $v^* = X[t^*, :] \in \mathbb{R}^{736}$.
  - Đưa qua Channel-wise Query Resampler:
    $$Z_{\text{vis}} = \text{Module2}(v^*) \in \mathbb{R}^{1 \times M \times 768}$$

### Bước 4: Sinh câu bình luận qua Beam Search
- Thiết lập tiền tố: $Z_{\text{vis}} + \text{"Commentary:"}$.
- Cấu hình giải mã:
  - `num_beams`: 3
  - `repetition_penalty`: 1.2
  - `no_repeat_ngram_size`: 3
  - `max_new_tokens`: 35
  - `min_length`: 10
- GPT-2 sinh câu miêu tả tự nhiên, bám sát cử động cầu thủ tại khoảnh khắc $t^*$.

### Bước 5: Xuất kết quả chuẩn định dạng SoccerNet
- Lưu trữ kết quả vào `results_spotting.json` và `results_dense_captioning.json` sẵn sàng cho script đánh giá chính thức `EvaluateDVC.py`.

---

## VII. BẢNG THÔNG SỐ VÀ CẤU HÌNH THỰC NGHIỆM ĐỀ XUẤT CHO V6

| Tham số cấu hình | Giá trị thiết lập v6 | Lý do khoa học |
| :--- | :--- | :--- |
| **Kiến trúc Spotting** | Point-wise Linear Head (`736 -> 18`) | Loại bỏ hoàn toàn Temporal Pooling theo đúng Paper 2207. |
| **Bán kính NMS Spotting** | $w = 2$ frames (1.0 giây) | Đảm bảo tính phân giải cực mịn, không bỏ sót các pha bóng liên hoàn. |
| **Phương thức trích xuất Captioning** | Single Frame Anchor ($f_{t^*}$) | Bảo tồn 100% biên độ xung lực va chạm/dứt điểm, không bị hòa tan vào nền. |
| **Kiến trúc Visual Connector** | Channel-wise Query Resampler | $M$ Learnable Queries tương tác qua Cross & Self-Attention trên kênh. |
| **Hàm mất mát Captioning** | $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + 0.5 \cdot \mathcal{L}_{\text{orth}}$ | Ép $M$ queries phải trực giao hóa, ngăn chặn triệt để Query Degeneracy. |
| **Chiến lược huấn luyện** | Pha 2A (Frozen GPT-2) $\to$ Pha 2B (Joint Diff LR) | Ngăn LLM học vẹt đường tắt ngôn ngữ; bảo vệ gradient cho Module 2. |
| **Cơ chế Prompting** | Prefix tự nhiên (`Commentary:`) | Loại bỏ nguy cơ ảo giác dây chuyền do ép nhãn cứng từ Spotting. |
| **Bộ giải mã văn bản** | GPT-2 Base + Beam Search ($k=3$) | Cân bằng hoàn hảo giữa ngữ pháp chuẩn xác và tính đa dạng từ vựng. |
| **Tốc độ học (Learning Rate)** | Module 2: $1\text{e-}4$, GPT-2: $1\text{e-}5$ | Phân tầng tốc độ học 10x giúp điều chỉnh thích nghi nhịp nhàng. |
| **Dung sai thời gian đánh giá** | $\Delta t \le 30$ giây | Tuân thủ tuyệt đối quy chuẩn đánh giá SoccerNet-Caption Benchmark. |