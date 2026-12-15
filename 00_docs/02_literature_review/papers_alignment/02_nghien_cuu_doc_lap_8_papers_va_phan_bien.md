# 🔬 NGHIÊN CỨU ĐỘC LẬP: ĐÁNH GIÁ 8 PAPER (`paper-2`) & PHẢN BIỆN PHÂN TÍCH CHATGPT (`phantich.md`)

> **Tài liệu nguồn đã đọc & đối chiếu trực tiếp:**
> - Phân tích tham khảo từ ChatGPT: [`01_phan_tich_tham_khao_chatgpt.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/01_phan_tich_tham_khao_chatgpt.md)
> - 8 bài báo đã chuyển sang Markdown bằng PyMuPDF tại [`papers/md/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md):
>   1. **BLIP-2 (ICML 2023):** [`li23q.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/li23q.md)
>   2. **VideoCLIP (EMNLP 2021):** [`2021.emnlp-main.544.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/2021.emnlp-main.544.md)
>   3. **ActionCLIP (IEEE TNNLS 2025):** [`wang2025aclip.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/wang2025aclip.md)
>   4. **LocoMotion (ACCV 2024):** [`2410.12018v2.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/2410.12018v2.md)
>   5. **TeachText (ICCV 2021):** [`Croitoru_TeachText_CrossModal_Generalized_Distillation_for_Text-Video_Retrieval_ICCV_2021_paper.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/Croitoru_TeachText_CrossModal_Generalized_Distillation_for_Text-Video_Retrieval_ICCV_2021_paper.md)
>   6. **MotionGPT (NeurIPS 2023):** [`NeurIPS-2023-motiongpt-human-motion-as-a-foreign-language-Paper-Conference.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/NeurIPS-2023-motiongpt-human-motion-as-a-foreign-language-Paper-Conference.md)
>   7. **Mavors (2025):** [`2504.10068v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/2504.10068v1.md)
>   8. **CogniGPT (2025):** [`2509.24943v2.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md/2509.24943v2.md)
> - Bằng chứng nội bộ dự án: [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md), [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md).

---

## 0. CHỐT RÕ BỐI CẢNH BÀI TOÁN CỦA TA (ĐỂ SO SÁNH CÔNG BẰNG)

Trước khi đọc từng paper, cần ghim chặt 4 ràng buộc thực tế của dự án **SoccerCommentator (E2E-Spot $\to$ GPT-2)**:
1. **Đầu vào là Frozen Offline Feature:** Chuỗi `43 × 736` (`20s @ 2.0833 FPS`) đã trích xuất sẵn từ `RegNet-Y 200MF + GSM (conv1) + 1-layer Bi-GRU` (pretrain ImageNet-1K, train end-to-end spotting). **Không can thiệp lại pixel ảnh thô**, và **mỗi frame `736d` đã chứa sẵn ngữ cảnh 2 chiều từ Bi-GRU** (cửa sổ 100 frames $\approx 48\text{s}$).
2. **Dữ liệu thật là SoccerNet-Caption:** **`471` trận đấu, `~36,894` câu bình luận**, gồm **15 lớp nhãn** trong `Labels-caption.json` (nhãn bóng sống `""` chiếm `62.69%`), và **toàn bộ tên riêng đã ẩn danh** (`[PLAYER]`, `[TEAM]`, `[COACH]`, `[REFEREE]`).
3. **Đặc tính đã chứng minh ở V2:** E2E-Spot rất cô đặc (`Eff Ratio = 58.59%`, gấp 4x Baidu), tách hành động sân cỏ tốt hơn Baidu (`Linear Probing 3-Action Macro-F1 = 0.6522` vs `0.5246`), nhưng có hình học khác Baidu (`CKA = 0.3510`, `high_impact = 0.2936`) và dao động răng cưa theo từng `0.48s`.
4. **Bộ giải mã & Tài nguyên:** `GPT-2` (~124M params, nhận visual soft-prefix `[Z_video; E_text]`), huấn luyện trên GPU hạn chế (Kaggle T4 / Colab) — không có cụm hàng trăm A100/A800.

---

## 1. PHÂN TÍCH ĐỘC LẬP TỪNG PAPER TRONG `paper-2/`

### 1.1. BLIP-2 (ICML 2023) — `li23q.pdf`
- **Bài toán gốc:** Bootstrapping Vision-Language Pre-training kết nối **frozen image encoder** với **frozen LLM** để làm Image Captioning, VQA và Image-Text Retrieval với chi phí thấp.
- **Dataset & Đầu vào:** `129M` cặp ảnh–caption (COCO, Visual Genome, CC3M, CC12M, SBU, 115M LAION400M + lọc CapFilt). Đầu vào là patch embeddings tĩnh từ `CLIP ViT-L/14` (`257 × 1024`) hoặc `EVA-CLIP ViT-g/14`.
- **Cơ chế xử lý:** Đề xuất **Q-Former** (`188M` params, khởi tạo từ `BERT_base`, `32` learnable queries × `768d`, cross-attention mỗi 2 block) huấn luyện **2 giai đoạn**:
  - *Stage 1 (Representation Learning):* Nối với frozen image encoder, tối ưu đồng thời 3 loss dùng chung trọng số nhưng khác **self-attention mask**: **ITC** (unimodal mask, chọn max similarity giữa 32 query và `[CLS]` text), **ITG** (multimodal causal mask ép query rút đủ thông tin để tự sinh caption), và **ITM** (bidirectional mask + hard negative mining).
  - *Stage 2 (Generative Learning):* Nối `Linear` chiếu `32` query thành **soft visual prompts** ghép trước text đưa vào frozen LLM (`OPT` hoặc `FlanT5`).
- **Kết quả chính:** Zero-shot VQAv2 `65.0%` (vượt Flamingo-80B `56.3%` dù ít hơn `54×` tham số huấn luyện); NoCaps CIDEr `121.6`; Flickr TR@1 `97.6` / IR@1 `89.7`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐⭐⭐⭐ (Sát nhất về tư duy)**
  - *Điểm ăn khớp:* Cùng kiến trúc lõi **frozen visual encoder $\to$ Q-Former bottleneck $\to$ soft visual prefix cho decoder LLM**. Quan trọng nhất: BLIP-2 chứng minh **chỉ dùng caption generation loss là không đủ để bắc cầu khoảng cách phương thức (modality gap)** — chính Stage 1 (ITC + ITM + ITG) mới là thứ ép các query học rút thông tin *có nghĩa ngôn ngữ*.
  - *Điểm khác cần lưu ý:* `QFormerVideoPooling` trong code gốc DeLTA-Lab **không phải Q-Former đầy đủ của BLIP-2** — nó chỉ là 4 tầng `TransformerDecoderLayer` thuần không có nhánh Text Transformer và không có ITC/ITM/ITG! Ngoài ra, BLIP-2 có `129M` ảnh và dùng LLM 2.7B–11B đóng băng, còn ta chỉ có `~37k` câu bóng đá ẩn danh với `GPT-2 124M`, nên ở Stage 2 ta nên **warmup đóng băng GPT-2 rồi mở khóa fine-tune nhẹ** (không giữ đóng băng cứng vĩnh viễn) để GPT-2 học đúng cú pháp bình luận `[PLAYER]/[TEAM]`.

---

### 1.2. VideoCLIP (EMNLP 2021) — `2021.emnlp-main.544.pdf`
- **Bài toán gốc:** Pre-training tương phản (Contrastive) cho Zero-shot Video–Text Understanding (Text-Video Retrieval, Multiple-Choice VideoQA, Action Segmentation, Action Step Localization). *Không làm Caption Generation.*
- **Dataset & Đầu vào:** `1.1M` video hướng dẫn **HowTo100M** (~6.5 phút/video, ~110 cặp clip–ASR/video). **Đầu vào cực giống ta:** dùng **frozen offline video feature S3D (`512d @ 1 FPS`)** trích sẵn $\to$ `1-layer MLP + GELU` chiếu sang `768d` $\to$ 6 tầng Video Transformer (`BERT_base`), song song 12 tầng Text Transformer (`BERT_base`), lấy `AvgPool` làm global embedding.
- **Cơ chế xử lý:**
  1. **Overlapped Video–Text Clips:** Không ép clip video và câu thoại trùng khít start/end mà lấy một đoạn video dài ngẫu nhiên `3–32s` chồng lấn quanh mốc câu thoại — giải quyết hiện tượng **Low Relevance Temporal Alignment** (con người nói và làm hành động lệch pha thời gian nhau).
  2. **Retrieval-Augmented Hard Negative Mining:** Cuối mỗi epoch, dùng FAISS gom cụm `k=32` video giống nhau về mặt ngữ nghĩa vào cùng 1 batch (`|B|=512`) để biến các clip gần giống nhau thành **hard negatives** cho InfoNCE loss.
- **Kết quả chính:** YouCook2 Retrieval Zero-shot R@1 `22.7` / Fine-tuned `32.2` (vượt các phương pháp supervised trước đó); MSR-VTT QA FT `92.1%`; COIN Action Segmentation FT `68.7%`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐⭐⭐⭐ (Cực sát cho Stage 1 Alignment)**
  - *Điểm ăn khớp:* (1) Cũng dùng **frozen offline video feature** (`S3D 512d` $\approx$ `E2E-Spot 736d`) + `MLP + GELU` chiếu sang `768d`; (2) Vấn đề **lệch pha giữa lời nói và hành động** của HowTo100M giống hệt SoccerNet-Caption (BLV bình luận lệch vài giây so với động tác sân cỏ, đã thấy rõ ở Notebook 08 v2); (3) **Hard Negative Mining** (gom các pha bóng dễ nhầm: sút vs chuyền, phạt góc vs đá phạt, hoặc các clip trong cùng trận đấu vào chung batch contrastive) là kỹ thuật rẻ, thực tế và đánh thẳng vào điểm yếu ngữ nghĩa của E2E-Spot.
  - *Điểm khác:* VideoCLIP dùng `AvgPool` cho bài toán retrieval/matching — nếu đưa thẳng 1 vector `AvgPool` vào GPT-2 sẽ mất cấu trúc diễn biến, nên ta chỉ mượn **temporal jitter/overlap + hard-negative InfoNCE** cho Stage 1, giữ `8` query tokens cho GPT-2.

---

### 1.3. ActionCLIP (IEEE TNNLS 2025) — `wang2025aclip.pdf`
- **Bài toán gốc:** Nhận diện hành động video (Action Recognition — phân loại & Zero-shot/Few-shot trên Kinetics-400, UCF-101, HMDB-51, Charades) bằng cách chuyển phân loại số nguyên thành **Video–Text Matching**.
- **Dataset & Đầu vào:** Video RGB thô `224×224` (`8/16/32` frames) trên Kinetics-400 (~240k video, 400 lớp), khởi tạo từ **CLIP ViT-B/16 hoặc B/32** (đã pretrain 400M cặp ảnh–text).
- **Cơ chế xử lý:** Quy trình **"Pre-train, Adapt, Fine-tune"**:
  - **KL-Divergence Contrastive Loss** thay cho Cross-Entropy 1-positive chuẩn (vì trong 1 batch nhiều video cùng chung 1 nhãn hành động $\to$ có nhiều positive hợp lệ).
  - **Textual Adapter:** Mở rộng tên lớp cụt ngủn bằng `K=18` prompt templates (*"a video of [action]"*, tăng `+0.54%`).
  - **Post-network Visual Adapter:** Thử `MeanP`, `Conv1D`, `LSTM`, `Transf` (6 tầng + residual) đặt *sau* encoder gốc. Kết quả ablation: `Transf` tăng `+1.25%`, còn sửa bên trong/trước encoder (`Joint`, `Shift`) tụt mạnh `-2.74% / -5.38%` do *catastrophic forgetting*.
- **Kết quả chính:** Kinetics-400 Top-1 **`83.8%`** (ViT-B/16, 32 frames, multi-view); multimodal supervision tăng `+2.91%` so với unimodal linear classifier; đóng băng cả 2 encoder làm tụt `-6.15%`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐⭐ (Tham khảo có chọn lọc về Loss & Adapter)**
  - *Điểm khác căn bản:* ActionCLIP khởi đầu từ **CLIP (đã align text cực tốt nhưng mù thời gian)** nên cần gắn temporal adapter để học thời gian; bài toán của ta **ngược lại** — E2E-Spot **đã giỏi thời gian (`GSM + Bi-GRU`) nhưng chưa align text**. Ngoài ra ActionCLIP chỉ phân loại 400 nhãn đóng, không sinh câu tự do.
  - *2 bài học kỹ thuật đáng mượn:* (1) **KL-divergence multi-positive contrastive loss** rất hữu ích nếu ta dùng nhãn lớp hoặc caption gần nghĩa trong batch (tránh việc InfoNCE chuẩn phạt oan hai pha sút bóng cùng loại trong cùng 1 batch); (2) **Residual post-network adapter** giúp chuyển đổi biểu diễn mà không phá vỡ cấu trúc động học sẵn có của E2E-Spot.

---

### 1.4. LocoMotion (ACCV 2024) — `2410.12018v2.pdf`
- **Bài toán gốc:** Học biểu diễn Video–Language **nhạy chuyển động (motion-focused)** vì các bộ web dataset (WebVid, YT-Temporal) bị *spatial-focused* (`82%–87%` caption đoán được chỉ bằng danh từ tĩnh). Đánh giá trên Text-to-Video Retrieval thiên động tác (SSv2-Template/Label, FineGym-99/288, HumanML3D, EPIC-Kitchens Verbs).
- **Dataset & Đầu vào:** 20% WebVid-2M (video RGB thô `224×224`, 4 frames train / 12 frames test) + ~70k vật thể cắt sẵn tạo từ Stable Diffusion (1203 lớp LVIS). Backbone: `BEiT-Base` + `BERT-Base` (9 tầng text + 3 tầng cross-modal).
- **Cơ chế xử lý:** Dán vật thể giả dịch chuyển & xoay theo 3 keyframes lên video thô $\to$ sinh mô tả công thức từ tham số chuyển động (tốc độ, hướng, quãng đường, góc xoay) $\to$ dùng **Vicuna-13B Verb-Variation Paraphrasing** để chuyển động từ thô thành động từ tự nhiên $\to$ huấn luyện với **3 loss: VTC + VTM + Video-Conditioned MLM**.
- **Kết quả chính:** Trên 25% SSv2-Template, R@1 tăng từ `46.6` $\to$ `52.3` (+Generated Motion) $\to$ `55.2` (+Motion Desc) $\to$ **`60.9`** (+Verb Paraphrasing, tổng `+14.3` R@1); khi fine-tune với chỉ 10% dữ liệu tăng `+13.3%`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐ (KHÔNG thể áp dụng trực tiếp — chỉ lấy tư duy động từ & 3 loss)**
  - *Phản biện trực tiếp:* ChatGPT xếp LocoMotion là **ưu tiên #1**, nhưng thực tế bài này **lệch pha về điều kiện đầu vào**: toàn bộ đóng góp cốt lõi của LocoMotion (dán vật thể tổng hợp lên pixel video + sinh caption từ tọa độ) **không thể thực hiện được** trên feature `.npy` `736d` đã đóng băng! Hơn nữa, E2E-Spot không bị bệnh *spatial-focused* như WebVid — nó vốn đã là đặc trưng chuyên chuyển động.
  - *Thứ duy nhất học được:* (1) Tổ hợp **VTC + VTM + V-MLM**; (2) Nhận thức rằng **động từ hành động (`verb`)** mới là cầu nối cốt lõi giữa chuyển động và câu bình luận (nếu tạo hard negative cho bóng đá, nên đối lập các *động từ/hành động* gần nhau như *shoots / crosses / clears / saves / tackles*).

---

### 1.5. TeachText (ICCV 2021) — `Croitoru_TeachText...pdf`
- **Bài toán gốc:** **Text–Video Retrieval** trên 7 benchmark (MSR-VTT, MSVD, DiDeMo, LSMDC, ActivityNet, VaTeX, QuerYD). *Không làm Caption Generation.*
- **Dataset & Đầu vào:** Offline multi-modal video experts (appearance, motion, audio...) + tập hợp nhiều pre-trained text embeddings (`w2v`, `mt_grovle`, `openai-gpt`, `gpt2-large`, `gpt2-xl`, `gpt2-xl-F`).
- **Cơ chế xử lý:** Train nhiều Teacher retrieval dùng các text encoder khác nhau, rồi chưng cất **ma trận tương đồng chéo $S_k \in \mathbb{R}^{B \times B}$** (trung bình $\Phi$) sang 1 Student duy nhất bằng **Huber Loss** (`L = L_r + L_d`). Lúc inference bỏ toàn bộ Teacher $\to$ **zero overhead**.
- **Kết quả chính:** Tăng đều trên cả 4 kiến trúc (MoEE, CE, MMT, CE+); VD trên MSR-VTT 1k-A, MoEE tăng từ `41.6` $\to$ `43.4` (geometric mean R1-R5-R10), bão hòa sau 3 teachers; fine-tune text embedding trên caption đích (`gpt2-xl-F`) đem lại lợi ích rõ rệt.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐⭐ (Ý tưởng phụ rất thông minh cho giai đoạn nâng cao)**
  - *Điểm không phù hợp nếu áp dụng máy móc:* Train 3–5 teacher chỉ để đổi text encoder cho retrieval rồi mới đem đi captioning là quá cồng kềnh.
  - *Góc nhìn sáng tạo (Privileged Information Distillation — điều ChatGPT bỏ sót):* Vì ta **có sẵn Baidu feature (`8576d`) ở tập Train** nhưng muốn **bỏ hoàn toàn Baidu ở lúc Inference**, ta có thể lấy **DeLTA-Lab (Baidu)** (hoặc ma trận similarity video–caption của Baidu) làm **Teacher đặc quyền lúc train**, chưng cất ma trận tương đồng (hoặc phân phối logit GPT-2) sang **Student dùng thuần E2E-Spot `736d`**, rồi vứt hẳn Baidu khi triển khai thực tế!

---

### 1.6. MotionGPT (NeurIPS 2023) — `NeurIPS-2023-motiongpt...pdf`
- **Bài toán gốc:** Mô hình thống nhất xử lý đa tác vụ **3D Human Motion** (Text-to-Motion, Motion-to-Text, Motion Prediction, Motion In-between) bằng cách coi chuyển động như một "ngoại ngữ".
- **Dataset & Đầu vào:** **HumanML3D** (`14,616` chuỗi, `44,970` mô tả) và **KIT** (`3,911` chuỗi). Đầu vào là **tọa độ/vận tốc/góc xoay khớp xương 3D sạch của 1 người duy nhất**.
- **Cơ chế xử lý:** 3 giai đoạn: (1) Train **VQ-VAE** (Conv1D downsample $l=4$, codebook `512 × 512`, `150k` steps) biến chuỗi 3D thành discrete token IDs; (2) Mở rộng từ điển của **Flan-T5-Base (220M)** với 512 motion tokens và tiếp tục pre-train `300k` steps; (3) Instruction tuning `300k` steps trên >1000 prompts (8–64 GPU V100).
- **Kết quả chính:** HumanML3D Motion-to-Text đạt BLEU@4 `12.47`, CIDEr `29.2` (vượt TM2T `7.00` / `16.8`).
- **So với bài toán của ta — Mức độ phù hợp: ⭐ (Không phù hợp — không nên làm)**
  - *Lý do:* (1) E2E-Spot `736d` mã hóa toàn cảnh sân bóng 22 cầu thủ + bóng + máy quay, không phải bộ xương 3D sạch 1 người — ép lượng tử hóa vào 512 mã rời rạc sẽ làm mất chi tiết nặng và dễ sập codebook; (2) Đòi hỏi mở rộng vocabulary + pre-train lại 600k steps trên 8 V100 với T5 encoder-decoder, hoàn toàn không khớp bài toán và tài nguyên của ta.

---

### 1.7. Mavors (2025) — `2504.10068v1.pdf`
- **Bài toán gốc:** Xây dựng **Multimodal LLM (7B)** hiểu video dài và captioning chi tiết (DREAM-1K, Video-MME, TempCompass, EventHallusion...) mà không mất chi tiết không gian hay tính liên tục thời gian.
- **Dataset & Đầu vào:** **Video RGB thô** (chia chunk `F=16` frames) và ảnh độ phân giải động. Huấn luyện trên **`~198 triệu` mẫu** (Stage 1: 127M, Stage 1.5: 52M, Stage 2: 19M + DPO) bằng **`416` GPU A800-80GB** (~276 giờ).
- **Cơ chế xử lý:** `Intra-chunk Vision Encoder` (3D Conv + SigLIP ViT + 2x2 pooling) $\to$ `Inter-chunk Feature Aggregator (IFA)` (3 tầng Causal Transformer với **Chunk-level RoPE `C-RoPE`** gắn timestamp thực) $\to$ `MLP Projector` $\to$ `Qwen2.5-7B`. Huấn luyện 4 chặng: Stage 1 (chỉ train IFA + Projector, đóng băng Vision & LLM) $\to$ Stage 1.5 (mở Vision) $\to$ Stage 2 (mở toàn bộ, `lr` bộ thị giác nhỏ hơn `1/10` LLM) $\to$ Stage 3 (DPO chống lặp/không dừng khi sinh caption).
- **Kết quả chính:** Mavors-7B đạt `DREAM-1K = 39.4` (vượt GPT-4o `39.2` và Qwen2.5-VL-7B `32.6`), `TempCompass = 77.4`, `EventHallusion = 73.5`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐⭐ (Không áp dụng kiến trúc, nhưng học được 2 kỹ thuật nhỏ cực hay)**
  - *Không áp dụng được:* Toàn bộ nhánh 3D Conv + SigLIP ViT + 198M mẫu + 416 A800 đều dành cho pixel video thô ở quy mô công nghiệp.
  - *2 ý tưởng nhỏ chuyển giao được ngay:* (1) **Tư duy tách Stage 1 (đóng băng LLM, chỉ train bộ tổng hợp thời gian + Projector) trước khi mở LLM**; (2) **Mã hóa vị trí theo timestamp tương đối (`C-RoPE` / relative time embedding `[-10s .. +10s]`)** thay cho chỉ số cứng `0..42` để Q-Former nhận biết tường minh frame nào trước/sau mốc `t*`.

---

### 1.8. CogniGPT (2025) — `2509.24943v2.pdf`
- **Bài toán gốc:** **Training-free LLM Agent** cho VideoQA trên **video cực dài (3–41 phút)** (EgoSchema, Video-MME long, NExT-QA, MovieChat) nhằm giảm số frame phải xử lý và khử ảo giác.
- **Dataset & Đầu vào:** Video RGB thô dài hàng chục phút + câu hỏi QA. Gọi trực tiếp các mô hình khổng lồ: **GPT-4** (làm 2 agent MPA & AVA), **EVA-CLIP-8B** và **LLaVA-NeXT**.
- **Cơ chế xử lý:** Vòng lặp tương tác giữa `Multi-Granular Perception Agent (MPA)` (chọn 3 hành động: Divergent Search dùng watershed trên cosine similarity, Temporal Focus dùng K-means, Spatial Focus dùng VQA) và `Active Verification Agent (AVA)` (tự sinh 2–3 câu hỏi kiểm chứng chéo loại ảo giác).
- **Kết quả chính:** EgoSchema `69.2%` chỉ dùng `11.2` frames; Video-MME long `54.7%` (`18.3` frames); NExT-QA `76.8%`; MovieChat `95.3%`.
- **So với bài toán của ta — Mức độ phù hợp: ⭐ (Lệch hoàn toàn bài toán)**
  - *Lý do:* Đây là hệ thống Agent gọi API GPT-4 + VLM lớn nhiều vòng tại thời điểm suy luận cho bài toán QA video 40 phút — không liên quan đến bài toán chuyển đổi frozen feature `736d` sang đầu vào GPT-2. *(Chỉ ghi nhận khái niệm Watershed Peak Selection ở góc độ lọc đỉnh đa dạng — khá gần ý tưởng NMS).*

---

## 2. PHẢN BIỆN ĐỘC LẬP CÁC LUẬN ĐIỂM CỦA CHATGPT (`phantich.md`)

### 2.1. Những điểm ChatGPT SAI DO THIẾU CONTEXT DỰ ÁN (Cần loại bỏ/đính chính ngay)

1. **Hiểu sai cỡ tập dữ liệu gấp ~100 lần (*Mục 8, dòng 863*):**
   - ChatGPT viết: *"Bạn có 395 sự kiện, trong đó chỉ 255 mẫu train và 140 mẫu test... Đây là lượng dữ liệu khá hạn chế"*.
   - **Sự thật:** `395` sự kiện chỉ là mẫu phân tầng của Notebook 07/08 để giải phẫu đặc trưng; **SoccerNet-Caption thực tế có `471` trận đấu và `~36,894` câu bình luận**! Với ~25k–30k mẫu train, ta hoàn toàn đủ dữ liệu để huấn luyện bài bản `Adapter + Q-Former + Alignment + GPT-2` (không phải tình huống 255 mẫu như ChatGPT tưởng).
2. **Không biết SoccerNet-Caption đã ẩn danh thực thể (*Mục 7, dòng 838–848*):**
   - ChatGPT cảnh báo E2E-Spot không đáp ứng được *"Tên cầu thủ cụ thể, Cầu thủ thuộc đội nào, Số áo"*.
   - **Sự thật:** Toàn bộ caption của SoccerNet-Caption đều đã được ẩn danh thành `[PLAYER]`, `[TEAM]`, `[COACH]`, `[REFEREE]`. Bài toán **không yêu cầu đoán tên riêng hay số áo**; nó chấm điểm khả năng mô tả đúng **hành động, diễn biến, vị trí/kết quả pha bóng** — đúng sở trường mà E2E-Spot vượt Baidu `+12.8%` Macro-F1!
3. **Đề xuất thêm `Temporal Transformer / TCN` trước `Q-Former` mà quên mất `Bi-GRU` (*Mục 5.1*):**
   - ChatGPT đề xuất chuỗi `E2E-Spot -> Feature Adapter -> Temporal Transformer/TCN -> Q-Former -> GPT-2`.
   - **Phản biện:** Mỗi vector `736d` của E2E-Spot **đã là đầu ra của `1-layer Bi-GRU` trên cửa sổ `100 frames` (~48s) gối đầu 50%** — tức là nó *đã* có tương tác thời gian 2 chiều sâu giữa các frame, khác hẳn frame ảnh tĩnh của CLIP (ActionCLIP) hay S3D độc lập (VideoCLIP). Chồng thêm cả `Temporal Transformer` lẫn `4-layer Q-Former` sẽ dễ gây thừa tham số/overfit. Hợp lý hơn là đi từ **`Non-linear Adapter (MLP + LayerNorm + GELU)` + `Q-Former`**, chỉ thêm `Conv1D` / `1–2 layer Temporal Transformer` như một nhánh ablation so sánh.
4. **Xếp `LocoMotion` làm ưu tiên số #1 (*Mục 9*):**
   - Như đã phân tích ở mục 1.4, sáng tạo chính của `LocoMotion` là can thiệp pixel thô + dán vật thể giả — **không dùng được với frozen `.npy` `736d`** và cũng giải quyết sai bệnh (E2E-Spot vốn đã giỏi chuyển động, không bị *spatial-focused*). Ưu tiên #1 và #2 thực sự phải là **BLIP-2** và **VideoCLIP**.
5. **Nhầm `4` nhóm giải phẫu làm nhãn cho `Auxiliary Event Loss` (*Mục 5.3*):**
   - ChatGPT đề xuất dùng 4 nhóm (`open_play`, `high_impact`, `set_piece`, `contextual`), trong khi `Labels-caption.json` có sẵn **15 lớp nhãn chi tiết** (mà `classifying.py` của DeLTA-Lab vốn đã tận dụng). Dùng thẳng 15 lớp nhãn gốc giàu thông tin hơn nhiều so với gộp về 4 nhóm.

### 2.2. Những luận điểm ĐÚNG & GIÁ TRỊ của ChatGPT (Nên tiếp thu)

1. **Phản biện sắc bén về CKA:** `CKA = 0.3510` với Baidu chỉ chứng tỏ E2E-Spot có hình học khác Baidu, *không tự đồng nghĩa* E2E-Spot cách xa GPT-2. Đánh giá cuối cùng bắt buộc phải đo trên chính chất lượng sinh caption (`METEOR`, `CIDEr`, `BLEU-4`).
2. **Phân biệt rõ *Embedding Alignment* vs *Visual Soft-Prefix Conditioning*:** DeLTA-Lab không dùng cross-attention trong GPT-2 mà ghép `[Z_video; E_text]` vào causal self-attention. Vì vậy mục tiêu của Q-Former là tạo ra **8 soft tokens điều kiện hóa tốt cho GPT-2**, chứ không phải ép vector video trùng 100% vector từ vựng.
3. **Tách rạch ròi *Kiến trúc* (Q-Former / Perceiver) vs *Mục tiêu huấn luyện* (ITC / ITM / Event CE / Caption CE):** Bản thân Q-Former chỉ là bộ nén; **chính hàm mất mát ở Stage 1 mới tạo ra ngữ nghĩa ngôn ngữ**.
4. **Ý tưởng Ablation `Pre-event (Q1–Q4)` vs `Post-event (Q5–Q8)` Queries:** Có cơ sở thực chứng trực tiếp từ $\alpha_{\text{open\_play}} = +0.0711$ của Notebook 08 v2 — rất gọn, dễ thử và có giá trị nghiên cứu riêng cho bài toán bình luận bóng đá.

---

## 3. TỔNG HỢP BẢNG XẾP HẠNG THAM KHẢO & LỘ TRÌNH THỰC TẾ CHO DỰ ÁN

| Hạng | Paper | Mức độ liên quan | Ý tưởng CỐT LÕI nên trích xuất vào dự án của ta |
| :---: | :--- | :---: | :--- |
| **#1** | **BLIP-2** (ICML 2023) | ⭐⭐⭐⭐⭐ | **Huấn luyện 2 giai đoạn:** Stage 1 dạy Q-Former căn chỉnh ngữ nghĩa (`ITC + ITM/Classifying`) trên frozen visual feature; Stage 2 nối soft-prefix vào LLM (warmup đóng băng GPT-2 $\to$ mở khóa fine-tune nhẹ). |
| **#2** | **VideoCLIP** (EMNLP 2021) | ⭐⭐⭐⭐⭐ | Xử lý **frozen offline feature** (`MLP + GELU`), **temporal overlap/jitter** (chống lệch pha lời nói–hành động) và **Hard Negative Mining** từ các pha bóng dễ nhầm / cùng trận đấu cho Contrastive Loss. |
| **#3** | **ActionCLIP** (TNNLS 2025) | ⭐⭐⭐ | **KL-divergence multi-positive contrastive loss** (tránh phạt oan các mẫu cùng sự kiện trong batch) & **Residual post-network adapter**. |
| **#4** | **TeachText** (ICCV 2021) | ⭐⭐⭐ | *(Giai đoạn nâng cao)* **Privileged Information Distillation:** dùng Baidu-DeLTA-Lab làm Teacher lúc train (chưng cất ma trận tương đồng / logit) sang Student thuần E2E-Spot, rồi bỏ hẳn Baidu lúc inference. |
| **#5** | **Mavors** (2025) | ⭐⭐ | **Relative timestamp positional encoding** (`-10s .. +10s` quanh tâm `t*`) thay cho chỉ số `0..42` cứng, và phân tầng learning rate khi mở khóa LLM. |
| **#6** | **LocoMotion** (ACCV 2024) | ⭐⭐ | Chỉ lấy tư duy **nhấn mạnh động từ hành động** khi xây hard negative (không dùng dán vật thể tổng hợp). |
| **#7** | **MotionGPT** (NeurIPS 2023) | ⭐ | Không phù hợp (feature toàn cảnh 22 người không hợp VQ-VAE 512 mã; chi phí T5 quá lớn). |
| **#8** | **CogniGPT** (2025) | ⭐ | Không phù hợp (Agent GPT-4 + VLM cho VideoQA 40 phút, lệch hoàn toàn bài toán). |

### Kiến nghị hướng đi thực tế nhất (tinh gọn, không vẽ vời):
1. **Baseline B0 (Chuẩn hóa mốc so sánh):** Chạy nguyên bản **DeLTA-Lab trên E2E-Spot chuẩn** (chỉ sửa `FPS_eff = 25/12`, `window_size = 20s` / `43 frames`, `max_len >= 64`, `IC != proj_size`) với `classifying` 15 lớp + `QFormerVideoPooling` + `GPT-2` để có con số chuẩn thật trên tập Val (~37k captions).
2. **Nâng cấp trọng tâm 1 (Stage 1 Alignment kiểu BLIP-2 + VideoCLIP):** Giữ `Non-linear Residual Adapter (736 -> 768)` + `Q-Former` (`8` queries, relative timestamp PE `[-10s, +10s]`), bổ sung **Video–Text Contrastive Loss (ITC với Hard Negatives / KL multi-positive)** kết hợp `Classifying 15 lớp` sử dụng sentence embedding từ chính text encoder nhẹ (ví dụ GPT-2 frozen hoặc BERT/MiniLM) để dạy Q-Former *nhìn động tác ra ngữ nghĩa*.
3. **Nâng cấp trọng tâm 2 (Stage 2 Warmup + Ablation mục tiêu):** Đóng băng GPT-2 warmup `Adapter + Q-Former` vài epoch rồi mới Joint Finetuning (`lr_visual = 5x–10x lr_gpt2`, Early Stopping theo Val, Beam Search `k=3`), sau đó mới làm ablation cho: (a) `Pre/Post-event Queries` (`Q1–Q4` vs `Q5–Q8`), (b) `T = 16s / 20s / 30s` và `[-12s, +8s]`, và (c) nếu cần đẩy trần điểm cao hơn nữa, thử **Privileged Distillation từ Baidu Teacher** kiểu TeachText.

---

## 4. PHÂN TÍCH LÝ THUYẾT: TẠI SAO Q-FORMER LÀ ĐỦ CHO E2E-SPOT & CÁCH SỬ DỤNG HÀM MẤT MÁT ĐỂ TẠO NGỮ NGHĨA

### 4.1. Tại sao về mặt lý thuyết, Q-Former (kèm Residual Adapter) là ĐỦ về năng lực biểu diễn cho E2E-Spot?

1. **Thông tin hành động cốt lõi ĐÃ CÓ SẴN trong chuỗi `43 × 736` (không cần trích lại từ pixel):**
   - Thực nghiệm NB07 v2 và NB08 v2 chứng minh chuỗi E2E-Spot `20s` đã phân tách tuyến tính 3 nhóm hành động đạt **`Macro-F1 = 0.7363`** và có mật độ chiều hữu hiệu **`58.59%`** (gấp 4x Baidu). Nghĩa là bài toán đặt ra cho tầng chuyển đổi **không phải là đi tìm thông tin hành động bị mất**, mà là **tổ chức lại (re-organize), lọc nhiễu răng cưa `0.48s` và chiếu phi tuyến** các khái niệm hành động đã có sang không gian ngữ nghĩa mà GPT-2 đọc được.
2. **Cơ chế toán học của Q-Former vừa giải quyết chọn lọc thời gian, vừa giải quyết ánh xạ phi tuyến:**
   - **Self-Attention giữa `K` queries (`K = 8` hoặc `16`):** Cho phép các query "phân công" nhau đọc các khía cạnh khác nhau của pha bóng (giai đoạn dẫn nhập, hành động chính, kết quả, phản ứng) thay vì cùng sập về một giá trị trung bình như Mean Pooling.
   - **Cross-Attention** $A = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V$ vào chuỗi `43 × 768` đã gắn **Relative Timestamp PE (`[-10s, +10s]`)**: Chọn đúng các frame mang đỉnh hành động và bỏ qua các bước răng cưa vô nghĩa mà vẫn giữ trọn cấu trúc trước–sau.
   - **Khối FFN phi tuyến (`Linear -> GELU -> Linear`) qua 4 tầng:** Đủ sức biểu diễn (*universal function approximation* trên miền 736D) để gỡ rối không gian trạng thái ẩn Bi-GRU (`CKA = 0.3510` với Baidu) và uốn nó về không gian embedding `768D` của GPT-2.
3. **Nguyên lý Cổ chai Thông tin (Information Bottleneck — BLIP-2):**
   - Nén `43 × 736` (`31,648` giá trị) xuống `8 × 768` (`6,144` giá trị) buộc Q-Former phải vứt bỏ nhiễu cục bộ (góc máy, rung lắc từng `0.48s`) và chỉ giữ đúng phần thông tin có ích nhất cho hàm mất mát ngôn ngữ.
4. **Giới hạn trung thực về mặt lý thuyết:**
   - Q-Former **đủ** để biến E2E-Spot thành *visual soft-prefix* giàu ngữ nghĩa cho mọi diễn biến **hành động sân cỏ** (sút, chuyền, phạt góc, thẻ phạt, cản phá...). Nó **không thể** tự sinh ra thông tin vốn không tồn tại trong `736d` (như thông số ngoài sân/lịch sử trận đấu ở nhóm `contextual`).

### 4.2. Bản chất Q-Former là bộ nén — vậy sử dụng HÀM MẤT MÁT thế nào để tạo ra ngữ nghĩa ngôn từ?

Nếu chỉ dùng duy nhất **Caption Cross-Entropy Loss** ($\mathcal{L}_{\text{cap}}$) qua GPT-2 ngay từ đầu, gradient đi ngược qua 12 tầng GPT-2 tới 8 visual tokens sẽ bị yếu đi và GPT-2 dễ đi đường tắt bằng **language prior** (học thuộc câu mẫu phổ biến và phớt lờ Q-Former).

Do đó, ta sử dụng hàm mất mát theo **2 giai đoạn rõ ràng**:

#### Giai đoạn 1 — Semantic Alignment Pre-training (chỉ train `Adapter + Q-Former`, CHƯA ghép GPT-2)
Mục tiêu là buộc `8` query output $Z_i = [z_{i,1}, \dots, z_{i,8}]$ học trực tiếp **ngữ nghĩa hành động + ngữ nghĩa câu bình luận**:
1. **Video–Text Contrastive Loss ($\mathcal{L}_{\text{ITC}}$ — tạo ngữ nghĩa ngôn từ):**
   - Dùng một **Frozen Text Encoder nhẹ** (VD: `all-MiniLM-L6-v2` hoặc `BERT-base`/`CLIP Text` đóng băng) để mã hóa câu bình luận thật $y_i$ thành vector ngữ nghĩa $t_i$.
   - Tính điểm tương đồng **kiểu BLIP-2**: $\text{sim}(Z_i, t_i) = \max_{k \in \{1..8\}} \cos(\text{proj}(z_{i,k}), t_i)$ — lấy `max` qua 8 queries để *mỗi query được phép chuyên về 1 ý* thay vì ép cả 8 query giống hệt nhau.
   - Tối ưu bằng **InfoNCE / KL-Divergence multi-positive** (ActionCLIP) kết hợp **Hard Negatives** từ các pha bóng dễ nhầm hoặc cùng trận đấu (VideoCLIP).
2. **Event Classification Loss ($\mathcal{L}_{\text{cls}}$ — bảo toàn ranh giới 15 lớp `Labels-caption.json`):**
   - Giống `classifying.py` của DeLTA-Lab trên **đủ 15 lớp nhãn gốc** (có cân bằng trọng số lớp / label smoothing nhẹ), đảm bảo Q-Former không đánh mất ưu thế tách hành động (`0.7363`) vốn có của E2E-Spot.
3. *(Tùy chọn)* **Query Diversity / Orthogonal Loss ($\mathcal{L}_{\text{orth}}$):**
   - Phạt nhẹ $\frac{1}{K(K-1)}\sum_{a \neq b} (\hat{z}_a^\top \hat{z}_b)^2$ nếu quan sát thấy 8 query có xu hướng sập về giống nhau.

$$\mathcal{L}_{\text{Stage1}} = \mathcal{L}_{\text{ITC}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} \quad (+ \lambda_{\text{orth}} \mathcal{L}_{\text{orth}})$$

#### Giai đoạn 2 — Generative Prefix Conditioning với GPT-2
Nối `Adapter + Q-Former` (đã có trọng số từ Stage 1) qua tầng chiếu `proj` vào `GPT-2` dưới dạng `8` soft-prefix tokens `[Z_video; ":"; E_text]`, tối ưu **Caption Cross-Entropy Loss** ($\mathcal{L}_{\text{cap}}$, chỉ tính trên token văn bản `x[:, FT:, :]`):
- **Pha 2A (Warmup — Khóa GPT-2, ~2–3 epochs):** Chỉ cập nhật `Adapter + Q-Former + proj` bằng $\mathcal{L}_{\text{cap}}$. Bước này ép Q-Former "dịch" các vector ngữ nghĩa ở Stage 1 sang đúng ngôn ngữ soft-prompt mà GPT-2 hiểu được, chặn triệt để GPT-2 học vẹt.
- **Pha 2B (Joint Fine-tuning — Mở khóa GPT-2, Early Stopping theo Val):** Mở khóa GPT-2 với tốc độ học phân tầng (`lr_visual = 5x–10x lr_gpt2`) để GPT-2 học đúng văn phong bóng đá ẩn danh (`[PLAYER]`, `[TEAM]`), đồng thời giữ thêm một thành phần phụ nhỏ làm **mỏ neo chống quên ngữ nghĩa**:

$$\mathcal{L}_{\text{Stage2B}} = \mathcal{L}_{\text{cap}} + 0.1\,\mathcal{L}_{\text{ITC}} \quad (\text{hoặc } 0.1\,\mathcal{L}_{\text{cls}})$$

