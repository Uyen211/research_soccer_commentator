# 📚 Thư Mục Nghiên Cứu (`e2e-spot/research`)

Thư mục này được chia thành 2 nhóm rõ ràng theo giai đoạn nghiên cứu:

---

## 1. [`01_current_alignment_research/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research) — ⭐ Nghiên Cứu Hiện Tại (Chuyển đổi E2E-Spot Chuẩn $\to$ Ngữ Nghĩa GPT-2)
Tập trung giải quyết nút thắt cốt lõi trên bộ E2E-Spot trích xuất chuẩn (`736d @ 2.0833 FPS`, cửa sổ `20s / 43 frames`): làm sao chuyển đổi đặc trưng hành động thành biểu diễn ngữ nghĩa điều kiện hóa tốt cho GPT-2.
* [`01_phan_tich_tham_khao_chatgpt.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/01_phan_tich_tham_khao_chatgpt.md): Khảo sát tham khảo tư duy từ ChatGPT *(cần đọc kèm bản phản biện số 02 do thiếu context dữ liệu SoccerNet-Caption)*.
* [`02_nghien_cuu_doc_lap_8_papers_va_phan_bien.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/02_nghien_cuu_doc_lap_8_papers_va_phan_bien.md): **Báo cáo nghiên cứu độc lập chính** — phân tích chi tiết cả 8 paper, phản biện thẳng 5 điểm sai/lệch bối cảnh của ChatGPT, phân tích lý thuyết vì sao Q-Former là đủ và cách thiết kế hàm mất mát 2 giai đoạn.
* [`papers/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers): 8 bài báo PDF gốc (BLIP-2, VideoCLIP, ActionCLIP, LocoMotion, TeachText, MotionGPT, Mavors, CogniGPT) và bản chuyển đổi Markdown tại [`papers/md/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/01_current_alignment_research/papers/md).

---

## 2. [`02_archive_v5_legacy/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/02_archive_v5_legacy) — Lưu Trữ Nghiên Cứu Cũ Thời v5
> [!WARNING]
> Các tài liệu trong thư mục này được viết trong giai đoạn xử lý thất bại của **v3–v5** (khi bộ E2E-Spot cũ bị trích xuất lỗi `conv2`, `FPS = 2.0`). Chỉ giữ lại để lưu trữ lịch sử, không dùng làm căn cứ cho thiết kế mới.
