# 📚 Trung Tâm Tài Liệu Kỹ Thuật (`00_docs/`)

Thư mục này tập trung toàn bộ tài liệu nghiên cứu, thiết kế kiến trúc, đánh giá thực nghiệm và nhật ký tiến trình của dự án **SoccerCommentator**:

1. [`00_onboarding/`](./00_onboarding/):
   * [`READING_GUIDE.md`](./00_onboarding/READING_GUIDE.md): Lộ trình đọc 6 chặng cho người mới.
   * [`RESEARCH_ROADMAP.md`](./00_onboarding/RESEARCH_ROADMAP.md): Lộ trình đọc hiểu & phản biện chuỗi suy luận nghiên cứu.
   * [`KAGGLE_SOP.md`](./00_onboarding/KAGGLE_SOP.md): Cẩm nang kỹ thuật Kaggle 2× T4 (Zero-Disk `/tmp/`, `mmap`, Auto-Resume).
2. [`01_problem_and_eda/`](./01_problem_and_eda/):
   * Phát biểu bài toán, pipeline dữ liệu, notebooks EDA (`soccernet_caption_eda.ipynb`, `soccernet_v2_eda.ipynb`), và [`label_decoding/`](./01_problem_and_eda/label_decoding/) (giải mã `62.69%` nhãn `""` và code gốc DeLTA Lab).
3. [`02_literature_review/`](./02_literature_review/):
   * Kho 85+ bài báo nền tảng ([`papers_foundation/`](./02_literature_review/papers_foundation/)), tài liệu căn chỉnh ngữ nghĩa ([`papers_alignment/`](./02_literature_review/papers_alignment/)), 10 bài báo điền khoảng trống bình luận ([`papers_gap_fill/`](./02_literature_review/papers_gap_fill/)), và sơ đồ kiến trúc ([`diagrams/`](./02_literature_review/diagrams/)).
4. [`03_feature_analysis/`](./03_feature_analysis/):
   * Trích xuất chuẩn E2E-Spot (`conv1`, `25/12 FPS`, 50% overlap), đối chiếu 2 bài báo gốc, báo cáo thực nghiệm V2 (`NB07` & `NB08`), và bảng đối chiếu kiến trúc Baidu vs E2E-Spot ([`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](./03_feature_analysis/01_theory_and_reasoning/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md)).
5. [`04_architecture_and_eval/`](./04_architecture_and_eval/):
   * Luồng suy luận, kế hoạch thực nghiệm `26` models + ghép chéo `3×3`, báo cáo chốt mô hình (`A3_k9` + `V2 + Q-Former M=16 + P3 + GPT-2`), phân tích `final-full-50ep` ([`NHAN_XET_FULL_DVC_E2E_V1.md`](./04_architecture_and_eval/03_final_reports_and_reviews/NHAN_XET_FULL_DVC_E2E_V1.md)), và thiết kế Gap-Fill Baseline V1.
6. [`05_activity_logs/`](./05_activity_logs/):
   * Nhật ký làm việc, rà soát lỗi & tối ưu thực nghiệm theo ngày của toàn dự án.
