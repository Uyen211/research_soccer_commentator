# 🧠 Kiến Trúc, Kế Hoạch Thực Nghiệm & Đánh Giá (`00_docs/04_architecture_and_eval/`)

Thư mục này tách rạch ròi 3 loại tài liệu:

1. [`01_reasoning_and_logic_plans/`](./01_reasoning_and_logic_plans/) — **Luồng suy luận & Kế hoạch logic thực nghiệm:**
   * [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](./01_reasoning_and_logic_plans/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md): Luồng suy luận thiết kế kiến trúc và thanh lọc phương án phân vân.
   * [`BANG_KY_HIEU_VA_THUC_NGHIEM_NB09_NB10.md`](./01_reasoning_and_logic_plans/BANG_KY_HIEU_VA_THUC_NGHIEM_NB09_NB10.md): Bảng ký hiệu và mã hóa thử nghiệm.
   * [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](./01_reasoning_and_logic_plans/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md): Ma trận thực nghiệm `26` models + ghép chéo `3×3`.
   * [`KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md`](./01_reasoning_and_logic_plans/KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md): Kế hoạch logic huấn luyện chính thức `50` epochs.
   * [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](./01_reasoning_and_logic_plans/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md): Thiết kế logic `Pause-Aware Sequential Filling` (Zero-Retrain).
2. [`02_code_plans_kaggle/`](./02_code_plans_kaggle/) — **Kế hoạch code & Triển khai Notebook cell-by-cell:**
   * [`KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md`](./02_code_plans_kaggle/KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md): Kế hoạch code `B0_full`.
   * [`KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md`](./02_code_plans_kaggle/KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md): Kế hoạch code `NB09` & `NB10` trên Kaggle 2× T4.
   * [`KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md`](./02_code_plans_kaggle/KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md): Kế hoạch code `NB12` (Gap-Fill + Video Demo `.mp4`).
3. [`03_final_reports_and_reviews/`](./03_final_reports_and_reviews/) — **Báo cáo kết luận & Nhận xét cuối cùng:**
   * [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](./03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md): Tổng kết `NB09–NB10` & chốt kiến trúc tốt nhất.
   * [`NHAN_XET_FULL_DVC_E2E_V1.md`](./03_final_reports_and_reviews/NHAN_XET_FULL_DVC_E2E_V1.md): Nhận xét, đối chiếu GT & chẩn đoán lỗi bản chính thức `final-full-50ep`.
