# 🔬 Phân Tích Đặc Trưng Baidu vs. E2E-Spot (`00_docs/03_feature_analysis/`)

Thư mục này được tách làm 3 nhóm theo đúng trình tự tư duy khoa học:

1. [`01_theory_and_reasoning/`](./01_theory_and_reasoning/) — **Lý thuyết & Luồng suy luận đối chiếu:**
   * [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](./01_theory_and_reasoning/02_so_sanh_2_paper_baidu_vs_e2espot.md): So sánh lý thuyết 2 bài báo gốc (`2106.14447v1` vs `2207.10213v1`).
   * [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](./01_theory_and_reasoning/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md): Cầu nối tư duy — vì sao DeLTA Lab hợp Baidu & phải đổi gì cho E2E-Spot.
2. [`02_experiment_and_code_plans/`](./02_experiment_and_code_plans/) — **Kế hoạch code & Kế hoạch thực nghiệm:**
   * [`01_ke_hoach_trich_xuat_e2espot.md`](./02_experiment_and_code_plans/01_ke_hoach_trich_xuat_e2espot.md): Kế hoạch code pipeline trích xuất chuẩn (`conv1`, `25/12 FPS`, 50% overlap, Zero-Disk).
   * [`03_ke_hoach_giai_phau_feature_nb07.md`](./02_experiment_and_code_plans/03_ke_hoach_giai_phau_feature_nb07.md): Kế hoạch thực nghiệm giải phẫu V2 (`NB07`).
   * [`04_ke_hoach_cua_so_thoi_gian_nb08.md`](./02_experiment_and_code_plans/04_ke_hoach_cua_so_thoi_gian_nb08.md): Kế hoạch thực nghiệm khảo sát cửa sổ thời gian tối ưu V2 (`NB08`).
3. [`03_reports_and_findings/`](./03_reports_and_findings/) — **Báo cáo & Nhận xét kết quả:**
   * [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](./03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md): Kết quả định lượng đầy đủ `NB07 v2` & `NB08 v2`.
