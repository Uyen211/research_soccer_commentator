# Danh Mục Bằng Chứng Thị Giác Đã Được Trích Xuất (Visual Evidence Manifest)

- **Trận đấu khảo sát:** `spain_laliga/2015-2016/2015-12-20 - 18-00 Real Madrid 1 - 0 Rayo Vallecano` và `spain_laliga/2016-2017/2017-05-21 - 21-00 Barcelona 4 - 2 Eibar`
- **Tổng số nhãn phân tích:** 17 nhãn
- **Thư mục lưu trữ:**
  1. `visual_evidence/1_anchor_strips/`: Dải 21 frames liên tiếp (-10f đến +10f @ 25 FPS) soi điểm neo vật lý và đo sai số jitter.
  2. `visual_evidence/2_action_spans_30s/`: Dải 31 frames (+-15s, step 1.0s) đo diễn tiến pha bóng và xác định t_onset, t_offset.
  3. `visual_evidence/3_resolution_tests/`: Bảng ảnh kiểm chứng 720p vs 224p vs 112p và Random Crop.
  4. `visual_evidence/4_unshown_inspect/`: Dải 11 frames soi các ca bị che khuất (Replay, cận cảnh HLV).
  5. `visual_evidence/5_class_galleries/`: Thư viện đối chiếu các cặp nhãn có độ tương đồng Cosine cao nhất.

## Hướng Dẫn Các Bước Khảo Sát Thị Giác Tiếp Theo:
1. Mở các ảnh trong `1_anchor_strips/` -> Ghi nhận điểm neo rơi vào vung chân hay chạm bóng; đo độ lệch frame -> điền sigma_jitter vào báo cáo.
2. Mở các ảnh trong `2_action_spans_30s/` kết hợp đồ thị `11_temporal_motion_signatures_17_events.png` -> Xác định t_onset và t_offset của 17 lớp -> chốt cửa sổ Clip W.
3. Mở các ảnh trong `4_unshown_inspect/` -> Khẳng định lý do loại bỏ unshown khỏi tập train thị giác.
