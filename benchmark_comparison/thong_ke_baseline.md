# Báo Cáo Thống Kê Chi Tiết: Mô Hình Baseline (Temporally-Aware Pooling)

*Tập kiểm thử: **98 trận đấu chính thức** thuộc tập test của SoccerNet-Caption.*

---

## 1. Bảng Chỉ Số Toàn Cục (Overall Performance)

| Chỉ số đánh giá | Ngưỡng Dung Sai 30 Giây (Chuẩn Paper) | Ngưỡng Dung Sai 5 Giây (Khắt khe) |
| :--- | :---: | :---: |
| **Tổng số sự kiện thực tế (Ground Truth)** | **7,826** sự kiện | **7,826** sự kiện |
| **Tổng số sự kiện mô hình dự đoán** | **11,809** đề xuất | **11,809** đề xuất |
| **Số sự kiện ghép khớp thành công (True Positive)** | **5,886** | **2,146** |
| **Độ chính xác (Precision)** | **49.84%** | **18.17%** |
| **Độ bao phủ (Recall)** | **75.21%** | **27.42%** |
| **Điểm cân bằng F1-Score** | **59.95%** | **21.86%** |

---

## 2. Thống Kê Phân Bổ Theo 5 Giải Đấu Lớn

| Giải đấu | Số trận test | Tổng GT | Dự đoán | Khớp (30s) | Precision@30s | Recall@30s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **England Epl** | 18 | 1,542 | 2,210 | 1,140 | 51.58% | 73.93% |
| **Europe Uefa-Champions-League** | 19 | 1,628 | 2,280 | 1,214 | 53.25% | 74.57% |
| **Germany Bundesliga** | 14 | 1,081 | 1,747 | 837 | 47.91% | 77.43% |
| **Italy Serie-A** | 22 | 1,634 | 2,638 | 1,208 | 45.79% | 73.93% |
| **Spain Laliga** | 25 | 1,941 | 2,934 | 1,487 | 50.68% | 76.61% |

---

## 3. Thống Kê Khả Năng Bắt Từng Loại Sự Kiện (Action Categories)

| Loại sự kiện | Số lượng Ground Truth | Mô hình bắt trúng (<= 30s) | Tỷ lệ bắt trúng (Recall) |
| :--- | :---: | :---: | :---: |
| `Bình luận chung (Action/Pass/Shot)` | 4,874 | 3,836 | **78.70%** |
| `corner` | 946 | 619 | **65.43%** |
| `substitution` | 566 | 479 | **84.63%** |
| `y-card` | 410 | 359 | **87.56%** |
| `whistle` | 294 | 95 | **32.31%** |
| `soccer-ball` | 284 | 244 | **85.92%** |
| `time` | 158 | 19 | **12.03%** |
| `injury` | 108 | 83 | **76.85%** |
| `funfact` | 58 | 49 | **84.48%** |
| `attendance` | 48 | 40 | **83.33%** |
| `penalty` | 38 | 33 | **86.84%** |

---

## 4. Các Ví Dụ Đối Chiếu Điển Hình (Trực quan hóa Thực tế)

Dưới đây là một số mẫu đối chiếu trực tiếp giữa dự đoán của mô hình và nhãn thực tế trích xuất từ 98 trận test:

### Ví dụ 1 · Trận: `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 10:57` | Mốc thực tế: `1 - 10:27` (Lệch: **30.0s**)
- **Độ tự tin mô hình:** `0.3816` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) makes a rough challenge and [REFEREE] blows his whistle for a foul ."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) delivers a promising cross into the box, but it's cleared."

### Ví dụ 2 · Trận: `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 11:49` | Mốc thực tế: `1 - 11:32` (Lệch: **17.0s**)
- **Độ tự tin mô hình:** `0.068` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) sends a long ball in , but [PLAYER] comfortably gathers the ball ."
- 🎯 **Ground Truth thực tế:**
  > "The game is interrupted, a clear handball by [PLAYER] ([TEAM])."

### Ví dụ 3 · Trận: `england_epl/2015-2016/2015-08-16 - 18-00 Manchester City 3 - 0 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 11:52` | Mốc thực tế: `1 - 11:27` (Lệch: **25.0s**)
- **Độ tự tin mô hình:** `0.2947` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) is moving okay again after that injury scare ."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) plays a one-two with [PLAYER], but the move breaks down."

### Ví dụ 4 · Trận: `england_epl/2015-2016/2015-08-16 - 18-00 Manchester City 3 - 0 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 13:12` | Mốc thực tế: `1 - 13:12` (Lệch: **0.0s**)
- **Độ tự tin mô hình:** `0.5622` | Loại hành động: `corner`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) takes the corner , but the opposition 's defence is ready and clears the ball to safety ."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) takes the resulting corner which is well defended."

### Ví dụ 5 · Trận: `england_epl/2015-2016/2015-08-23 - 15-30 West Brom 2 - 3 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 11:29` | Mốc thực tế: `1 - 11:41` (Lệch: **12.0s**)
- **Độ tự tin mô hình:** `0.3866` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) is caught offside !"
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) is caught offside!"

### Ví dụ 6 · Trận: `england_epl/2015-2016/2015-08-23 - 15-30 West Brom 2 - 3 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 12:50` | Mốc thực tế: `1 - 12:41` (Lệch: **9.0s**)
- **Độ tự tin mô hình:** `0.4277` | Loại hành động: `penalty`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) is going to take the penalty !"
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) brings his opponent down. [REFEREE] has a clear sight of it and blows his whistle for a foul. That's a penalty to [TEAM]! They have a good chance to score now."

---
*File JSON chi tiết chứa đầy đủ toàn bộ 98 trận đấu đã được lưu kèm cùng thư mục.*
