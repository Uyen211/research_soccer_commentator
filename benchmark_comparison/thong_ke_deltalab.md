# Báo Cáo Thống Kê Chi Tiết: Mô Hình DeLTA Lab (BLIP-2 Q-Former + GPT-2)

*Tập kiểm thử: **98 trận đấu chính thức** thuộc tập test của SoccerNet-Caption.*

---

## 1. Bảng Chỉ Số Toàn Cục (Overall Performance)

| Chỉ số đánh giá | Ngưỡng Dung Sai 30 Giây (Chuẩn Paper) | Ngưỡng Dung Sai 5 Giây (Khắt khe) |
| :--- | :---: | :---: |
| **Tổng số sự kiện thực tế (Ground Truth)** | **7,826** sự kiện | **7,826** sự kiện |
| **Tổng số sự kiện mô hình dự đoán** | **13,613** đề xuất | **13,613** đề xuất |
| **Số sự kiện ghép khớp thành công (True Positive)** | **6,141** | **2,004** |
| **Độ chính xác (Precision)** | **45.11%** | **14.72%** |
| **Độ bao phủ (Recall)** | **78.47%** | **25.61%** |
| **Điểm cân bằng F1-Score** | **57.29%** | **18.69%** |

---

## 2. Thống Kê Phân Bổ Theo 5 Giải Đấu Lớn

| Giải đấu | Số trận test | Tổng GT | Dự đoán | Khớp (30s) | Precision@30s | Recall@30s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **England Epl** | 18 | 1,542 | 2,577 | 1,193 | 46.29% | 77.37% |
| **Europe Uefa-Champions-League** | 19 | 1,628 | 2,630 | 1,278 | 48.59% | 78.50% |
| **Germany Bundesliga** | 14 | 1,081 | 1,949 | 845 | 43.36% | 78.17% |
| **Italy Serie-A** | 22 | 1,634 | 3,020 | 1,277 | 42.28% | 78.15% |
| **Spain Laliga** | 25 | 1,941 | 3,437 | 1,548 | 45.04% | 79.75% |

---

## 3. Thống Kê Khả Năng Bắt Từng Loại Sự Kiện (Action Categories)

| Loại sự kiện | Số lượng Ground Truth | Mô hình bắt trúng (<= 30s) | Tỷ lệ bắt trúng (Recall) |
| :--- | :---: | :---: | :---: |
| `Bình luận chung (Action/Pass/Shot)` | 4,874 | 4,096 | **84.04%** |
| `corner` | 946 | 615 | **65.01%** |
| `substitution` | 566 | 484 | **85.51%** |
| `y-card` | 410 | 352 | **85.85%** |
| `whistle` | 294 | 88 | **29.93%** |
| `soccer-ball` | 284 | 254 | **89.44%** |
| `time` | 158 | 10 | **6.33%** |
| `injury` | 108 | 92 | **85.19%** |
| `funfact` | 58 | 53 | **91.38%** |
| `attendance` | 48 | 41 | **85.42%** |
| `penalty` | 38 | 21 | **55.26%** |

---

## 4. Các Ví Dụ Đối Chiếu Điển Hình (Trực quan hóa Thực tế)

Dưới đây là một số mẫu đối chiếu trực tiếp giữa dự đoán của mô hình và nhãn thực tế trích xuất từ 98 trận test:

### Ví dụ 1 · Trận: `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 10:12` | Mốc thực tế: `1 - 10:12` (Lệch: **0.0s**)
- **Độ tự tin mô hình:** `0.8663` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) sends a cross into the box, but the opposition's defence clears the ball away to eliminate the danger."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) is first to the rebound but his shot is blocked. Wow, what an escape there for the opposition. The referee blows his whistle, [TEAM] are awarded a corner kick."

### Ví dụ 2 · Trận: `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 10:54` | Mốc thực tế: `1 - 10:27` (Lệch: **27.0s**)
- **Độ tự tin mô hình:** `0.951` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) makes a strong challenge and [REFEREE] blows for a foul. [TEAM] have a free kick."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) delivers a promising cross into the box, but it's cleared."

### Ví dụ 3 · Trận: `england_epl/2015-2016/2015-08-16 - 18-00 Manchester City 3 - 0 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 11:20` | Mốc thực tế: `1 - 11:27` (Lệch: **7.0s**)
- **Độ tự tin mô hình:** `0.8568` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) is able to continue to play."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) plays a one-two with [PLAYER], but the move breaks down."

### Ví dụ 4 · Trận: `england_epl/2015-2016/2015-08-16 - 18-00 Manchester City 3 - 0 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 12:33` | Mốc thực tế: `1 - 12:48` (Lệch: **15.0s**)
- **Độ tự tin mô hình:** `0.8936` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) sends a cross into the box, but the opposition's defence clears the ball away to eliminate the danger."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) swings in a cross, but the ball is cleared to safety by one of the defending players. The ball goes out of play and [TEAM] have been awarded a corner kick."

### Ví dụ 5 · Trận: `england_epl/2015-2016/2015-08-23 - 15-30 West Brom 2 - 3 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 11:23` | Mốc thực tế: `1 - 11:41` (Lệch: **18.0s**)
- **Độ tự tin mô hình:** `0.9787` | Loại hành động: `commentary`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) is adjudged to have been offside when making his run."
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) is caught offside!"

### Ví dụ 6 · Trận: `england_epl/2015-2016/2015-08-23 - 15-30 West Brom 2 - 3 Chelsea`
- **Thời điểm:** Hiệp 1 | Mốc dự đoán: `1 - 12:27` | Mốc thực tế: `1 - 12:41` (Lệch: **14.0s**)
- **Độ tự tin mô hình:** `0.9641` | Loại hành động: `penalty`
- 🤖 **Mô hình sinh câu:**
  > "[PLAYER] ([TEAM]) commits a foul after unfairly battling his opponent for the ball. [TEAM] win a free kick and will be able to apply some"
- 🎯 **Ground Truth thực tế:**
  > "[PLAYER] ([TEAM]) brings his opponent down. [REFEREE] has a clear sight of it and blows his whistle for a foul. That's a penalty to [TEAM]! They have a good chance to score now."

---
*File JSON chi tiết chứa đầy đủ toàn bộ 98 trận đấu đã được lưu kèm cùng thư mục.*
