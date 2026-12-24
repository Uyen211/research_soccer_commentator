# 📝 NHẬN XÉT & PHÂN TÍCH CHẤT LƯỢNG BÌNH LUẬN — GAP-FILL BASELINE V1

> **Phạm vi đánh giá:** Toàn bộ `98` trận Test (`52,920` câu bình luận) trích xuất từ [`results_dense_captioning_filled_test.zip`](../../../03_experiments_and_results/05_models_and_dvc_evals/gap_fill_baseline_v1/results_dense_captioning_filled_test.zip) thuộc GitHub Release `gap-fill-baseline-v1` (kế hoạch & logic xem tại [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](../01_reasoning_and_logic_plans/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md)).

---

## I. THỐNG KÊ ĐỊNH LƯỢNG TỔNG THỂ TRÊN `98` TRẬN TEST

### 1. Mật độ phủ khoảng trống & An toàn âm thanh

| Chỉ số | Trước Gap-Fill (`Major` only) | Sau Gap-Fill (`Major + Filler`) | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Tổng số câu (TB / trận)** | `9,921` (`101.23` / trận) | **`52,920`** (`540.00` / trận; Filler chiếm **`81.25%`**) | Mật độ nói tăng **5.33×** |
| **Khoảng lặng `Mean` / `Median`** | `47.87s` / `28.05s` | **`3.84s` / `2.14s`** | Bám sát chuẩn `τ_pause = 2.14s` |
| **Khoảng lặng `P95` / `Max`** | `150.77s` / `483.20s` | **`11.20s` / `42.75s`** | Không còn đoạn im lặng > 1 phút |
| **Tỷ lệ khoảng trống `> 30s` / `> 60s`** | `48.01%` / `26.85%` | **`0.04%` / `0.00%`** | Triệt tiêu hoàn toàn khoảng lặng dài |
| **Đè âm thanh (`t_end > t_next_start`)** | — | **`3 / 52,724` (`0.01%`)** | Gần như không đè tiếng |
| **Câu cắt cụt (thiếu `.` / `!` / `?`)** | `0` (`0.00%`) | **`0` (`0.00%`)** | 100% câu trọn vẹn ngữ pháp |

### 2. Độ đa dạng từ vựng & Hiện tượng lặp (`Major` vs. `Filler`)

| Nhóm câu | Độ dài từ (`Min / Med / Mean / P95 / Max`) | `Unique / Total` | `Vocab Size` | `Distinct-1` | `Distinct-2` | `Top-1 / Top-5 / Top-20` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Major` (`9,921`)** | `5 / 19.0 / 20.43 / 35.0 / 71` | `653 / 9,921` (`6.58%`) | `1,055` | `0.0052` | **`0.0163`** | `5.83%` / `17.57%` / `39.10%` |
| **`Filler` (`42,999`)** | `5 / 17.0 / 18.36 / 33.0 / 49` | `1,038 / 42,999` (`2.41%`) | `1,032` | `0.0013` | `0.0043` | `4.98%` / `19.44%` / **`46.93%`** |
| **Tổng hợp (`52,920`)** | `5 / 17.0 / 18.75 / 34.0 / 71` | `1,302 / 52,920` (`2.46%`) | `1,246` | `0.0013` | `0.0043` | `4.16%` / `16.22%` / `40.81%` |

* **Lặp liền kề & `Distinct-2` theo trận:**
  * Nhờ bộ lọc `2-gram Jaccard < 0.50` & `MiniLM cosine < 0.85` kiểm tra 2 câu gần nhất + câu `next`, tỷ lệ lặp **y hệt nguyên văn** giữa 2 câu liền kề giảm từ **`5.26%`** (`512/9,725` ở `Major`) xuống còn **`0.38%`** (`199/52,724`), và `2-gram Jaccard >= 0.50` chỉ còn `0.51%` (`268/52,724`).
  * Tuy nhiên, **`Per-match Distinct-2` tụt từ `0.4015` xuống `0.1611`** và **`Top-20` câu Filler chiếm tới `46.93%`** tổng số câu bồi. Hai câu lặp nhiều nhất là:
    * `[PLAYER] ([TEAM]) commits a foul after unfairly battling his opponent for the ball.` (`2,143` lần — `4.98%`)
    * `[PLAYER] ([TEAM]) attempts to find [PLAYER], but puts far too much on the pass and the chance is gone.` (`2,129` lần — `4.95%`)
* **Kiểm tra rò rỉ từ khóa bóng chết trên `"[open-play]:"` (`42,999` Fillers):**
  * `card`: `0.57%` (`247`), `substitution`: `0.42%` (`179`), `goal`: `0.42%` (`180`) — rất sạch.
  * `corner`: `4.46%` (`1,916`), `penalty`: `3.64%` (`1,564`, phần lớn là cụm *"penalty area"*), `whistle_half` (`blows his whistle` / `half`): `9.97%` (`4,286`).

---

## II. PHÂN TÍCH `15` PHÚT LIÊN TỤC (`Man Utd 1 - 1 Arsenal`, Hiệp 2: `00:00 – 15:00`)

Trong 15 phút đầu Hiệp 2 (`00:00 – 15:00`), hệ thống sinh **`87` câu** (`10` câu `[EVENT]` + `77` câu `[BO SUNG]`, trung bình **`5.8` câu/phút**).

### 1. Các đoạn trích thực tế tiêu biểu

* **Đoạn đầu Hiệp 2 (`00:01 – 02:10`): Ảo giác nối tiếp & Mật độ quá dày**
```text
2 - 00:01 (  1.4s ->   7.8s | 19w) [EVENT - substitution]: [COACH] has decided to make a substitution during the half-time break...
2 - 00:10 (  9.9s ->  13.2s | 10w) [BO SUNG]             : [PLAYER] ([TEAM]) is moving okay again after that injury scare.
2 - 00:15 ( 15.4s ->  22.1s | 20w) [BO SUNG]             : [PLAYER] ([TEAM]) hasn't suffered any serious injury which would see him leave the pitch. He's back in the game now.
2 - 00:24 ( 24.2s ->  28.5s | 13w) [BO SUNG]             : [PLAYER] ([TEAM]) commits a foul after unfairly battling his opponent for the ball.
2 - 00:31 ( 30.7s ->  42.3s | 35w) [BO SUNG]             : [PLAYER] ([TEAM]) is obviously not following the Golden Rule... He makes a bad challenge...
2 - 00:47 ( 46.6s ->  55.2s | 26w) [EVENT - open-play]   : [PLAYER] ([TEAM]) attempts to find his teammate with a pass from outside the box...
2 - 01:04 ( 64.3s ->  69.3s | 15w) [EVENT - open-play]   : [REFEREE] blows his whistle after [PLAYER] ([TEAM]) kicks an opponent's legs instead of the ball.
2 - 01:11 ( 71.5s ->  75.5s | 12w) [BO SUNG]             : [PLAYER] ([TEAM]) commits a foul and [REFEREE] immediately signals a free kick.
...
2 - 02:02 (122.4s -> 127.7s | 16w) [BO SUNG]             : [TEAM] are bossing possession at the moment by exchanging some precise passes from player to player.
2 - 02:10 (129.8s -> 137.8s | 24w) [BO SUNG]             : The [TEAM] players keep the ball and are exchanging a combination of passes. They are waiting for gaps in the defence to open up.
```

* **Đoạn `04:26 – 05:30` & `11:36 – 12:57`: Lặp ý (Paraphrase) & Bịa Phạt góc / Việt vị liên hoàn**
```text
2 - 04:26 (266.4s -> 269.7s) [EVENT - corner]    : [PLAYER] ([TEAM]) takes the resulting corner which is well defended.
2 - 04:46 (285.7s -> 296.0s) [BO SUNG]           : ... The ball goes behind for a corner. [TEAM] will have an opportunity to threaten...
2 - 05:02 (302.0s -> 314.3s) [BO SUNG]           : ... The ball is out of play and [TEAM] manage to earn a corner.
2 - 05:16 (316.4s -> 327.8s) [BO SUNG]           : ... [TEAM] force their opponents to concede a corner.
2 - 05:30 (329.9s -> 343.2s) [BO SUNG]           : ... The ball goes out of play. [TEAM] are awarded a corner kick.
...
2 - 11:36 (696.5s -> 700.5s) [BO SUNG]           : [PLAYER] ([TEAM]) is adjudged to have been offside when making his run.
2 - 11:43 (702.6s -> 708.6s) [BO SUNG]           : [PLAYER] ([TEAM]) finds himself beyond the last defender, but the game is stopped by the referee for offside.
...
2 - 12:37 (757.0s -> 761.6s) [EVENT - open-play] : Flag goes up against [PLAYER] ([TEAM]) and the referee blows his whistle for offside.
2 - 12:44 (763.8s -> 768.4s) [BO SUNG]           : The linesman signals that [PLAYER] ([TEAM]) is offside and the referee confirms the decision.
2 - 12:51 (770.6s -> 774.6s) [BO SUNG]           : [PLAYER] ([TEAM]) commits a foul and [REFEREE] immediately signals a free kick.
2 - 12:57 (776.7s -> 781.4s) [BO SUNG]           : Flag goes up against [PLAYER] ([TEAM]) and the referee blows his whistle for offside.
```

### 2. Đánh giá chất lượng trực tiếp từ 15 phút liên tục
* **Điểm làm tốt:** Kỹ thuật lập lịch Pause-Aware ổn định (`0.00%` cụt câu, `0.01%` overlap); các pha tấn công có chuyển động rõ (`08:16–08:44` tạt cánh $\to$ sút xa thủ môn cản phá, `13:04–13:24` sút bị block $\to$ sút vọt xà) đọc tự nhiên.
* **4 vấn đề lớn lộ ra:**
  1. **Lặp ý kiểu Paraphrase (lách bộ lọc `MiniLM < 0.85` & `Jaccard < 0.50`):** Vì `WAIT_SEC = 2.14s` quá sát, cửa sổ `30s` của 2 câu kề nhau gối đầu ~75% khung hình giống nhau $\implies$ sinh ra 2–3 câu khác chữ nhưng cùng một ý (`00:10 & 00:15` chấn thương ổn, `02:02 & 02:10` chuyền giữ bóng, `11:36 & 11:43` việt vị, `14:38 & 14:43` đá tiếp).
  2. **Bịa sự kiện liên hoàn:** Đoạn `04:46–05:30` có 4 câu `[BO SUNG]` liên tiếp đều kết thúc bằng *"kiếm được phạt góc"*; đoạn `12:37–12:57` có 3 câu bắt việt vị trong 20 giây — vì mỗi câu nhìn một lát `30s` cô lập không có trí nhớ câu trước.
  3. **Ngộp nhịp nói (`5.8` câu/phút):** Nói liên tục gần như không nghỉ kể cả khi bóng chết/chuyển cảnh chậm.
  4. **Thiếu vốn câu bình luận nền:** `branch_b_c2` chỉ học từ `SoccerNet-Caption` nên hay rơi về khuôn mẫu phạm lỗi/chuyền hỏng.

---

## III. GIẢI PHẪU NGUYÊN NHÂN CỐT LÕI CỦA 2 KIỂU LỖI SINH CÂU

### 1. Tại sao mô hình thường "đúng ý tổng thể nhưng sai chi tiết"?
*(Ví dụ: bắt đúng thời điểm có pha nguy hiểm trong vòng cấm, nhưng thực tế sút chân lại nói `"rises for a header"`, hoặc bóng đi chệch cột lại nói `"over the bar"`.)*
1. **Độ phân giải `224×224` + `Global Average Pooling (GAP)` làm mờ chi tiết không gian:** `RegNet-Y 200MF` nén toàn bộ ảnh `224×224` qua GAP thành 1 vector `368d` $\implies$ giữ được nhịp chuyển động tổng thể (lia máy vào vòng cấm, cầu thủ tranh chấp) nhưng xóa sạch tọa độ chi tiết của trái bóng và tư thế đầu/chân.
2. **Nút cổ chai nén `63 frames × 736d` $\rightarrow$ `16 visual tokens`:** `Q-Former` chỉ giữ khung cảnh & nhịp độ cấp cao cho `30s`, không đủ độ phân giải vật thể để mô tả quỹ đạo bóng chính xác.
3. **GPT-2 tự điền chi tiết bằng xác suất ngôn ngữ:** Khi nhận tín hiệu *"tạt bóng $\to$ dứt điểm"*, GPT-2 hoàn thành phần chi tiết theo mẫu phổ biến nhất trong tập train (như *"rises for a header, but sends the ball well over the bar"*).

### 2. Tại sao thỉnh thoảng lại "sai hoàn toàn" & hay spam `injury scare`, `corner`, `foul`?
1. **Lệch phân phối dữ liệu huấn luyện (Distribution Shift):** Trong `SoccerNet-Caption`, các câu nhãn `""` (`23,128` câu) đều là **biến cố nổi bật** (sút, phạm lỗi, việt vị, cứu thua, chấn thương nhẹ, phạt góc) chứ hầu như không có câu mô tả bóng lăn chậm ở giữa sân. Khi đặt mô hình vào khoảng trống bình yên và bắt nó nói với prompt `"[open-play]:"`, nó bị ép phải bịa một biến cố quen thuộc nhất (`commits a foul` 4.98%, `puts far too much on the pass` 4.95%, `injury scare` 3.27%...).
2. **Tín hiệu thị giác yếu ở khoảng trống $\implies$ GPT-2 trôi theo Language Prior:** Khi đoạn `30s` ít xung chuyển động, `16` visual tokens mờ nhạt nên GPT-2 + `Beam Search` tự động chọn các câu có xác suất chuỗi cao và an toàn nhất (`Top-20` chiếm `46.93%`).
3. **Hiệu ứng "gắn đuôi" câu (`...earn a corner`):** Nhiều câu trong tập train có cấu trúc `[đột phá/tạt bị chặn] + [và được hưởng phạt góc]`. Sau khi sinh vế 1, xác suất ngôn ngữ tự kéo tiếp sang vế 2 dù bóng chưa hết biên (`04:46–05:30`).
4. **Cảnh cầu thủ đi bộ chậm + bộ lọc đẩy sang ứng viên Beam thứ 2 (`injury scare`):** Khi bóng dừng hoặc cầu thủ đi bộ chậm, hình ảnh giống cảnh vừa đứng dậy sau va chạm; khi câu Top-1 (`foul`/chuyền hỏng) bị bộ lọc trùng chặn, Beam Search đẩy sang ứng viên thứ 2 rất hay gặp là *"is moving okay again after that injury scare"* (`1,406` lần) hoặc *"hasn't suffered any serious injury..."* (`1,000` lần).

---

## IV. ĐỀ XUẤT CẢI TIẾN CHO GAP-FILL V2
1. **Giãn nhịp nói (`WAIT_SEC = 5.0s – 8.0s`):** Giảm mật độ từ `5.8` xuống ~`2.5–3.5` câu/phút, giảm gối đầu cửa sổ `30s` và tạo nhịp thở tự nhiên.
2. **Chặn lặp theo chủ đề (`Event-Type Cooldown` `20–30s`):** Nếu câu trước đã nhắc `offside`, `corner`, `injury`, hoặc `foul`, tạm khóa các chủ đề đó ở bước filler tiếp theo để tránh chuỗi ảo giác liên hoàn.
3. **Bổ sung dữ liệu bình luận nền (`SoccerNet-Echoes`) & Trí nhớ câu trước:** Giúp mô hình có vốn câu mô tả nhịp trận đấu/kiểm soát bóng tự nhiên ở các khoảng lặng thay vì ép dùng mẫu biến cố.
