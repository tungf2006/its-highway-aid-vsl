# Kế Hoạch Triển Khai Đồ Án ITS — Nhóm Thanh Tùng

> **Đề tài:** Phát hiện sự cố (so sánh California cải tiến và MLP) và điều tiết tốc độ VSL trên cao tốc: Từ mô phỏng SUMO đến kiểm chứng video thực tế  
> **Học phần:** Chuyên đề Hệ thống Giao thông Thông minh (ITS — `124007`, UTH)  
> **Nhóm trưởng (Tech Lead):** Phan Thanh Tùng — **MSSV:** `066206004656` (Phụ trách **TV 5**) — **Quy mô:** 5 thành viên (`TV 1` → `TV 5`)  
> **Repository:** https://github.com/tungf2006/its-highway-aid-vsl

---

## 1. Mục Tiêu & Phạm Vi Hệ Thống

- **Môi trường mô phỏng:** Đoạn cao tốc Việt Nam dài `6 km` (`500 m` warm-up + **`5 km` đoạn nghiên cứu chính** + `500 m` thoát biên), chia thành **12 đoạn 500 m (`seg_00..seg_11`)**, mặt cắt **3 làn chính + 1 làn khẩn cấp**, đặt **11 trạm cảm biến vòng từ E1 (`S00..S10`)** lấy mẫu mỗi **30 giây**.
- **Điểm nhấn thực tế Việt Nam:** So sánh hành vi lái chuẩn (`vn_standard`) vs. ý thức kém (`vn_bad`: xe tải chạy chậm bám làn trái gây **sóng nén**, xe vi phạm **lấn làn khẩn cấp** khi ùn tắc, chuyển làn gắt `lcPushy`).
- **3 luồng vận hành gắn kết qua 1 Interface chuẩn (`BaseIncidentDetector`):**
  1. **Offline Benchmark (SUMO):** So sánh song song **California Gốc, #7, #8** và **MLP** (kèm RF tham khảo) trên cùng bộ dữ liệu CSV (`DR, FAR, MTTD, PI, ROC-AUC`).
  2. **Closed-loop TraCI VSL (SUMO):** Kết nối trực tiếp SUMO ↔ Detector ↔ VSL Controller (`100 → 80 → 60 km/h`, giảm tối đa `-20 km/h`/bước, giữ tối thiểu `60s`) để đo mức giảm độ trễ, hàng chờ và số lượt phanh gấp.
  3. **Kiểm chứng Sim-to-Real (Video CCTV thực tế):** Trích xuất `sensor_data.csv` qua 2 vùng dò ảo (*Virtual Loops*) từ 2–3 clip CCTV cố định trên cao tốc thật → chạy chính cặp mô hình **California cải tiến vs. MLP** đã tối ưu từ SUMO để đối chứng thực tế và xuất khuyến nghị VSL.
- **Hiện trạng Sprint 0 (Đã xong sẵn cho cả nhóm):** Khung code chạy thật cho cả 5 module + Mock Data (không cần chờ SUMO) + **25/25 unit tests TDD xanh** + 6 sơ đồ thiết kế (`.drawio` & Mermaid) + Branch Protection & GitHub Actions CI.

---

## 2. Phân Công Công Việc 5 Thành Viên (Vertical Slicing)

Mỗi thành viên sở hữu **1 nhánh Git + 1 thư mục code + phần báo cáo & slide** tương ứng (công bằng tuyệt đối, không dẫm chân nhau):

| Vai trò | Phụ trách | Nhánh Git | Thư mục sở hữu | Công việc thật cần thực hiện & Đầu ra bắt buộc (DoD) |
| :---: | :--- | :--- | :--- | :--- |
| **TV 1** | *(Chốt tên)* | `feat/tv1-sumo-sim` | `src/tv1_simulation/` | Cài Eclipse SUMO, biên dịch mạng 12 đoạn (`highway.net.xml`), tinh chỉnh hành vi VN chuẩn vs. kém, chạy đủ **12 kịch bản thật** (2 hành vi × 3 mức lưu lượng × 2 loại sự cố: 1 làn / 2 làn) và xuất E1 XML + JSON metadata. |
| **TV 2** | *(Chốt tên)* | `feat/tv2-sensor-pipeline` | `src/tv2_sensor_pipeline/` | Xử lý toàn bộ E1 XML thật của TV 1 → xuất `sensor_data.csv` & `ground_truth.csv` (kèm nhãn sóng nén `wave_events`); thử nghiệm **3 mức nhiễu cảm biến** (thấp/trung bình/cao) & so sánh bộ lọc trung vị / bù dữ liệu mất gói chống spike. |
| **TV 3** | *(Chốt tên)* | `feat/tv3-california-aid` | `src/tv3_california/` | Kiểm chứng California Gốc, #7, #8 trên dữ liệu SUMO thật; chạy **Grid Search** tối ưu ngưỡng `(T1, T2, T3, T4, T5)` theo từng mức lưu lượng & mức nhiễu; phân tích sâu hiệu quả khử báo giả (#7) & chống sóng nén xe tải chậm (#8). |
| **TV 4** | *(Chốt tên)* | `feat/tv4-ml-vsl` | `src/tv4_ml_vsl/` | Tối ưu mô hình **RF & MLP** đối chứng với California (tách Train/Test theo `scenario_id`, kèm phân tích **Feature Importance** chứng minh giá trị của `emergency_lane_flow_vph` VN); ghép **vòng lặp Closed-loop TraCI VSL** thật vào SUMO so sánh `No-VSL` vs. `VSL` (kích hoạt bằng Cal #8 vs. ML) → xuất `vsl_comparison.csv`. |
| **TV 5** | **Phan Thanh Tùng** (`066206004656`) *(Leader)* | `feat/tv5-eval-dashboard` | `src/tv5_eval_dashboard/` | Tổng hợp đánh giá `DR, FAR, MTTD, PI, ROC/AUC` + **Confusion Matrix** + so sánh `vn_standard` vs. `vn_bad`; nâng cấp **Streamlit TMC Dashboard** (bản đồ 5 km, biển báo VSL, **Auto-Play Replay**, xuất biểu đồ độ phân giải cao cho báo cáo). |

> **Vai trò Tech Lead — Phan Thanh Tùng (`066206004656`):** Giữ chuẩn `src/common/` & `configs/highway_config.yaml`, review mọi Pull Request vào `dev`/`main`, kiểm soát tiến độ 4 mốc kiểm soát (Gate 1–4) và trực tiếp phụ trách **TV 5 (Evaluation & TMC Dashboard)**.

---

## 3. Lộ Trình Thực Hiện 10 Tuần (5 Sprints × 2 Tuần & 5 Gates)

| Sprint / Tuần | Mục tiêu trọng tâm | Cổng kiểm soát cuối Sprint (Gate) |
| :---: | :--- | :--- |
| **Sprint 1**<br>*(Tuần 1–2)* | Setup môi trường `.venv`, chạy `pytest -v` (25/25 pass); TV 1 cài Eclipse SUMO, dựng mạng 12 đoạn 500 m chạy xe thật kiểm chứng trên `sumo-gui`; TV 2–TV 5 mở rộng code & unit test TDD trên Mock Data. | **Gate 1 (Cuối Tuần 2):** 5/5 bạn mở PR đầu tiên vào `dev`, CI `verify-contracts` xanh 100%, TV 1 demo video/ảnh chạy xe SUMO. |
| **Sprint 2**<br>*(Tuần 3–4)* | TV 1 hiệu chỉnh hành vi VN (`vn_standard` vs `vn_bad`), chạy đủ **12 kịch bản thật**; TV 2 xuất `sensor_data.csv` & `ground_truth.csv` thật (kèm 3 mức nhiễu & so sánh bộ lọc trung vị/bù mất gói). | **Gate 2 (Cuối Tuần 4):** Bộ dữ liệu SUMO thật v1.0 vượt qua 100% kiểm định Schema & bàn giao cho TV 3, TV 4, TV 5. |
| **Sprint 3**<br>*(Tuần 5–6)* | TV 3 chạy Grid Search tối ưu `(T1..T5)` theo mức lưu lượng/nhiễu trên dữ liệu thật; TV 4 huấn luyện RF & MLP (LOSO/GroupKFold) + phân tích **Feature Importance** (đặc trưng `emergency_lane_flow_vph` VN). | **Gate 3 (Cuối Tuần 6):** Chốt bảng đối chứng AID thật (`DR, FAR, MTTD, PI, ROC`, Confusion Matrix) giữa 5 mô hình. |
| **Sprint 4**<br>*(Tuần 7–8)* | TV 4 + TV 1 ghép **Closed-loop TraCI VSL** thật (`No-VSL` vs `VSL` kích hoạt bằng Cal #8 vs ML) xuất `vsl_comparison.csv`; TV 5 hoàn thiện Dashboard TMC (**Auto-Play Replay**, so sánh `vn_standard` vs `vn_bad`, xuất hình chuẩn báo cáo). | **Gate 4 — Code Freeze (Cuối Tuần 8):** Merge toàn bộ bản hoàn thiện vào `main`, demo chạy mượt 3 tab trên dữ liệu thật. |
| **Sprint 5**<br>*(Tuần 9–10)* | **Tuần 9:** Mỗi TV viết phần báo cáo Word chuẩn đại học VN & 3–4 slide đúng module mình code, Leader tổng hợp bản hoàn chỉnh. **Tuần 10 (Buffer):** Xử lý phát sinh, diễn tập demo 15 phút & luyện phản biện hội đồng. | **Gate 5 (Cuối Tuần 10):** Hoàn chỉnh báo cáo, slide, bộ video/demo bảo vệ sẵn sàng nộp. |

---

## 4. Quy Tắc Phối Hợp Bắt Buộc (Chuẩn Dự Án Thật)

1. **Khóa Hợp đồng Dữ liệu:** Mọi đầu vào/ra CSV tuân thủ tuyệt đối [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md) (4 bảng CSV + `BaseIncidentDetector`). Không tự ý sửa `src/common/` hoặc `configs/` khi chưa báo Leader.
2. **Luật Git & CI:** Code trên nhánh `feat/tvX-*` của mình → chạy `pytest -v` xanh → mở **Pull Request vào `dev`** → chờ GitHub Actions CI (`verify-contracts`) xanh & Leader duyệt merge. **Không push trực tiếp lên `main` hoặc `dev`.**
3. **Kỷ luật kiểm thử (TDD):** Mọi tính năng/sửa lỗi mới phải có unit test kèm theo trong `tests/test_tvX_*.py` và chứng minh test pass trước khi tạo PR.
4. **Nhịp đồng bộ bền sức 10 tuần:** Họp **Weekly Sync 15–20 phút tối Chủ nhật** hằng tuần (review PR & chốt tiến độ) + nhắn cập nhật nhanh 3 dòng vào **tối Thứ 4** (*Đã xong gì – Kẹt gì – 3 ngày tới xong gì*).

---

## 5. Tài Liệu Tham Chiếu Nhanh Trong Repo

- **Thiết kế & 6 sơ đồ (Architecture, ERD, Class, Sequence, State, Use Case):** [`docs/ARCHITECTURE_DESIGN.md`](ARCHITECTURE_DESIGN.md) & thư mục [`docs/diagrams/`](diagrams/)
- **Hợp đồng dữ liệu CSV & công thức ITS:** [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md)
- **Quy chuẩn Git, Commit & PR:** [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- **Hướng dẫn cài đặt & chạy nhanh (3 phút):** [`README.md`](../README.md)

---

## 6. Mời 4 Thành Viên Xem & Đánh Giá Kế Hoạch

Các bạn đọc kế hoạch trên và **phản hồi trực tiếp trên GitHub Issue** theo 3 nội dung:
- [ ] **Đăng ký / xác nhận 1 trong 4 vị trí còn lại** (`TV 1`, `TV 2`, `TV 3`, hoặc `TV 4`) kèm **Họ tên + MSSV** *(TV 5 đã do Leader Phan Thanh Tùng — `066206004656` đảm nhận)*.
- [ ] **Góp ý điều chỉnh** (nếu có điểm nào trong phạm vi, khối lượng việc hoặc lịch **10 tuần / 5 Sprint** chưa hợp lý).
- [ ] **Xác nhận đã cài `.venv` và chạy `pytest -v` thành công (25/25 passed)** trên máy cá nhân.
