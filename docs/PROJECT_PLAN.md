# Kế Hoạch Triển Khai Đồ Án ITS — Nhóm Thanh Tùng

> **Đề tài:** Xây dựng hệ thống mô phỏng phát hiện sự cố giao thông bằng thuật toán California cải tiến kết hợp Học máy và tự động điều tiết tốc độ biến thiên (VSL) trên cao tốc Việt Nam bằng SUMO  
> **Học phần:** Chuyên đề Hệ thống Giao thông Thông minh (ITS — `124007`, UTH)  
> **Nhóm trưởng (Tech Lead):** Phan Thanh Tùng — **MSSV:** `066206004656` (Phụ trách **TV 5**) — **Quy mô:** 5 thành viên (`TV 1` → `TV 5`)  
> **Repository:** https://github.com/tungf2006/its-highway-aid-vsl

---

## 1. Mục Tiêu & Phạm Vi Hệ Thống

- **Môi trường mô phỏng:** Đoạn cao tốc Việt Nam dài `6 km` (`500 m` warm-up + **`5 km` đoạn nghiên cứu chính** + `500 m` thoát biên), chia thành **12 đoạn 500 m (`seg_00..seg_11`)**, mặt cắt **3 làn chính + 1 làn khẩn cấp**, đặt **11 trạm cảm biến vòng từ E1 (`S00..S10`)** lấy mẫu mỗi **30 giây**.
- **Điểm nhấn thực tế Việt Nam:** So sánh hành vi lái chuẩn (`vn_standard`) vs. ý thức kém (`vn_bad`: xe tải chạy chậm bám làn trái gây **sóng nén**, xe vi phạm **lấn làn khẩn cấp** khi ùn tắc, chuyển làn gắt `lcPushy`).
- **2 chế độ vận hành gắn kết qua 1 Interface chuẩn (`BaseIncidentDetector`):**
  1. **Offline Benchmark:** Đánh giá công bằng 5 mô hình (**California Gốc, #7, #8, Random Forest, MLP**) trên cùng bộ dữ liệu CSV (`DR, FAR, MTTD, PI, ROC-AUC`).
  2. **Closed-loop TraCI VSL:** Kết nối trực tiếp SUMO ↔ Detector ↔ VSL Controller (`100 → 80 → 60 km/h`, giảm tối đa `-20 km/h`/bước, giữ tối thiểu `60s`) để đo mức giảm độ trễ, hàng chờ và số lượt phanh gấp.
- **Hiện trạng Sprint 0 (Đã xong sẵn cho cả nhóm):** Khung code chạy thật cho cả 5 module + Mock Data (không cần chờ SUMO) + **25/25 unit tests TDD xanh** + 6 sơ đồ thiết kế (`.drawio` & Mermaid) + Branch Protection & GitHub Actions CI.

---

## 2. Phân Công Công Việc 5 Thành Viên (Vertical Slicing)

Mỗi thành viên sở hữu **1 nhánh Git + 1 thư mục code + phần báo cáo & slide** tương ứng (công bằng tuyệt đối, không dẫm chân nhau):

| Vai trò | Phụ trách | Nhánh Git | Thư mục sở hữu | Công việc thật cần thực hiện & Đầu ra bắt buộc (DoD) |
| :---: | :--- | :--- | :--- | :--- |
| **TV 1** | *(Chốt tên)* | `feat/tv1-sumo-sim` | `src/tv1_simulation/` | Cài Eclipse SUMO, biên dịch mạng 12 đoạn (`highway.net.xml`), tinh chỉnh hành vi VN chuẩn vs. kém, chạy đủ **12 kịch bản thật** (2 hành vi × 3 mức lưu lượng × 2 loại sự cố: 1 làn / 2 làn) và xuất E1 XML + JSON metadata. |
| **TV 2** | *(Chốt tên)* | `feat/tv2-sensor-pipeline` | `src/tv2_sensor_pipeline/` | Xử lý toàn bộ E1 XML thật của TV 1 → xuất `sensor_data.csv` & `ground_truth.csv` (kèm nhãn sóng nén `wave_events`); thử nghiệm **3 mức nhiễu cảm biến** (thấp/trung bình/cao) & đánh giá phương pháp bù dữ liệu mất gói. |
| **TV 3** | *(Chốt tên)* | `feat/tv3-california-aid` | `src/tv3_california/` | Kiểm chứng California Gốc, #7, #8 trên dữ liệu SUMO thật; chạy **Grid Search** tối ưu ngưỡng `(T1, T2, T3, T4, T5)` cho cao tốc VN; phân tích sâu hiệu quả khử báo giả (#7) & chống sóng nén xe tải chậm (#8). |
| **TV 4** | *(Chốt tên)* | `feat/tv4-ml-vsl` | `src/tv4_ml_vsl/` | Tối ưu mô hình **RF & MLP** đối chứng với California (tách Train/Test theo `scenario_id`, cấm rò rỉ dữ liệu); ghép **vòng lặp Closed-loop TraCI VSL** thật vào SUMO đo so sánh `No-VSL` vs. `VSL` → xuất `vsl_comparison.csv`. |
| **TV 5** | **Phan Thanh Tùng** (`066206004656`) *(Leader)* | `feat/tv5-eval-dashboard` | `src/tv5_eval_dashboard/` | Tổng hợp đánh giá `DR, FAR, MTTD, PI, ROC/AUC` cho toàn bộ thực nghiệm thật; nâng cấp **Streamlit TMC Dashboard** (bản đồ 5 km, biển báo VSL, chế độ Replay, so sánh hành vi VN & hiệu quả VSL) + xuất biểu đồ chuẩn cho báo cáo. |

> **Vai trò Tech Lead — Phan Thanh Tùng (`066206004656`):** Giữ chuẩn `src/common/` & `configs/highway_config.yaml`, review mọi Pull Request vào `dev`/`main`, kiểm soát tiến độ 4 mốc kiểm soát (Gate 1–4) và trực tiếp phụ trách **TV 5 (Evaluation & TMC Dashboard)**.

---

## 3. Lộ Trình Thực Hiện 4 Tuần (4 Sprints & 4 Gates)

| Tuần | Mục tiêu trọng tâm | Cổng kiểm soát cuối tuần (Gate) |
| :---: | :--- | :--- |
| **Tuần 1** | Setup môi trường `.venv`, chạy `pytest -v` (25/25 pass); TV 1 dựng mạng SUMO chạy xe thật; TV 2–TV 5 mở rộng code & test trên Mock Data. | **Gate 1:** 5/5 bạn mở PR đầu tiên vào `dev`, CI `verify-contracts` xanh 100%. |
| **Tuần 2** | TV 1 chạy đủ 12 kịch bản thật → TV 2 xuất `sensor_data.csv` & `ground_truth.csv` bản v1.0 → TV 3 chạy Grid Search & TV 4 huấn luyện RF/MLP trên dữ liệu thật. | **Gate 2:** Có bảng đối chứng thật (`DR, FAR, MTTD, PI, ROC`) giữa 5 mô hình AID. |
| **Tuần 3** | TV 1 + TV 4 hoàn thiện Closed-loop TraCI VSL xuất `vsl_comparison.csv` thật; TV 5 nạp toàn bộ dữ liệu thật hoàn thiện Dashboard TMC. | **Gate 3 (Code Freeze):** Merge toàn bộ bản hoàn thiện vào `main`, demo chạy mượt 3 tab. |
| **Tuần 4** | Mỗi thành viên viết phần báo cáo Word & 3–4 slide đúng module mình code; tổng hợp báo cáo, diễn tập demo 15 phút & luyện phản biện. | **Gate 4:** Hoàn chỉnh báo cáo, slide, video/demo bảo vệ sẵn sàng nộp. |

---

## 4. Quy Tắc Phối Hợp Bắt Buộc (Chuẩn Dự Án Thật)

1. **Khóa Hợp đồng Dữ liệu:** Mọi đầu vào/ra CSV tuân thủ tuyệt đối [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md) (4 bảng CSV + `BaseIncidentDetector`). Không tự ý sửa `src/common/` hoặc `configs/` khi chưa báo Leader.
2. **Luật Git & CI:** Code trên nhánh `feat/tvX-*` của mình → chạy `pytest -v` xanh → mở **Pull Request vào `dev`** → chờ GitHub Actions CI (`verify-contracts`) xanh & Leader duyệt merge. **Không push trực tiếp lên `main` hoặc `dev`.**
3. **Kỷ luật kiểm thử:** Mọi tính năng/sửa lỗi mới phải có unit test kèm theo trong `tests/test_tvX_*.py` và chứng minh test pass trước khi tạo PR.
4. **Nhịp đồng bộ nhóm:** Stand-up ngắn **10 phút vào tối Thứ 4 & Chủ nhật** (3 ý: *Đã làm gì – Đang kẹt gì – 3 ngày tới xong gì*).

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
- [ ] **Góp ý điều chỉnh** (nếu có điểm nào trong phạm vi, khối lượng việc hoặc lịch 4 tuần chưa hợp lý).
- [ ] **Xác nhận đã cài `.venv` và chạy `pytest -v` thành công (25/25 passed)** trên máy cá nhân.
