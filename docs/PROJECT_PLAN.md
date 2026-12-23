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
- **Hiện trạng Sprint 0 (Đã xong sẵn cho cả nhóm):** Khung code chạy thật cho cả 5 module + Mock Data (không cần chờ SUMO) + **35/35 unit tests TDD xanh** + 6 sơ đồ thiết kế (`.drawio` & Mermaid) + Branch Protection & GitHub Actions CI.

---

## 2. Phân Công Công Việc 5 Thành Viên (Vertical Slicing)

Mỗi thành viên sở hữu **1 nhánh Git + 1 thư mục code + phần báo cáo & slide** tương ứng (công bằng tuyệt đối, không dẫm chân nhau):

| Vai trò | Phụ trách | Nhánh Git | Thư mục sở hữu | Công việc thật cần thực hiện & Đầu ra bắt buộc (DoD) |
| :---: | :--- | :--- | :--- | :--- |
| **TV 1** | **Lê Như Hoàng** (`066206005759` · `@HoangLN714`) | `feat/tv1-sumo-sim` | `src/tv1_simulation/` | Cài Eclipse SUMO, biên dịch mạng 12 đoạn (`highway.net.xml`), tinh chỉnh hành vi VN chuẩn vs. kém, chạy đủ **12 kịch bản thật** (2 hành vi × 3 mức lưu lượng × 2 loại sự cố: 1 làn / 2 làn) và xuất E1 XML + JSON metadata. |
| **TV 2** | **Trần Quốc Phong** (`075206006144` · `@tranquocphong113`) | `feat/tv2-sensor-pipeline` | `src/tv2_sensor_pipeline/` | Xử lý toàn bộ E1 XML thật của TV 1 → xuất `sensor_data.csv` & `ground_truth.csv` (kèm nhãn sóng nén `wave_events`); thử nghiệm **3 mức nhiễu cảm biến** & trích xuất **Virtual Loop CSV** từ 2–3 clip CCTV thật. |
| **TV 3** | **Dương Nguyễn Trung Kiên** (`079206002256` · `@trungkien09072006`) | `feat/tv3-california-aid` | `src/tv3_california/` | Kiểm chứng California Gốc, #7, #8 trên dữ liệu SUMO thật; chạy **Grid Search** tối ưu ngưỡng `(T1, T2, T3, T4, T5)` theo mức lưu lượng/nhiễu; xuất `cal8_params.json` kiểm chứng **Sim-to-Real**. |
| **TV 4** | **Phạm Minh Sơn** (`064206003269` · `@minhson152`) | `feat/tv4-ml-vsl` | `src/tv4_ml_vsl/` | Tối ưu **RF & MLP** (tách Train/Test theo `scenario_id`, xử lý lệch lớp, phân tích **Feature Importance** `emergency_lane_flow_vph` VN), xuất `mlp_model.joblib`; ghép **Closed-loop TraCI VSL** thật vào SUMO → xuất `vsl_comparison.csv`. |
| **TV 5** | **Phan Thanh Tùng** (`066206004656` · `@tungf2006`) *(Leader)* | `feat/tv5-eval-dashboard` | `src/tv5_eval_dashboard/` | Tổng hợp đánh giá `DR, FAR, MTTD, PI, ROC/AUC` + **Confusion Matrix** + so sánh `vn_standard` vs. `vn_bad`; hoàn thiện **Streamlit TMC Dashboard 4 tab** (Bản đồ 5 km, Benchmark, VSL, Sim-to-Real CCTV & Replay). |

> **Vai trò Tech Lead — Phan Thanh Tùng (`066206004656`):** Giữ chuẩn `src/common/` & `configs/highway_config.yaml`, review mọi Pull Request vào `dev`/`main`, kiểm soát tiến độ 4 mốc kiểm soát (Gate 1–4) và trực tiếp phụ trách **TV 5 (Evaluation & TMC Dashboard)**.

---

## 3. Lộ Trình Thực Hiện 4 Tuần Nén (5 Sprints & 5 Gates · Hạn nội bộ 18/01/2027, Đệm 19/01)

| Sprint / Mốc ngày | Mục tiêu trọng tâm | Cổng kiểm soát cuối Sprint (Gate) |
| :---: | :--- | :--- |
| **Sprint 1**<br>*(23/12 – 29/12/2026)* | Setup `.venv`, `pytest -v` xanh (**24/12**); TV 3 thu thập 2–3 clip CCTV + mốc sự cố (**27/12**); TV 1 cài Eclipse SUMO, hiệu chỉnh hành vi VN (`vn_standard` vs `vn_bad`) và chạy đủ **14 kịch bản thật** (**29/12**). | **Gate 1 (29/12/2026):** 5/5 mở PR vào `dev`, CI xanh 100%, đủ XML SUMO thật & clip CCTV trên Drive. |
| **Sprint 2**<br>*(30/12 – 06/01/2027)* | TV 2 xuất `sensor_data.csv` & `ground_truth.csv` thật + lọc nhiễu 3 mức (**02/01**); TV 2 chạy YOLOv8n + ByteTrack Virtual Loop xuất `video_sensor_data.csv` (**06/01**). | **Gate 2 (06/01/2027):** Dữ liệu SUMO thật v1.0 & dữ liệu Virtual Loop CCTV đạt 100% Schema Data Contract. |
| **Sprint 3**<br>*(03/01 – 08/01/2027 · gối đầu)* | TV 3 chạy Grid Search tối ưu `(T1..T5)` + phân tích sóng nén/nhiễu (**08/01**); TV 4 huấn luyện MLP (& RF tham khảo) theo LOSO + Feature Importance (**08/01**); cả nhóm dựng khung báo cáo Word song song từ **05/01**. | **Gate 3 (08/01/2027):** Chốt bảng đối chứng AID thật (`DR, FAR, MTTD, PI, ROC`, Confusion Matrix) & `cal8_params.json`, `mlp_model.joblib`. |
| **Sprint 4**<br>*(09/01 – 15/01/2027)* | TV 4 + TV 1 ghép **Closed-loop TraCI VSL** thật (`No-VSL` vs `VSL`) xuất `vsl_comparison.csv` (**11/01**); TV 5 chạy Sim-to-Real & hoàn thiện Dashboard TMC **4 tab** (**14/01**). | **Gate 4 — Hard Freeze (15/01/2027):** Đóng băng code, merge vào `main`, demo mượt 4 tab & xuất đủ hình ảnh/video dự phòng. |
| **Sprint 5**<br>*(16/01 – 18/01 + Đệm 19/01)* | TV 1 – TV 4 nộp chương Word + 3–4 slide đúng module (**16/01**); TV 5 tổng hợp chuẩn `tieu-luan-vn`, diễn tập 15 phút (**18/01**). Ngày **19/01** dành riêng để rà soát & chỉnh sửa lần cuối trước **20/01/2027**. | **Gate 5 (18/01/2027 · Đệm 19/01):** Hoàn chỉnh báo cáo, slide, video demo sẵn sàng nộp trước **20/01/2027**. |

---

## 4. Quy Tắc Phối Hợp Bắt Buộc (Chuẩn Dự Án Thật)

1. **Khóa Hợp đồng Dữ liệu:** Mọi đầu vào/ra CSV tuân thủ tuyệt đối [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md) (4 bảng CSV + `BaseIncidentDetector`). Không tự ý sửa `src/common/` hoặc `configs/` khi chưa báo Leader.
2. **Luật Git & CI:** Code trên nhánh `feat/tvX-*` của mình → chạy `pytest -v` xanh → mở **Pull Request vào `dev`** → chờ GitHub Actions CI (`verify-contracts`) xanh & Leader duyệt merge. **Không push trực tiếp lên `main` hoặc `dev`.**
3. **Kỷ luật kiểm thử (TDD):** Mọi tính năng/sửa lỗi mới phải có unit test kèm theo trong `tests/test_tvX_*.py` và chứng minh test pass trước khi tạo PR.
4. **Nhịp đồng bộ 4 tuần nước rút:** Họp **Stand-up nhanh 10–15 phút vào tối Thứ 4 & tối Chủ nhật** hằng tuần (review PR & tháo gỡ nút thắt ngay), kèm nguyên tắc báo tắc trong 24h để không trượt dây chuyền trước hạn **18/01/2027**.

---

## 5. Tài Liệu Tham Chiếu Nhanh Trong Repo

- **Thiết kế & 6 sơ đồ (Architecture, ERD, Class, Sequence, State, Use Case):** [`docs/ARCHITECTURE_DESIGN.md`](ARCHITECTURE_DESIGN.md) & thư mục [`docs/diagrams/`](diagrams/)
- **Hợp đồng dữ liệu CSV & công thức ITS:** [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md)
- **Quy chuẩn Git, Commit & PR:** [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- **Hướng dẫn cài đặt & chạy nhanh (3 phút):** [`README.md`](../README.md)

---

## 6. Mời 4 Thành Viên Xem & Đánh Giá Kế Hoạch

Các bạn đọc kế hoạch trên và **phản hồi trực tiếp trên GitHub Issue** theo 3 nội dung:
- [x] **Đăng ký / xác nhận đủ 5/5 vị trí** (`TV 1`: Lê Như Hoàng · `066206005759`, `TV 2`: Trần Quốc Phong · `075206006144`, `TV 3`: Dương Nguyễn Trung Kiên · `079206002256`, `TV 4`: Phạm Minh Sơn · `064206003269`, `TV 5`: Phan Thanh Tùng · `066206004656`).
- [ ] **Góp ý điều chỉnh** (nếu có điểm nào trong phạm vi, khối lượng việc hoặc lịch **4 tuần nén / hạn nội bộ 18/01/2027** chưa hợp lý).
- [ ] **Xác nhận đã cài `.venv` và chạy `pytest -v` thành công (100% passed)** trên máy cá nhân.
