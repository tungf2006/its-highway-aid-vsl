# Sổ Tay Leader & Kế Hoạch Kick-off — Nhóm Thanh Tùng

> **Nhóm trưởng / Tech Lead:** Phan Thanh Tùng — **MSSV:** `066206004656` (Phụ trách **TV 5**)  
> **Quy mô:** 5 thành viên (Leader + 4 thành viên)  
> **Ngày bắt đầu triển khai:** Ngày mai (Sprint 1 — Day 1)

---

## 1. Checklist Leader Phan Thanh Tùng Cần Làm Ngay Tối Nay (Trước Giờ Kick-off)

1. **Tạo GitHub Repository Private/Public** tên `its-highway-aid-vsl` và đẩy repo local này lên:
   ```powershell
   git remote add origin https://github.com/<username>/its-highway-aid-vsl.git
   git push -u origin main
   git push -u origin dev
   git push -u origin feat/tv1-sumo-sim feat/tv2-sensor-pipeline feat/tv3-california-aid feat/tv4-ml-vsl feat/tv5-eval-dashboard
   ```
2. **Bật Branch Protection trên GitHub** (`Settings → Branches → Add branch protection rule`):
   - Khóa nhánh `main`: bật *Require a pull request before merging* + *Require status checks to pass (`verify-contracts`)*.
   - Khóa nhánh `dev`: bật *Require a pull request before merging* (Leader review mới được merge).
3. **Mời 4 thành viên vào Repo** với quyền `Write` và gửi file [`docs/ITS_Team_Task_Assignment_and_Conventions.xlsx`](ITS_Team_Task_Assignment_and_Conventions.xlsx) (sheet `01_Chon_Vai_Tro`) để 4 bạn tự đăng ký vào 4 vai **TV 1 → TV 4** (Leader **Phan Thanh Tùng** — `066206004656` giữ cố định vai **TV 5** để kiểm soát Data Contract, bộ chỉ số đánh giá và Dashboard TMC).
4. **Tạo 5 GitHub Issues cho Tuần 1** (dùng mẫu `.github/ISSUE_TEMPLATE/task.md` đã dựng sẵn) & tạo sẵn 5 thư mục trên Google Drive chung (`01_SUMO_Raw_XML/`, `02_CCTV_Clips/`, `03_Processed_CSV/`, `04_Trained_Models/`, `05_Report_and_Slides/`) để trao đổi file nặng ngoài Git.

---

## 2. Agenda Họp Kick-off Sáng Mai (30 Phút Gọn Gàng, Ra Việc Ngay)

| Thời lượng | Nội dung | Đầu ra bắt buộc sau cuộc họp |
| :---: | :--- | :--- |
| **00–05 phút** | Leader giới thiệu đề tài, mục tiêu sản phẩm cuối (Demo Dashboard + Báo cáo so sánh 2 hành vi VN & No-VSL vs VSL) | Cả nhóm hiểu rõ bức tranh lớn |
| **05–15 phút** | Chốt phân công 5 người vào 5 module (`TV1..TV5`) & giải thích **Data Contract** (`docs/DATA_CONTRACT.md`) | Mỗi người nhận 1 nhánh `feat/tvX-*` & 1 thư mục riêng |
| **15–22 phút** | Demo trực tiếp trên máy Leader: chạy `scripts/run_pipeline_demo.py`, `pytest -v` và Dashboard Streamlit | Cả nhóm thấy khung code đã chạy thông mạch 100% |
| **22–30 phút** | Cài môi trường `.venv` tại chỗ cho 4 bạn, kiểm tra `git checkout feat/tvX-*` và chốt lịch Stand-up 10 phút vào thứ 4 & Chủ nhật | **100% thành viên chạy được `pytest` PASS ngay trong ngày đầu** |

---

## 3. Phân Công Chi Tiết, Ma Trận RACI & Tiêu Chuẩn Hoàn Thành (DoD)

| Module | Phụ trách (Điền tên) | Đầu vào | Đầu ra bắt buộc (Deliverables) | Mục báo cáo / Slide đảm nhận |
| :--- | :--- | :--- | :--- | :--- |
| **TV 1** | *(Điền tên)* | `highway_config.yaml` | Mạng SUMO 6 km (5 km chính, 3+1 làn), 2 profile hành vi VN, 12–14 kịch bản chạy ổn định + metadata sự cố; phối hợp TV 4 chuẩn hóa tên edge/lane cho TraCI VSL *(yêu cầu cài Eclipse SUMO)* | Chương Cơ sở mô phỏng SUMO & đặc trưng cao tốc VN |
| **TV 2** | *(Điền tên)* | E1 XML từ TV 1 + 2–3 clip CCTV & mốc sự cố từ TV 3 | `parser.py`, `noise_injector.py` (3 mức nhiễu + bộ lọc làm mượt), `ground_truth.py` → `sensor_data.csv` & `ground_truth.csv`; **thêm `video_virtual_loop.py`** (YOLOv8n + ByteTrack + đo ROI 3 vùng) xuất `video_sensor_data.csv` chuẩn Schema | Chương Thu thập dữ liệu cảm biến vòng từ, xử lý nhiễu & Vòng dò ảo CCTV |
| **TV 3** | *(Điền tên)* | `sensor_data.csv` + 2–3 clip CCTV thô | California Gốc, #7, #8 kế thừa `BaseIncidentDetector` + Grid Search tối ưu `(T1..T5)` + phân tích độ nhạy 3 mức nhiễu & `wave_false_alarms` + lưu `cal8_params.json`; **hỗ trợ TV 2 tìm & gán nhãn mốc giây sự cố trên 2–3 clip CCTV** | Chương Thuật toán AID họ California, chống sóng nén & tối ưu ngưỡng |
| **TV 4** | *(Điền tên & MSSV)* | `sensor_data.csv` + SUMO TraCI | Đối chứng chính **MLP** (kèm RF tham khảo, Feature Importance) + `mlp_model.joblib` cho Sim-to-Real → `predictions_mlp.csv`; VSL Controller (`100→80→60 km/h`) → `vsl_comparison.csv` *(bắt buộc cài Eclipse SUMO để chạy TraCI Closed-loop)* | Chương Mô hình MLP đối chứng & Điều khiển tốc độ biến thiên VSL |
| **TV 5** | **Phan Thanh Tùng** (`066206004656`) *(Leader)* | `ground_truth.csv`, `predictions_*.csv`, `vsl_comparison.csv`, `video_sensor_data.csv` | Bộ tính `DR, FAR, MTTD, PI, ROC/AUC` + Dashboard Streamlit TMC hoàn chỉnh (bản đồ 5 km, VSL, Replay & **Tab Sim-to-Real Video Verification**) | Chương Đánh giá thực nghiệm (SUMO + Sim-to-Real) & Demo TMC |

### Ma trận RACI (Ai làm — Ai chịu trách nhiệm cuối)
- **R (Responsible — Làm trực tiếp):** TV phụ trách đúng thư mục `src/tvX_*/`.
- **A (Accountable — Duyệt PR & giữ chuẩn):** Leader **Phan Thanh Tùng** (duyệt mọi PR vào `dev`/`main`, kiểm soát `src/common/`).
- **C (Consulted — Phối hợp biên):**
  - TV 1 ↔ TV 2: định dạng file XML E1 & JSON metadata sự cố.
  - TV 1 ↔ TV 4: hàm chạy Closed-loop TraCI & `edge.setMaxSpeed()`.
  - TV 3/TV 4 ↔ TV 5: cột `score` chuẩn hóa `[0, 1]` để vẽ ROC mượt.

---

## 4. Lộ Trình 10 Tuần (5 Sprints × 2 Tuần)

- **Sprint 1 — Tuần 1–2 (Khởi động, Setup & Chạy thông mạch Mock):**
  - Cả 5 người setup `.venv`, chạy `pytest -v` (đảm bảo **71+ passing tests**, 100% pass), mở PR đầu tiên vào `dev` làm quen quy trình Git + CI.
  - TV 1 & TV 4 cài Eclipse SUMO; TV 1 biên dịch mạng 12 đoạn 500 m (`seg_00..seg_11`) chạy xe cơ bản trên `sumo-gui`.
  - TV 2–TV 5 mở rộng tính năng và unit test TDD trên Mock Data.
  - **Gate 1 (Cuối Tuần 2):** Merge vòng 1 vào `dev`, CI xanh 100%, TV 1 xác nhận mạng SUMO chạy ổn định.

- **Sprint 2 — Tuần 3–4 (Dữ liệu SUMO thật & 3 Mức Nhiễu Cảm Biến):**
  - TV 1 hiệu chỉnh hành vi VN (`vn_standard` vs `vn_bad`), chạy đủ 12 kịch bản thật bàn giao XML + JSON metadata cho TV 2.
  - TV 2 xuất bộ dữ liệu thật `sensor_data.csv` & `ground_truth.csv` (v1.0) kèm thử nghiệm 3 mức nhiễu và bộ lọc trung vị/bù mất gói.
  - **Gate 2 (Cuối Tuần 4):** Bộ dữ liệu SUMO thật đạt 100% kiểm định Schema Data Contract.

- **Sprint 3 — Tuần 5–6 (Tối Ưu California & Học Máy Trên Dữ Liệu Thật):**
  - TV 3 chạy Grid Search tối ưu `(T1..T5)` theo từng mức lưu lượng/nhiễu và phân tích độ bền chống sóng nén của California #8.
  - TV 4 huấn luyện RF & MLP (tách theo `scenario_id`, chống data leakage) + phân tích **Feature Importance** chứng minh giá trị đặc trưng `emergency_lane_flow_vph` VN.
  - **Gate 3 (Cuối Tuần 6):** Chốt bảng đối chứng thật (`DR, FAR, MTTD, PI, ROC`, Confusion Matrix) giữa 5 mô hình AID.

- **Sprint 4 — Tuần 7–8 (Closed-loop TraCI VSL, Kiểm Chứng Video Sim-to-Real & TMC Dashboard):**
  - TV 4 + TV 1 ghép `California #8` & `MLP` vào vòng lặp TraCI kích hoạt VSL (`100 → 80 → 60 km/h`), chạy cặp `No-VSL` vs `VSL` cùng seed → xuất `vsl_comparison.csv` thật.
  - TV 2 chạy `video_virtual_loop.py` trên 2–3 clip CCTV cao tốc cố định → xuất `video_sensor_data.csv`; TV 3 & TV 4 nạp bộ ngưỡng `Cal #8` & model `MLP` đã tối ưu từ SUMO chạy đối chứng Sim-to-Real.
  - TV 5 (**Phan Thanh Tùng**) nạp toàn bộ dữ liệu thật vào Streamlit Dashboard TMC, hoàn thiện **Auto-Play Replay**, so sánh `vn_standard` vs `vn_bad`, **Tab Sim-to-Real Video Verification** (kèm Khuyến nghị VSL) và xuất hình chất lượng cao.
  - **Gate 4 — Code Freeze (Cuối Tuần 8):** Đóng băng tính năng, merge vào `main`.

- **Sprint 5 — Tuần 9–10 (Báo Cáo, Slide, Tuần Buffer & Diễn Tập Bảo Vệ):**
  - **Tuần 9:** Mỗi thành viên viết phần báo cáo Word (`tieu-luan-vn`) & 3–4 slide đúng module mình code; Leader tổng hợp bản hoàn chỉnh.
  - **Tuần 10 (Buffer):** Xử lý lỗi phát sinh, diễn tập demo 15 phút & luyện hỏi đáp phản biện (sóng nén, data leakage, làn khẩn cấp VN).
  - **Gate 5 (Cuối Tuần 10):** Hoàn thiện toàn bộ hồ sơ nộp & bảo vệ.

---

## 5. Mẫu Tin Nhắn Giao Việc Gửi Group Chat Ngay Hôm Nay (Copy & Dán)

> Chào team **Thanh Tùng**,
>
> Mình (Tùng) đã khởi tạo xong toàn bộ khung dự án chuẩn chỉnh cho đồ án ITS (`its-highway-aid-vsl`) gồm cấu trúc 5 module độc lập, bộ dữ liệu giả lập chạy được ngay (không cần chờ SUMO), bộ kiểm thử tự động CI và Dashboard khung.
>
> **Link repo:** `<dán-link-GitHub>`
>
> **Nhiệm vụ chuẩn bị trước buổi Kick-off ngày mai (15 phút):**
> 1. Mở file [`docs/ITS_Team_Task_Assignment_and_Conventions.xlsx`](ITS_Team_Task_Assignment_and_Conventions.xlsx) (sheet `01_Chon_Vai_Tro`) để xem chi tiết công việc & quy ước nhóm, sau đó đăng ký chọn vai **TV 1 → TV 4** (mình giữ **TV 5 — Leader**).
> 2. Cài Python 3.11+ và Git (riêng **TV 1 và TV 4** cài thêm Eclipse SUMO; **TV 2** cài thêm gói video sau khi nhận vai).
> 3. Clone repo, chạy lệnh cài `.venv` theo mục Quickstart trong `README.md` và chạy thử `pytest -v` (đảm bảo **71+ passing tests**, 100% pass).
> 4. Đọc trước `docs/DATA_CONTRACT.md` và `CONTRIBUTING.md` (mỗi bạn chỉ code trên nhánh `feat/tvX-*` và thư mục `src/tvX_*/` của mình; file `.xml`, `.mp4`, `.joblib` nặng trao đổi qua 5 thư mục Google Drive chung `01_SUMO_Raw_XML/`..`05_Report_and_Slides/`, tuyệt đối không đẩy lên Git hoặc đẩy trực tiếp lên `main`).
>
> Sáng mai lúc `<giờ>` nhóm họp Kick-off 30 phút chốt vai trò TV1–TV5, giao Issue Tuần 1 và bắt đầu chạy Sprint 1 luôn nhé!
