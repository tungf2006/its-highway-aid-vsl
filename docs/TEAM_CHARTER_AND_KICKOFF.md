# Sổ Tay Leader & Kế Hoạch Kick-off — Nhóm Thanh Tùng

> **Nhóm trưởng / Tech Lead:** Phan Thanh Tùng — **MSSV:** `066206004656` (Phụ trách **TV 5**)  
> **Quy mô:** 5 thành viên (Leader + 4 thành viên)  
> **Ngày bắt đầu triển khai:** 21/12/2026 (**Cập nhật tiến độ:** 23/12/2026 · **Hạn nội bộ:** 18/01/2027 · **Đệm rà soát cuối:** 19/01/2027 · **Mục tiêu dự kiến nộp:** trước **20/01/2027** — ~4 tuần)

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
3. **Mời 4 thành viên vào Repo** với quyền `Write`: **Lê Như Hoàng** (`@HoangLN714` — TV 1), **Trần Quốc Phong** (`@tranquocphong113` — TV 2), **Dương Nguyễn Trung Kiên** (`@trungkien09072006` — TV 3), **Phạm Minh Sơn** (`@minhson152` — TV 4). Danh sách đăng ký đã chốt **5/5** trong [`docs/ITS_Team_Task_Assignment_and_Conventions.xlsx`](ITS_Team_Task_Assignment_and_Conventions.xlsx) (Leader **Phan Thanh Tùng** — `066206004656`, `@tungf2006` giữ vai **TV 5**).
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

| Module | Phụ trách (Họ tên · MSSV · GitHub) | Đầu vào | Đầu ra bắt buộc (Deliverables) | Mục báo cáo / Slide đảm nhận |
| :--- | :--- | :--- | :--- | :--- |
| **TV 1** | **Lê Như Hoàng** (`066206005759` · `@HoangLN714`) | `highway_config.yaml` | Mạng SUMO 6 km (5 km chính, 3+1 làn), 2 profile hành vi VN, 12–14 kịch bản chạy ổn định + metadata sự cố; phối hợp TV 4 chuẩn hóa tên edge/lane cho TraCI VSL *(yêu cầu cài Eclipse SUMO)* | Chương Cơ sở mô phỏng SUMO & đặc trưng cao tốc VN |
| **TV 2** | **Trần Quốc Phong** (`075206006144` · `@tranquocphong113`) | E1 XML từ TV 1 + 2–3 clip CCTV & mốc sự cố từ TV 3 | `parser.py`, `noise_injector.py` (3 mức nhiễu + bộ lọc làm mượt), `ground_truth.py` → `sensor_data.csv` & `ground_truth.csv`; **thêm `video_virtual_loop.py`** (YOLOv8n + ByteTrack + đo ROI 3 vùng) xuất `video_sensor_data.csv` chuẩn Schema | Chương Thu thập dữ liệu cảm biến vòng từ, xử lý nhiễu & Vòng dò ảo CCTV |
| **TV 3** | **Dương Nguyễn Trung Kiên** (`079206002256` · `@trungkien09072006`) | `sensor_data.csv` + 2–3 clip CCTV thô | California Gốc, #7, #8 kế thừa `BaseIncidentDetector` + Grid Search tối ưu `(T1..T5)` + phân tích độ nhạy 3 mức nhiễu & `wave_false_alarms` + lưu `cal8_params.json`; **hỗ trợ TV 2 tìm & gán nhãn mốc giây sự cố trên 2–3 clip CCTV** | Chương Thuật toán AID họ California, chống sóng nén & tối ưu ngưỡng |
| **TV 4** | **Phạm Minh Sơn** (`064206003269` · `@minhson152`) | `sensor_data.csv` + SUMO TraCI | Đối chứng chính **MLP** (kèm RF tham khảo, Feature Importance) + `mlp_model.joblib` cho Sim-to-Real → `predictions_mlp.csv`; VSL Controller (`100→80→60 km/h`) → `vsl_comparison.csv` *(bắt buộc cài Eclipse SUMO để chạy TraCI Closed-loop)* | Chương Mô hình MLP đối chứng & Điều khiển tốc độ biến thiên VSL |
| **TV 5** | **Phan Thanh Tùng** (`066206004656` · `@tungf2006`) *(Leader)* | `ground_truth.csv`, `predictions_*.csv`, `vsl_comparison.csv`, `video_sensor_data.csv` | Bộ tính `DR, FAR, MTTD, PI, ROC/AUC` + Dashboard Streamlit TMC hoàn chỉnh (bản đồ 5 km, VSL, Replay & **Tab Sim-to-Real Video Verification**) | Chương Đánh giá thực nghiệm (SUMO + Sim-to-Real) & Demo TMC |

### Ma trận RACI (Ai làm — Ai chịu trách nhiệm cuối)
- **R (Responsible — Làm trực tiếp):** TV phụ trách đúng thư mục `src/tvX_*/`.
- **A (Accountable — Duyệt PR & giữ chuẩn):** Leader **Phan Thanh Tùng** (duyệt mọi PR vào `dev`/`main`, kiểm soát `src/common/`).
- **C (Consulted — Phối hợp biên):**
  - TV 1 ↔ TV 2: định dạng file XML E1 & JSON metadata sự cố.
  - TV 1 ↔ TV 4: hàm chạy Closed-loop TraCI & `edge.setMaxSpeed()`.
  - TV 3/TV 4 ↔ TV 5: cột `score` chuẩn hóa `[0, 1]` để vẽ ROC mượt.

---

## 4. Lộ Trình 4 Tuần Nén & Bảng Deadline Cụ Thể (23/12/2026 → 18/01/2027, Đệm 19/01)

> **Cập nhật lịch gấp:** Tuy giảng viên chưa công bố hạn chính thức nhưng nhóm đặt mục tiêu hoàn thành **trước 20/01/2027**. Toàn bộ kế hoạch được nén từ 10 tuần xuống **4 tuần thực chiến** với **hạn nội bộ 18/01/2027 (T2)** để dành trọn ngày **19/01/2027 (T3)** rà soát và chỉnh sửa lần cuối. Khung code, unit test và Dashboard khung đã sẵn sàng nên cả nhóm tập trung chạy dữ liệu thật và viết khung báo cáo song song từ Tuần 2.

### Bảng Deadline Cứng Theo Phụ Thuộc Dây Chuyền

| Mốc | Phụ trách | Đầu ra bắt buộc (Deliverables) | Deadline |
| :--- | :--- | :--- | :--- |
| **Checkpoint 0** | TV 1 – TV 4 | Cài `.venv`, chạy `pytest -v` xanh; TV 1 & TV 4 cài xong **Eclipse SUMO**; TV 2 cài `requirements-video.txt` | **24/12/2026** *(T5)* |
| **Mốc 1B** | **TV 3** *(song song)* | Tìm 2–3 clip CCTV cố định + bảng mốc giây sự cố thật lên Drive `02_CCTV_Clips/` | **27/12/2026** *(CN)* |
| **Mốc 1A** | **TV 1** | 12 kịch bản sự cố + 2 baseline sóng nén → upload `*_e1_output.xml` & JSON metadata lên Drive `01_SUMO_Raw_XML/` | **29/12/2026** *(T3)* |
| **Mốc 2A** | **TV 2** | `sensor_data.csv` & `ground_truth.csv` v1.0 đạt chuẩn Data Contract + bộ lọc làm mượt 3 mức nhiễu | **02/01/2027** *(T7)* |
| **Mốc 2B** | **TV 2** | `video_sensor_data.csv` từ Virtual Loop 3 vùng ROI trên 2–3 clip CCTV | **06/01/2027** *(T4)* |
| **Mốc 3A** | **TV 3** | California Gốc/#7/#8 + Grid Search (tách Train/Test chống leakage) + phân tích sóng nén/nhiễu + `cal8_params.json` | **08/01/2027** *(T6)* |
| **Mốc 3B** | **TV 4** | MLP (+ RF tham khảo) LOSO + Feature Importance (`emg_flow_up`) + `mlp_model.joblib` | **08/01/2027** *(T6)* |
| **Mốc 4** | **TV 4 + TV 1** | Closed-loop TraCI VSL (`No-VSL` vs `VSL`, cùng seed) → `vsl_comparison.csv` | **11/01/2027** *(T2)* |
| **Mốc 5 (Core MVP)** | **TV 5** *(Leader)* | Nạp toàn bộ dữ liệu thật + chạy `run_sim_to_real_eval.py` + chốt số liệu 4 tab Dashboard TMC | **14/01/2027** *(T5)* |
| **Hard Freeze** | **Cả nhóm** | Đóng băng toàn bộ code & tính năng, merge hoàn tất vào `main`, xuất biểu đồ & video demo | **15/01/2027** *(T6)* |
| **Nộp chương Word & Slide** | **TV 1 – TV 4** | Nộp bản nháp chương Word + 3–4 slide đúng module lên Drive `05_Report_and_Slides/` *(viết khung từ 05/01)* | **16/01/2027** *(T7)* |
| **Hoàn thiện nội bộ** | **Cả nhóm** | Hoàn tất báo cáo Word (`tieu-luan-vn`), slide hợp nhất và diễn tập phản biện 15 phút | **18/01/2027** *(T2)* |
| **Đệm rà soát cuối** | **Cả nhóm** | Soát lỗi chính tả, số liệu, trích dẫn, kiểm tra demo/link dự phòng trước hạn 20/01/2027 | **19/01/2027** *(T3)* |

### Diễn Giải Theo Giai Đoạn (5 Sprint Nén)

- **Sprint 1 (23/12 – 29/12/2026 | Setup, SUMO thật & Clip CCTV):**
  - Chốt Checkpoint 0 ngày **24/12**; TV 3 chạy song song thu thập 2–3 clip CCTV & gán mốc giây sự cố thật (**27/12**).
  - TV 1 hoàn tất mạng 6 km (12 đoạn `seg_00..seg_11`), tinh chỉnh hành vi VN (`vn_standard` vs `vn_bad`) và xuất đủ 14 kịch bản E1 XML + JSON metadata (**29/12**).
  - **Gate 1 (29/12/2026):** Đủ XML SUMO thật & clip CCTV trên Drive, CI xanh 100%.

- **Sprint 2 (30/12/2026 – 06/01/2027 | Dữ liệu sạch CSV & Virtual Loop CCTV):**
  - TV 2 bàn giao `sensor_data.csv` & `ground_truth.csv` v1.0 (**02/01**) để mở khóa ngay cho TV 3 & TV 4.
  - TV 2 chạy tiếp YOLOv8n + ByteTrack xuất `video_sensor_data.csv` (**06/01**).
  - **Gate 2 (06/01/2027):** Bộ dữ liệu SUMO thật v1.0 & dữ liệu vòng dò ảo CCTV đạt 100% Schema.

- **Sprint 3 (03/01 – 08/01/2027 | Gối đầu — Đối chứng AID California & MLP):**
  - TV 3 tối ưu California `(T1..T5)` + chống sóng nén, xuất `cal8_params.json` (**08/01**).
  - TV 4 huấn luyện MLP/RF theo LOSO + Feature Importance, xuất `mlp_model.joblib` (**08/01**).
  - *Song song:* Cả nhóm dựng sẵn khung chương báo cáo Word từ **05/01** để tránh dồn việc cuối kỳ.
  - **Gate 3 (08/01/2027):** Chốt bảng đối chứng thật (`DR, FAR, MTTD, PI, ROC`, Confusion Matrix) và đủ đầu vào Sim-to-Real.

- **Sprint 4 (09/01 – 15/01/2027 | Closed-loop VSL, Sim-to-Real, Dashboard & Hard Freeze):**
  - TV 4 + TV 1 ghép `California #8` & `MLP` vào TraCI Closed-loop VSL (`100 → 80 → 60 km/h`) → `vsl_comparison.csv` (**11/01**).
  - TV 5 (**Phan Thanh Tùng**) tích hợp toàn bộ dữ liệu thật + Tab 4 Sim-to-Real lên Dashboard TMC (**14/01**).
  - **Gate 4 — Hard Freeze (15/01/2027):** Đóng băng code, merge vào `main`, xuất toàn bộ hình ảnh & quay video demo dự phòng.

- **Sprint 5 (16/01 – 18/01/2027 + Đệm 19/01/2027 | Báo Cáo, Slide & Rà Soát Cuối):**
  - TV 1 – TV 4 nộp chương Word + 3–4 slide đúng module (**16/01**); TV 5 tổng hợp chuẩn `tieu-luan-vn`, hoàn thiện slide & diễn tập phản biện 15 phút (**18/01**).
  - **Gate 5 (18/01/2027):** Hoàn thiện nội bộ toàn bộ hồ sơ nộp.
  - **Đệm rà soát cuối (19/01/2027):** Kiểm tra lần cuối toàn bộ số liệu, trích dẫn, định dạng Word/Slide và sẵn sàng nộp trước **20/01/2027**.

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
