# Bảng Điều Hành Tiến Độ & Checklist Toàn Trình — Nhóm Thanh Tùng (`TEAM_PROGRESS.md`)

> **Cập nhật lần cuối:** `23/12/2026` *(bởi Tech Lead Phan Thanh Tùng — `@tungf2006`)*  
> **Mục tiêu hoàn thành nội bộ:** **`18/01/2027` (T2)** · **Đệm rà soát cuối:** **`19/01/2027` (T3)** *(sẵn sàng nộp trước `20/01/2027`)*  
> **Phạm vi tài liệu:** **Single Source of Truth** phủ **100% công việc từ Gate 0 hôm nay (`23/12/2026`) đến lúc đóng gói nộp bài & bảo vệ 15 phút (`19/01/2027`)**. Mọi tên file, cột CSV, cờ CLI và bảng số liệu dưới đây đều đối chiếu trực tiếp với mã nguồn trong repo.

---

## 1. Tổng Quan Gate 0, Trạng Thái PR & Chuỗi Phụ Thuộc

| Thành viên | Vai trò | Nhánh Git | Gate 0 (`pytest` + Tool) | PR đã merge vào `dev` | Nút thắt kế tiếp (Deadline) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Lê Như Hoàng** (`@HoangLN714`) | **TV 1** — SUMO & Incident Gen | `feat/tv1-sumo-sim` | **9/10** *(thiếu ảnh `git branch`)* | **PR #5, PR #7** | **`29/12/2026`** — 15 kịch bản XML thật |
| **Trần Quốc Phong** (`@tranquocphong113`) | **TV 2** — Sensor & Virtual Loop | `feat/tv2-sensor-pipeline` | **8.5/10** *(thiếu ảnh `git branch`)* | **PR #8** | **`02/01`** CSV thật · **`06/01`** CCTV CSV |
| **Dương Nguyễn Trung Kiên** (`@trungkien09072006`) | **TV 3** — California AID | `feat/tv3-california-aid` | **8.5/10** *(PASS)* | *(Chưa có PR)* | **`27/12/2026`** — Clip CCTV & nhãn giây |
| **Phạm Minh Sơn** (`@minhson152`) | **TV 4** — ML & Closed-loop VSL | `feat/tv4-ml-vsl` | **10/10** *(PASS)* | *(Chưa có PR)* | **`08/01`** MLP/RF · **`11/01`** VSL |
| **Phan Thanh Tùng** (`@tungf2006`) | **TV 5** — Eval & TMC Dashboard *(Leader)* | `feat/tv5-eval-dashboard` | **PASS** | **PR #2, PR #3, PR #6** | **`14/01/2027`** — Tích hợp Core MVP |

### Chuỗi phụ thuộc bắt buộc (Ai chờ ai?)
```text
TV 3 (27/12: 2–3 clip CCTV + bảng nhãn giây) ───────────────────► TV 2 (06/01: video_sensor_data.csv) ──┐
                                                                                                         ├──► TV 5 (14/01: Dashboard + Sim-to-Real)
TV 1 (29/12: 15 XML SUMO thật) ─► TV 2 (02/01: CSV thật v1.0) ─┬─► TV 3 (08/01: cal8_params.json) ──────┤
                                                                └─► TV 4 (08/01: mlp_model.joblib) ──────┤
                                                                    TV 4 + TV 1 (11/01: vsl_comparison) ─┘
```

### Quy ước 5 Thư mục Google Drive Chung (tất cả file nặng — không push lên Git)
- Thư mục gốc: [`ITS_ThanhTung_Shared_Data`](https://drive.google.com/drive/folders/1Pz41sXSgXXqgNDaAsiHUhgl36kRa7D2g)
  1. [`01_SUMO_Raw_XML`](https://drive.google.com/drive/folders/1Vn7HPKlJRrFqAZQC-iDFdQVp_aPB_dDI) — TV 1 nộp `handoff/*_e1_output.xml`, `*_incident_metadata.json`, `batch_manifest.json`.
  2. [`02_CCTV_Clips`](https://drive.google.com/drive/folders/13Z7WNaZAemwzZ4CHnwRnrW_X8YkrKzrL) — TV 3 nộp 2–3 clip `.mp4` + bảng nhãn `cctv_labels.csv` (hoặc `.md`).
  3. [`03_Processed_CSV`](https://drive.google.com/drive/folders/1F1ZHJfHARP10kkGVMl6uv3yjD7mOz20Y) — TV 2 nộp `sensor_data.csv`, `ground_truth.csv`, `video_sensor_data.csv` (và TV 3/4/5 trao đổi `predictions_*.csv`, `vsl_comparison.csv`).
  4. [`04_Trained_Models`](https://drive.google.com/drive/folders/12PF32veo7qrLgOsoYRhA_2BfJqISG21U) — TV 3 nộp `cal8_params.json`, TV 4 nộp `mlp_model.joblib` (kèm file text ghi phiên bản `scikit-learn`).
  5. [`05_Report_and_Slides`](https://drive.google.com/drive/folders/13hbiyxlom1GkHbgNLTXjSJsfwzJ0EGfs) — Cả nhóm nộp nháp chương Word, slide, báo cáo tổng hợp và video demo dự phòng.

---

## 2. Chi Tiết Từng Thành Viên (Đã Làm · Đang Làm · Cần Làm · Sẽ Phải Làm)

### TV 1 — Lê Như Hoàng (`066206005759` · `@HoangLN714`)
- **Nhánh:** `feat/tv1-sumo-sim` · **Thư mục:** `src/tv1_simulation/`
- **Đã làm:**
  - Merge **PR #5** (`93c06f2`): hiệu chỉnh `vn_violator`, sửa lỗi va chạm chướng ngại vật SUMO, thêm `batch_runner.py` (ma trận mặc định **15 kịch bản**: 12 sự cố + 3 baseline sóng nén) và bổ sung unit tests.
  - Merge **PR #7** (`81ca3c7`): bắt buộc xuất E1 XML, bổ sung trường metadata và hỗ trợ CLI `--seed`.
  - Nghiệm thu Gate 0: **`pytest -v` → `95 passed` (127.17s, Python `3.11.9`)**; đã chạy thật `sumo-gui` **Eclipse SUMO `1.29.0`** kịch bản `vn_bad_high_acc2` (246 xe tại `t=170`, đủ 3 làn chính + 1 làn khẩn cấp).
- **Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Xác nhận đứng đúng nhánh `feat/tv1-sumo-sim` (`git branch`) khi mở PR/comment kế tiếp.
  - [ ] Kích hoạt **`.venv`** khi chạy lệnh (ảnh Gate 0 đang chạy Python `3.11.9` global).
  - [ ] Đường dẫn local có dấu tiếng Việt (`D:\Code hệ thống an toàn giao thông\...`) — nếu CLI (`netconvert`/XML) báo lỗi Unicode thì chuyển sang đường dẫn không dấu (vd. `D:\its-highway-aid-vsl`).
- **Cần làm ngay — Hạn `29/12/2026` (T3, Mốc 1A — Nút mở khóa cả team):**
  - [ ] Soi trên `sumo-gui` tại **`t=900–1800`**: xác nhận xe tai nạn **không tự biến mất** (`time-to-teleport = -1`) và `vn_violator` chỉ lấn làn khẩn cấp khi ùn tắc (không lấn bậy lúc đường trống).
  - [ ] Chạy headless đủ **15 kịch bản** (`12` sự cố tại `pos_m ∈ {2250, 2750, 3250}`, `start_t=900, end_t=1800` + `3` baseline `vn_standard_medium_none`, `vn_bad_medium_none`, `vn_bad_high_none`):
    ```powershell
    python -m src.tv1_simulation.batch_runner --seed 42
    ```
  - [ ] Kiểm tra thư mục `data/raw/sumo_scenarios/handoff/` có đủ **15 cặp** `*_e1_output.xml` & `*_incident_metadata.json` + file `batch_manifest.json` → nén zip upload lên Drive **`01_SUMO_Raw_XML/`** *(không push XML nặng lên Git)*.
  - [ ] Phối hợp **Minh Sơn (TV 4)** chốt tên edge `seg_00..seg_11` tương thích `traci.edge.setMaxSpeed()`.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Dựng khung **Chương 3 (phần mô phỏng SUMO & đặc trưng hành vi VN)**.
  - **`11/01/2027` (T2 — Mốc 4):** Hỗ trợ TV 4 chạy kiểm chứng Closed-loop TraCI VSL (`No-VSL` vs `VSL`).
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp Word + 3–4 slide module TV 1 lên Drive `05_Report_and_Slides/`.
  - **`18–19/01/2027`:** Diễn tập phần mình (2–3 phút) & rà soát cuối.

---

### TV 2 — Trần Quốc Phong (`075206006144` · `@tranquocphong113`)
- **Nhánh:** `feat/tv2-sensor-pipeline` · **Thư mục:** `src/tv2_sensor_pipeline/`
- **Đã làm:**
  - Merge **PR #8** (`745b924`, `b8b7278`): thêm **bộ lọc làm mượt causal Median / EMA** trong `noise_injector.py`, mở rộng unit tests & chuẩn `ruff format`.
  - Nghiệm thu Gate 0: **`pytest -v` → `94 passed, 1 skipped` (169.80s, Python `3.14.11`)** *(1 skip do thiếu `kaleido` — chỉ TV 5 cần, không ảnh hưởng TV 2)*; cài thành công **`cv2` + `ultralytics` (`OK`)**.
- **Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Xác nhận đứng đúng nhánh `feat/tv2-sensor-pipeline` (`git branch`) khi mở PR/comment kế tiếp.
  - [ ] Nên chuyển repo khỏi `C:\Users\PHONG\.gemini\antigravity\scratch\` sang thư mục thường (vd. `D:\its-highway-aid-vsl`) tránh bị dọn nhầm.
  - [ ] Đang dùng **Python `3.14.11`** khá mới — cần smoke-test sớm `YOLOv8n + ByteTrack` trước khi nhận clip thật.
- **Cần làm ngay — Chuẩn bị & Mốc 2A (`02/01/2027`, T7):**
  - [ ] Smoke-test `video_virtual_loop.py` trên clip local `data/raw/highway_4lane_overhead_10s.mp4` để chắc chắn không lỗi wheel/torch/ByteTrack trên Python `3.14.11`.
  - [ ] Ngay khi TV 1 upload 15 XML (`29/12`), xuất **`sensor_data.csv` & `ground_truth.csv` v1.0** (đánh dấu đầy đủ `is_compression_wave` cho 3 kịch bản baseline & vùng sóng nén trong `vn_bad`).
  - [ ] Chạy kiểm nghiệm so sánh 3 mức nhiễu (`low`, `medium`, `high` trong `NOISE_PROFILES`) trước và sau bộ lọc **causal Median / EMA** (lưu bảng số liệu ngắn để đưa vào báo cáo).
  - [ ] Kiểm định schema bắt buộc trước khi upload Drive **`03_Processed_CSV/`**:
    ```powershell
    python scripts/tv5_cli.py validate-csv --schema sensor_data --path data/processed/sensor_data.csv
    python scripts/tv5_cli.py validate-csv --schema ground_truth --path data/processed/ground_truth.csv
    ```
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Dựng khung **Chương 3 (phần cảm biến vòng từ, lọc nhiễu & Virtual Loop CCTV)**.
  - **`06/01/2027` (T4 — Mốc 2B):** Nhận 2–3 clip CCTV + bảng nhãn giây từ TV 3 (`27/12`) → chạy Virtual Loop 3 vùng ROI xuất **`video_sensor_data.csv`**, kiểm định bằng `tv5_cli.py validate-csv --schema sensor_data` rồi up lên Drive **`03_Processed_CSV/`**.
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp Word + 3–4 slide module TV 2 lên Drive `05_Report_and_Slides/`.
  - **`18–19/01/2027`:** Diễn tập phần mình (2 phút) & rà soát cuối.

---

### TV 3 — Dương Nguyễn Trung Kiên (`079206002256` · `@trungkien09072006`)
- **Nhánh:** `feat/tv3-california-aid` · **Thư mục:** `src/tv3_california/`
- **Đã làm:**
  - **PASS Gate 0 (8.5/10):** **`pytest -v` → `95 passed` (88.37s, macOS)**, đứng đúng nhánh **`feat/tv3-california-aid`**.
  - Tìm được link YouTube CCTV cố định `wqctLW0Hb_0` (*"Road traffic video for object recognition"*, dài `1:00:25`), phù hợp cắt đoạn làm clip **baseline đo báo động giả (FAR)**.
- **Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Chạy `git fetch origin && git pull origin dev` để nhận **PR #5–#8** *(nhánh `origin/feat/tv3-california-aid` hiện chưa có commit mới)*.
  - [ ] Terminal có `(base)` conda bọc ngoài `.venv` — khi `pip install` kiểm tra cài đúng trong `.venv`.
  - [ ] **Không** tải nguyên file YouTube 1 tiếng `wqctLW0Hb_0`.
- **Cần làm ngay — Hạn `27/12/2026` (CN, Mốc 1B):**
  - [ ] Cắt **1 đoạn 3–5 phút** từ `wqctLW0Hb_0` (ưu tiên đoạn xe đông/chậm) làm clip baseline đo FAR.
  - [ ] Chọn thêm **1–2 clip có sự cố thật** (ưu tiên trong [`docs/VIDEO_CATALOG.md`](VIDEO_CATALOG.md): Iowa DOT `I-35` hoặc `KTLA 5`) — **bắt buộc lập kèm file bảng nhãn `cctv_labels.csv`** gồm 5 cột: `scenario_id,start_s,end_s,incident_type,notes` (để TV 2 & TV 5 đối chiếu trên Tab 4 Sim-to-Real) → upload cả clip `.mp4` lẫn `cctv_labels.csv` lên Drive **`02_CCTV_Clips/`**.
  - [ ] Trong lúc chờ CSV thật (`02/01`), chạy thử `grid_search.py` trên dữ liệu mock để quen tay (tách Train/Test theo `scenario_id`, tuyệt đối không tune & test chung tập).
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Dựng khung **Chương 4 (phần thuật toán AID họ California, chống sóng nén & tối ưu ngưỡng)**.
  - **`08/01/2027` (T6 — Mốc 3A):** Nhận `sensor_data.csv` & `ground_truth.csv` từ TV 2 (`02/01`) → hoàn tất **California Gốc (`cal_orig`), `#7` (`cal_7`), `#8` (`cal_8`)** + Grid Search (mở rộng `(T4, T5, suppression_steps)`, tách Train/Test theo `scenario_id`) + phân tích độ nhạy 3 mức nhiễu & `wave_false_alarms` → xuất:
    - `data/outputs/predictions_cal_orig.csv`, `predictions_cal_7.csv`, `predictions_cal_8.csv` (kiểm định bằng `tv5_cli.py validate-csv --schema predictions`) → Drive `03_Processed_CSV/`.
    - `data/outputs/cal8_params.json` → Drive **`04_Trained_Models/`**.
    - Mở **PR từ `feat/tv3-california-aid` → `dev`**.
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp Word + 3–4 slide module TV 3 lên Drive `05_Report_and_Slides/`.
  - **`18–19/01/2027`:** Diễn tập phần mình (2–3 phút) & rà soát cuối.

---

### TV 4 — Phạm Minh Sơn (`064206003269` · `@minhson152`)
- **Nhánh:** `feat/tv4-ml-vsl` · **Thư mục:** `src/tv4_ml_vsl/`
- **Đã làm:**
  - **PASS Gate 0 tuyệt đối (10/10):** **`pytest -v` → `95 passed` (300.68s, Python `3.13.14`)**, đứng đúng nhánh **`feat/tv4-ml-vsl`**.
  - Cài chuẩn **Eclipse SUMO `1.29.0`** (cả `sumo --version` và `netconvert --version`, đầy đủ PATH).
- **Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Chạy `git fetch origin && git pull origin dev` để nhận **PR #5–#8** và xác nhận `git status` sạch *(cuối ảnh Terminal Gate 0 có dòng `5 files changed, 424 insertions(+), 10 deletions(-)` dán nhầm)*.
  - [ ] Chạy kiểm tra **`python -c "import traci; print('OK')"`** trong `.venv`.
  - [ ] Khi chạy batch Closed-loop TraCI VSL luôn đặt **`use_gui=False`** (máy chạy `pytest` mất ~5 phút).
- **Cần làm ngay — Trước `02/01/2027`:**
  - [ ] Chạy thử Luồng A (`evaluate_leave_one_scenario_out` cho `mlp` & `rf` + trích `feature_importances_`) trên dữ liệu mock để nhận CSV thật là chốt thẳng.
  - [ ] Phối hợp **Như Hoàng (TV 1)** chốt tên edge `seg_00..seg_11` cho `traci.edge.setMaxSpeed()`.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Dựng khung **Chương 4 (phần mô hình MLP đối chứng & điều khiển VSL)**.
  - **`08/01/2027` (T6 — Mốc 3B):** Nhận `sensor_data.csv` & `ground_truth.csv` từ TV 2 (`02/01`) → huấn luyện **MLP (+ RF tham khảo)** theo **LOSO** (chống data leakage) + Feature Importance chứng minh vai trò `emergency_lane_flow_vph` → xuất:
    - `data/outputs/predictions_mlp.csv`, `predictions_rf.csv` (kiểm định bằng `tv5_cli.py validate-csv --schema predictions`) → Drive `03_Processed_CSV/`.
    - `data/outputs/mlp_model.joblib` + file ghi phiên bản `scikit-learn` (`sklearn_version.txt`) → Drive **`04_Trained_Models/`**.
  - **`11/01/2027` (T2 — Mốc 4):** Ghép `cal8_params.json` & `MLP` vào **Closed-loop TraCI VSL (`100 → 80 → 60 km/h`)**, chạy cặp `No-VSL` (`vsl_enabled=0`) vs `VSL` (`vsl_enabled=1`) **cùng `random_seed`** → xuất **`data/outputs/vsl_comparison.csv`** (kiểm định bằng `tv5_cli.py validate-csv --schema vsl_comparison`, lưu ý `total_delay_veh_hr` là tổng tích lũy toàn tuyến từ `t=0` lặp giống nhau trên mọi trạm cùng `timestamp`) → Drive `03_Processed_CSV/`.
  - Mở **PR từ `feat/tv4-ml-vsl` → `dev`**.
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp Word + 3–4 slide module TV 4 lên Drive `05_Report_and_Slides/`.
  - **`18–19/01/2027`:** Diễn tập phần mình (2–3 phút) & rà soát cuối.

---

### TV 5 — Phan Thanh Tùng (`066206004656` · `@tungf2006` · Leader)
- **Nhánh:** `feat/tv5-eval-dashboard` (+ quản trị `dev`, `main`) · **Thư mục:** `src/tv5_eval_dashboard/`, `src/common/`, `configs/`, `docs/`
- **Đã làm:**
  - Merge **PR #2, PR #3**: hoàn thiện khung TMC Dashboard **4 tab**, Phase 4A–4C analytics, Presentation Mode, Docker/Streamlit Cloud, CI `verify-contracts`, bộ 14 hình + 6 bảng mẫu 300 DPI, bản thảo `TV5_Evaluation_and_Dashboard_Report.docx`.
  - Merge **PR #6**: chốt danh sách 5 thành viên & `CODEOWNERS`.
  - Review & merge **PR #5, PR #7 (TV 1)**, **PR #8 (TV 2)**; hoàn tất chấm **Gate 0 cho 4/4 thành viên**.
  - Lập bảng điều hành này (**PR #9** + **Issue #10**).
- **Đang làm:**
  - [ ] Merge **PR #9** vào `dev` (CI `verify-contracts` đã xanh) và rà soát **PR #4** (`dev → main` baseline).
  - [ ] Theo dõi các mốc chặn dây chuyền (`27/12` CCTV → `29/12` XML → `02/01` CSV) và nhắc TV 1/TV 2 xác nhận `git branch`.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Dựng khung tổng hợp Word (`tieu-luan-vn`: **Mở đầu, Chương 1, Chương 2 nền tảng, Chương 5 đánh giá, Kết luận, Tài liệu tham khảo** từ `docs/REFERENCES_ITS.md`/`.bib`).
  - **`14/01/2027` (T5 — Mốc 5, tích hợp Core MVP):**
    - Tải đủ dữ liệu thật từ Drive vào `data/processed/` và `data/outputs/`.
    - Chạy pipeline đánh giá nghiêm ngặt & xuất toàn bộ hình/bảng 300 DPI mới:
      ```powershell
      python scripts/tv5_cli.py evaluate --strict-all-models --save-snapshot --label sumo_real_v1
      python scripts/tv5_cli.py export-assets --formats png,svg
      python scripts/tv5_cli.py health --json
      python scripts/run_sim_to_real_eval.py `
          --video-csv data/processed/video_sensor_data.csv `
          --cal8-json data/outputs/cal8_params.json `
          --mlp-joblib data/outputs/mlp_model.joblib `
          --out-dir data/outputs/sim_to_real
      ```
    - Xác nhận **`experiment_manifest.json`** ghi `data_source == "sumo_real"` và `contract_passed == True`.
    - Kiểm tra trực quan cả **4 tab Dashboard** (Tab 1–4, đặc biệt Tab 4 đối chiếu với `cctv_labels.csv` + video `.mp4`).
  - **`15/01/2027` (T6 — Hard Freeze):** Merge `dev → main`, gắn tag release `v1.0.0-submission`, cập nhật **số liệu thật vào `README.md` & `docs/DEFENSE_QA_PLAYBOOK.md`**, quay video demo dự phòng 3–5 phút.
  - **`16–18/01/2027`:** Hợp nhất báo cáo Word + Slide, tổ chức diễn tập phản biện 15 phút.
  - **`19/01/2027` (T3 — Đệm cuối):** Soát lỗi chính tả, số liệu, trích dẫn, test link Streamlit Cloud public & hoàn thiện hồ sơ nộp trước **`20/01/2027`**.

---

## 3. Tiêu Chuẩn "Xong" (Definition of Done) & Bộ Bảng Số Liệu Bắt Buộc

Một đầu việc chỉ được đánh dấu **XONG** khi thỏa **đúng** cột kiểm tra dưới đây (tuyệt đối không nộp miệng):

| Mốc / Module | Sản phẩm bàn giao | Điều kiện kiểm tra ĐẠT (DoD) |
| :--- | :--- | :--- |
| **TV 1 (`29/12`)** | `handoff/*_e1_output.xml`, `*_incident_metadata.json`, `batch_manifest.json` trên Drive `01_SUMO_Raw_XML/` | Đủ **15 kịch bản** (12 sự cố + 3 baseline); không có file rỗng; `time-to-teleport = -1` (xe tai nạn không biến mất) |
| **TV 3 CCTV (`27/12`)** | 2–3 clip `.mp4` (mỗi clip 3–5 phút) + `cctv_labels.csv` trên Drive `02_CCTV_Clips/` | Ít nhất **1 clip baseline không sự cố** + **1–2 clip có sự cố thật**; góc quay cố định; `cctv_labels.csv` có đủ cột `scenario_id,start_s,end_s,incident_type,notes` |
| **TV 2 SUMO (`02/01`)** | `sensor_data.csv`, `ground_truth.csv` trên Drive `03_Processed_CSV/` | Pass `tv5_cli.py validate-csv` cho cả 2 file; đủ 15 `scenario_id`; có cờ `is_compression_wave`; kèm bảng so sánh lọc Median/EMA ở 3 mức nhiễu `low/medium/high` |
| **TV 2 CCTV (`06/01`)** | `video_sensor_data.csv` trên Drive `03_Processed_CSV/` | Pass `tv5_cli.py validate-csv --schema sensor_data`; đủ ROI `S00`, `S01` (và làn khẩn cấp nếu clip có) |
| **TV 3 AID (`08/01`)** | `predictions_cal_orig.csv`, `predictions_cal_7.csv`, `predictions_cal_8.csv`, `cal8_params.json` + PR vào `dev` | Pass `validate-csv --schema predictions`; **tách Train/Test theo `scenario_id`** (không data leakage); có phân tích 3 mức nhiễu & `wave_false_alarms`; CI xanh |
| **TV 4 ML (`08/01`)** | `predictions_mlp.csv`, `predictions_rf.csv`, `mlp_model.joblib` + ghi chú version `scikit-learn` | Pass `validate-csv --schema predictions`; huấn luyện **LOSO** (chống data leakage); có biểu đồ/bảng **Feature Importance** (`emergency_lane_flow_vph`) |
| **TV 4 VSL (`11/01`)** | `vsl_comparison.csv` + PR vào `dev` | Pass `validate-csv --schema vsl_comparison`; cùng `random_seed` cho cặp `vsl_enabled=0/1`; `total_delay_veh_hr` tích lũy toàn tuyến từ `t=0` đúng chuẩn `DATA_CONTRACT.md`; CI xanh |
| **TV 5 Core (`14/01`)** | `experiment_manifest.json`, `table01..06`, `fig01..14`, `sim_to_real/*.csv` | `tv5_cli.py health` báo **PASS** & manifest đồng bộ; nguồn dữ liệu chuyển từ `mock` → **`sumo_real`**; 4 tab Dashboard hiển thị trơn tru không crash |

### Danh mục 6 Bảng & 14 Hình Bắt Buộc Trong Báo Cáo *(tự sinh bằng `tv5_cli.py export-assets`)*
- **6 Bảng (`docs/report_assets/table01..06.md` & `.tex`):**
  1. `table01_aid_benchmark` — So sánh 5 mô hình (`cal_orig`, `cal_7`, `cal_8`, `rf`, `mlp`): `TP, FP, TN, FN, DR_pct, FAR_pct, MTTD_s, PI, ROC_AUC, PR_AUC, wave_false_alarms`.
  2. `table02_segmented_behavior` — Phân tách hiệu năng theo hành vi VN (`vn_standard` vs `vn_bad`).
  3. `table03_vsl_kpi_summary` — Hiệu quả `No-VSL` vs `VSL` (`total_delay_veh_hr`, `hard_braking_count`, `queue_length_m`, `mean_speed_kmh`).
  4. `table04_bootstrap_ci` — Khoảng tin cậy Bootstrap 95%.
  5. `table05_mcnemar_pairwise` — Kiểm định ý nghĩa thống kê McNemar từng cặp.
  6. `table06_vsl_safety_compliance` — Tuân thủ bước nhảy an toàn gantry theo thời gian & không gian (`upstream_decel` vs `downstream_release`).
- **14 Hình (`docs/report_assets/fig01..14.png` 300 DPI + `.svg`):** Hồ sơ tuyến, bản đồ không–thời gian tốc độ/chiếm dụng, ROC/PR, Confusion Matrix (`cal_8`, `mlp`), FAR theo hành vi VN, độ trễ tích lũy & tác động VSL từng trạm, độ mượt dòng xe, Feature Importance RF, phân bố MTTD và timeline Sim-to-Real CCTV.

> **Cảnh báo chống sai số báo cáo:** Các con số hiện đang có trong `docs/report_assets/` và `docs/DEFENSE_QA_PLAYBOOK.md` là từ **Mock Data (Demo)**. Sau khi có dữ liệu SUMO thật (**`14/01`**), **bắt buộc** chạy lại `evaluate --strict-all-models` & `export-assets` và cập nhật lại toàn bộ số liệu trong Word, Slide, `README.md` và `DEFENSE_QA_PLAYBOOK.md` trước khi nộp!

---

## 4. Phân Công Báo Cáo Word (`tieu-luan-vn`), Slide & Kịch Bản Bảo Vệ 15 Phút

### A. Phân chia chương Báo cáo & Slide (Hạn nháp **`16/01/2027`**, tổng hợp **`18/01/2027`**)

Quy tắc đặt tên file nộp lên Drive **`05_Report_and_Slides/`**:  
- Word: `CH<so>_TV<X>_<TenKhongDau>.docx` *(vd. `CH3_TV1_Hoang_SUMO.docx`)*  
- Slide: `SLIDE_TV<X>_<TenKhongDau>.pptx` *(3–4 slide/người, font sạch, ưu tiên hình 300 DPI từ `docs/report_assets/`)*

| Phần báo cáo | Viết chính | Phối hợp / Rà soát | Nội dung bắt buộc | Slide |
| :--- | :--- | :--- | :--- | :---: |
| **Mở đầu & Chương 1** (Đặt vấn đề, mục tiêu, phạm vi) | **TV 5 (Tùng)** | Cả nhóm | Bài toán cao tốc VN, mục tiêu `AID + VSL + Sim-to-Real`, dẫn chứng thực tế VN (`VIDEO_CATALOG.md`) | 2 |
| **Chương 2** (Cơ sở lý thuyết & Kiến trúc hệ thống) | **TV 5 (Tùng)** | TV 3, TV 4 | Kiến trúc ITS/TIMS, `q–k–v–Occ`, công thức California/MLP/VSL, bộ 6 sơ đồ (`docs/ARCHITECTURE_DESIGN.md`), trích dẫn từ `docs/REFERENCES_ITS.bib` | 2–3 |
| **Chương 3A** (Mô phỏng SUMO & Hành vi VN) | **TV 1 (Hoàng)** | TV 4 | Mạng 6 km (`3+1` làn), profile `vn_standard` vs `vn_bad`, ma trận 15 kịch bản, lưu ý `time-to-teleport = -1` | 3 |
| **Chương 3B** (Cảm biến, Lọc nhiễu & Virtual Loop CCTV) | **TV 2 (Phong)** | TV 1, TV 3 | Parse E1 XML → CSV 30s, Data Contract, 3 mức nhiễu & bộ lọc causal Median/EMA, YOLOv8n + ByteTrack Virtual Loop | 3 |
| **Chương 4A** (Thuật toán AID họ California) | **TV 3 (Kiên)** | TV 2, TV 5 | California Gốc / `#7` / `#8`, chống sóng nén, Grid Search tách Train/Test, độ nhạy nhiễu & `wave_false_alarms` | 3 |
| **Chương 4B** (Học máy MLP/RF & Điều khiển VSL) | **TV 4 (Sơn)** | TV 1, TV 5 | Feature Engineering (`emergency_lane_flow_vph`), LOSO, Feature Importance, thuật toán VSL `100→80→60 km/h` & Closed-loop TraCI | 3–4 |
| **Chương 5** (Đánh giá thực nghiệm, Sim-to-Real & TMC Dashboard) | **TV 5 (Tùng)** | TV 3, TV 4 | Toàn bộ `table01..06` & `fig01..14` trên dữ liệu **`sumo_real`**, kiểm định McNemar/Bootstrap/PR-AUC, kết quả Sim-to-Real Tab 4 | 3–4 |
| **Kết luận, Hạn chế & Hướng phát triển** | **TV 5 (Tùng)** | Cả nhóm | Chốt đóng góp chính, hạn chế trung thực (vd. ranh giới giải tỏa hạ lưu VSL), dẫn hướng `FUTURE_DEVELOPMENT_PLAN.md` | 1 |

### B. Khung diễn tập thuyết trình **15 phút** (Ngày **`18/01/2027`**)
- `00:00 – 02:00` **TV 5 (Tùng):** Mở đầu, bài toán cao tốc VN & tổng quan kiến trúc 5 module.
- `02:00 – 04:00` **TV 1 (Hoàng):** Thiết kế mạng SUMO 6 km, hành vi `vn_bad` & 15 kịch bản sự cố.
- `04:00 – 06:00` **TV 2 (Phong):** Xử lý nhiễu vòng từ (Median/EMA) & Virtual Loop CCTV.
- `06:00 – 08:30` **TV 3 (Kiên):** So sánh California Gốc / `#7` / `#8` & khả năng chống sóng nén.
- `08:30 – 11:00` **TV 4 (Sơn):** MLP/RF (LOSO + `emergency_lane_flow_vph`) & Closed-loop VSL `100→80→60`.
- `11:00 – 14:00` **TV 5 (Tùng):** Bảng số liệu tổng hợp, kiểm định thống kê & **Demo trực tiếp Dashboard 4 tab** *(nếu mạng lỗi → bật video dự phòng)*.
- `14:00 – 15:00` **TV 5 (Tùng):** Kết luận & hướng phát triển.

---

## 5. Checklist Đóng Gói Cuối & Sẵn Sàng Nộp (`15/01 → 19/01/2027`)

- [ ] **Git & CI (`15/01`):** Toàn bộ PR TV1–TV4 đã merge vào `dev` → CI `verify-contracts` xanh 100% → merge `dev` → `main` & tạo Git tag **`v1.0.0-submission`**.
- [ ] **Số liệu thật đồng bộ (`15/01`):** Không còn sót số Mock Data trong `README.md`, `DEFENSE_QA_PLAYBOOK.md`, báo cáo Word hay Slide; `experiment_manifest.json` xác nhận `sumo_real`.
- [ ] **Live Demo & Dự phòng (`15–17/01`):**
  - [ ] Kiểm tra link **Streamlit Community Cloud** mở ẩn danh không lỗi.
  - [ ] Kiểm tra `docker compose up --build` chạy khỏe (`/_stcore/health`).
  - [ ] Quay sẵn **1 video demo 3–5 phút** (đầy đủ 4 tab Dashboard + cảnh chạy SUMO/CCTV) lưu Drive `05_Report_and_Slides/`.
- [ ] **Báo cáo & Slide (`18/01`):** File Word tổng hợp chuẩn `tieu-luan-vn` (mục lục, danh mục bảng/hình, trích dẫn đồng bộ `REFERENCES_ITS.bib`) + xuất bản **PDF** tránh nhảy font khi in/trình chiếu.
- [ ] **Phản biện (`18/01`):** Cả 5 người đọc kỹ [`docs/DEFENSE_QA_PLAYBOOK.md`](DEFENSE_QA_PLAYBOOK.md) (tập trung: *vì sao chọn PI*, *PR-AUC vs ROC-AUC*, *chống sóng nén California #8*, *data leakage*, *vai trò `emergency_lane_flow_vph`*, *tuân thủ an toàn VSL hạ lưu*).
- [ ] **Đệm kiểm tra cuối (`19/01`):** Check lại toàn bộ link nộp (GitHub repo, Drive 5 thư mục, Live Demo, PDF báo cáo, PDF/PPTX slide) sẵn sàng nộp trước **`20/01/2027`**.

---

## 6. Ranh Giới Phạm Vi: Bắt Buộc Trước `20/01` vs. Mở Rộng Để Sau

Vì lịch đang nén **4 tuần**, cả nhóm **chỉ làm đúng cột Bắt buộc**. Chỉ làm cột Mở rộng nếu **toàn bộ Core đã chốt xong sớm**:

| Bắt buộc trước `20/01/2027` (Core MVP) | Để sau / Stretch Goals ([`FUTURE_DEVELOPMENT_PLAN.md`](FUTURE_DEVELOPMENT_PLAN.md)) |
| :--- | :--- |
| 15 kịch bản SUMO thật (`batch_runner.py`), `sensor_data.csv` & `ground_truth.csv` thật | Hệ kịch bản khai báo `configs/scenarios.yaml` đa thời tiết (mưa/đêm/chói đèn) |
| Virtual Loop 3 vùng ROI trên 2–3 clip CCTV + bảng nhãn `cctv_labels.csv` | Hiệu chỉnh homography từng góc camera & nhận diện xe máy nâng cao |
| California Gốc / `#7` / `#8` (tách Train/Test), RF & MLP (LOSO), Closed-loop VSL `100→80→60` | Bổ sung `release_mode="gradual_downstream"` cho `S_{k+1} = 80 km/h` (trừ khi TV 4 dư thời gian) |
| `Calibrated` threshold / ECE / PSI / KS có sẵn từ TV 5 trên `sumo_real` | Học trực tuyến / cảnh báo drift thời gian thực hoặc thêm mô hình mới (XGBoost, LSTM) |

---

## 7. Quy Tắc Phối Hợp Hằng Ngày (Tránh Đứt Dây Chuyền)

- **Cách báo xong việc:** Mở PR từ `feat/tvX-*` → `dev` (chờ CI xanh) **hoặc** comment + tick trực tiếp trên **Issue #10** trên GitHub.
- **Nhịp Stand-up 4 tuần nước rút:** Tối **Thứ 4 & Chủ nhật** (10–15 phút). **Tắc quá 24h phải báo ngay** — không ôm lỗi sát deadline.
- **Chống xung đột Git:** Không push thẳng vào `main`/`dev`; không tự ý sửa `src/common/` hoặc `configs/highway_config.yaml` khi chưa báo Leader; không commit `.xml`, `.mp4`, `.pt`, `.joblib`, `.docx`, `.pptx` nặng lên Git.
- **Tài liệu gốc liên quan:** [`README.md`](../README.md) · [`DATA_CONTRACT.md`](DATA_CONTRACT.md) · [`MEMBER_GUIDE.md`](MEMBER_GUIDE.md) · [`TEAM_CHARTER_AND_KICKOFF.md`](TEAM_CHARTER_AND_KICKOFF.md) · [`PROJECT_PLAN.md`](PROJECT_PLAN.md) · [`VIDEO_CATALOG.md`](VIDEO_CATALOG.md) · [`DEFENSE_QA_PLAYBOOK.md`](DEFENSE_QA_PLAYBOOK.md) · [`FUTURE_DEVELOPMENT_PLAN.md`](FUTURE_DEVELOPMENT_PLAN.md) · [`REFERENCES_ITS.md`](REFERENCES_ITS.md).
