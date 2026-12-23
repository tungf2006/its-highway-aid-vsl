# Bảng Theo Dõi Tiến Độ Nhóm Thanh Tùng (`TEAM_PROGRESS.md`)

> **Cập nhật lần cuối:** `23/12/2026` *(bởi Tech Lead Phan Thanh Tùng — `@tungf2006`)*  
> **Mục tiêu hoàn thành nội bộ:** **`18/01/2027` (Thứ Hai)** · **Đệm rà soát cuối:** **`19/01/2027` (Thứ Ba)** *(sẵn sàng nộp trước `20/01/2027`)*  
> **Mục đích file này:** Nguồn thông tin duy nhất (*Single Source of Truth*) để 5 thành viên tự vào GitHub xem **mình đã làm xong gì, đang làm gì, cần làm ngay gì và sẽ phải làm gì tiếp theo** — không bị trôi tin nhắn trong group chat.

---

## 1. Tóm Tắt Nhanh Trạng Thái Gate 0 & Luồng Dữ Liệu

| Thành viên | Vai trò | Nhánh Git | Gate 0 (`pytest` + Tool) | PR đã merge vào `dev` | Nút thắt kế tiếp (Deadline) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Lê Như Hoàng** (`@HoangLN714`) | **TV 1** — SUMO & Incident Gen | `feat/tv1-sumo-sim` | **9/10** *(thiếu ảnh `git branch`)* | **PR #5, PR #7** | **`29/12/2026`** — 14+ kịch bản XML thật |
| **Trần Quốc Phong** (`@tranquocphong113`) | **TV 2** — Sensor & Virtual Loop | `feat/tv2-sensor-pipeline` | **8.5/10** *(thiếu ảnh `git branch`)* | **PR #8** | **`02/01/2027`** — CSV thật · **`06/01`** — CCTV CSV |
| **Dương Nguyễn Trung Kiên** (`@trungkien09072006`) | **TV 3** — California AID | `feat/tv3-california-aid` | **8.5/10** *(PASS)* | *(Chưa có PR)* | **`27/12/2026`** — Clip CCTV & nhãn giây |
| **Phạm Minh Sơn** (`@minhson152`) | **TV 4** — ML & Closed-loop VSL | `feat/tv4-ml-vsl` | **10/10** *(PASS)* | *(Chưa có PR)* | **`08/01/2027`** — MLP/RF · **`11/01`** — VSL |
| **Phan Thanh Tùng** (`@tungf2006`) | **TV 5** — Eval & TMC Dashboard *(Leader)* | `feat/tv5-eval-dashboard` | **PASS** | **PR #2, PR #3, PR #6** | **`14/01/2027`** — Tích hợp Core MVP |

### Chuỗi phụ thuộc (Ai chờ ai?)
```text
TV 3 (27/12: 2–3 clip CCTV + mốc giây) ──────────────────────────► TV 2 (06/01: video_sensor_data.csv) ──┐
                                                                                                         ├──► TV 5 (14/01: Dashboard + Sim-to-Real)
TV 1 (29/12: 14+ XML SUMO thật) ─► TV 2 (02/01: CSV thật v1.0) ─┬─► TV 3 (08/01: cal8_params.json) ──────┤
                                                                └─► TV 4 (08/01: mlp_model.joblib) ──────┤
                                                                    TV 4 + TV 1 (11/01: vsl_comparison) ─┘
```

---

## 2. Chi Tiết Từng Thành Viên (Đã Làm · Đang Làm · Cần Làm · Sẽ Phải Làm)

### TV 1 — Lê Như Hoàng (`066206005759` · `@HoangLN714`)
- **Nhánh:** `feat/tv1-sumo-sim` · **Thư mục:** `src/tv1_simulation/`
- **Đã làm:**
  - Merge **PR #5** (`93c06f2`): hiệu chỉnh hành vi `vn_violator`, sửa lỗi va chạm chướng ngại vật SUMO, thêm `batch_runner.py` (15 kịch bản) và bổ sung unit tests.
  - Merge **PR #7** (`81ca3c7`): bắt buộc xuất E1 XML, bổ sung trường metadata và hỗ trợ CLI `--seed`.
  - Nghiệm thu Gate 0: **`pytest -v` → `95 passed` (127.17s, Python `3.11.9`)**; đã mở chạy thật `sumo-gui` **Eclipse SUMO `1.29.0`** kịch bản `vn_bad_high_acc2` (246 xe tại `t=170`, đủ 3 làn chính + 1 làn khẩn cấp).
- **Đang làm / Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Chụp bổ sung **`git branch`** (hoặc xác nhận trên PR kế tiếp) để đảm bảo đang đứng đúng `feat/tv1-sumo-sim`.
  - [ ] Kích hoạt **`.venv`** khi chạy lệnh (ảnh Gate 0 đang dùng Python `3.11.9` global).
  - [ ] Đường dẫn local có dấu tiếng Việt (`D:\Code hệ thống an toàn giao thông\...`) — nếu gặp lỗi Unicode từ CLI (`netconvert`/XML) thì chuyển sang đường dẫn không dấu (vd. `D:\its-highway-aid-vsl`).
- **Cần làm ngay — Hạn `29/12/2026` (T3, Mốc 1A — Nút mở khóa cả team):**
  - [ ] Soi kỹ trên `sumo-gui` tại **`t=900–1800`**: đảm bảo xe tai nạn **không tự biến mất** (`time-to-teleport = -1`) và xe `vn_violator` chỉ lấn làn khẩn cấp khi ùn tắc (không lấn bậy khi đường trống).
  - [ ] Chạy `batch_runner.py` (`use_gui=False`, mỗi kịch bản 1 `output_prefix` riêng) để xuất đủ **12 kịch bản sự cố + 2–3 baseline sóng nén**.
  - [ ] Upload toàn bộ cặp `*_e1_output.xml` & `*_incident_metadata.json` lên Google Drive **`01_SUMO_Raw_XML/`** *(tuyệt đối không push XML nặng lên Git)*.
  - [ ] Phối hợp **Minh Sơn (TV 4)** chốt tên edge `seg_00..seg_11` cho `traci.edge.setMaxSpeed()`.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Bắt đầu dựng khung chương Word phần TV 1.
  - **`11/01/2027` (T2 — Mốc 4):** Phối hợp TV 4 chạy kiểm chứng Closed-loop TraCI VSL (`No-VSL` vs `VSL`).
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp chương Word + 3–4 slide module TV 1 lên Drive `05_Report_and_Slides/` *(hoàn thiện nội bộ `18/01`, rà soát cuối `19/01`)*.

---

### TV 2 — Trần Quốc Phong (`075206006144` · `@tranquocphong113`)
- **Nhánh:** `feat/tv2-sensor-pipeline` · **Thư mục:** `src/tv2_sensor_pipeline/`
- **Đã làm:**
  - Merge **PR #8** (`745b924`, `b8b7278`): bổ sung **bộ lọc làm mượt causal Median / EMA** trong `noise_injector.py`, mở rộng unit tests & chuẩn `ruff format`.
  - Nghiệm thu Gate 0: **`pytest -v` → `94 passed, 1 skipped` (169.80s, Python `3.14.11`)** *(1 skip do thiếu `kaleido` — chỉ TV 5 cần xuất ảnh Plotly, không ảnh hưởng TV 2)*; cài thành công **`cv2` + `ultralytics` (`OK`)**.
- **Đang làm / Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Chụp bổ sung **`git branch`** (hoặc xác nhận trên PR kế tiếp) để đảm bảo đang đứng đúng `feat/tv2-sensor-pipeline`.
  - [ ] Repo đang nằm ở `C:\Users\PHONG\.gemini\antigravity\scratch\its-highway-aid-vsl` — nên chuyển sang thư mục thường (vd. `D:\its-highway-aid-vsl` hoặc `Documents\`) để tránh bị dọn nhầm.
  - [ ] Đang dùng **Python `3.14.11`** khá mới — cần smoke-test sớm `YOLOv8n + ByteTrack` để chặn lỗi tương thích wheel/dependency sát hạn.
- **Cần làm ngay — Chuẩn bị & Mốc 2A (`02/01/2027`, T7):**
  - [ ] Smoke-test `video_virtual_loop.py` trên clip local `data/raw/highway_4lane_overhead_10s.mp4` để chắc chắn pipeline video chạy mượt trên Python `3.14.11`.
  - [ ] Ngay khi TV 1 upload XML (`29/12`), xuất **`sensor_data.csv` & `ground_truth.csv` v1.0** đạt 100% Schema Data Contract (kèm đánh dấu `wave_events` và so sánh bộ lọc Median/EMA ở 3 mức nhiễu `low/medium/high`) lên Drive **`03_Processed_CSV/`** → mở khóa cho TV 3 & TV 4.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Bắt đầu dựng khung chương Word phần TV 2.
  - **`06/01/2027` (T4 — Mốc 2B):** Nhận 2–3 clip CCTV từ TV 3 (`27/12`) → chạy Virtual Loop 3 vùng ROI xuất **`video_sensor_data.csv`** lên Drive **`03_Processed_CSV/`**.
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp chương Word + 3–4 slide module TV 2 lên Drive `05_Report_and_Slides/` *(hoàn thiện nội bộ `18/01`, rà soát cuối `19/01`)*.

---

### TV 3 — Dương Nguyễn Trung Kiên (`079206002256` · `@trungkien09072006`)
- **Nhánh:** `feat/tv3-california-aid` · **Thư mục:** `src/tv3_california/`
- **Đã làm:**
  - **PASS Gate 0 (8.5/10):** **`pytest -v` → `95 passed` (88.37s, macOS)**, đứng đúng nhánh **`feat/tv3-california-aid`**.
  - Đã tìm được 1 link YouTube CCTV cao tốc cố định (`wqctLW0Hb_0` — *"Road traffic video for object recognition"*, dài `1:00:25`), rất phù hợp để cắt đoạn làm clip **baseline đo báo động giả (FAR)**.
- **Đang làm / Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Kéo code mới nhất từ `dev` về nhánh trước khi code (`git fetch origin && git pull origin dev`) để nhận PR #5–#8 *(hiện `origin/feat/tv3-california-aid` chưa có commit mới)*.
  - [ ] Terminal có `(base)` conda bọc ngoài `.venv` — khi `pip install` nhớ kiểm tra cài đúng vào `.venv`.
  - [ ] Video `wqctLW0Hb_0` chỉ có dòng xe bình thường (**chưa có sự cố/dừng xe**) — **không tải nguyên file 1 tiếng**.
- **Cần làm ngay — Hạn `27/12/2026` (CN, Mốc 1B):**
  - [ ] Cắt **1 đoạn 3–5 phút** từ link `wqctLW0Hb_0` (ưu tiên đoạn đông xe/chậm) làm clip baseline đo FAR.
  - [ ] Chọn thêm **1–2 clip có sự cố thật** (ưu tiên trong [`docs/VIDEO_CATALOG.md`](VIDEO_CATALOG.md): Iowa DOT `I-35` hoặc `KTLA 5`), ghi rõ bảng mốc giây sự cố (`start_s → end_s`) và upload lên Drive **`02_CCTV_Clips/`** cho TV 2.
  - [ ] Trong lúc chờ `sensor_data.csv` thật (`02/01`), chạy thử `grid_search.py` trên dữ liệu mock để quen tay (tách Train/Test theo `scenario_id`, tránh data leakage).
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Bắt đầu dựng khung chương Word phần TV 3.
  - **`08/01/2027` (T6 — Mốc 3A):** Nhận `sensor_data.csv` từ TV 2 (`02/01`) → hoàn tất **California Gốc / `#7` / `#8`** + Grid Search (mở rộng `(T4, T5, suppression_steps)`) + phân tích độ nhạy 3 mức nhiễu & `wave_false_alarms` → xuất `predictions_cal_*.csv` & **`cal8_params.json`** (mở PR vào `dev`).
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp chương Word + 3–4 slide module TV 3 lên Drive `05_Report_and_Slides/` *(hoàn thiện nội bộ `18/01`, rà soát cuối `19/01`)*.

---

### TV 4 — Phạm Minh Sơn (`064206003269` · `@minhson152`)
- **Nhánh:** `feat/tv4-ml-vsl` · **Thư mục:** `src/tv4_ml_vsl/`
- **Đã làm:**
  - **PASS Gate 0 tuyệt đối (10/10):** **`pytest -v` → `95 passed` (300.68s, Python `3.13.14`)**, đứng đúng nhánh **`feat/tv4-ml-vsl`**.
  - Đã cài chuẩn **Eclipse SUMO `1.29.0`** (cả `sumo --version` và `netconvert --version`, đầy đủ PATH).
- **Đang làm / Lưu ý kỹ thuật cần chốt ngay:**
  - [ ] Kéo code mới nhất từ `dev` (`git fetch origin && git pull origin dev`) và kiểm tra `git status` sạch *(cuối ảnh Terminal Gate 0 có dòng `5 files changed, 424 insertions(+), 10 deletions(-)` giống log pull/merge dán nhầm)*.
  - [ ] Test nhanh **`python -c "import traci; print('OK')"`** trong `.venv`.
  - [ ] Khi chạy batch Closed-loop TraCI VSL nhớ đặt **`use_gui=False`** (máy chạy `pytest` mất ~5 phút).
- **Cần làm ngay — Trước `02/01/2027`:**
  - [ ] Chạy thử Luồng A (`evaluate_leave_one_scenario_out` cho `mlp` & `rf` + trích `feature_importances_`) trên dữ liệu mock để nhận CSV thật là chốt thẳng.
  - [ ] Phối hợp **Như Hoàng (TV 1)** chốt tên edge `seg_00..seg_11` cho `traci.edge.setMaxSpeed()`.
- **Sẽ phải làm:**
  - **`05/01/2027` (T3):** Bắt đầu dựng khung chương Word phần TV 4.
  - **`08/01/2027` (T6 — Mốc 3B):** Nhận `sensor_data.csv` từ TV 2 (`02/01`) → huấn luyện **MLP (+ RF tham khảo)** theo **LOSO** + Feature Importance (`emg_flow_up`) → xuất `predictions_mlp.csv`, `predictions_rf.csv` & **`mlp_model.joblib`** lên Drive **`04_Trained_Models/`** *(ghi kèm phiên bản `scikit-learn` để tránh lệch version khi TV 5 load)*.
  - **`11/01/2027` (T2 — Mốc 4):** Ghép `cal8_params.json` & `MLP` vào **Closed-loop TraCI VSL (`100 → 80 → 60 km/h`)**, chạy cặp `No-VSL` vs `VSL` cùng seed → xuất **`vsl_comparison.csv`**.
  - **`15/01/2027` (T6 — Hard Freeze):** Đóng băng code, merge vào `main`.
  - **`16/01/2027` (T7):** Nộp nháp chương Word + 3–4 slide module TV 4 lên Drive `05_Report_and_Slides/` *(hoàn thiện nội bộ `18/01`, rà soát cuối `19/01`)*.

---

### TV 5 — Phan Thanh Tùng (`066206004656` · `@tungf2006` · Leader)
- **Nhánh:** `feat/tv5-eval-dashboard` · **Thư mục:** `src/tv5_eval_dashboard/` (+ `src/common/`, `configs/`, CI)
- **Đã làm:**
  - Merge **PR #2, PR #3**: hoàn thiện khung TMC Dashboard **4 tab**, Phase 4A–4C analytics, Presentation Mode, Docker/Streamlit Cloud & CI `verify-contracts`, bộ ảnh 300 DPI, bản thảo `TV5_Evaluation_and_Dashboard_Report.docx`.
  - Merge **PR #6**: chốt danh sách 5 thành viên & `CODEOWNERS`.
  - Review & merge **PR #5, PR #7 (TV 1)**, **PR #8 (TV 2)**; hoàn tất chấm **Gate 0 cho 4/4 thành viên**.
- **Đang làm:**
  - Đồng bộ lịch **4 tuần nén (`23/12/2026 → 18/01/2027`, đệm `19/01`)**, bảng theo dõi này và `docs/VIDEO_CATALOG.md` lên GitHub.
  - Theo dõi các mốc chặn dây chuyền (`27/12` CCTV → `29/12` XML → `02/01` CSV).
- **Cần làm ngay:**
  - [ ] Kiểm tra **PR #4** (`chore(release): sync v0.1.0-kickoff baseline to main`) để quyết định merge baseline hay chờ Hard Freeze `15/01/2027`.
  - [ ] Nhắc TV 1 & TV 2 xác nhận `git branch` ở lần PR/Stand-up kế tiếp; cập nhật bảng này sau mỗi đợt merge.
- **Sẽ phải làm:**
  - **`14/01/2027` (T5 — Mốc 5):** Nạp toàn bộ CSV/model thật + chạy `scripts/run_sim_to_real_eval.py` + chốt số liệu 4 tab Dashboard TMC.
  - **`15/01/2027` (T6 — Hard Freeze):** Merge toàn bộ vào `main`, xuất biểu đồ & quay video demo dự phòng.
  - **`18/01/2027` (T2):** Tổng hợp báo cáo Word (`tieu-luan-vn`), hợp nhất slide & tổ chức diễn tập phản biện 15 phút.
  - **`19/01/2027` (T3):** Rà soát lỗi cuối cùng trước hạn `20/01/2027`.

---

## 3. Quy Tắc Phối Hợp Ngắn Gọn (Đỡ Phải Nhắn Lẻ)

- **Cách cập nhật tiến độ:** Mỗi khi xong 1 đầu việc, mở PR từ `feat/tvX-*` → `dev` (hoặc tick/comment trực tiếp trong **GitHub Issue Status Board**).
- **Nhịp Stand-up 4 tuần nước rút:** Tối **Thứ 4 & Chủ nhật** (10–15 phút). **Tắc quá 24h phải báo ngay** để không chặn người kế tiếp trong chuỗi phụ thuộc.
- **File nặng (`.xml`, `.mp4`, `.joblib`, `.docx`, `.pptx`):** Upload vào đúng 5 thư mục trên Google Drive chung (`01_SUMO_Raw_XML/` .. `05_Report_and_Slides/`), **tuyệt đối không push lên Git**.
- **Tài liệu liên quan:** [`docs/TEAM_CHARTER_AND_KICKOFF.md`](TEAM_CHARTER_AND_KICKOFF.md) · [`docs/PROJECT_PLAN.md`](PROJECT_PLAN.md) · [`docs/MEMBER_GUIDE.md`](MEMBER_GUIDE.md) · [`docs/VIDEO_CATALOG.md`](VIDEO_CATALOG.md) · [`docs/DATA_CONTRACT.md`](DATA_CONTRACT.md).
