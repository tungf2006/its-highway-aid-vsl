# ITS Highway AID & VSL Simulation (Nhóm Thanh Tùng)

[![CI — Verify Contracts](https://github.com/tungf2006/its-highway-aid-vsl/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/tungf2006/its-highway-aid-vsl/actions/workflows/ci.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=tungf2006/its-highway-aid-vsl&branch=dev&mainModule=streamlit_app.py)

> **Đề tài:** Phát hiện sự cố (so sánh California cải tiến và MLP) và điều tiết tốc độ VSL trên cao tốc: Từ mô phỏng SUMO đến kiểm chứng video thực tế.
>
> **Học phần:** Chuyên đề Hệ thống Giao thông Thông minh (ITS — `124007`, UTH)  
> **Nhóm thực hiện:** Nhóm **Thanh Tùng** (5 thành viên) — **Tech Lead / Nhóm trưởng:** Phan Thanh Tùng (`066206004656` — phụ trách TV 5)  
> **📌 Theo dõi tiến độ & việc cần làm ngay (cập nhật 23/12/2026):** Xem [`docs/TEAM_PROGRESS.md`](docs/TEAM_PROGRESS.md) *(lộ trình 4 tuần nén: hoàn thiện nội bộ **`18/01/2027`**, đệm **`19/01/2027`**)*

---

## 1. Dự Án Giải Quyết Vấn Đề Gì?

Hệ thống giải quyết bài toán **phát hiện sự cố nhanh – ít báo động giả** trên cao tốc Việt Nam (nơi phổ biến tình trạng xe tải chậm bám làn trái và xe lấn làn khẩn cấp) và **tự động điều tiết tốc độ từ xa bằng VSL (`100 → 80 → 60 km/h`)** để cắt giảm ùn tắc dây chuyền và ngăn tai nạn dồn toa thứ cấp.

| # | Thực trạng cao tốc Việt Nam | Giải pháp của hệ thống | KPI chứng minh |
| :-: | :--- | :--- | :--- |
| **1** | **Phát hiện sự cố chậm:** Phụ thuộc gọi báo hoặc quan sát thủ công làm kéo dài thời gian sự cố $T_i$, khiến tổng tổn thất ùn tắc tăng theo bình phương ($L \propto T_i^2$). | Hệ thống cảm biến vòng từ dọc tuyến 5 km + **AID tự động** phát hiện bất thường trong vài chục giây, kết hợp xác nhận trực quan (CCTV Verification) theo quy trình **TIMS** trên TMC Dashboard. | Tăng **DR**, giảm **MTTD**, tối ưu **PI** |
| **2** | **Báo động giả cao do đặc thù lái xe VN:** Thuật toán California gốc (`cal_orig`) dễ báo nhầm khi **xe tải chậm bám làn trái** tạo sóng nén (*compression wave*) hoặc **xe lấn làn khẩn cấp**. | Nâng cấp lên **California #7, #8** (lọc sóng nén) và chạy song song đối chứng với **MLP (Mạng nơ-ron đa tầng)** khai thác thêm đặc trưng lưu lượng làn khẩn cấp (`emergency_lane_flow_vph`). | Kéo giảm mạnh **FAR**, tăng **ROC-AUC** |
| **3** | **Tai nạn dồn toa & ùn tắc kéo dài:** Xe chạy `100 km/h` gặp đột ngột đuôi hàng xe dừng do sự cố phía trước gây phanh gấp liên hoàn và sóng ùn tắc lan ngược. | Tự động kích hoạt **VSL bậc thang (`100 → 80 → 60 km/h`)** tại thượng lưu (500 m – 1.500 m) ngay khi xác nhận sự cố để điều hòa tốc độ dòng xe từ xa. | Giảm `hard_braking_count` ($a \le -4.5\text{ m/s}^2$), `queue_length_m`, `total_delay_veh_hr` ($L$) |

> [!NOTE]
> **Vì sao đi từ mô phỏng SUMO đến kiểm chứng video thực tế (*Sim-to-Real*)?** Do không thể dàn dựng sự cố hay thay đổi biển báo tốc độ trực tiếp trên cao tốc đang khai thác, hệ thống dùng **SUMO** làm phòng thí nghiệm số vòng kín (*closed-loop*) để tối ưu **California cải tiến**, huấn luyện **MLP** và kiểm chứng định lượng hiệu quả **VSL**; sau đó trích xuất dữ liệu vòng dò ảo (*Virtual Loop*) từ **video CCTV cao tốc thật** để kiểm chứng khả năng phát hiện sự cố và xuất khuyến nghị VSL ngoài thực tế.

---

## 2. Tổng Quan Kiến Trúc

Hệ thống được thiết kế theo kiến trúc **Vertical Slicing (5 module độc lập)** gắn kết qua **Hợp đồng dữ liệu (`docs/DATA_CONTRACT.md`)** và **Python Interface chuẩn (`src/common/interfaces.py`)**, hỗ trợ 2 chế độ chạy:

1. **Offline Benchmark (Chạy song song không cần SUMO):**
   `SUMO / Mock Data` → `TV 2 (Sensor Pipeline + Noise + Ground Truth)` → `TV 3 (California Gốc/#7/#8)` & `TV 4 (Random Forest / MLP)` → `TV 5 (DR, FAR, MTTD, PI, ROC + Dashboard Replay)`.
2. **Closed-loop TraCI Control (Đo hiệu quả điều tiết VSL):**
   `SUMO Live (mỗi 30s)` ↔ `Detector (California #8 / ML)` ↔ `TV 4 (VSL Controller: 100 → 80 → 60 km/h)` → `TV 5 (So sánh No-VSL vs VSL)`.

### Thông số tuyến cao tốc mẫu (Chuẩn cao tốc Loại A Việt Nam)
- **Chiều dài mạng SUMO:** `6000 m` (`500 m` warm-up + **`5000 m` vùng quan trắc chính** + `500 m` thoát biên).
- **Mặt cắt ngang:** 3 làn chính (`lane_1, lane_2, lane_3`) + 1 làn khẩn cấp (`lane_0`).
- **Cảm biến vòng từ E1:** 11 trạm (`S00`..`S10`) đặt mỗi `500 m` → **10 cặp trạm (`P00`..`P09`)**, chu kỳ lấy mẫu `30 giây`.
- **Hành vi thực tế Việt Nam:** So sánh nhóm lái chuẩn (`vn_standard`) và ý thức kém (`vn_bad`: xe tải chạy chậm bám làn trái gây sóng nén, xe vi phạm lấn làn khẩn cấp khi ùn tắc, chuyển làn gắt `lcPushy`).

---

## 3. Phân Công 5 Thành Viên (Nhóm Thanh Tùng)

| Vai trò | Phụ trách (MSSV · GitHub) | Nhánh Git | Thư mục sở hữu | Nhiệm vụ chính |
| :--- | :--- | :--- | :--- | :--- |
| **Leader — Phan Thanh Tùng** | `066206004656` · `@tungf2006` | `main`, `dev` + `feat/tv5-eval-dashboard` | `src/common/`, `configs/`, `docs/`, CI + `src/tv5_eval_dashboard/` | Quản trị Git/PR, chốt Data Contract, review code, tích hợp hệ thống & trực tiếp phụ trách **TV 5** |
| **TV 1 (SUMO & Incident Gen)** | **Lê Như Hoàng** (`066206005759` · `@HoangLN714`) | `feat/tv1-sumo-sim` | `src/tv1_simulation/` | Dựng mạng 6 km (5 km chính, 12 đoạn 500 m), compile `.net.xml`, profile hành vi VN, script TraCI sinh 12+ kịch bản sự cố & baseline |
| **TV 2 (Sensor Pipeline)** | **Trần Quốc Phong** (`075206006144` · `@tranquocphong113`) | `feat/tv2-sensor-pipeline` | `src/tv2_sensor_pipeline/` | Parse E1 XML → CSV 30s, chèn nhiễu cảm biến, sinh `ground_truth.csv` & trích xuất **Virtual Loop CCTV** từ video thật |
| **TV 3 (California AID)** | **Dương Nguyễn Trung Kiên** (`079206002256` · `@trungkien09072006`) | `feat/tv3-california-aid` | `src/tv3_california/` | Cài đặt California Gốc, #7 (khử báo giả), #8 (chống sóng nén) + Grid Search tối ưu `(T1..T5)` & xuất `cal8_params.json` |
| **TV 4 (ML + VSL Control)** | **Phạm Minh Sơn** (`064206003269` · `@minhson152`) | `feat/tv4-ml-vsl` | `src/tv4_ml_vsl/` | Feature Engineering + RF/MLP đối chứng (`mlp_model.joblib`); ghép **Closed-loop TraCI VSL (`100→80→60 km/h`)** & đo KPI |
| **TV 5 (Eval & TMC Dashboard)** | **Phan Thanh Tùng** (`066206004656` · `@tungf2006`) | `feat/tv5-eval-dashboard` | `src/tv5_eval_dashboard/` | Tính `DR, FAR, MTTD, PI, ROC/AUC` + dựng Streamlit TMC Dashboard 4 tab (Bản đồ 5 km, Benchmark, VSL & Sim-to-Real CCTV) |

> Xem chi tiết lịch họp Kick-off, tiêu chuẩn hoàn thành (DoD) từng tuần và checklist Day-1 tại [`docs/TEAM_CHARTER_AND_KICKOFF.md`](docs/TEAM_CHARTER_AND_KICKOFF.md).

---

## 4. Quickstart (Chạy Được Ngay Sau 3 Phút)

### Bước 1: Clone repo & tạo môi trường ảo Python 3.11+
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Bước 2: Chạy toàn bộ pipeline demo (từ Mock Data → California & ML → KPI)
```powershell
python scripts/run_pipeline_demo.py
```

### Bước 3: Chạy bộ kiểm thử tự động (Data Contract & Unit Tests)
```powershell
pytest -v
```

### Bước 4: Mở Dashboard Trung tâm Điều hành (TMC)
```powershell
streamlit run src/tv5_eval_dashboard/app.py
```

### Deploy Live Web Demo (Streamlit Community Cloud & Docker)
- **Streamlit Community Cloud:** Chọn entrypoint `streamlit_app.py` (tự bật `ITS_AUTO_BOOTSTRAP_DEMO=1` để sinh dữ liệu demo + manifest ngay lần khởi động đầu tiên, không cần cài Python trên máy người xem).
- **Docker / Docker Compose:**
  ```powershell
  docker compose up --build
  ```
  Sau khi build xong, mở `http://localhost:8501`. Image đã dựng sẵn dữ liệu mẫu, chạy đánh giá nghiêm ngặt 5 mô hình và kèm `HEALTHCHECK` tự động tại `/_stcore/health`.

### Quality Gates & Reproducibility (CI/CD)
Mỗi Pull Request vào `dev`/`main` tự động kiểm tra qua job `verify-contracts`:
```powershell
pip install -r requirements-dev.txt
ruff check src scripts tests streamlit_app.py
ruff format --check src scripts tests streamlit_app.py
mypy src scripts streamlit_app.py
pytest -v --cov=src --cov-report=term-missing
python scripts/run_pipeline_demo.py
python scripts/run_full_evaluation.py --strict-all-models
```
Lệnh `run_full_evaluation.py` luôn xuất kèm **`data/outputs/experiment_manifest.json`** (schema `1.0`: git commit SHA, hash SHA-256 của config + toàn bộ CSV đầu vào/đầu ra, kết quả kiểm định Data Contract) và hiển thị trực tiếp qua **Data Health Badge** trên thanh sidebar Dashboard.

---

## 5. Tài Liệu Bắt Buộc Đọc Trước Khi Code

1. [`docs/TEAM_PROGRESS.md`](docs/TEAM_PROGRESS.md) — **Bảng tiến độ tổng hợp TV 1 → TV 5** (đã làm, đang làm, cần làm ngay, deadline cứng & lưu ý kỹ thuật từng người).
2. [`docs/MEMBER_GUIDE.md`](docs/MEMBER_GUIDE.md) — **Sổ tay "cầm tay chỉ việc" từng bước cho TV 1 → TV 5** (cài đặt, lệnh chạy mẫu từng module, Sim-to-Real CCTV & FAQ xử lý lỗi).
3. [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — **Bản kế hoạch tổng hợp ngắn gọn** (phân công 5 TV, lộ trình 4 tuần nén / hạn nội bộ **18/01/2027**, đệm 19/01 trước hạn 20/01/2027).
4. [`docs/TEAM_CHARTER_AND_KICKOFF.md`](docs/TEAM_CHARTER_AND_KICKOFF.md) — Sổ tay Leader, Agenda Kick-off, bảng deadline cứng 23/12 → 19/01/2027 & ma trận RACI chi tiết.
5. [`docs/VIDEO_CATALOG.md`](docs/VIDEO_CATALOG.md) — Danh mục clip CCTV mẫu & 5 link sự cố cao tốc thực tế cho luồng Sim-to-Real.
6. [`docs/ARCHITECTURE_DESIGN.md`](docs/ARCHITECTURE_DESIGN.md) — Thiết kế hệ thống & bộ 6 sơ đồ (Architecture, ERD, Class, Sequence, State Machine, Use Case + file `.drawio`).
7. [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) — Schema 4 bảng CSV & Interface Python dùng chung.
8. [`CONTRIBUTING.md`](CONTRIBUTING.md) — Luật nhánh Git, quy ước Commit & quy trình Pull Request.
