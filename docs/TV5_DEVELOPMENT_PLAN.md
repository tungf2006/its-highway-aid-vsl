# Kế Hoạch Phát Triển Độc Lập TV5 (`its-highway-aid-vsl`)

> **Phạm vi tuyệt đối (Zero-Overlap Boundary):** Tài liệu này **100% dành riêng cho phần việc của TV5 / Tech Lead** (`src/tv5_eval_dashboard/`, `scripts/`, `tests/test_tv5_*.py`, `.github/workflows/`, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `docs/`).  
> **Vùng đóng băng (Strict Freeze):** **KHÔNG sửa** bất kỳ dòng code nào trong `src/tv1_simulation/`, `src/tv2_sensor_pipeline/`, `src/tv3_california/`, `src/tv4_ml_vsl/`, hoặc `src/common/`. File `docs/FUTURE_DEVELOPMENT_PLAN.md` vẫn được giữ nguyên làm roadmap toàn nhóm (TV1–TV5).

---

## 1. Bám Sát Tên Đề Tài Đã Đăng Ký Với Giảng Viên

**Tên đề tài (UTH ITS — `124007`):**  
*"Xây dựng hệ thống mô phỏng phát hiện sự cố giao thông bằng thuật toán California cải tiến kết hợp Học máy và tự động điều tiết tốc độ biến thiên (VSL) trên cao tốc Việt Nam bằng SUMO"*

| Quyết định thiết kế | Lý do bám sát đề tài |
| :--- | :--- |
| **Giữ nguyên 4 tab ITS cốt lõi** (không mở Tab 5 "MLOps") | Cả 4 tab hiện tại khớp trực tiếp tên đề tài: *(1) Bản đồ cao tốc 5 km & VSL*, *(2) Benchmark AID (California vs MLP)*, *(3) Hiệu quả điều tiết VSL*, *(4) Kiểm chứng Video thực tế (Sim-to-Real)*. |
| **Diễn đạt lại bài toán Drift theo ngôn ngữ ITS** | Không gọi là "MLOps Drift" xa đề tài mà gắn trực tiếp vào câu hỏi nghiên cứu: *Dịch chuyển phân bố dòng xe Việt Nam (`vn_standard` vs `vn_bad`)* và *Sim-to-Real (`SUMO` vs `CCTV`)*. |
| **Giấu công cụ phụ Tech Lead vào CLI / Expander** | Multi-Run Diff và CSV Contract Sandbox phục vụ kiểm tra dữ liệu bàn giao của TV1–TV4 nên đặt trong `scripts/tv5_cli.py` hoặc expander thu gọn, giữ giao diện hội đồng tập trung hoàn toàn vào ITS. |

---

## 2. Ma Trận 5 Phase Độc Lập Của TV5

| Phase | Trọng tâm | Trạng thái | File sở hữu (TV5) |
| :---: | :--- | :---: | :--- |
| **4A** | **Scientific ITS Analytics Engine v2** | **Đã triển khai** | `metrics.py`, `calibration.py`, `drift.py`, `error_analysis.py`, `__init__.py`, `tests/test_tv5_phase4_science.py` |
| **4B** | **TMC 4-Tab Operational UX & Presentation Mode** | **Đã triển khai** | `app.py`, `tabs/tab_corridor.py`, `tabs/tab_benchmark.py`, `tabs/tab_vsl.py`, `tabs/tab_sim2real.py`, `run_history.py` |
| **4C** | **Modular Refactor & Unified TV5 CLI** | **Đã triển khai** | `charts/` package (tách `charts.py`), `styles.py`/`ui_components.py` (tách `theme.py`), `scripts/tv5_cli.py`, `tests/test_tv5_phase4_ops.py` |
| **4D** | **Multi-Stage Docker & Nightly E2E/Kaleido CI** | **Đã triển khai** | `Dockerfile`, `.github/workflows/nightly-e2e.yml`, `.pre-commit-config.yaml` |
| **4E** | **Academic Defense Pack & Báo Cáo `.docx`** | **Đã triển khai** | `docs/REFERENCES_ITS.{md,bib}`, `docs/DEFENSE_QA_PLAYBOOK.md`, `scripts/build_tv5_report_docx.py`, đồng bộ `docs/ARCHITECTURE_DESIGN.md` & `.drawio` |

---

## 3. Chi Tiết Từng Phase & Tiêu Chí Nghiệm Thu

### Phase 4A — Scientific ITS Analytics Engine v2 (`Đã triển khai`)
- **Tách chiều an toàn VSL (`src/tv5_eval_dashboard/metrics.py`):** Mở rộng `compute_vsl_safety_metrics()` thêm `upstream_decel_*` (giảm tốc đột ngột gây nguy hiểm) và `downstream_release_*` (bước tăng tốc giải tỏa hạ lưu) mà vẫn giữ nguyên 100% key cũ.
- **Fundamental Diagram Stats (`src/tv5_eval_dashboard/metrics.py`):** Hàm `compute_fundamental_diagram_stats()` phân vùng 3 chế độ dòng xe (`free_flow`, `transition`, `congested`), tốc độ tại sức chứa, và tương quan tốc độ–chiếm dụng.
- **Chẩn đoán hiệu chỉnh xác suất (`src/tv5_eval_dashboard/calibration.py`):** `compute_calibration_metrics()` tính **ECE, MCE, Brier Score** và bảng bin Reliability Diagram trên cột `score ∈ [0, 1]`; `optimize_decision_threshold()` quét ngưỡng tối ưu theo `f1`, `youden`, hoặc `pi`.
- **Phân tích dịch chuyển phân bố dòng xe (`src/tv5_eval_dashboard/drift.py`):** `compute_psi()`, `classify_psi_severity()` và `compute_traffic_distribution_shift()` tính **PSI & KS-test** cho cả cặp đặc trưng cảm biến lẫn đặc trưng cặp trạm (`occ_diff`, `occ_rel_diff`, `speed_diff`) giữa `vn_standard` vs `vn_bad` hoặc `SUMO` vs `CCTV`.
- **Phân tích nguyên nhân lỗi (`src/tv5_eval_dashboard/error_analysis.py`):** `extract_failure_cases()` và `summarize_failure_taxonomy()` phân loại ca `FP`, `MISSED_INCIDENT`, `LATE_DETECTION` theo nguyên nhân ITS (`compression_wave`, `recovery_tail`, `shoulder_violation_vn_bad`, `boundary_pair`, `low_flow_regime`, `persistence_lag`).
- **Tiêu chí nghiệm thu:** `ruff`, `mypy`, `pytest --cov >= 85%` pass hoàn toàn; 0 dòng sửa đổi ngoài phạm vi TV5.

### Phase 4B — TMC 4-Tab Operational UX & Presentation Mode (`Đã triển khai`)
- **Tab 1 (`tab_corridor.py`):** Biểu đồ *Fundamental Diagram ($q\text{–}o$ & $v\text{–}q$)* + hỗ trợ nhảy thẳng từ bảng lỗi Tab 2 sang đúng `(scenario_id, timestamp)` trên bản đồ tuyến.
- **Tab 2 (`tab_benchmark.py`):** 3 panel thu gọn (expander/sub-tab): *Calibration & Reliability Curve*, *Dịch chuyển phân bố dòng xe (`vn_standard` vs `vn_bad`)*, và *Failure Case Inspector* có nút xem lại trên Tab 1.
- **Tab 3 (`tab_vsl.py`):** Bộ lọc kịch bản/hành vi (`All` / `vn_standard` / `vn_bad` / `scenario_id`) + thẻ an toàn VSL tách 3 chỉ số (`Temporal`, `Upstream Decel`, `Downstream Release`).
- **Tab 4 (`tab_sim2real.py`):** Thẻ *Sim-to-Real Domain Shift* (PSI/KS giữa `SUMO` và `CCTV`).
- **Sidebar (`app.py`):** Nút bật *Presentation Mode* (tối ưu máy chiếu khi bảo vệ hội đồng) + expander *Công cụ Tech Lead* (kiểm định nhanh CSV & so sánh 2 phiên chạy qua `run_history.py`).
- **Tiêu chí nghiệm thu:** Giữ nguyên đúng 4 tab chính; `AppTest` + kiểm tra Chrome `1440×900` và `390×844` (`overflowPx == 0`, 0 console error).

### Phase 4C — Modular Refactor & Unified TV5 CLI (`Đã triển khai`)
- Tách `charts.py` (~1,446 dòng) thành subpackage `src/tv5_eval_dashboard/charts/` (`styles.py`, `corridor.py`, `benchmark.py`, `vsl.py`, `sim2real.py`, `__init__.py` re-export ngược 100%).
- Tách `theme.py` (~967 dòng) thành `styles.py` + `ui_components.py` (giữ `_esc()` chống XSS và re-export tại `theme.py`).
- Tạo `scripts/tv5_cli.py` với các lệnh con: `evaluate`, `export-assets`, `validate-csv`, `health`.
- **Tiêu chí nghiệm thu:** Toàn bộ test cũ và `tests/test_tv5_phase4_ops.py` pass mà không sửa assertion cũ.

### Phase 4D — Production DevOps & Nightly E2E/Kaleido CI (`Đã triển khai`)
- Chuyển `Dockerfile` sang Multi-Stage Build (wheelhouse builder → `python:3.12-slim`), giảm ≥ 25% dung lượng image, giữ `appuser` (uid 1000) và `/_stcore/health`.
- Giữ nguyên tuyệt đối job `verify-contracts` trong `.github/workflows/ci.yml`; thêm `.github/workflows/nightly-e2e.yml` (`schedule` + `workflow_dispatch`) kiểm chứng Kaleido asset export, Docker healthcheck và Playwright responsive.
- Bổ sung `.pre-commit-config.yaml` (`ruff check`, `ruff format --check`, `mypy`).

### Phase 4E — Academic Defense Pack & Báo Cáo Word `.docx` (`Đã triển khai`)
- Tra cứu và xác minh DOI/tác giả/năm thật bằng *Scientific Literature* để tạo `docs/REFERENCES_ITS.md` & `docs/REFERENCES_ITS.bib` (Payne & Tignor 1978, Hegyi VSL/SPECIALIST, ML AID & PR-AUC).
- Viết `docs/DEFENSE_QA_PLAYBOOK.md` (18–20 câu hỏi phản biện hội đồng gắn số liệu từ `docs/report_assets/table01..06.*`).
- Tạo `scripts/build_tv5_report_docx.py` xuất `docs/TV5_Evaluation_and_Dashboard_Report.docx` chuẩn tiểu luận ĐH Việt Nam (nhúng bảng & hình PNG 300 DPI).
- Đồng bộ `docs/ARCHITECTURE_DESIGN.md` và sơ đồ `docs/diagrams/01_system_architecture.drawio`, `03_class_diagram.drawio`.
