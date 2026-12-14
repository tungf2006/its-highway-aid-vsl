# Design Specification: Clean-Room Rebuild of ITS Highway AID & VSL Starter System

- **Date:** 2026-12-14
- **Project:** `its-highway-aid-vsl` — Nhóm **Thanh Tùng** (Leader: **Phan Thanh Tùng**, 5 thành viên)
- **Course:** Chuyên đề Hệ thống Giao thông Thông minh (ITS — `124007`, UTH)
- **Methodology:** `obra/superpowers` (`brainstorming` → `writing-plans` → Strict TDD `RED → GREEN → REFACTOR` → `subagent-driven-development` 2-stage review → `verification-before-completion`)

---

## 1. Intent and Why

Nhóm 5 sinh viên cần một **khung dự án chuẩn công nghiệp (Executable Starter Template)** cho đề tài:
> *"Xây dựng hệ thống mô phỏng phát hiện sự cố giao thông bằng thuật toán California cải tiến kết hợp Học máy và tự động điều tiết tốc độ biến thiên (VSL) trên cao tốc Việt Nam bằng SUMO."*

Phiên dựng đầu tiên đã chạy được và có hạ tầng Git/CI/Sơ đồ tốt, nhưng phần mã nguồn (`src/`, `scripts/`, `tests/`) được viết trước rồi mới thêm 5 smoke test một lượt — **vi phạm quy chuẩn `obra/superpowers`** (chưa có Design Spec qua Builder Check, chưa có Plan chuẩn có `Review Focus`, chưa qua vòng **Strict TDD RED → GREEN → REFACTOR**, và chưa có 2 lớp Review độc lập cho từng module).

Leader **Phan Thanh Tùng** quyết định thực hiện **Clean-Room Rebuild** cho toàn bộ mã nguồn Python (`src/`, `scripts/`, `tests/`) theo đúng *Iron Law* của TDD (`NO PRODUCTION CODE WITHOUT A FAILING TEST FIRST`), giữ nguyên bộ tài liệu thiết kế/quản trị và sơ đồ đã kiểm định.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Clean-Room Strict TDD:** Xóa sạch `src/`, `scripts/`, `tests/` hiện tại và xây lại hoàn toàn từ đầu theo chu kỳ `RED → GREEN → REFACTOR`, mỗi module có bộ unit test chuyên biệt bao phủ cả happy path lẫn edge cases (`tests/test_common.py`, `tests/test_tv1_simulation.py`, `tests/test_tv2_sensor_pipeline.py`, `tests/test_tv3_california.py`, `tests/test_tv4_ml_vsl.py`, `tests/test_tv5_eval_dashboard.py`).
2. **Parallel 5-Member Readiness:** Cả 5 thành viên (`TV 1..TV 5`) đều có khung chạy thật trên Mock Data (không phụ thuộc cài SUMO trên mọi máy), bám chặt một **Data Contract** và **Python Interface** duy nhất.
3. **Dual-Mode Architecture:** Cùng một `BaseIncidentDetector` chạy được cả **Offline Benchmark** (đánh giá công bằng 5 mô hình trên CSV) lẫn **Closed-loop TraCI VSL** (chạy từng bước 30 giây).
4. **Vietnam Expressway Realism:** Mô hình hóa đúng 3 làn chính + 1 làn khẩn cấp (`lane_0`), xe tải chậm bám làn trái gây sóng nén (test California #8), và xe vi phạm lấn làn khẩn cấp khi ùn tắc (`emergency_lane_flow_vph`).
5. **Verified End-to-End Delivery:** Trước khi hoàn tất phải có chứng cứ tươi 100%: toàn bộ `pytest -v` pass, `scripts/run_pipeline_demo.py` chạy thông, Streamlit Dashboard kiểm chứng trực quan đủ 3 tab trên trình duyệt thật (gồm màu KPI Tab 3 xanh lá đúng ngữ nghĩa), và GitHub Actions CI pass.

### Non-Goals (Out of Scope for Sprint 0 Rebuild)
- Không chạy 12 kịch bản mô phỏng SUMO binary thật (đó là công việc Sprint 1–2 của TV 1 trên máy cài Eclipse SUMO).
- Không dùng Computer Vision / YOLO / GPU; toàn bộ stack thuần Python chạy mượt trên laptop sinh viên.
- Không thay đổi hay vẽ lại 6 file `.drawio` (`score: 0`), `docs/ARCHITECTURE_DESIGN.md`, `docs/DATA_CONTRACT.md`, `docs/TEAM_CHARTER_AND_KICKOFF.md`, `configs/highway_config.yaml`, hay cấu hình GitHub Branch Protection (trừ cập nhật nhẹ tài liệu nếu cần đồng bộ).

### Anti-Goals (Failure Even If Code Runs)
- **Data Leakage trong ML:** Tuyệt đối cấm chia train/test ngẫu nhiên theo dòng trên chuỗi thời gian; bắt buộc tách theo `scenario_id` (Leave-One-Scenario-Out hoặc GroupKFold) và chỉ dùng đặc trưng nhân quả (lags `t, t-1, t-2`).
- **Sai cấp độ chỉ số ITS:** Tuyệt đối không tính `DR` theo dòng hay đánh nhãn `is_incident = 1` tràn lan ra tất cả 10 cặp trạm; `DR` & `MTTD` tính ở **cấp vụ sự cố** `(scenario_id, incident_id, pair_id)`, còn `FAR` tính ở **cấp khoảng thời gian không sự cố**.
- **Vi phạm an toàn VSL:** Không bao giờ giảm quá `20 km/h` trong một bước điều khiển 30 giây (`100 → 60` ngay lập tức là lỗi an toàn giao thông).
- **Bỏ qua TDD hoặc bỏ qua Verification tươi:** Không chấp nhận viết production code trước test, hoặc tuyên bố xong khi chưa chạy lệnh verify mới nhất sau dòng sửa cuối.

---

## 3. Global Constraints

- **Runtime & OS:** Python `>=3.10` (local Windows PowerShell 5.1 với `.venv` Python 3.12; GitHub Actions CI chạy `ubuntu-latest` Python 3.12).
- **Dependencies (`requirements.txt`):** `numpy>=1.26.0`, `pandas>=2.2.0`, `pyyaml>=6.0.1`, `scikit-learn>=1.4.0`, `streamlit>=1.35.0`, `plotly>=5.20.0`, `pytest>=8.0.0`, `traci>=1.19.0`, `sumolib>=1.19.0`.
- **Single Source of Truth:** Toàn bộ hằng số tuyến đường, ngưỡng mặc định, tham số VSL và trọng số `PI` phải đọc từ `configs/highway_config.yaml`:
  - Chiều dài mạng SUMO: `6000 m` (`500 m` warm-up + `5000 m` vùng quan trắc + `500 m` exit).
  - Mặt cắt: 4 làn (`lane_0` khẩn cấp `allow="emergency custom1"`, `lane_1..lane_3` làn chính 100 km/h).
  - 11 trạm cảm biến E1: `S00..S10` tại `500, 1000, ..., 5500 m` → 10 cặp trạm liên tiếp `P00..P09`.
  - Chu kỳ lấy mẫu: `30` giây (`timestamp` dương, bội số của 30).
- **Preserved Assets (Không xóa khi Clean-Room Rebuild):** `configs/`, `docs/`, `.github/`, `.gitignore`, `.editorconfig`, `README.md`, `CONTRIBUTING.md`, `requirements.txt`, `pyproject.toml`, `data/*/.gitkeep`, `.venv/`, `.git/`.
- **Clean-Room Deleted & Rebuilt Targets:** Xóa trắng và xây mới hoàn toàn `src/`, `scripts/`, `tests/`.
- **Streamlit Compatibility:** Tương thích Streamlit `>=1.68` (dùng `width="stretch"`, cấm dùng `use_container_width=True`).

---

## 4. Approaches Considered & Selected

| Phương án | Mô tả ngắn | Đánh đổi (Trade-offs) |
| :--- | :--- | :--- |
| **A. TDD Hardening giữ code hiện tại** | Giữ `src/` hiện có, thêm Spec/Plan rồi viết bổ sung test biên cho từng module. | Nhanh hơn nhưng vi phạm *Iron Law* của TDD vì code sản xuất đã tồn tại trước test. |
| **B. Clean-Room Rebuild *(Đã chọn)*** | Xóa sạch `src/`, `scripts/`, `tests/`; đi đủ chuỗi Spec → Builder Check → Plan → Strict TDD (`RED → GREEN → REFACTOR`) → 2-stage Review → Fresh Verification. | Tốn công sức và thời gian hơn phương án A, nhưng đảm bảo 100% tính thuần khiết TDD, mọi dòng code đều được bảo vệ bởi test viết trước, và loại sạch giả định ẩn. |
| **C. Chỉ bổ sung Spec/Plan cho Sprint 1** | Không đụng code Sprint 0, chỉ lập tài liệu mẫu cho các Sprint sau. | Nhanh nhất nhưng giữ nguyên rủi ro của 5 smoke test mỏng ở Sprint 0. |

**Quyết định của Leader Phan Thanh Tùng:** Chọn **Phương án B — Clean-Room Rebuild**.

---

## 5. System & Component Specification

### 5.1. `src/common/` — Core Configuration, Data Contract, Interfaces & Mock Data
1. **`src/common/config.py`**:
   - Exports: `PROJECT_ROOT`, `CONFIG_PATH`, `DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `OUTPUT_DATA_DIR`, `load_config(path=None) -> dict`, `STATION_IDS` (`S00..S10`), `STATION_POSITIONS_M`, `STATION_PAIRS` (`[('P00','S00','S01'), ...]`), `PAIR_IDS` (`P00..P09`).
2. **`src/common/schemas.py`**:
   - Exact column lists: `SENSOR_COLUMNS`, `GROUND_TRUTH_COLUMNS`, `PREDICTION_COLUMNS`, `VSL_COMPARISON_COLUMNS`.
   - Validators: `validate_sensor_data(df)`, `validate_ground_truth(df)`, `validate_predictions(df)`, `validate_vsl_comparison(df)`.
   - Must reject (`ValueError` with descriptive message): missing columns, empty DataFrame, `NaN` in required numeric/key columns, duplicate composite primary keys (`(scenario_id, timestamp, station_id)` for sensor, `(scenario_id, timestamp, pair_id)` for ground_truth, `(scenario_id, timestamp, pair_id, model_name)` for predictions, `(scenario_id, vsl_enabled, timestamp, station_id)` for vsl_comparison), invalid `station_id`/`pair_id`, non-positive or non-multiple-of-30 `timestamp`, out-of-range values (`flow < 0`, `speed_kmh` outside `[0.0, 130.0]` per `docs/DATA_CONTRACT.md`, `occupancy_pct` outside `[0.0, 100.0]`, `score` outside `[0.0, 1.0]`, `alarm_state` not in `{0, 1, 2}`, `pred_incident` not in `{0, 1}`), cross-column prediction invariant violation `(alarm_state == 2) != (pred_incident == 1)`, invalid `incident_type` not in `{"none", "breakdown_1lane", "accident_2lanes"}`.
3. **`src/common/interfaces.py`**:
   - `BaseIncidentDetector(ABC)`: attribute `name: str`, abstract `reset() -> None`, abstract `detect_step(timestamp: int, station_snapshot: dict[str, dict[str, float]]) -> list[dict[str, Any]]`, concrete `detect_batch(sensor_df: pd.DataFrame) -> pd.DataFrame` that validates input, resets between scenarios, iterates sorted timestamps, clamps scores into `[0.0, 1.0]`, and validates output predictions.
   - `BaseVSLController(ABC)`: abstract `reset() -> None`, abstract `compute_speed_limits(timestamp: int, pair_alarms: list[dict[str, Any]], station_snapshot: dict[str, dict[str, float]]) -> dict[str, float]`.
4. **`src/common/mock_data.py`**:
   - `generate_mock_datasets(duration_s=3600, interval_s=30, seed=42, scenarios=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` and `save_mock_datasets(...) -> tuple[Path, Path, Path]`.
   - Deterministic under fixed `seed`. Generates 3 default scenarios (`vn_standard_medium_acc2`, `vn_bad_high_acc2` with upstream-traveling slow-truck compression wave + emergency-lane violators, `vn_bad_low_brk1`) plus `vsl_comparison.csv` (`vsl_enabled` 0 vs 1 on `vn_bad_high_acc2` demonstrating positive delay, hard-braking, and max-queue reductions).

### 5.2. `src/tv1_simulation/` — SUMO 12-Segment Network Builder & TraCI Incident Generator
1. **`network_builder.py`**:
   - `build_sumo_xml_files(output_dir=SUMO_FILES_DIR, behavior="vn_bad", demand_level="medium") -> dict[str, Path]`.
   - Validates `behavior` and `demand_level` against `highway_config.yaml` (raises `ValueError` on unknown keys).
   - **12-Segment Edge Topology (Leader Decision):**
     - 13 priority nodes `n_00` (`x=0 m`) .. `n_12` (`x=6000 m`), spaced every `500 m`.
     - 12 consecutive 4-lane edges `seg_00` (`n_00 -> n_01`, warm-up 0–500 m), `seg_01..seg_10` (study corridor 500–5500 m matching `P00..P09`), `seg_11` (exit buffer 5500–6000 m). Each edge has `lane 0` emergency shoulder `allow="emergency custom1"` and `lanes 1..3` main lanes (`100 km/h`).
     - Route `r_main` traverses `seg_00 seg_01 ... seg_11`.
     - 44 E1 induction loops (`S00_L0..S10_L3`, period `30s`): station `S{k:02d}` sits at `pos="5.0"` on edge `seg_{k+1:02d}` (`S00` on `seg_01`, ..., `S10` on `seg_11`).
     - VSL mapping helper `station_to_vsl_edge(station_id: str) -> str`: maps `S{k:02d}` → `seg_{k:02d}` (the 500 m upstream approach segment directly feeding station `S_k`, enabling direct `traci.lane.setMaxSpeed(f"{edge}_{lane}", speed_kmh / 3.6)`).
   - Vehicle profiles match `vn_standard` (no slow left-lane trucks or violators) vs `vn_bad` (includes `truck_slow_left` departing lane 3 and `vn_violator` `vClass="custom1"`).
2. **`incident_generator.py`**:
   - Frozen dataclass `IncidentEvent(scenario_id, incident_id, incident_type, position_m, blocked_lanes, start_t, end_t)` with input validation (`500 <= position_m < 5500`, `start_t < end_t`, non-empty `blocked_lanes` subset of `{1, 2, 3}`).
   - Helper `position_to_edge_offset(position_m: float) -> tuple[str, float]`: maps `position_m` to `(f"seg_{int(position_m // 500):02d}", float(position_m % 500))`.
   - `run_sumo_incident_scenario(sumocfg_path, event, use_gui=False, metadata_out=None, traci_module=None) -> Path`: imports `traci` lazily (raising clear `RuntimeError` if SUMO/TraCI unavailable; accepts optional `traci_module` injection for deterministic unit testing), places stopped obstacle vehicles on `f"{edge_id}_{lane_idx}"` at `local_pos` during `[start_t, end_t]`, closes TraCI safely in `finally`, and writes JSON metadata.

### 5.3. `src/tv2_sensor_pipeline/` — E1 XML Parser, Noise Injector & Ground Truth
1. **`parser.py`**:
   - `parse_e1_xml(xml_path: Path, scenario_id: str) -> pd.DataFrame`.
   - Parses SUMO `<interval id="SXX_LY" end="..." flow="..." speed="..." occupancy="..."/>`.
   - Aggregates main lanes (`L1..L3`): sums `flow_vph`, averages `occupancy_pct`, computes flow-weighted mean `speed_kmh` (converting `m/s -> km/h` by `×3.6`, defaulting to highway speed limit `100.0 km/h` when all lanes have `speed < 0` i.e. empty interval!). Extracts `L0` flow into `emergency_lane_flow_vph`. Ignores `end == 0` if present and validates output with `validate_sensor_data`.
2. **`noise_injector.py`**:
   - `inject_sensor_noise(sensor_df: pd.DataFrame, level: str = "medium", seed: int = 42) -> pd.DataFrame`.
   - Supports `"low"`, `"medium"`, `"high"` (raises `ValueError` otherwise). Applies Gaussian noise, occasional loop spikes, and packet dropouts recovered per `(scenario_id, station_id)` via `ffill().bfill()` (never bleeding values across different scenarios or stations!). Clips to valid physical bounds, sets `is_noisy = 1`, validates output.
3. **`ground_truth.py`**:
   - `locate_pair_for_position(position_m: float) -> str`: maps `[500, 1000) -> P00`, ..., `[5000, 5500) -> P09`; raises `ValueError` outside `[500, 5500)`.
   - `build_ground_truth(sensor_df: pd.DataFrame, incident_events: list[dict], wave_events: list[dict] | None = None) -> pd.DataFrame`: builds exact pair-level labels for every `(scenario_id, timestamp, pair_id)` present in `sensor_df`, setting `is_incident = 1` only on the matching `pair_id` within `[start_t, end_t]`. *[Engineer Call]* Optional `wave_events` (each with `scenario_id`, `pair_id` or `position_m`, `start_t`, `end_t`) sets `is_compression_wave = 1` without circularity against `cal_8`; defaults to `0` when omitted.

### 5.4. `src/tv3_california/` — California AID Family & Grid Search
1. **`algorithms.py`** *(State transitions pinned explicitly as Engineer Calls)*:
   - `CaliforniaOriginalDetector` (`name = "cal_orig"`): Computes `OCCDF = OCC_up - OCC_down`, `OCCRDF = OCCDF / max(OCC_up, eps)`, `DOCCTD = (OCC_down(t-2) - OCC_down(t)) / max(OCC_down(t-2), eps)`. Guards `OCC_up == 0` and `OCC_down(t-2) == 0` without `ZeroDivisionError`. From `State 0`: transitions directly to `State 2` when `OCCDF >= T1 & OCCRDF >= T2 & DOCCTD >= T3`, to `State 1` when only `OCCDF >= T1 & OCCRDF >= T2`, else `State 0`. From `State 1/2`: stays `State 2` while `OCCRDF >= T2 & OCCDF >= 0.7 * T1`, else resets to `State 0`.
   - `California7Detector` (`name = "cal_7"`): Uses `cond = (OCCDF >= T1) & (OCCRDF >= T2) & (OCC_down <= T3)` plus `persistence_steps` (default `2`) consecutive intervals (`State 0 -> State 1 -> State 2`) so single-interval spikes do NOT trigger confirmed alarms. From `State 2`: stays `State 2` while `OCCRDF >= T2`, else resets to `State 0`.
   - `California8Detector` (`name = "cal_8"`): Enforces `persistence_steps = 2` (`State 0 -> State 1 -> State 2`) with `cond = (OCCDF >= T1) & (OCCRDF >= T2) & (OCC_down <= T3)` and confirmed hysteresis (`State 2` persists while `OCCRDF >= T2 & OCCDF >= 0.6 * T1`). When in `State 0` and not currently suppressed, downstream compression-wave detection (`(OCC_down >= T5 and DOCCTD <= -T4)` or `(OCC_down(t-2) >= T5 and OCC_down < OCC_down(t-2) and DOCCTD >= T4)`) sets `_suppress_timer = suppression_steps` (default `10` = 5 min). While `_suppress_timer > 0` in `State 0`, the timer decrements by 1 per step without resetting on the same passing wave and suppresses alarms (`State 0`).
   - All three return `score` in `[0.0, 1.0]` suitable for ROC-AUC computation and reset completely on `reset()`.
2. **`grid_search.py`**:
   - `grid_search_california(sensor_df, gt_df, variant="cal_8", t1_grid=None, t2_grid=None, t3_grid=None) -> pd.DataFrame`.
   - Evaluates parameter combinations via `compute_aid_metrics` and sorts ascending by `["PI", "FAR_pct", "MTTD_s"]`.

### 5.5. `src/tv4_ml_vsl/` — Causal Features, ML Benchmark & VSL Controller
1. **`features.py`**:
   - 15 strictly causal features (`FEATURE_COLUMNS`): `occ_up`, `occ_down`, `occ_diff`, `occ_rel_diff`, `speed_up`, `speed_down`, `speed_diff`, `flow_up`, `flow_down`, `emg_flow_up`, `occ_up_lag1`, `occ_up_lag2`, `occ_down_lag1`, `occ_down_lag2`, `occ_diff_delta`.
   - `build_pair_feature_dict(...)` and `extract_pair_features(sensor_df)` with zero cross-scenario lag bleeding and zero future lookahead.
2. **`ml_models.py`**:
   - `MLIncidentDetector(model_type="rf"|"mlp", threshold=0.5, persistence_steps=2, random_state=42)` inheriting `BaseIncidentDetector`.
   - Raises `RuntimeError` if `detect_step()` is called before `fit()`.
   - Includes `evaluate_leave_one_scenario_out(model_type, sensor_df, gt_df, ...)` helper enforcing zero time-series data leakage (raises `ValueError` if fewer than 2 distinct scenarios are provided).
3. **`vsl_controller.py`**:
   - `RuleBasedVSLController(BaseVSLController)`:
     - On confirmed incident at `P_k`: sets targets `S_k -> 60`, `S_{k-1} -> 80`, `S_{k-2} -> 80`, others `100` (taking `min()` when multiple incidents overlap).
     - Enforces `max_step_change_kmh = 20.0` (so `100 -> 80 -> 60` takes at least 2 steps, never jumps `40 km/h` in one step).
     - Enforces `min_hold_steps = 2` hysteresis before ramping speed back up by `+20 km/h` per step after clearance.
     - Safe boundary handling when incident occurs at `P00` (`k=0`, no negative station index!) or `P01` (`k=1`).

### 5.6. `src/tv5_eval_dashboard/` & `scripts/run_pipeline_demo.py`
1. **`metrics.py`**:
   - `compute_aid_metrics(gt_df, pred_df) -> dict`:
     - `DR_pct` (**Leader Decision — Exact Pair Match**): incident-level across unique `(scenario_id, incident_id, pair_id)` where `pred_incident == 1` occurs on that exact `pair_id` during `[incident_start_t, incident_end_t]`. *(Sync `docs/DATA_CONTRACT.md` §5 wording to match exact pair match.)*
     - `FAR_pct` (interval-level over all rows where `is_incident == 0`).
     - `MTTD_s` (mean seconds from `incident_start_t` to first confirmed alarm on that exact `pair_id`; `None` if 0 incidents detected).
     - `PI` (`max((100 - DR)/100, 0.001)^n * max(FAR, 0.01)^p * (MTTD_s or 3600.0)^q`).
     - `ROC_AUC` (`None` if single-class ground truth).
     - `wave_false_alarms` (count of `pred_incident == 1` where `is_compression_wave == 1` and `is_incident == 0`).
   - `compute_roc_data(gt_df, pred_df) -> tuple[np.ndarray, np.ndarray, float]`.
   - `compute_vsl_kpi_summary(vsl_df) -> dict` *(Row-level aggregation & sign convention pinned as Engineer Call)*:
     - `total_delay_veh_hr` is **corridor-wide cumulative per scenario** (at each `timestamp`, corridor value = `max` across stations; across multiple scenarios, sum each scenario's final cumulative delay).
     - `hard_braking_count` is **per-30s-interval per-station** (summed across all rows for each `vsl_enabled` group).
     - `max_queue_m` is the **maximum single-station `queue_length_m`** across all rows for each `vsl_enabled` group.
     - Reduction metrics (`delay_reduction_pct`, `hard_braking_reduction_pct`, `max_queue_reduction_pct`) are returned as **positive percentages when VSL reduces the metric** (e.g., `+17.38` means 17.38% reduction). `app.py` Tab 3 formats the Streamlit delta string as `f"-{pct}%"` (or `f"+{abs(pct)}%"` if negative) with `delta_color="inverse"` so improvements render in green.
     - Guards missing `vsl_enabled == 0` or `1` group with `ValueError`.
2. **`app.py`**:
   - 3-tab Streamlit TMC Control Room Dashboard using `width="stretch"` (zero deprecation warnings):
     - Tab 1: 4 KPI cards (`Min Speed` with `delta_color="off"`), dual-axis Plotly Occupancy & Speed bar+line chart, 11 circular VSL gantry signs (`100` green ring / `80` & `60` red ring) derived via `RuleBasedVSLController` or pair alarms.
     - Tab 2: Benchmark table + multi-model Plotly ROC curve.
     - Tab 3: 3 VSL KPI cards with `delta_color="inverse"` (so negative % delay/braking/queue reductions display in green!) + cumulative delay comparison line chart.
   - Graceful warning when `data/processed/` is empty.
3. **`scripts/run_pipeline_demo.py`**:
   - Generates mock datasets, runs `cal_orig`, `cal_7`, `cal_8`, plus Leave-One-Scenario-Out `rf` and `mlp`, saves `predictions_*.csv` and `metrics_summary.csv`, prints KPI summary cleanly.

---

## 6. What's Left to the Builder

- Internal helper function decomposition within each module file as long as all public signatures and Data Contract schemas in Section 5 are honored verbatim.
- Exact visual CSS polish and Plotly color palette choices inside `src/tv5_eval_dashboard/app.py` (provided dark TMC control-room contrast, circular VSL signs, `width="stretch"`, and semantic `delta_color` rules are met).
- Exact mapping formula for California continuous `score` as long as it lies strictly in `[0.0, 1.0]`, is monotonic with `OCCDF`/`OCCRDF`, and separates confirmed alarms cleanly for ROC-AUC.
- Exact synthetic data noise parameters in `mock_data.py` as long as `cal_orig` produces more compression-wave false alarms than `cal_8` and all 3 scenarios have distinct incident signatures.
