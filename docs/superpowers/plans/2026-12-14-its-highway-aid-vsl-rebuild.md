# ITS Highway AID & VSL Clean-Room Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete `src/`, `scripts/`, and `tests/` inside `its-highway-aid-vsl/` and rebuild the entire 5-module Vietnam Expressway AID + VSL starter system from scratch under Strict TDD (`RED → GREEN → REFACTOR`) with 12-segment SUMO topology, full edge-case test coverage, and fresh end-to-end verification.

**Architecture:** Dual-mode Python architecture with topological zero-cycle module boundaries: `src/common` (Single Source of Truth config, strict CSV Data Contract validators, `BaseIncidentDetector`/`BaseVSLController`, deterministic physical mock data) → `tv1_simulation` (12-segment 500 m SUMO XML + TraCI incident runner) → `tv2_sensor_pipeline` (E1 XML parser, bounded noise injector, pair-level ground truth with optional wave labels) → `tv5_eval_dashboard.metrics` (exact-pair DR/MTTD, interval FAR, PI, ROC-AUC, VSL KPIs) → `tv3_california` (Orig/#7/#8 + PI-ranked Grid Search) → `tv4_ml_vsl` (causal lags RF/MLP with scenario-grouped LOSO + safety-limited VSL controller) → `tv5_eval_dashboard.app` + `scripts/run_pipeline_demo.py`.

**Tech Stack:** Python 3.12 (`.venv`), `numpy`, `pandas`, `pyyaml`, `scikit-learn`, `streamlit>=1.68`, `plotly`, `pytest`, `traci`/`sumolib` (lazy-imported), GitHub Actions CI.

**Spec:** `its-highway-aid-vsl/docs/superpowers/specs/2026-12-14-its-highway-aid-vsl-design.md`

---

## Global Constraints

- Python `>=3.10` (Windows PowerShell 5.1 local `.venv` Python 3.12; GitHub Actions `ubuntu-latest` Python 3.12).
- All highway/sensor/California/VSL/PI constants read from `configs/highway_config.yaml` (`6000 m = 500 + 5000 + 500`, 4 lanes, 11 stations `S00..S10`, 10 pairs `P00..P09`, `30s` interval).
- Preserved untouched: `configs/`, `docs/TEAM_CHARTER_AND_KICKOFF.md`, `docs/ARCHITECTURE_DESIGN.md`, `docs/diagrams/*.drawio`, `.github/`, `README.md`, `CONTRIBUTING.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `.editorconfig`, `.venv/`, `.git/`. (`docs/DATA_CONTRACT.md` §5 gets a 1-line sync for exact `pair_id` match.)
- Strict TDD Iron Law: **NO production code written before watching its failing test fail for the right reason.**
- Streamlit `>=1.68`: use `width="stretch"` (never `use_container_width=True`); Tab 1 Min Speed uses `delta_color="off"`; Tab 3 VSL reductions display `"-X%"` with `delta_color="inverse"`.
- Zero data leakage: ML features strictly causal (`t, t-1, t-2`); train/test strictly split by `scenario_id`.

## Review Focus

1. **Empty SUMO E1 interval (`speed="-1.0"`) & `end="0"` tick:** `parse_e1_xml()` must ignore `end == 0`, default `speed_kmh` to `100.0` when all main lanes have `speed < 0`, and never emit negative speeds *(pinned in Task 3: `test_parse_e1_xml_handles_empty_interval_and_zero_end`)*.
2. **Zero occupancy (`OCC_up == 0` / `OCC_down(t-2) == 0`) & single-interval spikes / compression-wave timer:** California detectors must never raise `ZeroDivisionError`; `#7`/`#8` must reject 1-step spikes; `#8` must suppress passing waves for `suppression_steps` without infinitely resetting its timer *(pinned in Task 5: `test_california_zero_occ_spike_rejection_and_wave_suppression`)*.
3. **Cross-scenario lag/imputation bleeding & `< 2` scenario ML split:** `inject_sensor_noise()` and `extract_pair_features()` must isolate `(scenario_id, station_id)` groups; `evaluate_leave_one_scenario_out()` must raise `ValueError` on `< 2` scenarios *(pinned in Task 3 & Task 6: `test_noise_dropout_does_not_bleed_across_stations`, `test_features_no_cross_scenario_bleed_and_loso_guard`)*.
4. **Boundary incidents (`P00`, `P01`), overlapping dual incidents, and safety step-limit / hysteresis in VSL:** `RuleBasedVSLController` must never wrap negative indices (`STATION_IDS[-1]`), must take `min()` over simultaneous incidents, cap drops at `-20 km/h/step`, and hold `min_hold_steps=2` before ramping up *(pinned in Task 6: `test_vsl_boundary_overlap_rate_limit_and_hysteresis`)*.
5. **Zero detected incidents, single-class ground truth, or missing VSL group (`0`/`1`) in metrics:** `compute_aid_metrics()` must return `MTTD_s=None` (finite `PI`), `ROC_AUC=None` on single-class GT; `compute_vsl_kpi_summary()` must raise `ValueError` on missing baseline/treatment group and aggregate multi-scenario delays accurately *(pinned in Task 4: `test_metrics_zero_detections_single_class_and_vsl_guards`)*.

---

## Tasks (Strict Topological Order — Zero Forward Dependencies)

### Task 0: Clean-Room Wipe & Contract Sync

**Files:**
- Delete: `src/`, `scripts/`, `tests/` (clean-room reset per Leader's Approach B)
- Modify: `docs/DATA_CONTRACT.md` (§5 exact `pair_id` alignment)
- Keep & Stage: `docs/superpowers/specs/2026-12-14-its-highway-aid-vsl-design.md`, `docs/superpowers/plans/2026-12-14-its-highway-aid-vsl-rebuild.md`

**Interfaces:**
- Consumes: Preserved `configs/highway_config.yaml`, `docs/DATA_CONTRACT.md`.
- Produces: Clean empty slate for `src/`, `scripts/`, `tests/`; synced `docs/DATA_CONTRACT.md` §5.

- [ ] **Step 1:** Remove `src/`, `scripts/`, `tests/`, and generated mock CSVs inside `data/processed/` and `data/outputs/` (preserving `.gitkeep`).
- [ ] **Step 2:** Update `docs/DATA_CONTRACT.md` §5 so `DR` and `MTTD` specify exact `(scenario_id, incident_id, pair_id)` matching.
- [ ] **Step 3:** Verify `src/`, `scripts/`, `tests/` no longer exist and `configs/`, `docs/diagrams/*.drawio`, `.github/` remain intact.
- [ ] **Step 4:** Commit: `chore(rebuild): clean-room reset of src, scripts, tests and add Superpowers spec/plan`.

---

### Task 1: Core Common (`config.py`, `schemas.py`, `interfaces.py`, `mock_data.py`)

**Files:**
- Create: `src/__init__.py`, `src/common/__init__.py`, `src/common/config.py`, `src/common/schemas.py`, `src/common/interfaces.py`, `src/common/mock_data.py`
- Test: `tests/test_common.py`

**Interfaces:**
- Consumes: `configs/highway_config.yaml`
- Produces:
  - `src.common.config`: `PROJECT_ROOT`, `CONFIG_PATH`, `DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `OUTPUT_DATA_DIR`, `load_config(path=None) -> dict`, `STATION_IDS`, `STATION_POSITIONS_M`, `STATION_PAIRS`, `PAIR_IDS`.
  - `src.common.schemas`: `SENSOR_COLUMNS`, `GROUND_TRUTH_COLUMNS`, `PREDICTION_COLUMNS`, `VSL_COMPARISON_COLUMNS`, `validate_sensor_data(df)`, `validate_ground_truth(df)`, `validate_predictions(df)`, `validate_vsl_comparison(df)`.
  - `src.common.interfaces`: `BaseIncidentDetector(ABC)` (`name`, `reset()`, `detect_step(timestamp, station_snapshot)`, `detect_batch(sensor_df)`), `BaseVSLController(ABC)` (`reset()`, `compute_speed_limits(timestamp, pair_alarms, station_snapshot)`).
  - `src.common.mock_data`: `MockScenarioSpec`, `DEFAULT_MOCK_SCENARIOS`, `generate_mock_datasets(duration_s=3600, interval_s=30, seed=42, scenarios=None)`, `save_mock_datasets(processed_dir=..., output_dir=...)`.

- [ ] **Step 1 (RED):** Write `tests/test_common.py` asserting:
  - `test_config_constants_match_yaml`: 11 stations `S00..S10`, 10 pairs `P00..P09`, positions `500..5500`.
  - `test_schema_validators_reject_contract_violations`: missing cols, empty df, `NaN`, duplicate composite PKs, `speed_kmh > 130.0`, `occupancy_pct > 100.0`, non-30s timestamp, prediction invariant `(alarm_state == 2) != (pred_incident == 1)`, invalid `incident_type`.
  - `test_base_detector_batch_resets_per_scenario_and_clamps_scores`: dummy subclass verifying `reset()` called once per scenario, timestamps ordered ascending, scores clamped into `[0, 1]`.
  - `test_mock_data_deterministic_and_schema_valid`: fixed seed produces identical DataFrames, passes all 3 validators, includes compression wave + VN emergency-lane flow on `vn_bad_high_acc2`.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_common.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'src'`).
- [ ] **Step 3 (GREEN):** Implement `src/__init__.py`, `src/common/__init__.py`, `config.py`, `schemas.py`, `interfaces.py`, `mock_data.py` cleanly per Spec §5.1.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_common.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(common): implement config, strict Data Contract validators, interfaces, and mock generator via TDD`.

---

### Task 2: TV 1 — SUMO 12-Segment Network Builder & Incident Generator

**Files:**
- Create: `src/tv1_simulation/__init__.py`, `src/tv1_simulation/network_builder.py`, `src/tv1_simulation/incident_generator.py`
- Test: `tests/test_tv1_simulation.py`

**Interfaces:**
- Consumes: `src.common.config` (`load_config`, `RAW_DATA_DIR`, `STATION_IDS`).
- Produces:
  - `src.tv1_simulation.network_builder`: `SUMO_FILES_DIR`, `station_to_vsl_edge(station_id: str) -> str`, `build_sumo_xml_files(output_dir=SUMO_FILES_DIR, behavior="vn_bad", demand_level="medium") -> dict[str, Path]`.
  - `src.tv1_simulation.incident_generator`: `IncidentEvent`, `position_to_edge_offset(position_m: float) -> tuple[str, float]`, `run_sumo_incident_scenario(sumocfg_path, event, use_gui=False, metadata_out=None, traci_module=None) -> Path`.

- [ ] **Step 1 (RED):** Write `tests/test_tv1_simulation.py` asserting:
  - `test_build_sumo_xml_12_segment_topology`: 13 nodes `n_00..n_12`, 12 edges `seg_00..seg_11` each with 4 lanes (`lane 0` has `allow="emergency custom1"`), route `r_main` spans all 12 segments, 44 E1 loops (`S{k}` at `pos="5.0"` on `seg_{k+1}`), well-formed XML via `ET.parse`.
  - `test_network_builder_profiles_and_validation`: `vn_standard` omits `f_truck_slow_left` & `f_vn_violator`; `vn_bad` includes both; unknown behavior/demand raises `ValueError`.
  - `test_station_to_vsl_edge_and_position_mapping`: `station_to_vsl_edge("S04") == "seg_04"`, `position_to_edge_offset(2750.0) == ("seg_05", 250.0)`, out-of-range raises `ValueError`.
  - `test_incident_event_validation_and_mocked_traci_lifecycle`: invalid bounds/lanes raise `ValueError`; mocked `traci_module` verifies obstacle added at `start_t` on `seg_05_1`/`seg_05_2`, removed at `end_t`, `traci.close()` called even on error, and JSON metadata written.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv1_simulation.py -v` → Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3 (GREEN):** Implement `src/tv1_simulation/__init__.py`, `network_builder.py`, `incident_generator.py` per Spec §5.2.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_tv1_simulation.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(tv1): implement 12-segment SUMO network builder and TraCI incident generator via TDD`.

---

### Task 3: TV 2 — Sensor Pipeline (`parser.py`, `noise_injector.py`, `ground_truth.py`)

**Files:**
- Create: `src/tv2_sensor_pipeline/__init__.py`, `src/tv2_sensor_pipeline/parser.py`, `src/tv2_sensor_pipeline/noise_injector.py`, `src/tv2_sensor_pipeline/ground_truth.py`
- Test: `tests/test_tv2_sensor_pipeline.py`

**Interfaces:**
- Consumes: `src.common.config`, `src.common.schemas`.
- Produces:
  - `src.tv2_sensor_pipeline.parser`: `parse_e1_xml(xml_path: Path, scenario_id: str) -> pd.DataFrame`.
  - `src.tv2_sensor_pipeline.noise_injector`: `NOISE_PROFILES`, `inject_sensor_noise(sensor_df: pd.DataFrame, level: str = "medium", seed: int = 42) -> pd.DataFrame`.
  - `src.tv2_sensor_pipeline.ground_truth`: `locate_pair_for_position(position_m: float) -> str`, `build_ground_truth(sensor_df: pd.DataFrame, incident_events: list[dict], wave_events: list[dict] | None = None) -> pd.DataFrame`.

- [ ] **Step 1 (RED):** Write `tests/test_tv2_sensor_pipeline.py` asserting:
  - `test_parse_e1_xml_aggregates_lanes_and_emergency_flow`: sums `L1..L3` flow, averages occupancy, flow-weighted `speed * 3.6`, extracts `L0` into `emergency_lane_flow_vph`.
  - `test_parse_e1_xml_handles_empty_interval_and_zero_end` *(Review Focus #1)*: ignores `end="0"`, defaults `speed_kmh == 100.0` when all main lanes report `speed="-1.0"`, passes `validate_sensor_data`.
  - `test_noise_dropout_does_not_bleed_across_stations` *(Review Focus #3)*: deterministic dropout imputation stays strictly within `(scenario_id, station_id)`, clips to `[0, 130]` / `[0, 100]`, flags `is_noisy == 1`, rejects unknown level.
  - `test_ground_truth_pair_mapping_and_wave_events`: exact `locate_pair_for_position` boundaries (`500 -> P00`, `5499.9 -> P09`, `499`/`5500` raise `ValueError`); `build_ground_truth` sets `is_incident == 1` only on true `pair_id` in `[start_t, end_t]` and `is_compression_wave == 1` when `wave_events` provided (default `0` when omitted).
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv2_sensor_pipeline.py -v` → Expected: FAIL.
- [ ] **Step 3 (GREEN):** Implement `src/tv2_sensor_pipeline/__init__.py`, `parser.py`, `noise_injector.py`, `ground_truth.py` per Spec §5.3.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_tv2_sensor_pipeline.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(tv2): implement E1 XML parser, bounded noise injector, and ground-truth builder via TDD`.

---

### Task 4: TV 5 (Part A) — ITS Evaluation Metrics Engine (`metrics.py`)

**Files:**
- Create: `src/tv5_eval_dashboard/__init__.py`, `src/tv5_eval_dashboard/metrics.py`
- Test: `tests/test_tv5_metrics.py`

**Interfaces:**
- Consumes: `src.common.config` (`load_config`), `src.common.schemas`.
- Produces:
  - `src.tv5_eval_dashboard.metrics`: `compute_aid_metrics(gt_df, pred_df) -> dict`, `compute_roc_data(gt_df, pred_df) -> tuple[np.ndarray, np.ndarray, float]`, `compute_vsl_kpi_summary(vsl_df) -> dict`.

- [ ] **Step 1 (RED):** Write `tests/test_tv5_metrics.py` asserting:
  - `test_compute_aid_metrics_exact_pair_dr_mttd_far_and_wave_fa`: alarm only on `P_{k-1}` does NOT count toward `DR_pct` (and DOES count in `FAR_pct`); alarm on exact `pair_id` at `start_t + 60` yields `DR_pct == 100.0`, `MTTD_s == 60.0`; `wave_false_alarms` counts only non-incident wave rows.
  - `test_metrics_zero_detections_single_class_and_vsl_guards` *(Review Focus #5)*: 0 detections returns `DR_pct == 0.0`, `MTTD_s is None`, finite `PI`; single-class GT returns `ROC_AUC is None`; `compute_vsl_kpi_summary` raises `ValueError` if `vsl_enabled == 0` or `1` is missing; multi-scenario `vsl_comparison` sums per-scenario final cumulative delays and returns positive reduction percentages.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv5_metrics.py -v` → Expected: FAIL.
- [ ] **Step 3 (GREEN):** Implement `src/tv5_eval_dashboard/__init__.py` and `metrics.py` per Spec §5.6.1.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_tv5_metrics.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(tv5): implement exact-pair ITS metrics and VSL KPI summary engine via TDD`.

---

### Task 5: TV 3 — California AID Family & PI-Ranked Grid Search

**Files:**
- Create: `src/tv3_california/__init__.py`, `src/tv3_california/algorithms.py`, `src/tv3_california/grid_search.py`
- Test: `tests/test_tv3_california.py`

**Interfaces:**
- Consumes: `src.common.config`, `src.common.interfaces.BaseIncidentDetector`, `src.tv5_eval_dashboard.metrics.compute_aid_metrics`.
- Produces:
  - `src.tv3_california.algorithms`: `CaliforniaOriginalDetector` (`cal_orig`), `California7Detector` (`cal_7`), `California8Detector` (`cal_8`).
  - `src.tv3_california.grid_search`: `grid_search_california(sensor_df, gt_df, variant="cal_8", t1_grid=None, t2_grid=None, t3_grid=None) -> pd.DataFrame`.

- [ ] **Step 1 (RED):** Write `tests/test_tv3_california.py` asserting:
  - `test_california_zero_occ_spike_rejection_and_wave_suppression` *(Review Focus #2)*: `OCC_up == 0` & `OCC_down == 0` cause zero exceptions; single-step occupancy spike triggers `cal_7` `alarm_state == 1` (`pred_incident == 0`) then clears; passing downstream compression wave engages `cal_8` suppression for `suppression_steps` without infinitely resetting on subsequent wave steps, suppressing false alarms; sustained incident transitions `0 -> 1 -> 2` and clears when `OCCRDF < T2`.
  - `test_california_family_on_mock_datasets_wave_reduction`: on mock datasets, all 3 achieve valid predictions, `DR_pct >= 66.0`, `ROC_AUC > 0.85`, and `cal_8` produces strictly fewer `wave_false_alarms` than `cal_orig`.
  - `test_grid_search_california_ranks_by_pi_and_far_pct`: small 2×2×1 grid returns DataFrame with `PI`, `FAR_pct`, `MTTD_s` sorted ascending without `KeyError`, and rejects unknown variant.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv3_california.py -v` → Expected: FAIL.
- [ ] **Step 3 (GREEN):** Implement `src/tv3_california/__init__.py`, `algorithms.py`, `grid_search.py` per Spec §5.4.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_tv3_california.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(tv3): implement California Original, #7, #8 and PI-ranked Grid Search via TDD`.

---

### Task 6: TV 4 — Causal ML Benchmark & Safety-Limited VSL Controller

**Files:**
- Create: `src/tv4_ml_vsl/__init__.py`, `src/tv4_ml_vsl/features.py`, `src/tv4_ml_vsl/ml_models.py`, `src/tv4_ml_vsl/vsl_controller.py`
- Test: `tests/test_tv4_ml_vsl.py`

**Interfaces:**
- Consumes: `src.common.config`, `src.common.interfaces` (`BaseIncidentDetector`, `BaseVSLController`).
- Produces:
  - `src.tv4_ml_vsl.features`: `FEATURE_COLUMNS` (15 causal cols), `build_pair_feature_dict(...)`, `extract_pair_features(sensor_df)`.
  - `src.tv4_ml_vsl.ml_models`: `MLIncidentDetector`, `evaluate_leave_one_scenario_out(model_type, sensor_df, gt_df, ...)`.
  - `src.tv4_ml_vsl.vsl_controller`: `RuleBasedVSLController`.

- [ ] **Step 1 (RED):** Write `tests/test_tv4_ml_vsl.py` asserting:
  - `test_features_no_cross_scenario_bleed_and_loso_guard` *(Review Focus #3)*: first timestamp of scenario 2 uses its own reading for `lag1`/`lag2` (never scenario 1's last reading); unfitted `MLIncidentDetector.detect_step()` raises `RuntimeError`; invalid `model_type` raises `ValueError`; `evaluate_leave_one_scenario_out()` raises `ValueError` on 1 scenario and succeeds cleanly on 3 mock scenarios for both `"rf"` and `"mlp"`.
  - `test_vsl_boundary_overlap_rate_limit_and_hysteresis` *(Review Focus #4)*:
    - Incident at `P00` affects `S00` (`100 -> 80 -> 60`) and NEVER wraps to `S10` (`S10 == 100.0`).
    - Incident at `P04` steps `S04: 100 -> 80 -> 60`, `S03: 80`, `S02: 80`, never dropping `> 20 km/h` per step.
    - Simultaneous incidents at `P03` and `P04` yield `S03 == 60` (`min(60, 80)`).
    - After clearance, speeds hold for `min_hold_steps = 2` steps before ramping up `+20 km/h` per step back to `100.0`.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv4_ml_vsl.py -v` → Expected: FAIL.
- [ ] **Step 3 (GREEN):** Implement `src/tv4_ml_vsl/__init__.py`, `features.py`, `ml_models.py`, `vsl_controller.py` per Spec §5.5.
- [ ] **Step 4 (Verify GREEN):** Run `.\.venv\Scripts\pytest.exe tests/test_tv4_ml_vsl.py -v` → Expected: ALL PASS.
- [ ] **Step 5 (Commit):** `feat(tv4): implement causal RF/MLP benchmark and safety-limited VSL controller via TDD`.

---

### Task 7: TV 5 (Part B) — TMC Streamlit Dashboard, Demo Runner & Fresh Verification

**Files:**
- Create: `src/tv5_eval_dashboard/app.py`, `scripts/run_pipeline_demo.py`
- Test: `tests/test_tv5_dashboard_and_demo.py`

**Interfaces:**
- Consumes: `src.common.*`, `src.tv3_california.*`, `src.tv4_ml_vsl.*`, `src.tv5_eval_dashboard.metrics.*`.
- Produces: Runnable `scripts/run_pipeline_demo.py` (`main()`) and Streamlit TMC app (`src/tv5_eval_dashboard/app.py`).

- [ ] **Step 1 (RED):** Write `tests/test_tv5_dashboard_and_demo.py` asserting:
  - `test_run_pipeline_demo_creates_all_artifacts`: executes `run_pipeline_demo.main()` (isolated or repo data dirs) and verifies `sensor_data.csv`, `ground_truth.csv`, `vsl_comparison.csv`, 5 `predictions_*.csv`, and `metrics_summary.csv` exist and pass schema checks.
  - `test_streamlit_dashboard_renders_3_tabs_without_errors_or_deprecations`: `AppTest.from_file("src/tv5_eval_dashboard/app.py")` runs with zero `at.exception`, renders 3 tabs & 7 metric cards, verifies `"use_container_width"` does not appear in `app.py` source, and verifies `delta_color="inverse"` is set on Tab 3 VSL KPI cards and `delta_color="off"` on Tab 1 Min Speed.
- [ ] **Step 2 (Verify RED):** Run `.\.venv\Scripts\pytest.exe tests/test_tv5_dashboard_and_demo.py -v` → Expected: FAIL.
- [ ] **Step 3 (GREEN):** Implement `scripts/run_pipeline_demo.py` and `src/tv5_eval_dashboard/app.py` per Spec §5.6.2–5.6.3.
- [ ] **Step 4 (Verify GREEN):** Run FULL test suite `.\.venv\Scripts\pytest.exe -v` → Expected: 100% PASS, 0 warnings/failures.
- [ ] **Step 5 (Fresh End-to-End Verification & Push):**
  - Run `python scripts/run_pipeline_demo.py` (fresh outputs).
  - Restart/reload Streamlit on `http://localhost:8501` and dispatch `browser` subagent to visually verify **all 3 tabs**, specifically confirming **Tab 3 VSL KPI deltas render in GREEN** (`delta_color="inverse"`).
  - Commit: `feat(tv5): implement TMC Streamlit dashboard and end-to-end demo pipeline via TDD`.
  - Fast-forward `dev` and all 5 `feat/tv*` branches to `main`, push `--all` to GitHub, and verify `gh run list` shows **CI green (`completed success`)** on the latest commit.

---

## Self-Review Checklist (Completed)
- **Spec coverage:** Every item in Spec §5.1–§5.6 and §3 Global Constraints maps 1-to-1 to Tasks 0–7.
- **Topological safety:** Task 4 (`metrics.py`) precedes Task 5 (`grid_search.py`), eliminating forward imports.
- **Review Focus coverage:** All 5 failure modes explicitly pinned to named unit tests in Tasks 3, 4, 5, 6.
- **Proportion & unambiguity:** Every task specifies exact files, signatures, `Consumes/Produces`, assertions, and exact pytest commands without duplicating production code bodies.
