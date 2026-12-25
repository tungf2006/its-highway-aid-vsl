# Future Development Plan — ITS Highway AID & VSL

> **Scope:** Post-audit technical roadmap for `its-highway-aid-vsl` (`feat/tv5-eval-dashboard`), grounded in the current module architecture (`src/tv1_simulation/` → `src/tv5_eval_dashboard/`), Data Contract (`src/common/schemas.py`), and verified baseline telemetry (`experiment_manifest.json` schema `1.0`).

---

## Executive Summary & Priority Matrix

| Phase | Initiative | Priority | Primary Owners | Target Milestone |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Real SUMO Multi-Scenario Batching (12–14 Scenarios) | **P0** | TV1 + TV2 + TV4 | Sprint A (SUMO Real v1.0) |
| **2** | Sim-to-Real CCTV & Virtual Loop Calibration | **P1** | TV2 + TV3 | Sprint B (Field Video Parity) |
| **3** | Directional VSL Release Smoothing (`S_k → S_{k+1}`) | **P1** | TV4 + TV5 | Sprint B (VSL Safety v2) |
| **4** | ML Probability Calibration & Online Drift Monitoring | **P2** | TV4 + TV5 | Sprint C (MLOps Hardening) |
| **5** | CI/Docker & Browser E2E Hardening | **P2** | TV5 (Tech Lead) | Sprint C (Release Gate) |

---

## Phase 1 — Real SUMO Multi-Scenario Batching (P0)

**Current Gap:** `configs/highway_config.yaml` defines 3 demand levels (`1800`, `3600`, `5200 vph`) and 2 driver behavior profiles (`vn_standard`, `vn_bad`), and `src/tv1_simulation/` (`network_builder.py`, `incident_generator.py`) supports single-scenario TraCI execution via `IncidentEvent`. However, the end-to-end offline repo pipeline still defaults to synthetic mock generation (`scripts/run_pipeline_demo.py`) when SUMO XML outputs are absent, and no declarative multi-scenario manifest exists yet for batching all 12–14 Vietnamese expressway scenarios.

**Planned Implementation:**
- Introduce a declarative scenario catalog (`configs/scenarios.yaml`) enumerating 12–14 scenarios across `(low, medium, high)` × `(vn_standard, vn_bad)` × `(breakdown_1lane, accident_2lanes, compression_wave_baseline)` with deterministic seeds.
- Add a headless batch runner (`scripts/run_sumo_batch.py`) that invokes `compile_sumo_network()` + `run_sumo_incident_scenario()` (TV1), parses E1 XML via `src/tv2_sensor_pipeline/parser.py` + `noise_injector.py` + `ground_truth.py` (TV2), and executes `run_closed_loop_vsl_scenario()` in `src/tv4_ml_vsl/closed_loop_runner.py` (TV4) across paired `vsl_enabled=False/True` runs.
- Ensure `src/tv5_eval_dashboard/manifest.py` (`infer_data_source()`) flips cleanly to `sumo_real` with SHA-256 provenance across all 12–14 scenario CSVs when `scripts/run_full_evaluation.py --strict-all-models` runs.

**Acceptance Criteria:**
- Zero `FileNotFoundError` or overlapping `output_prefix` XML writes across all 12–14 batch runs.
- `validate_sensor_data`, `validate_ground_truth`, and `validate_vsl_comparison` pass 100% on real SUMO outputs.
- `data/outputs/experiment_manifest.json` reports `data_source.label == "sumo_real"` and `contract_validation.passed == True`.

---

## Phase 2 — Sim-to-Real CCTV & Virtual Loop Calibration (P1)

**Current Gap:** `src/tv2_sensor_pipeline/video_virtual_loop.py` (`VirtualLoopZone`, `VirtualLoopAggregator`, `extract_virtual_loop_csv_from_video()`) maps fixed camera ROIs (`S00`, `S01`, plus shoulder lane) to `SENSOR_COLUMNS` using static `meters_per_pixel=0.08`. Meanwhile, `scripts/run_sim_to_real_eval.py` requires `--video-csv`, `--cal8-json`, and `--mlp-joblib` with no CLI demo fallback, so when real CCTV CSV outputs are absent, `src/tv5_eval_dashboard/data_loader.py` (`load_sim_to_real_bundle()`) falls back to `build_demo_sim_to_real_bundle()`.

**Planned Implementation:**
- Standardize a ground-truth annotation schema (`video_ground_truth.csv` aligned with `GROUND_TRUTH_COLUMNS`) for real Vietnamese expressway CCTV clips (daylight, rain/glare, and night regimes) curated jointly by TV2 & TV3.
- Calibrate homography / `meters_per_pixel` per camera mount angle and add occlusion/drop-frame robustness into `src/tv2_sensor_pipeline/noise_injector.py` and `video_virtual_loop.py` (handling missed YOLO/ByteTrack detections without spurious zero-speed spikes).
- Add automated ROI sanity checks (minimum pixel area, perspective distortion bounds, and vehicle-class mapping for motorcycles vs heavy trucks).

**Acceptance Criteria:**
- Real CCTV clips produce `video_sensor_data.csv` with zero `validate_sensor_data` violations and `sim_to_real_source == "real_csv"` in `asset_manifest.json`.
- California #8 and MLP retain `DR >= 90%` and `FAR <= 0.5%` on annotated real CCTV test clips without retraining on test footage.

---

## Phase 3 — Directional VSL Release Smoothing (`S_k → S_{k+1}`) (P1)

**Verified Architectural Trade-Off (Audit Finding):**
On the current canonical evaluation dataset (`docs/report_assets/table06_vsl_safety_compliance.md`):
- `RuleBasedVSLController` (`src/tv4_ml_vsl/vsl_controller.py`) enforces upstream deceleration cascades (`S_k = 60`, `S_{k-1} = 80`, `S_{k-2} = 80 km/h`) while leaving downstream station `S_{k+1} = 100 km/h` (contract enforced by `tests/test_tv4_ml_vsl.py`).
- Meanwhile, `compute_vsl_safety_metrics()` (`src/tv5_eval_dashboard/metrics.py`) measures **bidirectional** adjacent-gantry step compliance (`|posted[i+1] - posted[i]| <= 20 km/h`).
- As a result, **temporal compliance is `100.0%` (`0` violations)**, whereas **spatial compliance is `97.50%` (`30` violations, `max_spatial_gantry_jump_kmh = 40.0`)** solely at the downstream release boundary (`60 → 100 km/h` between `S_k` and `S_{k+1}`).

**Planned Implementation:**
- Preserve the existing upstream-only mode as `release_mode="immediate"` (maintaining full backward compatibility with `tests/test_tv4_ml_vsl.py` and `tests/test_tv5_tier2_science.py`).
- Add an opt-in `release_mode="gradual_downstream"` configuration in `configs/highway_config.yaml` and `RuleBasedVSLController`: assign `S_{k+1} = 80 km/h` (`S_{k+2} = 100 km/h`) as a downstream acceleration transition zone with `min_hold_steps` hysteresis.
- Extend `compute_vsl_safety_metrics()` in `src/tv5_eval_dashboard/metrics.py` to report **both** bidirectional compliance and separated `upstream_decel_compliance_pct` vs `downstream_release_compliance_pct` so safety audits distinguish hazardous sudden braking from benign exit acceleration.

**Acceptance Criteria:**
- Under `release_mode="gradual_downstream"`, spatial compliance improves from `97.50%` to `100.0%` (`max_spatial_gantry_jump_kmh <= 20.0`) while preserving delay and hard-braking reductions (`table03_vsl_kpi_summary`).
- Existing `tests/test_tv4_ml_vsl.py` and `tests/test_tv5_tier2_science.py` contracts remain 100% intact.

---

## Phase 4 — ML Probability Calibration & Online Adaptation (P2)

**Current Gap:** `MLIncidentDetector` (`src/tv4_ml_vsl/ml_models.py`) outputs raw `predict_proba()` scores from `RandomForestClassifier` and `MLPClassifier` trained with LOSO splits across `FEATURE_COLUMNS` (`src/tv4_ml_vsl/features.py`). Raw tree/MLP probabilities can cluster near extremes (e.g., per `docs/report_assets/table01_aid_benchmark.md`, ML `ROC_AUC` spans `0.9962–0.9994` — `0.9962–0.999991` across all 5 models — while `rf` drops to `PR_AUC = 0.7613` vs `mlp` `PR_AUC = 0.9737` on imbalanced windows) and shift under unseen noise or night/rain regimes.

**Planned Implementation:**
- Wrap RF and MLP estimators with cross-validated probability calibration (`CalibratedClassifierCV` using sigmoid/Platt scaling or isotonic regression grouped by `scenario_id`) inside `src/tv4_ml_vsl/ml_models.py` to stabilize operating thresholds across `0.3–0.7`.
- Add regime-stratified threshold tuning (`vn_standard` vs `vn_bad` vs degraded sensor noise) and Expected Calibration Error (ECE) reporting in `src/tv5_eval_dashboard/metrics.py`.
- Extend `src/tv5_eval_dashboard/xai.py` to track sliding-window feature distribution drift (PSI/KS-test on `occ_diff`, `speed_diff`, and `emg_flow_up`) and surface drift alerts in Tab 2 (`src/tv5_eval_dashboard/tabs/tab_benchmark.py`).

**Acceptance Criteria:**
- RF `PR_AUC` and Brier score improve on LOSO holdout without regressing `DR_pct` or `MTTD_s`.
- Probability threshold slider in the What-If Lab (`src/tv5_eval_dashboard/what_if.py`) exhibits smooth, monotonic precision–recall trade-offs.

---

## Phase 5 — CI/Docker & E2E Hardening (P2)

**Current Gap:** `.github/workflows/ci.yml` (`verify-contracts`) validates `ruff`, `mypy`, `pytest` (`>= 85%` coverage), and strict manifest generation, and `tests/test_tv5_apptest_ui.py` tests Streamlit state via `AppTest`, while `kaleido` report export and live browser responsive rendering (`1440×900` desktop vs `390×844` mobile) are verified manually.

**Planned Implementation:**
- Add a non-blocking or nightly CI job (`export-assets-check`) installing `kaleido` + headless Chromium to run `scripts/export_report_assets.py` and verify non-empty 300 DPI PNG/SVG outputs and `asset_manifest.json` parity.
- Add a Playwright headless E2E smoke test verifying all 4 Streamlit tabs, replay controls (`Phát`/`Tạm dừng`), sidebar Data Health badge (`MANIFEST SYNCED`), and zero horizontal overflow on mobile (`390×844`).
- Refactor `Dockerfile` into a multi-stage build (`builder` wheelhouse → `python:3.12-slim` runtime) to shrink image size and speed up layer caching while preserving non-root `appuser` (`uid 1000`) and `/_stcore/health`.

**Acceptance Criteria:**
- CI catches asset-exporter regressions, HTML layout overflows, and container healthcheck failures automatically on PRs to `dev`/`main`.
- Docker image size reduced by `>= 25%` with zero runtime import errors.
