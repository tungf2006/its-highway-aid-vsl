# Tài Liệu Thiết Kế Kiến Trúc & Logic Hệ Thống (System Architecture & Design)

> **Đề tài:** Phát hiện sự cố (so sánh California cải tiến và MLP) và điều tiết tốc độ VSL trên cao tốc: Từ mô phỏng SUMO đến kiểm chứng video thực tế  
> **Nhóm thực hiện:** Nhóm **Thanh Tùng** — **Tech Lead:** Phan Thanh Tùng (`@tungf2006`, TV 5) | **Thành viên:** Lê Như Hoàng (`@HoangLN714`, TV 1), Trần Quốc Phong (`@tranquocphong113`, TV 2), Dương Nguyễn Trung Kiên (`@trungkien09072006`, TV 3), Phạm Minh Sơn (`@minhson152`, TV 4)  
> **Bộ file chỉnh sửa trực tiếp (`.drawio`):** Nằm trong thư mục [`docs/diagrams/`](diagrams/) — mở bằng [app.diagrams.net](https://app.diagrams.net) hoặc VS Code Draw.io Extension để chỉnh tay và xuất ảnh PNG/SVG độ phân giải cao chèn báo cáo Word.

---

## Danh Mục 6 Sơ Đồ Thiết Kế

| # | Sơ đồ | File `.drawio` (Chỉnh tay / Chèn Word) | Mục đích chính |
| :-: | :--- | :--- | :--- |
| 1 | **System Architecture** | [`01_system_architecture.drawio`](diagrams/01_system_architecture.drawio) | Kiến trúc 3 luồng: Offline Benchmark, Closed-loop TraCI VSL & Sim-to-Real CCTV |
| 2 | **Logical ERD (Data Model)** | [`02_logical_erd.drawio`](diagrams/02_logical_erd.drawio) | Quan hệ 5 bảng CSV Data Contract + `incident_metadata.json` |
| 3 | **UML Class Diagram** | [`03_class_diagram.drawio`](diagrams/03_class_diagram.drawio) | Kiến trúc OOP đa hình (`BaseIncidentDetector`, `BaseVSLController`, `VirtualLoopAggregator`) |
| 4 | **Sequence Diagram (VSL Loop)** | [`04_sequence_closed_loop_vsl.drawio`](diagrams/04_sequence_closed_loop_vsl.drawio) | Luồng tương tác thời gian thực mỗi chu kỳ 30s qua `closed_loop_runner.py` & SUMO TraCI |
| 5 | **State Machine (Cal #8 & VSL)** | [`05_state_machine_cal8_vsl.drawio`](diagrams/05_state_machine_cal8_vsl.drawio) | Máy trạng thái California #8 (chống sóng nén tăng vọt hạ lưu) & VSL Hysteresis |
| 6 | **Use Case Diagram** | [`06_use_case_its_tmc.drawio`](diagrams/06_use_case_its_tmc.drawio) | 11 Ca sử dụng chuẩn UML 2.5 của Kỹ sư Mô phỏng/AI ITS & Điều hành viên TMC |

---

## 1. Sơ Đồ Kiến Trúc Tổng Thể (System Architecture — 3 Luồng Vận Hành)

Kiến trúc tách bạch **Offline Benchmark** (đảm bảo 5 mô hình California & ML chạy công bằng trên cùng bộ dữ liệu tĩnh, hỗ trợ phát triển song song bằng Mock Data), **Closed-loop TraCI** (điều khiển động tốc độ biến thiên VSL trực tiếp trên SUMO) và **Kiểm chứng Sim-to-Real CCTV** (trích xuất vòng dò ảo 3 làn từ video cao tốc thật để đối chứng California #8 vs. MLP và xuất khuyến nghị VSL).

```mermaid
%% System Architecture: 3-Mode Offline Benchmark + Closed-loop TraCI VSL + Sim-to-Real CCTV
flowchart LR
    cfg[("configs/highway_config.yaml\nSingle Source of Truth\n6km | 3+1 lanes | 11 E1 / 500m")]

    subgraph offline["LUỒNG 1: OFFLINE BENCHMARK (SUMO & Mock Data)"]
        direction LR
        tv1["TV 1: SUMO Simulation\nnetwork_builder.py + compile_sumo_network\nincident_generator.py (teleport=-1)"]
        mock["Mock Data Generator\nsrc/common/mock_data.py\n(Song song Day-1)"]
        tv2["TV 2: Sensor Pipeline\nparser.py + noise_injector.py\nground_truth.py"]
        csv_proc[("data/processed/\nsensor_data.csv\nground_truth.csv")]
        tv3["TV 3: California AID\nOrig / #7 / #8\nGrid Search -> cal8_params.json"]
        tv4a["TV 4A: ML Benchmark\nfeatures.py (15 causal lags)\nRF & MLP (LOSO + balance_classes)\n-> mlp_model.joblib"]
        csv_pred[("data/outputs/\npredictions_*.csv")]
    end

    subgraph closedloop["LUỒNG 2: CLOSED-LOOP TRACI (closed_loop_runner.py)"]
        direction LR
        sumo_live["SUMO Live Engine\n(Bước 1s, lấy mẫu 30s)"]
        det_if["BaseIncidentDetector\ndetect_step(t, snapshot)"]
        vsl_ctrl["TV 4B: RuleBasedVSLController\n100 -> 80 -> 60 km/h\nMax step -20 km/h | Hold 60s"]
        csv_vsl[("data/outputs/\nvsl_comparison.csv")]
    end

    subgraph sim2real["LUỒNG 3: KIỂM CHỨNG SIM-TO-REAL VIDEO CCTV"]
        direction LR
        cctv["Video CCTV (.mp4)\n2-3 clip cố định"]
        vloop["TV 2: video_virtual_loop.py\nYOLOv8 + ByteTrack (3 làn)\n-> video_sensor_data.csv"]
        s2r_eval["run_sim_to_real_eval.py\nCal #8 vs MLP + Advisory VSL"]
        csv_s2r[("outputs/sim_to_real/\npredictions_video_*.csv\nadvisory_vsl_video.csv")]
    end

    tv5["TV 5: Evaluation & TMC Dashboard\nmetrics.py (DR, FAR, MTTD, PI, ROC/PR, CI, McNemar)\ncalibration.py + drift.py + error_analysis.py\nmanifest.py + run_history.py + tv5_cli.py\nStreamlit app.py (4 Tabs + Replay + Presentation)"]

    cfg --> tv1
    cfg --> tv2
    cfg --> tv3
    cfg --> vsl_ctrl

    tv1 -->|"e1_output.xml + metadata.json"| tv2
    mock -.->|"Khớp Data Contract"| csv_proc
    tv2 --> csv_proc
    csv_proc --> tv3
    csv_proc --> tv4a
    tv3 --> csv_pred
    tv4a --> csv_pred
    csv_pred --> tv5
    csv_proc --> tv5

    sumo_live -->|"seg_01..seg_11 & L0 (30s)"| det_if
    det_if -->|"pair_alarms (state=2)"| vsl_ctrl
    vsl_ctrl -->|"traci.edge.setMaxSpeed(seg_k, v/3.6)"| sumo_live
    sumo_live -->|"No-VSL vs VSL KPI"| csv_vsl
    csv_vsl --> tv5

    cctv --> vloop
    vloop --> s2r_eval
    tv3 -.->|"cal8_params.json"| s2r_eval
    tv4a -.->|"mlp_model.joblib"| s2r_eval
    s2r_eval --> csv_s2r
    csv_s2r --> tv5

    classDef store fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef module fill:#0f172a,stroke:#10b981,color:#f8fafc
    classDef control fill:#3b0764,stroke:#c084fc,color:#f8fafc
    classDef real fill:#134e4a,stroke:#14b8a6,color:#f8fafc
    classDef ui fill:#172554,stroke:#f59e0b,color:#f8fafc

    class cfg,csv_proc,csv_pred,csv_vsl,csv_s2r store
    class tv1,mock,tv2,tv3,tv4a module
    class sumo_live,det_if,vsl_ctrl control
    class cctv,vloop,s2r_eval real
    class tv5 ui
```

---

## 2. Sơ Đồ Quan Hệ Dữ Liệu Logic (Logical ERD — Data Contract v1.0)

Dù lưu trữ dưới dạng các file CSV nhẹ cho sinh viên, 5 bảng dữ liệu + 1 bảng metadata sự cố tuân thủ chặt ràng buộc khóa ghép (**Composite Primary Key**) và khóa ngoại logic (**Foreign Key**) do `src/common/schemas.py` kiểm định tự động trong CI.

```mermaid
%% Logical ERD for CSV Data Contract v1.0 + Sim-to-Real
erDiagram
    INCIDENT_METADATA {
        string scenario_id PK "Mã kịch bản (vd: vn_bad_high_acc2)"
        string incident_id PK "Mã sự cố (vd: INC_002 hoặc rỗng)"
        string incident_type "none | breakdown_1lane | accident_2lanes"
        float position_m "Tọa độ sự cố [500, 5500) hoặc null"
        string edge_id "seg_01..seg_10 hoặc null"
        float local_pos_m "Tọa độ cục bộ trên edge hoặc null"
        string blocked_lanes "Các làn bị chặn (L1..L3)"
        int start_t "Thời điểm bắt đầu (s) hoặc -1"
        int end_t "Thời điểm giải phóng (s) hoặc -1"
        string output_prefix "Tiền tố tránh ghi đè e1_output.xml"
    }

    SENSOR_DATA {
        string scenario_id PK,FK "Mã kịch bản SUMO hoặc clip CCTV"
        int timestamp PK "Mốc 30s (30, 60, ..., 3600)"
        string station_id PK "S00..S10 (CCTV: S00, S01)"
        int position_m "Vị trí trạm (500..5500 m)"
        float flow_vph "Lưu lượng 3 làn chính (xe/h)"
        float speed_kmh "Tốc độ trung bình (km/h)"
        float occupancy_pct "Độ chiếm dụng vòng từ (%)"
        float emergency_lane_flow_vph "Lưu lượng xe lấn làn khẩn cấp"
        int is_noisy "0: sạch | 1: đã chèn nhiễu / CCTV"
    }

    GROUND_TRUTH {
        string scenario_id PK,FK "Mã kịch bản"
        int timestamp PK "Mốc 30s"
        string pair_id PK "Cặp trạm P00..P09"
        string upstream_station FK "Trạm thượng lưu S00..S09"
        string downstream_station FK "Trạm hạ lưu S01..S10"
        int is_incident "0 | 1 tại đúng cặp trạm"
        string incident_id FK "Khớp INC_xxx hoặc rỗng"
        string incident_type "none | breakdown_1lane | accident_2lanes"
        int incident_start_t "Thời điểm bắt đầu hoặc -1"
        int incident_end_t "Thời điểm kết thúc hoặc -1"
        int is_compression_wave "1 nếu có sóng nén xe tải chậm"
    }

    PREDICTIONS_MODEL {
        string scenario_id PK,FK "Mã kịch bản"
        int timestamp PK "Mốc 30s"
        string pair_id PK,FK "Cặp trạm P00..P09"
        string model_name PK "cal_orig | cal_7 | cal_8 | rf | mlp"
        int alarm_state "0: Normal | 1: Tentative | 2: Confirmed"
        int pred_incident "0 | 1 (1 khi alarm_state == 2)"
        float score "Xác suất / điểm [0.0, 1.0] vẽ ROC"
    }

    ADVISORY_VSL_VIDEO {
        string scenario_id PK,FK "Mã clip CCTV"
        int timestamp PK "Mốc 30s"
        string model_name PK,FK "cal_8 | mlp"
        int active_incident "0 | 1"
        float advisory_vsl_s00_kmh "Khuyến nghị VSL S00 (100|80|60)"
        float score "Điểm cảnh báo tối đa [0.0, 1.0]"
    }

    VSL_COMPARISON {
        string scenario_id PK "Mã kịch bản gốc"
        int vsl_enabled PK "0: Baseline No-VSL | 1: Có VSL"
        int timestamp PK "Mốc 30s"
        string station_id PK,FK "Trạm / Gantry biển báo S00..S10"
        float posted_speed_kmh "Tốc độ biển báo (100 | 80 | 60)"
        float mean_speed_kmh "Tốc độ thực tế dòng xe"
        float queue_length_m "Chiều dài hàng chờ (m)"
        float total_delay_veh_hr "Tổng độ trễ tích lũy toàn tuyến từ t=0"
        int hard_braking_count "Số pha phanh gấp (a <= -4.5 m/s2)"
    }

    INCIDENT_METADATA ||--o{ GROUND_TRUTH : "gán nhãn theo pair_id"
    SENSOR_DATA ||--o{ GROUND_TRUTH : "ghép cặp (S_k, S_k+1)"
    GROUND_TRUTH ||--o{ PREDICTIONS_MODEL : "đối chiếu tính DR/FAR/MTTD/ROC"
    PREDICTIONS_MODEL ||--o| ADVISORY_VSL_VIDEO : "xuất khuyến nghị S00 trên CCTV"
    SENSOR_DATA ||--o{ VSL_COMPARISON : "cùng hệ tọa độ trạm S00..S10"
```

---

## 3. Sơ Đồ Lớp Hướng Đối Tượng (UML Class Diagram)

Thiết kế tuân thủ nguyên lý **Dependency Inversion (SOLID)**: vòng lặp TraCI VSL của TV 4, bộ đối chứng Sim-to-Real và bộ đánh giá của TV 5 đều giao tiếp qua lớp trừu tượng `BaseIncidentDetector` & `BaseVSLController`, đồng bộ tên thuộc tính và phương thức đúng 100% với mã nguồn Python.

```mermaid
%% UML Class Diagram for ITS Highway AID, VSL & Sim-to-Real
classDiagram
    class BaseIncidentDetector {
        <<abstract>>
        +str name
        +reset()* None
        +detect_step(timestamp: int, station_snapshot: dict)* list~dict~
        +detect_batch(sensor_df: DataFrame) DataFrame
    }

    class CaliforniaOriginalDetector {
        +float t1
        +float t2
        +float t3
        -dict~str, deque~ _down_occ_hist
        -dict~str, int~ _state
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
    }

    class California7Detector {
        +float t1
        +float t2
        +float t3
        +int persistence_steps
        -dict~str, int~ _tentative_count
        -dict~str, int~ _state
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
        +save_thresholds(path) Path
        +load_thresholds(path)$ California7Detector
    }

    class California8Detector {
        +float t1
        +float t2
        +float t3
        +float t4
        +float t5
        +int persistence_steps
        +int suppression_steps
        -dict~str, int~ _suppress_timer
        -dict~str, deque~ _down_occ_hist
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
        +save_thresholds(path) Path
        +load_thresholds(path)$ California8Detector
    }

    class MLIncidentDetector {
        +str model_type
        +float threshold
        +int persistence_steps
        +bool balance_classes
        -RandomForestClassifier|Pipeline _model
        -dict~str, deque~ _station_history
        +fit(sensor_df: DataFrame, gt_df: DataFrame) MLIncidentDetector
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
        +save(path) Path
        +load(path)$ MLIncidentDetector
    }

    class BaseVSLController {
        <<abstract>>
        +reset()* None
        +compute_speed_limits(timestamp, pair_alarms, station_snapshot)* dict~str, float~
    }

    class RuleBasedVSLController {
        +float normal_speed_kmh
        +float upstream_1_speed_kmh
        +float upstream_2_speed_kmh
        +float upstream_3_speed_kmh
        +float max_step_change_kmh
        +int min_hold_steps
        -dict~str, float~ _current_speeds
        -dict~str, int~ _hold_counters
        +reset() None
        +compute_speed_limits(timestamp, pair_alarms, station_snapshot) dict~str, float~
    }

    class VirtualLoopZone {
        <<dataclass>>
        +str station_id
        +float x1
        +float y1
        +float x2
        +float y2
        +float meters_per_pixel
        +int num_lanes
        +contains(cx_norm, cy_norm) bool
        +lane_index(cx_norm, cy_norm) int|None
    }

    class VirtualLoopAggregator {
        +VirtualLoopZone upstream_zone
        +VirtualLoopZone downstream_zone
        +VirtualLoopZone|None emergency_zone
        +float fps
        +int sampling_interval_s
        +update_frame(frame_idx, detections) None
        +to_dataframe() DataFrame
    }

    class SchemaValidator {
        <<module: src.common.schemas>>
        +validate_sensor_data(df) None
        +validate_ground_truth(df) None
        +validate_predictions(df) None
        +validate_vsl_comparison(df) None
    }

    class EvaluationMetrics {
        <<module: src.tv5_eval_dashboard.metrics>>
        +compute_aid_metrics(gt_df, pred_df) dict
        +compute_roc_data(gt_df, pred_df) tuple
        +compute_pr_data(gt_df, pred_df) tuple
        +compute_aid_bootstrap_ci(gt_df, pred_df) dict
        +compute_mcnemar_test(gt_df, pred_a, pred_b) dict
        +compute_vsl_kpi_summary(vsl_df) dict
        +compute_vsl_safety_metrics(vsl_df) dict
        +compute_fundamental_diagram_stats(sensor_df) dict
    }

    class TV5AnalyticsSuite {
        <<package: src.tv5_eval_dashboard>>
        +calibration.py (ECE, MCE, Brier, threshold opt)
        +drift.py (PSI, KS-test vn/Sim-to-Real)
        +error_analysis.py (Failure Case Taxonomy)
        +manifest.py + run_history.py (SHA-256 & diff)
        +charts/ subpackage + styles.py + ui_components.py
        +scripts/tv5_cli.py + build_tv5_report_docx.py
    }

    BaseIncidentDetector <|-- CaliforniaOriginalDetector
    BaseIncidentDetector <|-- California7Detector
    BaseIncidentDetector <|-- California8Detector
    BaseIncidentDetector <|-- MLIncidentDetector
    BaseVSLController <|-- RuleBasedVSLController
    VirtualLoopAggregator *-- VirtualLoopZone : composes 2..3

    BaseIncidentDetector ..> SchemaValidator : «uses»
    VirtualLoopAggregator ..> SchemaValidator : «validates»
    RuleBasedVSLController ..> BaseIncidentDetector : consumes pair_alarms
    EvaluationMetrics ..> SchemaValidator : «validates»
```

---

## 4. Sơ Đồ Tuần Tự Vòng Lặp Closed-loop TraCI + VSL (Sequence Diagram)

Mô tả chính xác trình tự tương tác trong [`closed_loop_runner.py`](../src/tv4_ml_vsl/closed_loop_runner.py) giữa SUMO (`seg_00..seg_11`), Detector (`Cal #8` / `MLP`) và `RuleBasedVSLController` theo chu kỳ điều khiển 30 giây.

```mermaid
%% Sequence Diagram: Closed-loop TraCI Simulation & VSL Control
sequenceDiagram
    autonumber
    participant Runner as Closed-Loop Runner (closed_loop_runner.py)
    participant SUMO as SUMO Engine (seg_00..seg_11)
    participant E1 as 11 Trạm E1 / Edge (S00..S10)
    participant AID as BaseIncidentDetector (Cal #8 / MLP)
    participant VSL as RuleBasedVSLController (TV 4)
    participant Log as KPI Logger (vsl_comparison.csv)

    Runner->>SUMO: traci.start(["sumo", "-c", "highway.sumocfg"])
    Runner->>AID: reset()
    Runner->>VSL: reset()

    loop Mỗi giây mô phỏng t = 0 .. total_steps-1
        opt t == incident_start_t
            Runner->>SUMO: add() + moveTo(seg_05_1/2) + setSpeedMode(0) + setLaneChangeMode(0) + setSpeed(0)
        end
        opt t == incident_end_t
            Runner->>SUMO: if veh_id in getIDList() -> vehicle.remove(veh_id)
        end
        Runner->>SUMO: traci.simulationStep()
        SUMO-->>Runner: Cộng dồn total_delay_veh_hr & đếm phanh gấp (a <= -4.5 m/s2)

        opt Mỗi chu kỳ điều khiển 30 giây (sim_t % 30 == 0)
            Runner->>E1: Đọc seg_01..seg_11 (speed, occ, veh, halting) + làn L0
            E1-->>Runner: station_snapshot[S00..S10] & queue_lengths

            Runner->>AID: detect_step(sim_t, station_snapshot)
            AID-->>Runner: pair_alarms[P00..P09] (alarm_state=0|1|2, pred_incident, score)

            opt vsl_enabled == True
                Runner->>VSL: compute_speed_limits(sim_t, pair_alarms, station_snapshot)
                Note right of VSL: Hạ tốc bậc thang thượng lưu:<br/>S_k -> 60 | S_{k-1}, S_{k-2} -> 80 km/h<br/>Giới hạn -20 km/h/bước | Hold 60s (2 bước)
                VSL-->>Runner: speed_limits[S00..S10]
                Runner->>SUMO: traci.edge.setMaxSpeed(station_to_vsl_edge(sid), v_limit / 3.6)
            end

            Runner->>Log: validate_vsl_comparison() & ghi (vsl_enabled, sim_t, S00..S10, delay, hb)
        end
    end

    Runner->>SUMO: traci.close()
```

---

## 5. Sơ Đồ Trạng Thái Thuật Toán California #8 & VSL (State Machine Diagram)

### 5.1. Máy trạng thái Phát hiện Sự cố California #8 (Chống Sóng Nén Tăng Vọt Hạ Lưu)

```mermaid
%% State Machine: California Algorithm #8 (Per Station Pair P_k)
stateDiagram-v2
    [*] --> Normal_0 : reset()

    Normal_0 : State 0 — Normal (Bình thường)
    Suppressed : Wave Suppressed (Chặn báo giả 5 phút / 10 bước)
    Tentative_1 : State 1 — Tentative (Cảnh báo sơ bộ)
    Confirmed_2 : State 2 — Confirmed (Xác nhận sự cố -> Kích hoạt VSL)

    Normal_0 --> Suppressed : Sóng nén tăng vọt tại hạ lưu\n(OCC_down >= T5 & DOCCTD <= -T4)\n[_suppress_timer = 9]
    Suppressed --> Suppressed : _suppress_timer > 0\n[_suppress_timer -= 1, giữ alarm=0]
    Suppressed --> Normal_0 : _suppress_timer == 0\n(Hết cửa sổ 5 phút)

    Normal_0 --> Tentative_1 : Không bị chặn &\nOCCDF >= T1 & OCCRDF >= T2 & OCC_down <= T3
    Tentative_1 --> Confirmed_2 : Bước 30s kế tiếp vẫn thỏa\n(_tentative_count >= 2)
    Tentative_1 --> Normal_0 : Điều kiện tắt\n(Khử nhiễu spike đơn lẻ)

    Confirmed_2 --> Confirmed_2 : OCCRDF >= T2 &\nOCCDF >= 0.6 * T1
    Confirmed_2 --> Normal_0 : Giải phóng hiện trường\n(OCCRDF < T2 hoặc OCCDF < 0.6 * T1)
```

### 5.2. Máy trạng thái Biển Báo Tốc Độ Biến Thiên VSL (Safety Step-Limit & Hysteresis)

```mermaid
%% State Machine: VSL Posted Speed Limit per Upstream Station
stateDiagram-v2
    [*] --> V100 : reset() (100 km/h)

    V100 : 100 km/h (Bình thường)
    V80 : 80 km/h (Vùng đệm thượng lưu 1000-1500m)
    V60 : 60 km/h (Sát nút cổ chai 500m)

    V100 --> V80 : Target <= 80 [-20 km/h/bước, hold=0]
    V80 --> V60 : Target == 60 [-20 km/h/bước, hold=0]
    V60 --> V60 : Target == 60 hoặc (Target > 60 & _hold_counters < 2)
    V60 --> V80 : Target > 60 & _hold_counters >= 2\n[Tăng dần +20 km/h]
    V80 --> V80 : Target == 80 hoặc (Target == 100 & _hold_counters < 2)
    V80 --> V100 : Target == 100 & _hold_counters >= 2\n[Khôi phục 100 km/h]
```

---

## 6. Sơ Đồ Ca Sử Dụng & Đặc Tả Chức Năng (Use Case — Hệ Thống ITS & TMC)

> **Lưu ý chuẩn UML 2.5:** Sơ đồ Use Case trực quan (Actor, System Boundary, Oval và quan hệ `«include»` / `«extend»` đúng ngữ nghĩa UML) được vẽ chuẩn mực trong [`docs/diagrams/06_use_case_its_tmc.drawio`](diagrams/06_use_case_its_tmc.drawio). Quan hệ `«include»` chỉ dùng cho hành vi bắt buộc nằm trong ca sử dụng khác (ví dụ `UC-06` điều khiển Closed-loop luôn thực thi `UC-02` chạy mô phỏng SUMO qua TraCI), không lạm dụng nối tuần tự bước xử lý dữ liệu.

| Mã UC | Tên Ca sử dụng (Use Case) | Tác nhân (Actor) | Quan hệ UML | Module thực thi |
| :---: | :--- | :--- | :--- | :--- |
| **UC-01** | Cấu hình mạng cao tốc 6 km & hành vi VN | Kỹ sư Mô phỏng & AI ITS | — | `TV 1 (network_builder.py)` |
| **UC-02** | Mô phỏng kịch bản sự cố & baseline trên SUMO qua TraCI | Kỹ sư Mô phỏng & AI ITS | — | `TV 1 (incident_generator.py)` |
| **UC-03** | Parse E1 XML, chèn nhiễu & gán nhãn Ground-Truth | Kỹ sư Mô phỏng & AI ITS | — | `TV 2 (parser/noise/gt)` |
| **UC-04** | Tối ưu ngưỡng California (#7, #8) bằng Grid Search | Kỹ sư Mô phỏng & AI ITS | — | `TV 3 (algorithms/grid_search)` |
| **UC-05** | Huấn luyện & đánh giá LOSO Học máy (RF / MLP) | Kỹ sư Mô phỏng & AI ITS | — | `TV 4 (features/ml_models)` |
| **UC-06** | Điều khiển Closed-loop VSL (`100→80→60`) trên SUMO | Kỹ sư Mô phỏng & AI ITS | `«include»` UC-02 | `TV 4 (closed_loop_runner / vsl_controller)` |
| **UC-07** | Giám sát bản đồ 5 km & biển báo VSL (Replay) | Điều hành viên TMC / Hội đồng | — | `TV 5 (app.py — Tab 1)` |
| **UC-08** | Đối chứng KPI AID (`DR, FAR, MTTD, PI, ROC`) | Điều hành viên TMC / Hội đồng | — | `TV 5 (metrics.py — Tab 2)` |
| **UC-09** | Đánh giá hiệu quả VSL (`Delay, Queue, Phanh gấp`) | Điều hành viên TMC / Hội đồng | — | `TV 5 (metrics.py — Tab 3)` |
| **UC-10** | Trích xuất Virtual Loop 3 làn từ Video CCTV | Kỹ sư Mô phỏng & AI ITS | — | `TV 2 (video_virtual_loop.py)` |
| **UC-11** | Kiểm chứng Sim-to-Real CCTV & Advisory VSL | Điều hành viên TMC / Hội đồng | — | `TV 5 (app.py — Tab 4)` |
| **UC-11a** | Phát lại clip CCTV (`.mp4`) đối chiếu trực quan | Điều hành viên TMC / Hội đồng | `«extend»` UC-11 | `TV 5 (app.py — Tab 4)` |
