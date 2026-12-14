# Tài Liệu Thiết Kế Kiến Trúc & Logic Hệ Thống (System Architecture & Design)

> **Đề tài:** Phát hiện sự cố (so sánh California cải tiến và MLP) và điều tiết tốc độ VSL trên cao tốc: Từ mô phỏng SUMO đến kiểm chứng video thực tế  
> **Nhóm thực hiện:** Nhóm **Thanh Tùng** — **Tech Lead:** Phan Thanh Tùng  
> **Bộ file chỉnh sửa trực tiếp (`.drawio`):** Nằm trong thư mục [`docs/diagrams/`](diagrams/) — mở bằng [app.diagrams.net](https://app.diagrams.net) hoặc VS Code Draw.io Extension để chỉnh tay và xuất ảnh PNG/SVG độ phân giải cao chèn báo cáo Word.

---

## Danh Mục 6 Sơ Đồ Thiết Kế

| # | Sơ đồ | File `.drawio` (Chỉnh tay / Chèn Word) | Mục đích chính |
| :-: | :--- | :--- | :--- |
| 1 | **System Architecture** | [`01_system_architecture.drawio`](diagrams/01_system_architecture.drawio) | Kiến trúc 2 chế độ: Offline Benchmark (TV 1–5) & Closed-loop TraCI VSL |
| 2 | **Logical ERD (Data Model)** | [`02_logical_erd.drawio`](diagrams/02_logical_erd.drawio) | Quan hệ 4 bảng CSV Data Contract + `incident_metadata.json` |
| 3 | **UML Class Diagram** | [`03_class_diagram.drawio`](diagrams/03_class_diagram.drawio) | Kiến trúc OOP đa hình (`BaseIncidentDetector`, `BaseVSLController`) |
| 4 | **Sequence Diagram (VSL Loop)** | [`04_sequence_closed_loop_vsl.drawio`](diagrams/04_sequence_closed_loop_vsl.drawio) | Luồng tương tác thời gian thực mỗi chu kỳ 30s qua SUMO TraCI |
| 5 | **State Machine (Cal #8 & VSL)** | [`05_state_machine_cal8_vsl.drawio`](diagrams/05_state_machine_cal8_vsl.drawio) | Máy trạng thái California #8 (chống sóng nén 5 phút) & VSL Hysteresis |
| 6 | **Use Case Diagram** | [`06_use_case_its_tmc.drawio`](diagrams/06_use_case_its_tmc.drawio) | Ca sử dụng của Kỹ sư Mô phỏng ITS & Điều hành viên Trung tâm TMC |

---

## 1. Sơ Đồ Kiến Trúc Tổng Thể (System Architecture — 2 Chế Độ)

Kiến trúc tách bạch **Offline Benchmark** (đảm bảo 5 mô hình California & ML chạy công bằng trên cùng bộ dữ liệu tĩnh, đồng thời cho phép 5 thành viên phát triển song song bằng Mock Data) và **Closed-loop TraCI** (điều khiển động tốc độ biến thiên VSL trực tiếp trên SUMO).

```mermaid
%% System Architecture: Dual-mode Offline Benchmark + Closed-loop TraCI VSL
flowchart LR
    cfg[("configs/highway_config.yaml\nSingle Source of Truth\n6km | 3+1 lanes | 11 E1 / 500m")]

    subgraph offline["LUỒNG 1: OFFLINE BENCHMARK (Đánh giá công bằng 5 mô hình AID)"]
        direction LR
        tv1["TV 1: SUMO Simulation\nnetwork_builder.py\nincident_generator.py\n12 kịch bản VN"]
        mock["Mock Data Generator\nsrc/common/mock_data.py\n(Song song Day-1)"]
        tv2["TV 2: Sensor Pipeline\nparser.py + noise_injector.py\nground_truth.py"]
        csv_proc[("data/processed/\nsensor_data.csv\nground_truth.csv")]
        tv3["TV 3: California AID\nOrig / #7 / #8\nGrid Search (T1,T2,T3)"]
        tv4a["TV 4A: ML Benchmark\nfeatures.py (causal lags)\nRF & MLP (GroupKFold)"]
        csv_pred[("data/outputs/\npredictions_*.csv")]
    end

    subgraph closedloop["LUỒNG 2: CLOSED-LOOP TRACI (Đo hiệu quả điều tiết VSL)"]
        direction LR
        sumo_live["SUMO Live Engine\n(Bước 1s, lấy mẫu 30s)"]
        det_if["BaseIncidentDetector\ndetect_step(t, snapshot)"]
        vsl_ctrl["TV 4B: RuleBasedVSLController\n100 -> 80 -> 60 km/h\nMax step -20 km/h | Hold 60s"]
        csv_vsl[("data/outputs/\nvsl_comparison.csv")]
    end

    tv5["TV 5: Evaluation & TMC Dashboard\nmetrics.py (DR, FAR, MTTD, PI, ROC)\nStreamlit app.py (3 Tabs + Replay)"]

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

    sumo_live -->|"E1 occ/speed (30s)"| det_if
    det_if -->|"pair_alarms (state=2)"| vsl_ctrl
    vsl_ctrl -->|"TraCI lane.setMaxSpeed()"| sumo_live
    sumo_live -->|"No-VSL vs VSL KPI"| csv_vsl
    csv_vsl --> tv5

    classDef store fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef module fill:#0f172a,stroke:#10b981,color:#f8fafc
    classDef control fill:#3b0764,stroke:#c084fc,color:#f8fafc
    classDef ui fill:#172554,stroke:#f59e0b,color:#f8fafc

    class cfg,csv_proc,csv_pred,csv_vsl store
    class tv1,mock,tv2,tv3,tv4a module
    class sumo_live,det_if,vsl_ctrl control
    class tv5 ui
```

---

## 2. Sơ Đồ Quan Hệ Dữ Liệu Logic (Logical ERD — Data Contract v1.0)

Dù lưu trữ dưới dạng các file CSV nhẹ cho sinh viên, 4 bảng dữ liệu + 1 bảng metadata sự cố tuân thủ chặt ràng buộc khóa ghép (**Composite Primary Key**) và khóa ngoại logic (**Foreign Key**) do `src/common/schemas.py` kiểm định tự động trong CI.

```mermaid
%% Logical ERD for CSV Data Contract v1.0
erDiagram
    INCIDENT_METADATA {
        string scenario_id PK "Mã kịch bản (vd: vn_bad_high_acc2)"
        string incident_id PK "Mã sự cố (vd: INC_002)"
        string incident_type "breakdown_1lane | accident_2lanes"
        float position_m "Tọa độ sự cố [500, 5500)"
        string blocked_lanes "Các làn bị chặn (L1 hoặc L1,L2)"
        int start_t "Thời điểm bắt đầu (s)"
        int end_t "Thời điểm giải phóng (s)"
    }

    SENSOR_DATA {
        string scenario_id PK,FK "Mã kịch bản"
        int timestamp PK "Mốc 30s (30, 60, ..., 3600)"
        string station_id PK "Trạm cảm biến S00..S10"
        int position_m "Vị trí trạm (500..5500 m)"
        float flow_vph "Lưu lượng 3 làn chính (xe/h)"
        float speed_kmh "Tốc độ trung bình (km/h)"
        float occupancy_pct "Độ chiếm dụng vòng từ (%)"
        float emergency_lane_flow_vph "Lưu lượng xe lấn làn khẩn cấp"
        int is_noisy "0: sạch | 1: đã chèn nhiễu"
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

    PREDICTIONS {
        string scenario_id PK,FK "Mã kịch bản"
        int timestamp PK "Mốc 30s"
        string pair_id PK,FK "Cặp trạm P00..P09"
        string model_name PK "cal_orig | cal_7 | cal_8 | rf | mlp"
        int alarm_state "0: Normal | 1: Tentative | 2: Confirmed"
        int pred_incident "0 | 1 (1 khi alarm_state == 2)"
        float score "Xác suất / điểm [0.0, 1.0] vẽ ROC"
    }

    VSL_COMPARISON {
        string scenario_id PK "Mã kịch bản gốc"
        int vsl_enabled PK "0: Baseline No-VSL | 1: Có VSL"
        int timestamp PK "Mốc 30s"
        string station_id PK,FK "Trạm / Gantry biển báo S00..S10"
        float posted_speed_kmh "Tốc độ biển báo (100 | 80 | 60)"
        float mean_speed_kmh "Tốc độ thực tế dòng xe"
        float queue_length_m "Chiều dài hàng chờ (m)"
        float total_delay_veh_hr "Tổng tổn thất tích lũy (xe.giờ)"
        int hard_braking_count "Số pha phanh gấp (a <= -4.5 m/s2)"
    }

    INCIDENT_METADATA ||--o{ GROUND_TRUTH : "gán nhãn theo pair_id"
    SENSOR_DATA ||--o{ GROUND_TRUTH : "ghép cặp (S_k, S_k+1)"
    GROUND_TRUTH ||--o{ PREDICTIONS : "đối chiếu tính DR/FAR/MTTD/ROC"
    SENSOR_DATA ||--o{ VSL_COMPARISON : "cùng hệ tọa độ trạm S00..S10"
```

---

## 3. Sơ Đồ Lớp Hướng Đối Tượng (UML Class Diagram)

Thiết kế tuân thủ nguyên lý **Dependency Inversion (SOLID)**: vòng lặp TraCI VSL của TV 4 và bộ đánh giá của TV 5 chỉ phụ thuộc vào lớp trừu tượng `BaseIncidentDetector` & `BaseVSLController`, giúp thay nóng giữa `California8Detector` và `MLIncidentDetector` chỉ bằng 1 dòng code.

```mermaid
%% UML Class Diagram for ITS Highway AID & VSL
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
    }

    class California8Detector {
        +float t1
        +float t2
        +float t3
        +float t4
        +float t5
        +int suppression_steps
        -dict~str, int~ _suppress_timer
        -dict~str, deque~ _down_occ_hist
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
    }

    class MLIncidentDetector {
        +float threshold
        +int persistence_steps
        +Pipeline pipeline
        -bool _is_fitted
        -deque _snap_history
        +fit(sensor_df: DataFrame, gt_df: DataFrame) MLIncidentDetector
        +reset() None
        +detect_step(timestamp, station_snapshot) list~dict~
    }

    class BaseVSLController {
        <<abstract>>
        +reset()* None
        +compute_speed_limits(timestamp, pair_alarms, station_snapshot)* dict~str, float~
    }

    class RuleBasedVSLController {
        +float normal_speed
        +float up1_speed
        +float up2_speed
        +float up3_speed
        +float max_step_change
        +int min_hold_steps
        -dict~str, float~ _current_limits
        -dict~str, int~ _hold_counters
        +reset() None
        +compute_speed_limits(timestamp, pair_alarms, station_snapshot) dict~str, float~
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
        +compute_vsl_kpi_summary(vsl_df) dict
    }

    BaseIncidentDetector <|-- CaliforniaOriginalDetector
    BaseIncidentDetector <|-- California7Detector
    BaseIncidentDetector <|-- California8Detector
    BaseIncidentDetector <|-- MLIncidentDetector
    BaseVSLController <|-- RuleBasedVSLController

    BaseIncidentDetector ..> SchemaValidator : validates I/O
    RuleBasedVSLController ..> BaseIncidentDetector : consumes pair_alarms
    EvaluationMetrics ..> SchemaValidator : validates inputs
```

---

## 4. Sơ Đồ Tuần Tự Vòng Lặp Closed-loop TraCI + VSL (Sequence Diagram)

Mô tả chính xác trình tự tương tác giữa TV 1 (SUMO) và TV 4 (Detector + VSL Controller) trong suốt 3600 giây mô phỏng, với chu kỳ điều khiển 30 giây.

```mermaid
%% Sequence Diagram: Closed-loop TraCI Simulation & VSL Control
sequenceDiagram
    autonumber
    participant Runner as TraCI Runner (TV 1 / TV 4)
    participant SUMO as SUMO Engine (6km Highway)
    participant E1 as 11 E1 Loop Stations (S00..S10)
    participant AID as BaseIncidentDetector (Cal #8 / RF)
    participant VSL as RuleBasedVSLController (TV 4)
    participant Log as KPI Logger (vsl_comparison.csv)

    Runner->>SUMO: traci.start(highway_vn_bad.sumocfg, seed=42)
    Runner->>AID: reset()
    Runner->>VSL: reset()

    loop Mỗi giây mô phỏng t = 1..3600
        Runner->>SUMO: traci.simulationStep()
        opt t == incident_start_t (vd: 1200s)
            Runner->>SUMO: Chèn xe dừng sự cố trên main_hwy_1, main_hwy_2
        end
        Runner->>SUMO: Ghi nhận phanh gấp (decel <= -4.5 m/s2) & hàng chờ

        opt Mỗi chu kỳ lấy mẫu 30 giây (t % 30 == 0)
            Runner->>E1: Đọc flow, speed, occupancy (L1..L3) & emg_flow (L0)
            E1-->>Runner: station_snapshot[S00..S10]

            Runner->>AID: detect_step(t, station_snapshot)
            AID-->>Runner: pair_alarms[P00..P09] (alarm_state, pred_incident, score)

            alt Có cặp P_k xác nhận sự cố (pred_incident == 1)
                Runner->>VSL: compute_speed_limits(t, pair_alarms, station_snapshot)
                Note right of VSL: Hạ tốc bậc thang thượng lưu:<br/>S_k -> 60 | S_{k-1}, S_{k-2} -> 80 km/h<br/>Giới hạn an toàn: giảm tối đa 20 km/h/bước
                VSL-->>Runner: speed_limits[S00..S10]
                Runner->>SUMO: traci.lane.setMaxSpeed(segment_k, v_limit / 3.6)
            else Không có sự cố hoạt động
                Runner->>VSL: compute_speed_limits(t, pair_alarms, station_snapshot)
                Note right of VSL: Đếm ngược hysteresis (min_hold_steps=2)<br/>rồi nâng dần +20 km/h về 100 km/h
                VSL-->>Runner: speed_limits[S00..S10]
                Runner->>SUMO: Khôi phục maxSpeed dần về 100 km/h
            end

            Runner->>Log: Ghi bản ghi (vsl_enabled, t, station_id, posted_speed, delay, hard_brakes)
        end
    end

    Runner->>SUMO: traci.close()
```

---

## 5. Sơ Đồ Trạng Thái Thuật Toán California #8 & VSL (State Machine Diagram)

### 5.1. Máy trạng thái Phát hiện Sự cố California #8 (Chống Sóng Nén Xe Tải Chậm)

```mermaid
%% State Machine: California Algorithm #8 (Per Station Pair P_k)
stateDiagram-v2
    [*] --> Normal_0 : reset()

    Normal_0 : State 0 — Normal (Bình thường)
    Suppressed : Wave Suppressed (Chặn báo giả 5 phút / 10 bước)
    Tentative_1 : State 1 — Tentative (Cảnh báo sơ bộ)
    Confirmed_2 : State 2 — Confirmed (Xác nhận sự cố -> Kích hoạt VSL)

    Normal_0 --> Suppressed : Sóng nén tại trạm hạ lưu\n(OCC_down >= T5 & |DOCCTD| >= T4)\n[timer = 10 bước]
    Suppressed --> Suppressed : timer > 0\n[timer -= 1, giữ alarm=0]
    Suppressed --> Normal_0 : timer == 0\n(Hết cửa sổ 5 phút)

    Normal_0 --> Tentative_1 : Không bị chặn &\nOCCDF >= T1 & OCCRDF >= T2 & OCC_down <= T3
    Tentative_1 --> Confirmed_2 : Bước 30s kế tiếp vẫn thỏa\n(Persistence Passed)
    Tentative_1 --> Normal_0 : Điều kiện tắt\n(Khử nhiễu spike đơn lẻ)

    Confirmed_2 --> Confirmed_2 : OCCRDF >= T2 &\nOCCDF >= 0.6 * T1
    Confirmed_2 --> Normal_0 : Sự cố đã giải phóng\n(OCCRDF < T2)
```

### 5.2. Máy trạng thái Biển Báo Tốc Độ Biến Thiên VSL (Safety Step-Limit & Hysteresis)

```mermaid
%% State Machine: VSL Posted Speed Limit per Upstream Station
stateDiagram-v2
    [*] --> V100 : Khởi tạo (100 km/h)

    V100 : 100 km/h (Bình thường)
    V80 : 80 km/h (Vùng đệm thượng lưu 1000-1500m)
    V60 : 60 km/h (Sát nút cổ chai 500m)

    V100 --> V80 : Phát hiện sự cố (Target <= 80)\n[Giảm tối đa -20 km/h/bước, hold=2]
    V80 --> V60 : Bước kế tiếp & Target == 60\n[Giảm tiếp -20 km/h, hold=2]
    V60 --> V60 : Sự cố còn hoặc hold_timer > 0
    V60 --> V80 : Hết sự cố & hold_timer == 0\n[Tăng dần +20 km/h]
    V80 --> V80 : Sự cố còn hoặc hold_timer > 0
    V80 --> V100 : Hết sự cố & hold_timer == 0\n[Khôi phục 100 km/h]
```

---

## 6. Sơ Đồ Ca Sử Dụng & Đặc Tả Chức Năng (Use Case — Hệ Thống ITS & TMC)

> **Lưu ý chuẩn UML:** Sơ đồ Use Case trực quan (hình người Actor, khung System Boundary, hình Oval và quan hệ `<<include>>` / `<<extend>>`) được vẽ chuẩn mực trong file editable [`docs/diagrams/06_use_case_its_tmc.drawio`](diagrams/06_use_case_its_tmc.drawio) để xuất chèn thẳng vào báo cáo. Dưới đây là bảng đặc tả đi kèm:

| Mã UC | Tên Ca sử dụng (Use Case) | Tác nhân (Actor) | Quan hệ UML | Module thực thi |
| :---: | :--- | :--- | :--- | :--- |
| **UC-01** | Cấu hình mạng cao tốc 5 km & hành vi VN | Kỹ sư Mô phỏng ITS | — | `TV 1 (network_builder.py)` |
| **UC-02** | Sinh kịch bản sự cố qua TraCI (1 làn / 2 làn) | Kỹ sư Mô phỏng ITS | `<<include>>` UC-01 | `TV 1 (incident_generator.py)` |
| **UC-03** | Trích xuất dữ liệu E1, chèn nhiễu & gán nhãn GT | Kỹ sư Mô phỏng ITS | `<<include>>` UC-02 | `TV 2 (parser/noise/gt)` |
| **UC-04** | Tối ưu ngưỡng California (#7, #8) bằng Grid Search | Kỹ sư Mô phỏng ITS | `<<include>>` UC-03 | `TV 3 (algorithms/grid_search)` |
| **UC-05** | Huấn luyện & đối chứng Học máy (RF / MLP) | Kỹ sư Mô phỏng ITS | `<<include>>` UC-03 | `TV 4 (features/ml_models)` |
| **UC-06** | Chạy điều khiển Closed-loop VSL (`100→80→60`) | Kỹ sư Mô phỏng ITS | `<<extend>>` UC-04 / UC-05 | `TV 4 (vsl_controller.py)` |
| **UC-07** | Giám sát bản đồ 5 km & biển báo VSL (Replay) | Điều hành viên TMC | — | `TV 5 (app.py — Tab 1)` |
| **UC-08** | Đối chứng KPI AID (`DR, FAR, MTTD, PI, ROC`) | Điều hành viên TMC | `<<include>>` UC-07 | `TV 5 (metrics.py — Tab 2)` |
| **UC-09** | Đánh giá hiệu quả VSL (Delay, Queue, Phanh gấp) | Điều hành viên TMC | `<<include>>` UC-07 | `TV 5 (metrics.py — Tab 3)` |
