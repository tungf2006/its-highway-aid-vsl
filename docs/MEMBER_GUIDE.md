# Sổ Tay Thực Hành Từng Thành Viên (Member Playbook: TV 1 → TV 5)

> **Dự án:** Phát hiện sự cố (so sánh California cải tiến và MLP) và điều tiết tốc độ VSL trên cao tốc: Từ mô phỏng SUMO đến kiểm chứng video thực tế  
> **Nhóm trưởng / Tech Lead:** Phan Thanh Tùng (`066206004656`) — **Phụ trách TV 5**  
> **Mục đích tài liệu:** Cầm tay chỉ việc từ lúc cài máy đến khi xuất dữ liệu thật, mở Pull Request (PR) sạch lỗi và ghép hoàn chỉnh lên TMC Dashboard 4 tab. Xem kèm bảng phân công tổng thể & quy ước Drive tại [`docs/ITS_Team_Task_Assignment_and_Conventions.xlsx`](ITS_Team_Task_Assignment_and_Conventions.xlsx).

---

## Phần 0 — Thiết Lập Ngày Đầu (Bắt Buộc Cho Cả 5 Thành Viên)

### 1. Clone repo, cài môi trường ảo và kiểm tra xanh 100%
Mở PowerShell tại thư mục làm việc của bạn và chạy đúng 5 lệnh sau:

```powershell
git clone https://github.com/tungf2006/its-highway-aid-vsl.git
cd its-highway-aid-vsl

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Chạy kiểm thử ngay để chắc chắn máy bạn chạy thông mạch toàn bộ suite (**71+ passing tests**):

```powershell
pytest -v
python scripts/run_pipeline_demo.py
streamlit run src/tv5_eval_dashboard/app.py
```

### 2. Quy trình Git hằng ngày (Chống xung đột tuyệt đối)
Mỗi thành viên chỉ làm việc trên **đúng nhánh `feat/tvX-*`** và **đúng thư mục `src/tvX_*/`** của mình:

```powershell
# 1. Luôn kéo bản mới nhất từ dev về nhánh của mình trước khi code
git checkout dev
git pull origin dev
git checkout feat/tvX-<ten-nhanh-cua-ban>
git merge dev

# 2. Sau khi code & viết test xong: BẮT BUỘC chạy pytest xanh trước khi commit
pytest -v
git status   # Kiểm tra KHÔNG dính file .mp4, .pt, XML nặng hay .venv/

# 3. Commit theo chuẩn Conventional Commits & push lên nhánh của mình
git add src/tvX_*/ tests/test_tvX_*.py
git commit -m "feat(tvX): mo ta ngan gon cong viec da lam"
git push -u origin feat/tvX-<ten-nhanh-cua-ban>
```

Sau đó lên GitHub mở **Pull Request (PR)** từ `feat/tvX-*` → `dev` và gắn Reviewer là **Leader Phan Thanh Tùng**.
- **Cấm tuyệt đối:** `git push` thẳng vào `main` hoặc `dev`, sửa ngang `src/common/` hoặc `configs/highway_config.yaml` khi chưa báo Leader, hoặc commit video `.mp4`, model YOLO `.pt`, XML nặng hàng trăm MB.

---

## Phần 1 — Hướng Dẫn Chi Tiết TV 1: SUMO & Incident Generator (`feat/tv1-sumo-sim`)

- **Phụ trách:** Lê Như Hoàng (`066206005759` · `@HoangLN714`) — **Thư mục sở hữu:** `src/tv1_simulation/` và `tests/test_tv1_simulation.py`
- **Nhiệm vụ cốt lõi:** Dựng mạng cao tốc 6 km (`500 m` warm-up + `5000 m` chính + `500 m` exit, 3 làn chính + 1 làn khẩn cấp), hiệu chỉnh hành vi lái xe Việt Nam và sinh tối thiểu **12 kịch bản sự cố + kịch bản baseline sóng nén**.

### Bước 1: Cài Eclipse SUMO
1. Tải và cài **Eclipse SUMO** bản mới nhất cho Windows tại [eclipse.dev/sumo](https://eclipse.dev/sumo/), tích chọn **Add SUMO to PATH** khi cài.
2. Mở PowerShell mới và kiểm tra:
   ```powershell
   sumo --version
   netconvert --version
   ```

### Bước 2: Quy trình dựng mạng & chạy kịch bản bằng code có sẵn
Khung sườn đã cài sẵn `time-to-teleport = -1` (để xe tai nạn không tự biến mất sau 5 phút) và hỗ trợ `output_prefix` (để các kịch bản không ghi đè file `e1_output.xml`):

```python
from pathlib import Path
from src.tv1_simulation import (
    IncidentEvent,
    build_sumo_xml_files,
    compile_sumo_network,
    run_sumo_incident_scenario,
)

out_dir = Path("data/raw/vn_bad_high_acc2")
paths = build_sumo_xml_files(
    output_dir=out_dir,
    behavior="vn_bad",        # "vn_standard" hoặc "vn_bad"
    demand_level="high",      # "low" (1800) | "medium" (3600) | "high" (5200)
)
# Biên dịch highway.nod.xml + highway.edg.xml -> highway.net.xml
compile_sumo_network(paths["nodes"], paths["edges"])

# 1) Chạy kịch bản có sự cố (tọa độ trong [500, 5500))
event = IncidentEvent(
    scenario_id="vn_bad_high_acc2",
    incident_id="INC_001",
    incident_type="accident_2lanes",  # hoặc "breakdown_1lane"
    position_m=2750.0,
    blocked_lanes=(1, 2),             # 1 làn: (1,) | 2 làn: (1, 2)
    start_t=900,
    end_t=1800,
)
run_sumo_incident_scenario(
    sumocfg_path=paths["sumocfg"],
    event=event,
    use_gui=False,                    # Đổi True khi kiểm tra trực quan trên sumo-gui
    output_prefix="vn_bad_high_acc2_",
)

# 2) Chạy kịch bản baseline KHÔNG sự cố (để TV 3 & TV 4 đo FAR khi có sóng nén xe tải)
run_sumo_incident_scenario(
    sumocfg_path=paths["sumocfg"],
    event=None,
    scenario_id="vn_bad_high_none",
    output_prefix="vn_bad_high_none_",
)
```

### Bước 3: Ma trận kịch bản cần sinh & tinh chỉnh hành vi VN
1. **Ma trận tối thiểu 12 kịch bản sự cố + 2 baseline:**
   - `2 hành vi` (`vn_standard`, `vn_bad`) × `3 mức lưu lượng` (`low`, `medium`, `high`) × `2 loại sự cố` (`breakdown_1lane`, `accident_2lanes`) = **12 kịch bản**.
   - Kèm **2–3 kịch bản `event=None`** (`vn_bad_medium_none`, `vn_bad_high_none`) để tạo sóng nén tự nhiên do xe tải chậm bám làn trái (`truck_left_lane_ratio = 0.12`).
2. **Điểm cần nâng cấp thêm trong `src/tv1_simulation/`:**
   - Kiểm tra trực quan trên `sumo-gui`: tinh chỉnh tham số xe `vn_violator` để xe chỉ lách vào làn khẩn cấp (`lane_0`) khi tốc độ dòng chính giảm sâu (ùn tắc), tránh lấn làn khẩn cấp ngay cả khi đường trống.
   - Viết script batch runner `src/tv1_simulation/batch_runner.py` (kèm unit test trong `tests/test_tv1_simulation.py`) để chạy hàng loạt 14 kịch bản và lưu gọn vào `data/raw/`.
3. **Bàn giao cho TV 2:** Thư mục chứa các cặp `*_e1_output.xml` và `*_incident_metadata.json` (upload lên Google Drive chung thư mục `01_SUMO_Raw_XML/`, không push file XML nặng lên Git).
4. **Phối hợp TV 4 (Sprint 4):** Chốt tên edge `seg_00..seg_11` và kiểm tra tương thích `traci.edge.setMaxSpeed()` để TV 4 chạy Closed-loop VSL trên mạng SUMO thật.

---

## Phần 2 — Hướng Dẫn Chi Tiết TV 2: Sensor Pipeline & Virtual Loop CCTV (`feat/tv2-sensor-pipeline`)

- **Phụ trách:** Trần Quốc Phong (`075206006144` · `@tranquocphong113`) — **Thư mục sở hữu:** `src/tv2_sensor_pipeline/` và `tests/test_tv2_sensor_pipeline.py` (và mở rộng `tests/test_sim_to_real.py`)
- **Nhiệm vụ cốt lõi:** (A) Chuyển toàn bộ dữ liệu SUMO E1 XML thành `sensor_data.csv` & `ground_truth.csv` sạch lỗi (kèm 3 mức nhiễu); (B) Trích xuất dữ liệu vòng dò ảo từ **2–3 clip CCTV cao tốc thật** cho luồng Sim-to-Real.

### Luồng A — Xử lý dữ liệu SUMO E1 XML → CSV chuẩn Data Contract
1. Đọc từng file E1 XML của TV 1 bằng `parse_e1_xml(xml_path, scenario_id)`. Hàm đã tự động bỏ qua tick khởi động `end="0"` và tick lẻ cuối file (vd `end="3601.00"`).
2. Thử nghiệm chèn 3 mức nhiễu (`low`, `medium`, `high`) bằng `inject_sensor_noise(df, level="medium", seed=42)`.
   - **Đất diễn nghiên cứu:** Hãy triển khai thêm bộ lọc làm mượt (ví dụ Median Filter / Exponential Moving Average) trong `src/tv2_sensor_pipeline/` để so sánh hiệu quả chống nhiễu spike của cảm biến vòng từ ở mức `high` cho báo cáo!
3. Sinh `ground_truth.csv` từ `incident_metadata.json` bằng `build_ground_truth(sensor_df, incident_events, wave_events=...)`:
   - Đọc `is_compression_wave`: đánh dấu `wave_events` ở các khoảng thời gian sóng nén (khi `occ_up` và `occ_down` tăng đột biến do xe tải chậm trong `vn_bad` mà không có sự cố) để TV 3 & TV 5 tính chính xác chỉ số `wave_false_alarms`.
4. Chạy `validate_sensor_data(sensor_df)` và `validate_ground_truth(gt_df)` trước khi xuất ra `data/processed/sensor_data.csv` và `data/processed/ground_truth.csv`.

### Luồng B — Sim-to-Real: Trích xuất Virtual Loop 3 làn từ Video CCTV
1. Cài thư viện xử lý video (chỉ máy TV 2 / người chạy video cần cài):
   ```powershell
   pip install -r requirements-video.txt
   ```
2. Chuẩn bị **2–3 clip CCTV cao tốc cố định** (`.mp4`, thời lượng 3–5 phút/clip, có ít nhất 1 clip thông thoáng/ùn ứ nhẹ và 1 clip có sự cố/xe dừng rõ rệt). **TV 3 phối hợp tìm clip & lập bảng mốc giây sự cố thật để san tải cho TV 2; clip lưu tại Google Drive `02_CCTV_Clips/` và máy cục bộ `data/raw/` (đã được `.gitignore` chặn, tuyệt đối không commit lên Git).**
3. Mở 1 frame đầu của từng clip để đo tọa độ chuẩn hóa `[0.0, 1.0]` cho 3 vùng ROI:
   - `upstream_zone` (`S00`, vùng gần camera, `num_lanes=3`, `meters_per_pixel ≈ 0.05–0.07`).
   - `downstream_zone` (`S01`, vùng xa camera, `num_lanes=3`, `meters_per_pixel ≈ 0.12–0.18`).
   - `emergency_zone` (làn khẩn cấp bên phải nếu clip có làn khẩn cấp).
4. Gọi hàm trích xuất:
   ```python
   from src.tv2_sensor_pipeline.video_virtual_loop import (
       VirtualLoopZone,
       extract_virtual_loop_csv_from_video,
   )

   up_zone = VirtualLoopZone(station_id="S00", x1=0.15, y1=0.62, x2=0.80, y2=0.82, meters_per_pixel=0.06, num_lanes=3)
   down_zone = VirtualLoopZone(station_id="S01", x1=0.25, y1=0.30, x2=0.75, y2=0.46, meters_per_pixel=0.14, num_lanes=3)
   emg_zone = VirtualLoopZone(station_id="S00", x1=0.82, y1=0.62, x2=0.96, y2=0.82, meters_per_pixel=0.06, num_lanes=1)

   df_clip = extract_virtual_loop_csv_from_video(
       video_path="data/raw/cctv_clip_01.mp4",
       scenario_id="cctv_clip_01",
       upstream_zone=up_zone,
       downstream_zone=down_zone,
       emergency_zone=emg_zone,
       frame_stride=2,
   )
   ```
5. Gộp 2–3 clip thành 1 file `data/processed/video_sensor_data.csv`, kiểm tra bằng `validate_sensor_data()` và upload lên Drive `03_Processed_CSV/` bàn giao cho TV 3, TV 4, TV 5.

---

## Phần 3 — Hướng Dẫn Chi Tiết TV 3: California AID & Tối Ưu Ngưỡng (`feat/tv3-california-aid`)

- **Phụ trách:** Dương Nguyễn Trung Kiên (`079206002256` · `@trungkien09072006`) — **Thư mục sở hữu:** `src/tv3_california/` và `tests/test_tv3_california.py`
- **Nhiệm vụ cốt lõi:** Đánh giá công bằng **California Gốc (`cal_orig`)**, **California #7 (`cal_7`)** và **California #8 (`cal_8`)** trên dữ liệu SUMO thật của TV 2; chạy Grid Search tối ưu ngưỡng (tránh data leakage), phân tích độ nhạy theo 3 mức nhiễu & sóng nén, lưu `cal8_params.json`; **đồng thời hỗ trợ TV 2 tìm 2–3 clip CCTV và lập bảng mốc giây sự cố thật (Ground Truth clip)** cho luồng Sim-to-Real.

### Bước 1: Tách tập Train/Test theo `scenario_id` & chạy Grid Search
> **Lưu ý chống Data Leakage:** Không tune ngưỡng trên toàn bộ tập dữ liệu rồi báo cáo trên chính tập đó. Hãy tách tập kịch bản **Train** (ví dụ 8 kịch bản) để chạy Grid Search, và đánh giá bộ ngưỡng tốt nhất trên tập **Test** (4+ kịch bản còn lại) hoặc chạy cross-validation theo kịch bản.

```python
import pandas as pd
from src.tv3_california.algorithms import (
    California7Detector,
    California8Detector,
    CaliforniaOriginalDetector,
)
from src.tv3_california.grid_search import grid_search_california

sensor_df = pd.read_csv("data/processed/sensor_data.csv")
gt_df = pd.read_csv("data/processed/ground_truth.csv", keep_default_na=False)

# Tách kịch bản Train (tune ngưỡng) vs Test (đánh giá khách quan)
train_ids = [...]  # Chọn 70% scenario_id
train_s = sensor_df[sensor_df["scenario_id"].isin(train_ids)]
train_gt = gt_df[gt_df["scenario_id"].isin(train_ids)]

res_cal8 = grid_search_california(
    train_s,
    train_gt,
    variant="cal_8",
    t1_grid=[6.0, 8.0, 10.0, 12.0],
    t2_grid=[0.25, 0.30, 0.35],
    t3_grid=[20.0, 25.0, 30.0],
)
best = res_cal8.iloc[0]
```

### Bước 2: Xuất bộ dự đoán & lưu `cal8_params.json` cho Sim-to-Real
```python
cal8_best = California8Detector(t1=best["T1"], t2=best["T2"], t3=best["T3"])
pred_cal8 = cal8_best.detect_batch(sensor_df)
pred_cal8.to_csv("data/outputs/predictions_cal_8.csv", index=False)

# Lưu file JSON để chạy trực tiếp trên video CCTV ở Tab 4
cal8_best.save_thresholds("data/outputs/cal8_params.json")
```
Làm tương tự cho `cal_orig` (`predictions_cal_orig.csv`) và `cal_7` (`predictions_cal_7.csv`).
- **Đất diễn nghiên cứu:** Mở rộng `grid_search.py` để tối ưu thêm `(T4, T5, suppression_steps)` của `California8Detector` và lập bảng phân tích độ nhạy (`DR, FAR, MTTD, wave_false_alarms`) ở cả 3 mức nhiễu (`low`, `medium`, `high`).
- **Hỗ trợ TV 2 (Cân bằng tải):** Soi trước 2–3 clip CCTV (`02_CCTV_Clips/`), ghi rõ từng clip có sự cố xảy ra từ giây thứ mấy đến giây thứ mấy để TV 5 đối chiếu trên Tab 4 Sim-to-Real.

---

## Phần 4 — Hướng Dẫn Chi Tiết TV 4: Machine Learning & Closed-loop VSL (`feat/tv4-ml-vsl`)

- **Phụ trách:** Phạm Minh Sơn (`064206003269` · `@minhson152`) — **Thư mục sở hữu:** `src/tv4_ml_vsl/` và `tests/test_tv4_ml_vsl.py`
- **Nhiệm vụ cốt lõi:** (A) Huấn luyện **MLP** (và **RF** tham khảo) đối chứng với California bằng **Leave-One-Scenario-Out (LOSO)**, lưu `mlp_model.joblib` (upload lên Drive `04_Trained_Models/`); (B) Chạy vòng lặp **Closed-loop TraCI VSL** trên SUMO so sánh `No-VSL` vs `VSL`.
- **Yêu cầu cài đặt:** **TV 4 bắt buộc phải cài Eclipse SUMO** (làm giống Bước 1 của TV 1) để kết nối TraCI chạy Luồng B.

### Luồng A — Huấn luyện ML (LOSO) & Feature Importance
```python
import pandas as pd
from src.tv4_ml_vsl import MLIncidentDetector, evaluate_leave_one_scenario_out
from src.tv4_ml_vsl.features import FEATURE_COLUMNS

sensor_df = pd.read_csv("data/processed/sensor_data.csv")
gt_df = pd.read_csv("data/processed/ground_truth.csv", keep_default_na=False)

# 1. Đánh giá LOSO công bằng (không rò rỉ dữ liệu giữa các kịch bản)
pred_mlp = evaluate_leave_one_scenario_out("mlp", sensor_df, gt_df, threshold=0.5, persistence_steps=2)
pred_rf = evaluate_leave_one_scenario_out("rf", sensor_df, gt_df, threshold=0.5, persistence_steps=2)
pred_mlp.to_csv("data/outputs/predictions_mlp.csv", index=False)
pred_rf.to_csv("data/outputs/predictions_rf.csv", index=False)

# 2. Fit MLP trên toàn bộ dữ liệu SUMO (tự động xử lý mất cân bằng lớp balance_classes=True)
#    rồi lưu joblib để kiểm chứng Sim-to-Real trên video CCTV
mlp_full = MLIncidentDetector(model_type="mlp", threshold=0.5, persistence_steps=2, balance_classes=True)
mlp_full.fit(sensor_df, gt_df)
mlp_full.save("data/outputs/mlp_model.joblib")
```
- **Đất diễn nghiên cứu:** Trích xuất `feature_importances_` từ Random Forest (hoặc Permutation Importance của MLP) để chứng minh cột **`emg_flow_up` (lưu lượng lấn làn khẩn cấp VN)** đóng góp lớn như thế nào vào việc phân biệt sự cố thật và sóng nén.

### Luồng B — Closed-loop TraCI VSL (`No-VSL` vs `VSL`)
Sử dụng hàm [`run_closed_loop_vsl_scenario()`](../src/tv4_ml_vsl/closed_loop_runner.py) đã dựng sẵn, chạy từng cặp kịch bản cùng `random_seed` với `vsl_enabled=False` và `vsl_enabled=True`:

```python
import pandas as pd
from src.tv1_simulation import IncidentEvent
from src.tv3_california.algorithms import California8Detector
from src.tv4_ml_vsl import run_closed_loop_vsl_scenario

cal8 = California8Detector.load_thresholds("data/outputs/cal8_params.json")
event = IncidentEvent("vn_bad_high_acc2", "INC_001", "accident_2lanes", 2750.0, (1, 2), 900, 1800)

df_no_vsl = run_closed_loop_vsl_scenario(
    sumocfg_path="data/raw/vn_bad_high_acc2/highway.sumocfg",
    scenario_id="vn_bad_high_acc2",
    detector=cal8,
    vsl_enabled=False,
    event=event,
)
df_vsl = run_closed_loop_vsl_scenario(
    sumocfg_path="data/raw/vn_bad_high_acc2/highway.sumocfg",
    scenario_id="vn_bad_high_acc2",
    detector=cal8,
    vsl_enabled=True,
    event=event,
)
vsl_all = pd.concat([df_no_vsl, df_vsl], ignore_index=True)
vsl_all.to_csv("data/outputs/vsl_comparison.csv", index=False)
```
*(Ghi chú: `total_delay_veh_hr` là tổng độ trễ tích lũy toàn tuyến từ `t=0`, ghi lặp lại giống nhau cho cả 11 trạm tại cùng `timestamp` để khớp `compute_vsl_kpi_summary()`).*

---

## Phần 5 — Hướng Dẫn Chi Tiết TV 5: Evaluation, Sim-to-Real & TMC Dashboard (`feat/tv5-eval-dashboard`)

- **Phụ trách:** Phan Thanh Tùng (`066206004656` · `@tungf2006`) — **Thư mục sở hữu:** `src/tv5_eval_dashboard/` và `tests/test_tv5_*.py`
- **Nhiệm vụ cốt lõi:**
  1. Tổng hợp bảng `data/outputs/metrics_summary.csv` từ 5 file `predictions_*.csv` (`DR, FAR, MTTD, PI, ROC-AUC, wave_false_alarms`), bổ sung Confusion Matrix & phân tích tách riêng `vn_standard` vs `vn_bad`.
  2. Chạy đối chứng Sim-to-Real khi nhận đủ 3 file từ TV 2, TV 3, TV 4:
     ```powershell
     python scripts/run_sim_to_real_eval.py `
         --video-csv data/processed/video_sensor_data.csv `
         --cal8-json data/outputs/cal8_params.json `
         --mlp-joblib data/outputs/mlp_model.joblib `
         --out-dir data/outputs/sim_to_real
     ```
  3. Mở Dashboard kiểm tra toàn bộ **4 Tab** (Tab 1: Bản đồ 5 km & biển báo VSL, Tab 2: Benchmark 5 mô hình & ROC, Tab 3: Hiệu quả VSL, Tab 4: Kiểm chứng Sim-to-Real CCTV chọn từng clip + tải file `.mp4` đối chiếu trực quan):
     ```powershell
     streamlit run src/tv5_eval_dashboard/app.py
     ```

---

## Phần 6 — Xử Lý Nhanh Các Lỗi Thường Gặp (Troubleshooting FAQ)

| Triệu chứng lỗi | Nguyên nhân | Cách xử lý ngay |
| :--- | :--- | :--- |
| `pytest : The term 'pytest' is not recognized` | Chưa kích hoạt môi trường ảo `.venv` | Chạy `.\.venv\Scripts\Activate.ps1` (hoặc gọi `.\.venv\Scripts\pytest.exe -v`) |
| PowerShell báo lỗi `cannot be loaded because running scripts is disabled` | ExecutionPolicy của Windows chặn script `.ps1` | Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` hoặc gọi thẳng `.\.venv\Scripts\python.exe` |
| `SUMO 'netconvert' binary not found` | Chưa cài Eclipse SUMO hoặc chưa thêm vào `PATH` | Cài SUMO, thêm `C:\Program Files (x86)\Eclipse\Sumo\bin` vào PATH rồi mở lại terminal |
| `ValueError: column 'timestamp' must be positive multiples of 30s` | File CSV có `timestamp = 0` hoặc tick lẻ không chia hết cho `30` | Dùng `parse_e1_xml()` bản mới nhất (kéo từ `dev`) để tự lọc bỏ tick `0` và tick lẻ |
| `Git push rejected` hoặc lỗi branch protection trên `main`/`dev` | Bạn đang push nhầm vào `main`/`dev` thay vì `feat/tvX-*` | Chuyển về nhánh của bạn (`git checkout feat/tvX-*`), push lên nhánh đó rồi mở PR vào `dev` |
| Lỗi `Video extraction requires opencv-python and ultralytics` | Máy chưa cài gói optional cho CCTV | Chạy `pip install -r requirements-video.txt` |
