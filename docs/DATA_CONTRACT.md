# Hợp Đồng Dữ Liệu (Data Contract v1.0) — Nhóm Thanh Tùng

> **Người giữ chuẩn:** Phan Thanh Tùng (Tech Lead)  
> **Trình kiểm định tự động:** `src/common/schemas.py` & `tests/test_common.py`

Mọi module giao tiếp với nhau **duy nhất** thông qua 4 chuẩn CSV và 2 Python Interface dưới đây. Việc thay đổi tên cột, kiểu dữ liệu hoặc đơn vị đo chỉ được thực hiện thông qua PR của Leader vào nhánh `dev`.

---

## 1. `data/processed/sensor_data.csv` (TV 2 xuất → TV 3, TV 4, TV 5 đọc)

Dữ liệu gộp trên **3 làn chính** (`lane_1, lane_2, lane_3`) theo chu kỳ **30 giây**, kèm 1 cột riêng đo lưu lượng xe lấn **làn khẩn cấp** (`lane_0`):

| Cột | Kiểu | Đơn vị / Miền | Ghi chú |
| :--- | :--- | :--- | :--- |
| `scenario_id` | `str` | `{behavior}_{demand}_{incident}` | Vd: `vn_bad_high_acc2`, `vn_standard_medium_brk1` |
| `timestamp` | `int` | giây (`30, 60, ...`) | Bội số của 30 giây |
| `station_id` | `str` | `S00` .. `S10` | Tăng dần theo chiều xe chạy |
| `position_m` | `int` | mét (`500` .. `5500`) | Cách đều 500 m |
| `flow_vph` | `float` | xe/giờ ($\ge 0$) | $q = N_{30s} \times 120$ |
| `speed_kmh` | `float` | km/h (`0.0` .. `130.0`) | Tốc độ trung bình dòng xe |
| `occupancy_pct` | `float` | `%` (`0.0` .. `100.0`) | Độ chiếm dụng vòng từ $Occ$ (%) |
| `emergency_lane_flow_vph` | `float` | xe/giờ ($\ge 0$) | Lưu lượng xe lấn làn khẩn cấp `lane_0` |
| `is_noisy` | `int` | `0` hoặc `1` | `1` nếu đã áp dụng nhiễu cảm biến |

---

## 2. `data/processed/ground_truth.csv` (TV 2 xuất → TV 3, TV 4, TV 5 đọc)

Nhãn chân lý được định nghĩa **theo từng cặp trạm liên tiếp `pair_id`** (`P00` = `(S00, S01)` ... `P09` = `(S09, S10)`):

| Cột | Kiểu | Miền giá trị | Ghi chú |
| :--- | :--- | :--- | :--- |
| `scenario_id` | `str` | khớp `sensor_data.csv` | Mã kịch bản |
| `timestamp` | `int` | giây (`30, 60, ...`) | Mốc 30s |
| `pair_id` | `str` | `P00` .. `P09` | Cặp trạm `(upstream, downstream)` |
| `upstream_station` | `str` | `S00` .. `S09` | Trạm thượng lưu |
| `downstream_station` | `str` | `S01` .. `S10` | Trạm hạ lưu |
| `is_incident` | `int` | `0` hoặc `1` | `1` khi sự cố đang diễn ra tại đúng đoạn `pair_id` |
| `incident_id` | `str` | `INC_001` hoặc `""` | Dùng để nhóm cấp vụ sự cố khi tính DR & MTTD |
| `incident_type` | `str` | `none`, `breakdown_1lane`, `accident_2lanes` | Loại sự cố |
| `incident_start_t` | `int` | giây hoặc `-1` | Thời điểm bắt đầu sự cố thật |
| `incident_end_t` | `int` | giây hoặc `-1` | Thời điểm giải phóng hiện trường |
| `is_compression_wave` | `int` | `0` hoặc `1` | `1` nếu có sóng nén xe tải chậm (test California #8) |

---

## 3. `data/outputs/predictions_<model>.csv` (TV 3 & TV 4 xuất → TV 5 đọc)

Tên model chuẩn: `cal_orig`, `cal_7`, `cal_8`, `rf`, `mlp`.

| Cột | Kiểu | Miền giá trị | Ghi chú |
| :--- | :--- | :--- | :--- |
| `scenario_id` | `str` | khớp `ground_truth.csv` | Mã kịch bản |
| `timestamp` | `int` | giây | Mốc 30s |
| `pair_id` | `str` | `P00` .. `P09` | Cặp trạm được dự đoán |
| `model_name` | `str` | `cal_orig` / `cal_7` / `cal_8` / `rf` / `mlp` | Tên thuật toán |
| `alarm_state` | `int` | `0` (Normal), `1` (Tentative), `2` (Confirmed) | Trạng thái máy trạng thái AID |
| `pred_incident` | `int` | `0` hoặc `1` | `1` khi `alarm_state == 2` |
| `score` | `float` | `0.0` .. `1.0` | Xác suất ML hoặc điểm chuẩn hóa California để vẽ ROC |

---

## 4. `data/outputs/vsl_comparison.csv` (TV 4 xuất → TV 5 đọc)

Ghi nhận cặp kịch bản chạy Closed-loop TraCI cùng `random_seed` giữa `vsl_enabled = 0` và `vsl_enabled = 1`:

| Cột | Kiểu | Đơn vị | Ghi chú |
| :--- | :--- | :--- | :--- |
| `scenario_id` | `str` | — | Mã kịch bản gốc |
| `vsl_enabled` | `int` | `0` hoặc `1` | `0` = Không VSL, `1` = Có VSL (`100→80→60`) |
| `timestamp` | `int` | giây | Mốc 30s |
| `station_id` | `str` | `S00` .. `S10` | Vị trí trạm / biển báo VSL |
| `posted_speed_kmh` | `float` | km/h | Tốc độ hiển thị trên biển báo (`100`, `80`, `60`) |
| `mean_speed_kmh` | `float` | km/h | Tốc độ thực tế của dòng xe |
| `queue_length_m` | `float` | mét | Chiều dài hàng chờ ùn tắc |
| `total_delay_veh_hr` | `float` | xe·giờ | Tổng độ trễ tích lũy **toàn tuyến từ `t=0`** (lặp lại giá trị giống nhau trên mọi `station_id` tại cùng `timestamp`, khớp `compute_vsl_kpi_summary`) |
| `hard_braking_count` | `int` | lượt | Số pha phanh gấp ($a \le -4.5\text{ m/s}^2$) |

---

## 5. Quy Ước Công Thức Đánh Giá (TV 5)

- **Detection Rate (DR — cấp vụ sự cố):** Tỷ lệ số `incident_id` có ít nhất 1 báo động `pred_incident == 1` trong khoảng `[incident_start_t, incident_end_t]` tại đúng `pair_id` của sự cố *(Exact Pair Match — đã chốt cùng Design Spec 2026-12-14)*.
- **False Alarm Rate (FAR — cấp khoảng thời gian):** Tỷ lệ bản ghi có `pred_incident == 1` trên tổng số bản ghi có `is_incident == 0`.
- **Mean Time To Detect (MTTD — giây):** Trung bình độ trễ $(t_{\text{first\_alarm}} - t_{\text{incident\_start}})$ trên các sự cố được phát hiện đúng.
- **Performance Index (PI):** $PI = \left(\frac{100 - DR}{100}\right)^n \cdot FAR^p \cdot MTTD^q$ (càng nhỏ càng tốt; áp dụng sàn số học `DR` floor `0.001`, `FAR` floor `0.01%`, `MTTD` quantization floor `15.0 s = Δt/2`, fallback `3600.0 s` khi `DR = 0`).
