# Sổ Tay Phản Biện Hội Đồng (20 Câu Hỏi & Trả Lời Chuẩn Số Liệu) — TV5

> Toàn bộ con số dưới đây trích xuất trực tiếp từ bộ kết quả chuẩn đã kiểm định tại `docs/report_assets/table01..06.md` (`experiment_manifest.json` schema `1.0`, nguồn `Mock Data (Demo)` 3.600 cặp chu kỳ–trạm). Khi TV1–TV4 bàn giao dữ liệu SUMO thật, chỉ cần chạy lại `scripts/tv5_cli.py evaluate --strict-all-models` và `scripts/tv5_cli.py export-assets` để cập nhật tự động.

---

## Nhóm 1 — Kiến trúc & Dữ liệu Cao Tốc Việt Nam

**Q1. Tại sao chọn mô phỏng tuyến 5 km (mặt cắt 3 làn chính + 1 làn khẩn cấp) với 11 trạm cảm biến mỗi 500 m?**  
Khoảng cách 500 m phù hợp với chuẩn bố trí vòng từ thực tế trên cao tốc để thuật toán California tính chênh lệch chiếm dụng (`OCCDF`, `OCCRDF`) giữa 2 trạm kề `S_i` và `S_{i+1}` kịp thời, đồng thời đủ dài để đặt tầng giảm tốc VSL thượng lưu (`S_{k-2} → S_{k-1} → S_k`).

**Q2. Điểm khác biệt Việt Nam (`vn_standard` vs `vn_bad`) thể hiện thế nào trong kết quả đánh giá TV5?**  
Theo `table02_segmented_behavior.md`, ở nhóm `vn_standard`, **cả 5 mô hình đều đạt `FAR = 0.00%` và `0` báo giả sóng nén**. Toàn bộ sự phân hóa xảy ra ở `vn_bad` (xe tải chậm bám làn trái gây sóng nén & xe lấn làn khẩn cấp): `cal_orig` bị `FAR = 0.5560%` (`12` báo giả sóng nén), `cal_7`/`rf`/`mlp` đều có `6` báo giả sóng nén, trong khi **`cal_8` triệt tiêu hoàn toàn về `0` báo giả sóng nén (`FAR = 0.0428%`)**.

**Q3. Vì sao bảng điều khiển TMC chỉ dùng 4 tab thay vì thêm Tab 5 "MLOps"?**  
Bám sát tên đề tài đã đăng ký với giảng viên UTH (`124007`): (1) Bản đồ cao tốc 5 km & VSL, (2) Benchmark AID (Cal vs MLP), (3) Hiệu quả VSL, (4) Kiểm chứng Video Sim-to-Real. Các công cụ kỹ thuật phụ trợ (CSV Contract Sandbox, Multi-Run Diff, Calibration, PSI/KS Drift) được đặt gọn trong expander hoặc `scripts/tv5_cli.py` để giữ màn hình bảo vệ tập trung vào bài toán ITS.

---

## Nhóm 2 — So sánh California #8 vs Học máy (RF & MLP)

**Q4. Nhìn vào `table01_aid_benchmark.md`, cả 5 mô hình đều đạt `DR = 100%`. Vậy tiêu chí nào phân định mô hình tốt nhất?**  
Dùng chỉ số tổng hợp **Performance Index (`PI`)** theo chuẩn ITS (kết hợp đồng thời tỷ lệ bỏ sót, `FAR` và `MTTD`, **càng thấp càng tốt**): **`cal_8` đứng #1 (`PI = 0.0009`)**, vượt trội so với `cal_orig` (`0.0056`), `mlp` (`0.0060`), `cal_7` (`0.0068`) và `rf` (`0.0080`).

**Q5. Tại sao `cal_orig` có `MTTD = 0 s` và `TP = 93/93` (`FN = 0`) mà vẫn xếp sau `cal_8`?**  
Vì `cal_orig` không có bộ lọc duy trì (persistence) và không có khử sóng nén, nên nó phát báo động sớm nhất (`0 s`) nhưng phải trả giá bằng **`FP = 13` (12 trong số đó là báo giả sóng nén xe tải)** — gấp **13 lần** `cal_8` (`FP = 1`, `0` báo giả sóng nén). Trong thực tế vận hành TMC, báo động giả liên tục gây "mỏi cảnh báo" và làm giảm tốc vô cớ dòng xe.

**Q6. Tại sao `cal_8` có `FN = 3` nhưng `DR_pct` vẫn ghi `100%`?**  
Do sự khác nhau giữa **mức khoảng thời gian 30 s** và **mức sự cố (incident-level)**: `cal_8` chờ thêm đúng 1 chu kỳ (`30 s`) để xác nhận sóng nén không phải báo giả trước khi bật cảnh báo (`MTTD = 30 s`). Ba khoảng thời gian `FN = 3` chính là 3 chu kỳ đầu tiên của 3 sự cố (`t = start_t`), còn về mặt sự cố thì **100% sự cố đều được phát hiện thành công**.

**Q7. Trong môi trường giao thông thực tế nhiều nhiễu, ML (MLP/RF) còn vai trò gì nếu `cal_8` đang thắng trên Mock Data?**  
Trên Mock Data, quy luật vật lý khá sạch nên bộ ngưỡng California #8 được tối ưu rất khớp. Trên dữ liệu SUMO thật và CCTV (nhiều nhiễu mất gói, thay đổi thời tiết, chuyển làn phức tạp), MLP và RF học được tín hiệu phi tuyến đa biến — đặc biệt là đặc trưng lấn làn khẩn cấp `emergency_lane_flow_vph` — nên cần đánh giá song song để kiểm chứng tính tổng quát hóa (LOSO cross-validation).

---

## Nhóm 3 — Kiểm định Thống kê (Bootstrap CI, McNemar, PR-AUC, ECE)

**Q8. Tại sao phải dùng PR-AUC thay vì chỉ báo cáo ROC-AUC?**  
Theo Saito & Rehmsmeier (2015), trên dữ liệu mất cân bằng nặng (ở đây chỉ có `93 / 3,600 ≈ 2.58%` mẫu sự cố), **ROC-AUC bị kéo vọt gần `1.0`** do số mẫu âm `TN = 3,494..3,506` quá lớn. Điều này thấy rõ ở `rf`: `ROC_AUC = 0.9962` (tưởng gần hoàn hảo), nhưng **`PR_AUC` rớt xuống `0.7613`** (kém xa `mlp = 0.9737` và `cal_8 = 0.9995`).

**Q9. Sự vượt trội của `cal_8` so với `mlp` và `rf` có ý nghĩa thống kê không?**  
Có! Theo `table05_mcnemar_pairwise.md` (Exact Binomial do số mẫu bất đồng `< 25`, `α = 0.05`):
- `cal_8` vs `cal_orig`: `n10 = 3`, `n01 = 12`, **`p = 0.0352 < 0.05`** (ưu thế `cal_8`).
- `cal_8` vs `cal_7`: `n10 = 0`, `n01 = 7`, **`p = 0.0156 < 0.05`** (ưu thế `cal_8`).
- `cal_8` vs `rf`: `n10 = 7`, `n01 = 0`, **`p = 0.0156 < 0.05`** (ưu thế `cal_8`).
- `cal_8` vs `mlp`: `n10 = 6`, `n01 = 0`, **`p = 0.0312 < 0.05`** (ưu thế `cal_8`).
Trong khi đó, giữa `cal_7`, `rf`, và `mlp` với nhau (`p = 1.0000`), chênh lệch **chưa có ý nghĩa thống kê**.

**Q10. Khoảng tin cậy Bootstrap 95% (`table04_bootstrap_ci.md`) nói lên điều gì?**  
Với `cal_8`, `FAR = 0.0285%` có 95% CI **`[0.0000%, 0.1005%]`** và `PI = 0.0009 [0.0003, 0.0030]`. Đáng chú ý, `cal_8` có cận trên `PI` (`0.0030`) còn **thấp hơn cả điểm ước lượng** của `cal_orig` (`0.0056`), `mlp` (`0.0060`), `cal_7` (`0.0068`) và `rf` (`0.0080`), khẳng định tính ổn định cao.

**Q11. Chỉ số ECE, MCE và Brier Score (Phase 4A) dùng để làm gì?**  
Kiểm định xem khi mô hình trả về xác suất `p = 0.80` thì thực tế có đúng khoảng `80%` là sự cố thật hay không (Guo et al., 2017). Kết hợp hàm `optimize_decision_threshold()` giúp TV5 quét ngưỡng hậu kỳ tối ưu theo `F1`, `Youden's J` hoặc `PI` mà không cần huấn luyện lại mô hình TV4.

---

## Nhóm 4 — Hiệu quả Điều tiết VSL & An toàn Chuyển Bậc Gantry

**Q12. Bật VSL đem lại cải thiện định lượng bao nhiêu?**  
Theo `table03_vsl_kpi_summary.md`:
- Tổng độ trễ toàn tuyến: **`45.36 → 37.76 xe·giờ` (giảm `16.76%`)**.
- Số lượt phanh gấp: **`551 → 281 lượt` (giảm `49.00%`)**.
- Chiều dài hàng chờ tối đa: **`479.15 → 363.83 m` (giảm `24.07%`)**.
- Tốc độ trung bình tuyến tăng nhẹ: **`82.17 → 82.61 km/h`**.

**Q13. Trong `table06_vsl_safety_compliance.md`, tại sao có `30` vi phạm bước nhảy không gian (`97.50%`, `max = 40 km/h`)?**  
Đây là phát hiện kiểm định rất giá trị của TV5! Khi tách 2 chiều trong Phase 4A:
- **Theo thời gian (`temporal`):** **`100.0%` tuân thủ (`0` vi phạm, max `20 km/h`)**.
- **Giảm tốc thượng lưu (`upstream_decel`, nguy hiểm gây phanh gấp):** **`100.0%` tuân thủ** (`100 → 80 → 60 km/h`).
- **Giải tỏa hạ lưu (`downstream_release`, tăng tốc thoát sự cố):** `30` vi phạm duy nhất xảy ra tại ranh giới `S_k (60 km/h) → S_{k+1} (100 km/h)` do bộ điều khiển TV4 hiện tại chỉ đặt vùng đệm ở thượng lưu. Đề xuất `release_mode="gradual_downstream"` (`S_{k+1} = 80`) đã được ghi nhận trong `FUTURE_DEVELOPMENT_PLAN.md`.

**Q14. Độ mượt dòng xe thay đổi thế nào khi có VSL?**  
Độ phân tán tốc độ `σ_v` giảm **`16.25%`** (`4.245 → 3.555 km/h`), chênh lệch tốc độ giữa 2 trạm kề giảm **`12.38%`** (`3.398 → 2.977 km/h`), và tỷ lệ sốc tốc độ (`> 20 km/h`) giảm mạnh **`31.91%`** (`3.917% → 2.667%`).

---

## Nhóm 5 — Sim-to-Real CCTV, Drift & Failure Analysis

**Q15. Tại sao TV5 không gọi PSI/KS là "MLOps Drift" mà gọi là "Dịch chuyển phân bố dòng xe"?**  
Vì trong phạm vi ITS, chỉ số PSI và kiểm định Kolmogorov–Smirnov 2 mẫu trả lời đúng 2 câu hỏi khoa học: (1) dòng xe `vn_bad` khác `vn_standard` mạnh nhất ở biến nào (`emergency_lane_flow_vph`, `occ_diff`, `speed_diff`)? (2) dữ liệu trích từ video CCTV thực tế lệch bao nhiêu so với dữ liệu mô phỏng SUMO?

**Q16. Quy tắc diễn giải ngưỡng PSI trong `drift.py` là gì?**  
`PSI < 0.10`: ổn định (`stable`); `0.10 ≤ PSI < 0.25`: dịch chuyển vừa (`moderate`); `PSI ≥ 0.25`: dịch chuyển lớn (`major`), cần hiệu chuẩn lại ngưỡng hoặc tái huấn luyện mô hình trước khi triển khai thực tế.

**Q17. `Failure Case Inspector` phân loại các nguyên nhân lỗi như thế nào?**  
Mỗi ca lỗi được gắn 1 trong 3 loại (`FP`, `MISSED_INCIDENT`, `LATE_DETECTION`) kèm nhãn nguyên nhân ITS (`compression_wave`, `recovery_tail`, `shoulder_violation_vn_bad`, `boundary_pair`, `low_flow_regime`, `persistence_lag`, `spurious_noise`), và hỗ trợ nút nhảy thẳng sang đúng `(scenario_id, timestamp)` trên Tab 1 để kiểm tra trực quan.

---

## Nhóm 6 — Kỹ thuật Phần mềm, Tái lập & Giới hạn Hiện tại

**Q18. Làm sao đảm bảo số liệu trong báo cáo, Dashboard và bảng biểu khớp nhau 100% (reproducibility)?**  
Mọi lần chạy `scripts/tv5_cli.py evaluate --strict-all-models` đều sinh `experiment_manifest.json` (schema `1.0`) lưu Git SHA, hash SHA-256 của `configs/highway_config.yaml` và toàn bộ 8 file CSV đầu vào + 5 file đầu ra. Sidebar Dashboard hiển thị badge **Data Health & Manifest** tự cảnh báo `OUT-OF-SYNC` nếu bất kỳ file CSV nào bị sửa mà chưa đánh giá lại.

**Q19. Các kiểm thử tự động nào đang bảo vệ chất lượng repo?**  
GitHub Actions CI (`verify-contracts`) kiểm soát `ruff check`, `ruff format --check`, `mypy`, `pytest --cov=src --cov-fail-under=85`, `run_pipeline_demo.py`, `run_full_evaluation.py --strict-all-models` và kiểm định `experiment_manifest.json`. Ngoài ra, `nightly-e2e.yml` kiểm tra Kaleido 300 DPI asset export, Docker healthcheck và Playwright responsive (`1440×900` & `390×844`).

**Q20. Hạn chế trung thực nhất hiện tại của bản báo cáo là gì?**  
Các số liệu baseline hiện chạy trên **Mock Data (Demo)** đã kiểm định chặt chẽ Data Contract để sẵn sàng chạy Demo và kiểm thử xuyên suốt khi TV1–TV4 hoàn tất batch 12–14 kịch bản SUMO thật và clip CCTV gán nhãn. Dashboard và `manifest.py` sẽ tự động chuyển nhãn sang **`SUMO REAL DATA`** ngay khi dữ liệu thật được đổ vào `data/raw/` và `data/processed/`.
