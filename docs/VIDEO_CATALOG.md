# Danh Mục Video Kiểm Chứng Sim-to-Real & Dẫn Chứng Thực Tế (`VIDEO_CATALOG.md`)

> Tài liệu tập trung các **video cao tốc thực tế** phục vụ đồ án **`its-highway-aid-vsl/`** (nhóm **Thanh Tùng**):
> - **2 clip local** trong `data/raw/` (đã tải & kiểm tra thông số qua `ffprobe`, đã soi frame) để kiểm thử pipeline **Virtual Loop** (`src/tv2_sensor_pipeline/video_virtual_loop.py`) và đối chứng báo động giả (**FAR**).
> - **5 link YouTube CCTV sự cố** (đã xác minh còn sống qua YouTube oEmbed ngày `2026-12-21`) làm dẫn chứng thực tế & nguồn kiểm chứng **California `#7/#8` vs. `MLP`**.
> - Các file `*.mp4` đã được loại khỏi Git tại `.gitignore` (dòng 35); chỉ lưu metadata/catalog này trong repo.

---

## 1. Clip Local Đã Tải (`data/raw/`) — Dùng Trực Tiếp Cho Pipeline TV 2

| # | Tên file | Dung lượng | Độ phân giải / FPS | Thời lượng / Frames | Góc quay & Kịch bản | Nguồn gốc | Vai trò trong dự án |
| :-: | :--- | :-: | :-: | :-: | :--- | :--- | :--- |
| 1 | `data/raw/highway_freeflow_720p_27s.mp4` | `26.0 MB` | `1280×720` / `30 fps` | `27.07 s` / `812` frames | CCTV cố định trên cao, **3 làn/chiều + làn khẩn cấp**, 2 chiều tách biệt, lưu thông bình thường (*free-flow*) | GitHub: `HodenX/python-traffic-counter-with-yolo-and-sort` (`input/highway.mp4`) | **Clip chính** để đặt `VirtualLoopZone` `S00` (thượng lưu) & `S01` (hạ lưu) cùng 1 chiều chạy; test đối chứng **FAR** |
| 2 | `data/raw/highway_4lane_overhead_10s.mp4` | `1.9 MB` | `1280×720` / `29.97 fps` | `10.04 s` / `301` frames | CCTV cố định nhìn thẳng xuống **4 làn 1 chiều**, trời sáng, cực nét (*free-flow*) | GitHub: `Kalebu/Real-time-Vehicle-Dection-Python` (`cars.mp4`) | **Clip siêu nhẹ** để smoke-test nhanh YOLOv8 + ByteTrack |

> **Lưu ý kỹ thuật:** `src/tv2_sensor_pipeline/video_virtual_loop.py` mặc định dùng `SAMPLING_INTERVAL_S = 30s`. Với clip 1 (`27.07 s`) chỉ đủ ~1 cửa sổ chuẩn; khi smoke-test có thể tạm hạ chu kỳ lấy mẫu (vd. `5s`/`10s`) hoặc lặp kiểm thử để sinh nhiều dòng `sensor_data.csv`.

---

## 2. 5 Link YouTube CCTV Sự Cố Cao Tốc (Đã Xác Minh Hoạt Động)

| # | Tiêu đề gốc | Kênh đăng | Link YouTube | Loại sự cố | Cách dùng trong báo cáo / dự án |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | *WATCH: Iowa DOT releases raw video from I-35 pileup near Ames* | **DMRegister** (nguồn gốc: Iowa DOT) | [watch?v=-QCmuqS0Kac](https://www.youtube.com/watch?v=-QCmuqS0Kac) | Va chạm liên hoàn & dồn ứ (*pileup*), video thô CCTV cao tốc I-35 | **Dẫn chứng chính số 1** cho kịch bản ùn tắc lan truyền trên cao tốc; phù hợp minh họa nguyên lý `California #7/#8` & `Advisory VSL` |
| 2 | *Iowa DOT shares video of scary crash to remind drivers to move over for stopped vehicles* | **KCRG-TV9** (nguồn gốc: Iowa DOT) | [watch?v=RRscNqwKmNw](https://www.youtube.com/watch?v=RRscNqwKmNw) | Xe dừng trên cao tốc gây tai nạn thứ cấp (*stopped vehicle crash*) | Minh họa rủi ro **sự cố dừng xe chặn làn** và vai trò cảnh báo sớm `100 → 80 → 60 km/h` |
| 3 | *Scary video of crash on Interstate 380 in Iowa involving Highway Helper* | **KCCI** (nguồn gốc: Iowa DOT) | [watch?v=5ZGN369ZG7I](https://www.youtube.com/watch?v=5ZGN369ZG7I) | Va chạm cao tốc I-380 liên quan xe cứu hộ (*Highway Helper*) | Dẫn chứng thực tế về **thời gian phản ứng TIMS** & an toàn hiện trường sự cố |
| 4 | *Violent crash involving stalled vehicle on freeway caught on camera* | **KTLA 5** | [watch?v=dssX-AB6pVY](https://www.youtube.com/watch?v=dssX-AB6pVY) | Tai nạn do xe chết máy dừng giữa làn cao tốc (*stalled vehicle*) | Minh họa đúng tình huống mô phỏng trong SUMO (1 xe dừng chắn làn tốc độ cao) |
| 5 | *Thót tim xe máy đi ngược chiều lao như bay trên cao tốc Pháp Vân - Cầu Giẽ \| ANTV* | **ANTV - Truyền hình Công an Nhân dân** | [watch?v=-i6jslE_bjc](https://www.youtube.com/watch?v=-i6jslE_bjc) | Sự cố bất thường tại Việt Nam (đi ngược chiều trên cao tốc) | Dẫn chứng **tính cấp thiết & bối cảnh thực tiễn tại Việt Nam** (Chương 1 / Đặt vấn đề) |

---

## 3. Dataset Học Thuật Khuyến Nghị Nếu Cần Mở Rộng Tập Test
- **AI City Challenge 2021 — Track 4 (Traffic Anomaly Detection, Iowa DOT):** [aicitychallenge.org/dataset-quick-access](https://www.aicitychallenge.org/dataset-quick-access/) — trích dẫn `naphade20215th` (CVPR Workshops 2021).
- **CADP (CCTV Traffic Camera based Accident Dataset):** trích dẫn `shah2018cadp` (IEEE AVSS 2018, DOI: `10.1109/AVSS.2018.8639160`).
- **ACCIDENT Benchmark (CVPR 2026):** [accidentbench.github.io](https://accidentbench.github.io/) — 2.027 clip CCTV thật kèm nhãn thời điểm & tọa độ va chạm.
