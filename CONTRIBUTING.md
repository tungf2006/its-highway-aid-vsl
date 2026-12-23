# Hướng Dẫn Đóng Góp & Quy Trình Git (Nhóm Thanh Tùng)

Tài liệu này quy định chuẩn làm việc nhóm để **5 thành viên code song song mà không xung đột (Zero Merge Conflict)** và giữ lịch sử Git sạch sẽ như dự án thực tế.

---

## 1. Mô Hình Nhánh Git (Git Flow Tinh Gọn)

- `main`: Nhánh **sản phẩm ổn định (Production / Demo)**. **Cấm push trực tiếp.** Chỉ Leader **Phan Thanh Tùng** merge từ `dev` vào cuối mỗi Sprint khi toàn bộ test xanh 100%.
- `dev`: Nhánh **tích hợp chung (Integration)**. Mọi thành viên mở Pull Request (PR) từ nhánh tính năng vào `dev`.
- `feat/tv1-sumo-sim`: Nhánh riêng của **TV 1 — Lê Như Hoàng** (`066206005759`, `@HoangLN714`).
- `feat/tv2-sensor-pipeline`: Nhánh riêng của **TV 2 — Trần Quốc Phong** (`075206006144`, `@tranquocphong113`).
- `feat/tv3-california-aid`: Nhánh riêng của **TV 3 — Dương Nguyễn Trung Kiên** (`079206002256`, `@trungkien09072006`).
- `feat/tv4-ml-vsl`: Nhánh riêng của **TV 4 — Phạm Minh Sơn** (`064206003269`, `@minhson152`).
- `feat/tv5-eval-dashboard`: Nhánh riêng của **TV 5 — Phan Thanh Tùng** (`066206004656`, `@tungf2006`, Leader).

### Quy tắc vàng chống xung đột
1. **Đúng phạm vi thư mục:** Mỗi thành viên chỉ chỉnh sửa trong thư mục `src/tvX_*/` và thêm test trong `tests/test_tvX_*.py`.
2. **Khóa lõi dùng chung (`src/common/`, `configs/`):** Không tự ý đổi tên cột CSV, đơn vị đo hay chữ ký hàm trong `src/common/`. Nếu cần bổ sung, tạo Issue hoặc báo Leader Phan Thanh Tùng cập nhật trên `dev` để cả 5 người cùng kéo về.
3. **Đồng bộ hằng ngày:** Trước khi bắt đầu code mỗi ngày, kéo `dev` mới nhất về nhánh của mình:
   ```powershell
   git checkout dev
   git pull origin dev
   git checkout feat/tvX-<ten-nhanh>
   git merge dev
   ```

---

## 2. Quy Ước Đặt Tên Commit (Conventional Commits)

Mỗi commit phải ngắn gọn, rõ phạm vi module theo cấu trúc `<type>(<scope>): <mô tả>`:

- `feat(tv1): add 6km SUMO highway network and VN bad-behavior routes`
- `feat(tv2): implement Gaussian and dropout noise injector`
- `feat(tv3): implement California #8 compression wave suppression`
- `feat(tv4): add RandomForest benchmark and TraCI VSL 100-80-60 controller`
- `feat(tv5): build 5km corridor map and VSL sign indicator on Streamlit`
- `fix(tv3): fix D2 division-by-zero guard when upstream occupancy is zero`
- `test(tv5): add unit tests for incident-level DR and MTTD metrics`
- `docs(lead): update DATA_CONTRACT with vsl_comparison schema`

---

## 3. Quy Trình Mở Pull Request (PR) & Review

Trước khi tạo PR vào nhánh `dev`, thành viên **bắt buộc** thực hiện 3 bước:
1. Chạy kiểm thử hợp đồng dữ liệu:
   ```powershell
   pytest -v
   ```
2. Không commit file rác (`.venv/`, `__pycache__/`, file XML nặng hàng trăm MB trong `data/raw/`).
3. Điền đầy đủ mẫu **Pull Request Template** và gán Reviewer là **Leader Phan Thanh Tùng**.

GitHub Actions CI (`.github/workflows/ci.yml`) sẽ tự động chạy `pytest`. PR chỉ được merge vào `dev` khi **CI báo xanh (Passed)** và được Leader duyệt.
