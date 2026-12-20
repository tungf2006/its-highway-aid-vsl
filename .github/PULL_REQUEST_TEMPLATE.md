## Mô tả thay đổi
- **Thành viên:** TV ___ (Họ tên)
- **Module:** `src/tv___/`
- **Issue liên quan:** Closes #___
- **Tóm tắt thay đổi:**
  - ...

## Checklist bắt buộc trước khi gửi Leader review
- [ ] Chỉ chỉnh sửa trong thư mục module được phân công (không tự ý đổi `src/common/`, `configs/` hoặc `docs/DATA_CONTRACT.md`).
- [ ] Đã chạy `ruff check src scripts tests streamlit_app.py` (0 lỗi).
- [ ] Đã chạy `ruff format --check src scripts tests streamlit_app.py` (đúng format).
- [ ] Đã chạy `mypy src scripts streamlit_app.py` (0 lỗi typing).
- [ ] Đã chạy `pytest -v` trên máy local và **100% PASS**.
- [ ] Nếu cập nhật dữ liệu/mô hình, đã chạy `python scripts/run_full_evaluation.py --strict-all-models` và kiểm tra `experiment_manifest.json`.
- [ ] Output CSV (nếu có) tuân thủ đúng `docs/DATA_CONTRACT.md`.
- [ ] Không commit file tạm, `.venv/`, `__pycache__/` hoặc file XML/CSV dung lượng lớn.
- [ ] Đã cập nhật ghi chú / kết quả thử nghiệm (ảnh biểu đồ hoặc log số liệu) bên dưới.

## Kết quả kiểm thử / Minh chứng
```text
(Dán output pytest / ruff / mypy hoặc log chạy thử vào đây)
```
