# EpiNet: mô phỏng lây nhiễm và chiến lược tiêm chủng trên mạng

Bài tập dự án của nhóm 16, học phần CSE3003 - Toán rời rạc, Trường Đại học Việt Nhật, ĐHQGHN (Đề tài 19).

EpiNet mô phỏng dịch bệnh lây lan trên mạng tiếp xúc theo mô hình SIR, rồi so sánh các chiến lược tiêm chủng khi số liều vaccine có hạn.

**Câu hỏi chính:** với k liều vaccine, tiêm cho ai thì số người từng nhiễm là ít nhất, trên từng loại mạng?

## Chức năng

- Sinh mạng Erdős–Rényi, Watts–Strogatz và Barabási–Albert
- Mô phỏng SIR và SEIR, có hoạt cảnh lây lan và đường cong dịch theo thời gian
- Năm chiến lược tiêm chủng: ngẫu nhiên, theo bậc, theo độ trung gian, theo đỉnh cắt, tiêm cho láng giềng
- Biểu đồ so sánh các chiến lược theo số liều

Dự án đang được phát triển. Hiện phần mô phỏng chạy trên trình duyệt; lõi Python và API đang được xây dựng.

## Công nghệ

- Lõi mô phỏng: Python 3.12, NumPy, NetworkX, Numba
- API: FastAPI
- Giao diện: HTML, JavaScript, Chart.js
- Kiểm thử: pytest, Hypothesis, mypy, Ruff, GitHub Actions
- Chứng minh hình thức: Lean 4 (dự kiến)

## Cài đặt

Cần có [Git](https://git-scm.com) và [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cmai118/Toan-roi-rac-de-19-cute.git epinet
cd epinet
uv sync
```

## Chạy ứng dụng

```bash
uv run python -m uvicorn app.main:app --app-dir src --reload
```

- Giao diện: http://127.0.0.1:8000
- Tài liệu API: http://127.0.0.1:8000/docs

## Kiểm thử

```bash
uv run python -m pytest
```

## Cấu trúc thư mục

```
src/app/     API FastAPI
src/core/    Lõi mô phỏng và thuật toán
tests/       Kiểm thử
web/         Giao diện
```

## Thành viên

| Thành viên | Phụ trách |
|---|---|
| Thu Trang | Toán, hình thức hóa bằng Lean 4, điều phối |
| Minh Trâm | Lõi thuật toán |
| Chi Mai | Sản phẩm và kỹ thuật |
