# EpiNet: mô phỏng lây nhiễm và chiến lược tiêm chủng trên mạng

Bài tập dự án của nhóm 16, học phần CSE3003 - Toán rời rạc, Trường Đại học Việt Nhật, ĐHQGHN (Đề tài 19).

EpiNet mô phỏng dịch bệnh lây lan trên mạng tiếp xúc theo mô hình SIR/SEIR, rồi so sánh các chiến lược tiêm chủng khi số liều vaccine có hạn.

**Câu hỏi chính:** với k liều vaccine, tiêm cho ai thì số người từng nhiễm là ít nhất, trên từng loại mạng?

## Chức năng

- Sinh mạng Erdős–Rényi (Batagelj–Brandes), Watts–Strogatz và Barabási–Albert lưu dạng CSR (`src/core/mang.py`)
- Mô phỏng SIR rời rạc, SEIR rời rạc, SIR thời gian liên tục (Gillespie) và mô hình mạng 3 lớp gia đình / trường học / nơi làm việc (`src/core/`)
- Chiến lược tiêm chủng: ngẫu nhiên, theo bậc, theo độ trung gian (Brandes), theo đỉnh cắt (Tarjan không đệ quy), tiêm cho láng giềng, tham lam và CELF
- Thẩm thấu cạnh Newman–Ziff với Union-Find hợp theo hạng và nén đường (`src/core/tham_thau.py`)
- API FastAPI (`src/app/api.py`): `POST /network`, `POST /vaccinate`, `POST /simulate`, `POST /simulate/multilayer`, `POST /network/edgelist`
- Giao diện web (`web/index.html`): hoạt cảnh lây lan trực tiếp, gọi API lấy đường cong trung bình + dải tin cậy 95%, so sánh các chiến lược theo số liều, tab mạng 3 lớp (T7) và tab lý thuyết hiển thị công thức bằng KaTeX
- Đọc & tính chỉ số cho mạng thật từ SocioPatterns và SNAP (`data/`, `src/app/mang_that.py`, `src/app/chi_so.py`)
- Đối chứng mô phỏng với thư viện EoN bằng kiểm định Kolmogorov–Smirnov (`scripts/doi_chung.py`, `scripts/kiem_tra_eon.py`)
- Chứng minh hình thức bằng Lean 4: hoàn tất định lý bắt tay `T1_handshaking` không còn `sorry` (`lean/EpinetLean/Theorems.lean`)

## Công nghệ

- Lõi mô phỏng: Python 3.12, NumPy, NetworkX, Numba
- API: FastAPI, Pydantic, Uvicorn
- Giao diện: HTML, JavaScript, Tailwind CSS, Chart.js, KaTeX
- Kiểm thử & đối chứng: pytest, Hypothesis, mypy (`strict`), Ruff, EoN, SciPy, GitHub Actions
- Chứng minh hình thức: Lean 4 (Mathlib)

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

## Kiểm thử & Script thực nghiệm

```bash
uv run python -m pytest --cov=src
uv run python -m ruff check .
uv run python -m mypy src

# Đối chứng SIR rời rạc (gamma = 1) với EoN.basic_discrete_SIR
uv run python scripts/doi_chung.py

# Đối chứng SIR liên tục với EoN.fast_SIR
uv run python scripts/kiem_tra_eon.py

# Phân tích 2 bộ dữ liệu mạng thật (SocioPatterns & SNAP)
uv run python scripts/kiem_tra_mang_that.py
```

## Cấu trúc thư mục

```
src/app/     API FastAPI, tính chỉ số mạng và đọc mạng thật
src/core/    Lõi mô phỏng, sinh mạng CSR, chiến lược tiêm chủng, mạng nhiều lớp
tests/       Kiểm thử đơn vị và kiểm thử API
web/         Giao diện web (HTML/JS/Chart.js/KaTeX)
lean/        Chứng minh hình thức bằng Lean 4
docs/        Chứng minh toán học T1–T6
scripts/     Script đối chứng EoN, mạng thật và thí nghiệm CELF
data/        Dữ liệu mạng thật (SocioPatterns Hospital, SNAP ego-Facebook)
results/     Kết quả thực nghiệm JSON
```

## Thành viên

| Thành viên | Phụ trách |
|---|---|
| Thu Trang | Toán (T1–T6), hình thức hóa bằng Lean 4, thực nghiệm N3/N4, báo cáo & slide |
| Minh Trâm | Lõi thuật toán (T0–T6), benchmark N1 |
| Chi Mai | Sản phẩm & kỹ thuật (M0–M5), mạng nhiều lớp (T7), API, web, mạng thật, đối chứng EoN rời rạc |
