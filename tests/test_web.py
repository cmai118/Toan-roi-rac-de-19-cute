from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_web_nap_katex() -> None:
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "katex.min.css" in html
    assert "auto-render.min.js" in html
    assert "renderMathInElement" in html


def test_web_sua_noi_dung_t3_va_t6() -> None:
    html = client.get("/").text
    assert "1 - e^{-\\beta/\\gamma}" not in html
    assert "\\gamma = 1" in html
    assert "đảm bảo tham lam đạt $1 - 1/e$" not in html
    assert "<strong>không</strong> có tính dưới môđun" in html
    assert "<strong>không</strong> có bảo đảm tỷ lệ xấp xỉ $1 - 1/e$" in html


def test_web_ten_mang_tab2_va_trang_thai_reset() -> None:
    html = client.get("/").text.replace("\r\n", "\n")
    assert "graph.type = type;" in html
    assert "const type = graph.type || 'BA';" in html
    assert "const netType = graph.type || 'BA';" in html
    assert (
        "function resetSimulation() {\n"
        "            stopPlay();\n"
        "            document.getElementById('sim-status-badge').textContent = "
        "'Sẵn sàng';"
    ) in html


def test_web_lean_api_va_tab_nhieu_lop() -> None:
    html = client.get("/").text
    assert "theorem T1_handshaking" in html
    assert "sorry" not in html.split('id="lean-code"')[1].split("</pre>")[0]
    assert "fetch('/simulate'" in html
    assert "fetch('/simulate/multilayer'" in html
    assert 'id="tab-4"' in html
    assert 'id="tab-btn-4"' in html


def test_web_do_thi_3d_va_2d() -> None:
    html = client.get("/").text
    assert 'id="btn-view-3d"' in html
    assert 'id="btn-view-2d"' in html
    assert 'id="btn-auto-rotate"' in html
    assert "function setViewMode(" in html
    assert "function toggleAutoRotate(" in html
    assert "function computeForceLayout(" in html


def test_web_phong_cach_tap_chi_va_tuong_tac_moi() -> None:
    html = client.get("/").text
    assert "Newsreader" in html
    assert "#F7F5F0" in html
    assert "function applyPreset(" in html
    assert "function setClickMode(" in html
    assert 'value="HOSPITAL"' in html
    assert "🚀" not in html
    assert "📊" not in html
    assert "💡" not in html
