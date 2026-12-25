from pathlib import Path

import numpy as np
import pytest

from app.chi_so import tinh_chi_so_mang
from app.mang_that import (
    chuyen_sang_mang,
    doc_canh_tu_van_ban,
    doc_danh_sach_canh,
    tu_canh,
)
from core.sir import chay_sir


def test_chi_so_do_thi_rong_va_mot_dinh() -> None:
    rong = tinh_chi_so_mang(0, [])
    assert rong.so_dinh == 0
    assert rong.so_canh == 0
    assert rong.bac_trung_binh == 0.0
    assert rong.phan_bo_bac == {}
    assert rong.he_so_phan_cum == 0.0
    assert rong.duong_kinh == 0
    assert rong.lien_thong is True
    assert rong.duong_kinh_tren_thanh_phan_lon_nhat is False
    assert rong.kich_thuoc_thanh_phan_lon_nhat == 0

    mot = tinh_chi_so_mang(1, [])
    assert mot.so_dinh == 1
    assert mot.so_canh == 0
    assert mot.phan_bo_bac == {0: 1}
    assert mot.duong_kinh == 0
    assert mot.lien_thong is True
    assert mot.duong_kinh_tren_thanh_phan_lon_nhat is False
    assert mot.kich_thuoc_thanh_phan_lon_nhat == 1


def test_chi_so_k4_va_p4() -> None:
    canh_k4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    k4 = tinh_chi_so_mang(4, canh_k4)
    assert k4.so_canh == 6
    assert k4.bac_trung_binh == pytest.approx(3.0)
    assert k4.phan_bo_bac == {3: 4}
    assert k4.he_so_phan_cum == pytest.approx(1.0)
    assert k4.duong_kinh == 1
    assert k4.lien_thong is True
    assert k4.duong_kinh_tren_thanh_phan_lon_nhat is False
    assert k4.kich_thuoc_thanh_phan_lon_nhat == 4

    canh_p4 = [(0, 1), (1, 2), (2, 3)]
    p4 = tinh_chi_so_mang(4, canh_p4)
    assert p4.so_canh == 3
    assert p4.bac_trung_binh == pytest.approx(1.5)
    assert p4.phan_bo_bac == {1: 2, 2: 2}
    assert p4.he_so_phan_cum == pytest.approx(0.0)
    assert p4.duong_kinh == 3
    assert p4.lien_thong is True


def test_chi_so_khong_lien_thong_va_bo_khuyen_canh_trung() -> None:
    # P4 (0-1-2-3) + K3 (4-5-6) + khuyen va canh trung
    canh = [
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 1),
        (1, 1),
        (4, 5),
        (5, 6),
        (4, 6),
    ]
    cs = tinh_chi_so_mang(7, canh)
    assert cs.so_canh == 6
    assert cs.lien_thong is False
    assert cs.duong_kinh_tren_thanh_phan_lon_nhat is True
    assert cs.kich_thuoc_thanh_phan_lon_nhat == 4
    assert cs.duong_kinh == 3


def test_chi_so_dau_vao_sai() -> None:
    with pytest.raises(ValueError, match="khong am"):
        tinh_chi_so_mang(-1, [])

    with pytest.raises(ValueError, match="khong hop le"):
        tinh_chi_so_mang(3, [(0, 3)])


def test_doc_canh_dinh_dang_snap() -> None:
    noi_dung = """
    # Directed/undirected graph
    % Comment line
    10 20
    20 10
    10 10
    20 35
    35 100
    """
    dl = doc_canh_tu_van_ban(noi_dung)
    assert dl.so_dinh == 4
    assert dl.anh_xa_dinh == {"10": 0, "20": 1, "35": 2, "100": 3}
    assert dl.canh == [(0, 1), (1, 2), (2, 3)]

    cs = tinh_chi_so_mang(dl.so_dinh, dl.canh)
    assert cs.duong_kinh == 3
    assert cs.lien_thong is True


def test_doc_canh_sociopatterns_va_csv(tmp_path: Path) -> None:
    duong_dan_sp = tmp_path / "sociopatterns.txt"
    duong_dan_sp.write_text(
        "100 501 502\n120 502 501\n140 502 502\n160 502 503\n",
        encoding="utf-8",
    )
    dl_sp = doc_danh_sach_canh(duong_dan_sp, cot_u=1, cot_v=2)
    assert dl_sp.so_dinh == 3
    assert dl_sp.canh == [(0, 1), (1, 2)]

    duong_dan_csv = tmp_path / "edges.csv"
    duong_dan_csv.write_text(
        "source,target\nA,B\nB,C\nC,A\nA,A\n",
        encoding="utf-8",
    )
    dl_csv = doc_danh_sach_canh(duong_dan_csv, bo_dong_dau=True, dau_phan_cach=",")
    assert dl_csv.so_dinh == 3
    assert dl_csv.canh == [(0, 1), (0, 2), (1, 2)]

    cs = tinh_chi_so_mang(dl_csv.so_dinh, dl_csv.canh)
    assert cs.he_so_phan_cum == pytest.approx(1.0)
    assert cs.duong_kinh == 1


def test_doc_canh_dau_vao_sai() -> None:
    with pytest.raises(ValueError, match="khong am"):
        doc_canh_tu_van_ban("1 2\n", cot_u=-1, cot_v=0)

    with pytest.raises(ValueError, match="khac nhau"):
        doc_canh_tu_van_ban("1 2\n", cot_u=1, cot_v=1)

    with pytest.raises(ValueError, match="khong du cot"):
        doc_canh_tu_van_ban("1\n")


def test_tu_canh_va_chuyen_sang_mang() -> None:
    mang_rong = tu_canh(0, [])
    assert mang_rong.so_dinh == 0
    assert mang_rong.dau.tolist() == [0]
    assert len(mang_rong.ke) == 0

    dl = doc_canh_tu_van_ban("10 20\n20 10\n10 10\n20 30\n30 10\n")
    mang = chuyen_sang_mang(dl)
    assert mang.so_dinh == 3
    assert mang.dau.tolist() == [0, 2, 4, 6]
    assert mang.ke.tolist() == [1, 2, 0, 2, 0, 1]

    kq = chay_sir(mang, beta=0.5, gamma=0.3, dinh_nhiem_ban_dau=[0], so_buoc=10, seed=7)
    assert np.all(kq.S + kq.I + kq.R == 3)

    with pytest.raises(ValueError, match="khong am"):
        tu_canh(-1, [])
    with pytest.raises(ValueError, match="khong hop le"):
        tu_canh(2, [(0, 2)])
