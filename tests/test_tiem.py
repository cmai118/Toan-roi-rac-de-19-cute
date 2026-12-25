import numpy as np
import pytest

from core.kieu import Mang
from core.tiem import chon_nguoi_tiem


def tao_mang_hinh_sao() -> Mang:
    return Mang(
        so_dinh=5,
        dau=np.array([0, 4, 5, 6, 7, 8], dtype=np.int64),
        ke=np.array([1, 2, 3, 4, 0, 0, 0, 0], dtype=np.int64),
    )


def tao_mang_rong(n: int) -> Mang:
    return Mang(
        so_dinh=n,
        dau=np.zeros(n + 1, dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )


def test_random_chon_du_k_dinh_khac_nhau():
    mang = tao_mang_hinh_sao()

    ket_qua = chon_nguoi_tiem(mang, "random", 3, 42)

    assert len(ket_qua) == 3
    assert len(set(ket_qua)) == 3
    assert all(0 <= u < mang.so_dinh for u in ket_qua)


def test_degree_chon_dinh_co_bac_cao_nhat():
    mang = tao_mang_hinh_sao()

    ket_qua = chon_nguoi_tiem(mang, "degree", 3, 42)

    assert ket_qua == [0, 1, 2]


def test_acquaintance_chon_du_k_dinh_khac_nhau():
    mang = tao_mang_hinh_sao()

    ket_qua = chon_nguoi_tiem(mang, "acquaintance", 4, 42)

    assert len(ket_qua) == 4
    assert len(set(ket_qua)) == 4
    assert all(0 <= u < mang.so_dinh for u in ket_qua)


def test_cung_seed_cho_ket_qua_giong_nhau():
    mang = tao_mang_hinh_sao()

    for cach in ("random", "degree", "acquaintance"):
        kq_1 = chon_nguoi_tiem(mang, cach, 3, 123)
        kq_2 = chon_nguoi_tiem(mang, cach, 3, 123)

        assert kq_1 == kq_2


def test_acquaintance_xu_ly_mang_khong_co_canh():
    mang = tao_mang_rong(5)

    ket_qua = chon_nguoi_tiem(mang, "acquaintance", 5, 42)

    assert len(ket_qua) == 5
    assert len(set(ket_qua)) == 5
    assert set(ket_qua) == set(range(5))


def test_chon_k_bang_0_va_mang_khong_co_dinh():
    mang = tao_mang_rong(0)

    assert chon_nguoi_tiem(mang, "random", 0, 42) == []
    assert chon_nguoi_tiem(mang, "degree", 0, 42) == []
    assert chon_nguoi_tiem(mang, "acquaintance", 0, 42) == []


def test_chon_nguoi_tiem_bao_loi_khi_dau_vao_khong_hop_le():
    mang = tao_mang_hinh_sao()

    with pytest.raises(ValueError):
        chon_nguoi_tiem(mang, "random", -1, 42)

    with pytest.raises(ValueError):
        chon_nguoi_tiem(mang, "random", 6, 42)

    with pytest.raises(ValueError):
        chon_nguoi_tiem(mang, "invalid", 2, 42)  # type: ignore[arg-type]
