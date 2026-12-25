import numpy as np
import pytest

from core.kieu import Mang
from core.tham_thau import chay_newman_ziff


def test_newman_ziff_tren_mang_khong_co_canh():
    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    kq = chay_newman_ziff(mang, 42)

    assert kq.so_canh_da_them == []
    assert kq.kich_thuoc_lon_nhat == []
    assert kq.do_nhay == []
    assert kq.nguong is None


def test_newman_ziff_tren_mang_chi_co_mot_canh():
    mang = Mang(
        so_dinh=2,
        dau=np.array([0, 1, 2], dtype=np.int64),
        ke=np.array([1, 0], dtype=np.int64),
    )

    kq = chay_newman_ziff(mang, 42)

    assert kq.so_canh_da_them == [1]
    assert kq.kich_thuoc_lon_nhat == [2]
    assert kq.do_nhay == pytest.approx([0.0])
    assert kq.nguong == 1.0


def test_newman_ziff_tinh_dung_do_nhay():
    # Mang gom hai canh roi nhau: (0, 1) va (2, 3).
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        ke=np.array([1, 0, 3, 2], dtype=np.int64),
    )

    kq = chay_newman_ziff(mang, 42)

    assert kq.so_canh_da_them == [1, 2]
    assert kq.kich_thuoc_lon_nhat == [2, 2]
    assert kq.do_nhay == pytest.approx([0.5, 1.0])
    assert kq.nguong == 1.0


def test_newman_ziff_tinh_deterministic():
    # Mang hinh vuong co 4 canh.
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 2, 4, 6, 8], dtype=np.int64),
        ke=np.array([1, 3, 0, 2, 1, 3, 0, 2], dtype=np.int64),
    )

    kq_1 = chay_newman_ziff(mang, 123)
    kq_2 = chay_newman_ziff(mang, 123)

    assert kq_1 == kq_2


def test_newman_ziff_tu_choi_mang_khong_hop_le():
    mang = Mang(
        so_dinh=0,
        dau=np.array([0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    with pytest.raises(ValueError):
        chay_newman_ziff(mang, 42)
