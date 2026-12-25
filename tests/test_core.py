import numpy as np

from core.kieu import Mang
from core.mang import sinh_er
from core.sir import chay_sir


def test_sinh_er_truong_hop_mang_rong_va_mang_day_du():
    mang_rong = sinh_er(10, 0.0, 42)
    assert mang_rong.so_dinh == 10
    assert len(mang_rong.ke) == 0

    mang_day = sinh_er(5, 1.0, 42)
    assert mang_day.so_dinh == 5
    assert len(mang_day.ke) == 20


def test_sinh_er_tinh_deterministic_va_cau_truc_csr():
    mang_1 = sinh_er(100, 0.1, 123)
    mang_2 = sinh_er(100, 0.1, 123)

    assert np.array_equal(mang_1.dau, mang_2.dau)
    assert np.array_equal(mang_1.ke, mang_2.ke)

    for u in range(mang_1.so_dinh):
        hang_xom = mang_1.ke[mang_1.dau[u]:mang_1.dau[u + 1]]
        assert u not in hang_xom

        for v in hang_xom:
            hang_xom_v = mang_1.ke[mang_1.dau[v]:mang_1.dau[v + 1]]
            assert u in hang_xom_v


def test_sir_tren_mang_khong_co_canh():
    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    kq = chay_sir(mang, 0.5, 0.5, [0], 5, 42)

    assert np.array_equal(kq.S, [2, 2, 2, 2, 2, 2])
    assert kq.S[0] + kq.I[0] + kq.R[0] == 3
    assert np.all(kq.S + kq.I + kq.R == 3)


def test_sir_lay_nhiem_va_bao_toan_dan_so():
    mang = Mang(
        so_dinh=2,
        dau=np.array([0, 1, 2], dtype=np.int64),
        ke=np.array([1, 0], dtype=np.int64),
    )

    kq = chay_sir(mang, 1.0, 0.0, [0], 2, 42)

    assert np.array_equal(kq.S, [1, 0, 0])
    assert np.array_equal(kq.I, [1, 2, 2])
    assert np.array_equal(kq.R, [0, 0, 0])
    assert np.all(kq.S + kq.I + kq.R == 2)
