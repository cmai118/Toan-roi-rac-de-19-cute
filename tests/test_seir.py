import numpy as np
import pytest

from core.kieu import Mang
from core.seir import chay_seir


def tao_mang_chuoi() -> Mang:
    return Mang(
        so_dinh=3,
        dau=np.array([0, 1, 3, 4], dtype=np.int64),
        ke=np.array([1, 0, 2, 1], dtype=np.int64),
    )


def test_seir_chuyen_trang_thai_dung_thu_tu():
    mang = tao_mang_chuoi()

    kq = chay_seir(mang, 1.0, 1.0, 0.0, [0], 3, 42)

    assert np.array_equal(kq.S, [2, 1, 1, 0])
    assert np.array_equal(kq.E, [0, 1, 0, 1])
    assert np.array_equal(kq.I, [1, 1, 2, 2])
    assert np.array_equal(kq.R, [0, 0, 0, 0])


def test_seir_tren_mang_khong_co_canh():
    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    kq = chay_seir(mang, 0.5, 0.5, 0.5, [0], 5, 42)

    assert np.all(kq.S + kq.E + kq.I + kq.R == 3)
    assert np.all(kq.S == 2)


def test_seir_bao_toan_dan_so():
    mang = tao_mang_chuoi()

    kq = chay_seir(mang, 0.4, 0.3, 0.2, [0], 20, 42)

    assert np.all(kq.S + kq.E + kq.I + kq.R == 3)


def test_seir_tinh_deterministic():
    mang = tao_mang_chuoi()

    kq_1 = chay_seir(mang, 0.5, 0.5, 0.5, [0], 10, 123)
    kq_2 = chay_seir(mang, 0.5, 0.5, 0.5, [0], 10, 123)

    assert np.array_equal(kq_1.S, kq_2.S)
    assert np.array_equal(kq_1.E, kq_2.E)
    assert np.array_equal(kq_1.I, kq_2.I)
    assert np.array_equal(kq_1.R, kq_2.R)


@pytest.mark.parametrize(
    ("beta", "sigma", "gamma"),
    [
        (-0.1, 0.5, 0.5),
        (1.1, 0.5, 0.5),
        (0.5, -0.1, 0.5),
        (0.5, 1.1, 0.5),
        (0.5, 0.5, -0.1),
        (0.5, 0.5, 1.1),
    ],
)
def test_seir_tu_choi_xac_suat_khong_hop_le(
    beta: float,
    sigma: float,
    gamma: float,
) -> None:
    with pytest.raises(ValueError):
        chay_seir(tao_mang_chuoi(), beta, sigma, gamma, [0], 5, 42)


def test_seir_tu_choi_so_buoc_am():
    with pytest.raises(ValueError):
        chay_seir(tao_mang_chuoi(), 0.5, 0.5, 0.5, [0], -1, 42)


def test_seir_tu_choi_dinh_nhiem_khong_hop_le():
    with pytest.raises(ValueError):
        chay_seir(tao_mang_chuoi(), 0.5, 0.5, 0.5, [3], 5, 42)


def test_seir_tu_choi_dinh_nhiem_trung_lap():
    with pytest.raises(ValueError):
        chay_seir(tao_mang_chuoi(), 0.5, 0.5, 0.5, [0, 0], 5, 42)
