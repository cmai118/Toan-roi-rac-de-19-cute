import numpy as np
import pytest

from core.kieu import Mang
from core.muc_tieu_tiem import chay_sir_co_tiem, tinh_so_dinh_duoc_cuu


@pytest.fixture
def mang_duong_di() -> Mang:
    return Mang(
        so_dinh=3,
        dau=np.array([0, 1, 3, 4], dtype=np.int64),
        ke=np.array([1, 0, 2, 1], dtype=np.int64),
    )


def test_vaccine_chan_lay_lan(mang_duong_di: Mang) -> None:
    ket_qua = chay_sir_co_tiem(
        mang_duong_di, 1.0, 0.0, [0], [1], 3, 42
    )

    assert ket_qua.I[-1] == 1
    assert ket_qua.S[-1] == 1
    assert ket_qua.R[-1] == 0


def test_khong_tiem_thi_benh_lay_het(mang_duong_di: Mang) -> None:
    ket_qua = chay_sir_co_tiem(
        mang_duong_di, 1.0, 0.0, [0], [], 3, 42
    )

    assert ket_qua.I[-1] == 3


def test_vaccine_khong_bi_tinh_la_nguoi_nhiem(
    mang_duong_di: Mang,
) -> None:
    ket_qua = chay_sir_co_tiem(
        mang_duong_di, 0.0, 0.0, [0], [1], 0, 42
    )

    assert ket_qua.S[0] + ket_qua.I[0] + ket_qua.R[0] == 2


def test_khong_cho_phep_vua_nhiem_vua_tiem(
    mang_duong_di: Mang,
) -> None:
    with pytest.raises(ValueError):
        chay_sir_co_tiem(
            mang_duong_di, 0.5, 0.5, [0], [0], 3, 42
        )


def test_khong_cho_phep_dinh_tiem_khong_hop_le(
    mang_duong_di: Mang,
) -> None:
    with pytest.raises(ValueError):
        chay_sir_co_tiem(
            mang_duong_di, 0.5, 0.5, [0], [3], 3, 42
        )


def test_khong_tiem_thi_so_dinh_duoc_cuu_bang_khong(
    mang_duong_di: Mang,
) -> None:
    ket_qua = tinh_so_dinh_duoc_cuu(
        mang_duong_di, 0.5, 0.5, [0], [], 5, [11, 22, 33]
    )

    assert ket_qua == 0.0


def test_tu_choi_danh_sach_seed_rong(mang_duong_di: Mang) -> None:
    with pytest.raises(ValueError):
        tinh_so_dinh_duoc_cuu(
            mang_duong_di, 0.5, 0.5, [0], [], 5, []
        )

def test_ham_muc_tieu_moi_khop_ham_cu(mang_duong_di: Mang) -> None:
    from core.muc_tieu_tiem import (
        tao_ham_muc_tieu_tiem,
        tinh_so_dinh_duoc_cuu,
    )

    tham_so = {
        "mang": mang_duong_di,
        "beta": 1.0,
        "gamma": 0.0,
        "dinh_nhiem_ban_dau": [0],
        "so_buoc": 2,
        "cac_seed": [11, 22, 33],
    }

    muc_tieu = tao_ham_muc_tieu_tiem(**tham_so)

    ket_qua_moi = muc_tieu([1])
    ket_qua_cu = tinh_so_dinh_duoc_cuu(
        **tham_so,
        dinh_da_tiem=[1],
    )

    assert ket_qua_moi == ket_qua_cu


def test_ham_muc_tieu_moi_khong_tiem_bang_khong(
    mang_duong_di: Mang,
) -> None:
    from core.muc_tieu_tiem import tao_ham_muc_tieu_tiem

    muc_tieu = tao_ham_muc_tieu_tiem(
        mang=mang_duong_di,
        beta=1.0,
        gamma=0.0,
        dinh_nhiem_ban_dau=[0],
        so_buoc=2,
        cac_seed=[11, 22, 33],
    )

    assert muc_tieu([]) == 0.0


def test_ham_muc_tieu_moi_tu_choi_seed_rong(
    mang_duong_di: Mang,
) -> None:
    from core.muc_tieu_tiem import tao_ham_muc_tieu_tiem

    with pytest.raises(ValueError):
        tao_ham_muc_tieu_tiem(
            mang=mang_duong_di,
            beta=1.0,
            gamma=0.0,
            dinh_nhiem_ban_dau=[0],
            so_buoc=2,
            cac_seed=[],
        )
