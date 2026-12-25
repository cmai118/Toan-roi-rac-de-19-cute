import numpy as np
import pytest

from core.kieu import Mang
from core.mang import sinh_ba
from core.muc_tieu_tiem import chay_sir_co_tiem


def chay_sir_python_goc(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    dinh_da_tiem: list[int],
    so_buoc: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lay_lan = rng.random((so_buoc, len(mang.ke)))
    phuc_hoi = rng.random((so_buoc, mang.so_dinh))

    trang_thai = np.zeros(mang.so_dinh, dtype=np.int8)
    trang_thai[dinh_nhiem_ban_dau] = 1
    trang_thai[dinh_da_tiem] = 3

    S = np.zeros(so_buoc + 1, dtype=np.int64)
    I = np.zeros(so_buoc + 1, dtype=np.int64)
    R = np.zeros(so_buoc + 1, dtype=np.int64)

    def ghi_nhan(buoc: int) -> None:
        S[buoc] = np.count_nonzero(trang_thai == 0)
        I[buoc] = np.count_nonzero(trang_thai == 1)
        R[buoc] = np.count_nonzero(trang_thai == 2)

    ghi_nhan(0)

    for buoc in range(1, so_buoc + 1):
        dang_nhiem = np.flatnonzero(trang_thai == 1)
        moi_nhiem = np.zeros(mang.so_dinh, dtype=bool)

        for u in dang_nhiem:
            bat_dau = int(mang.dau[u])
            ket_thuc = int(mang.dau[u + 1])
            hang_xom = mang.ke[bat_dau:ket_thuc]
            nhay_cam = trang_thai[hang_xom] == 0

            if np.any(nhay_cam):
                phep_thu = lay_lan[
                    buoc - 1, bat_dau:ket_thuc
                ][nhay_cam]
                bi_lay = phep_thu < beta
                moi_nhiem[hang_xom[nhay_cam][bi_lay]] = True

        if len(dang_nhiem) > 0:
            hoi_phuc = phuc_hoi[buoc - 1, dang_nhiem] < gamma
            trang_thai[dang_nhiem[hoi_phuc]] = 2

        trang_thai[moi_nhiem] = 1
        ghi_nhan(buoc)

    return S, I, R


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize(
    ("beta", "gamma", "dinh_da_tiem"),
    [
        (0.15, 0.3, []),
        (0.5, 0.2, [1, 5, 10]),
        (1.0, 0.0, [2, 8]),
        (0.0, 1.0, []),
    ],
)
def test_numba_khop_python_goc(
    seed: int,
    beta: float,
    gamma: float,
    dinh_da_tiem: list[int],
) -> None:
    mang = sinh_ba(50, 2, 42)

    numba = chay_sir_co_tiem(
        mang, beta, gamma, [0], dinh_da_tiem, 30, seed
    )
    python = chay_sir_python_goc(
        mang, beta, gamma, [0], dinh_da_tiem, 30, seed
    )

    assert np.array_equal(numba.S, python[0])
    assert np.array_equal(numba.I, python[1])
    assert np.array_equal(numba.R, python[2])
