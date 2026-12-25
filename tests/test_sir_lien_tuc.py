import numpy as np
import pytest

from core.kieu import Mang
from core.sir_lien_tuc import chay_sir_lien_tuc


def tao_mang_chuoi() -> Mang:
    return Mang(
        so_dinh=3,
        dau=np.array([0, 1, 3, 4], dtype=np.int64),
        ke=np.array([1, 0, 2, 1], dtype=np.int64),
    )


def test_sir_lien_tuc_khong_lay_khi_beta_bang_khong():
    kq = chay_sir_lien_tuc(tao_mang_chuoi(), 0.0, 1.0, [0], 42)

    assert kq.tong_so_nhiem == 1
    assert kq.thoi_gian_ket_thuc > 0.0


def test_sir_lien_tuc_khong_hoi_phuc():
    kq = chay_sir_lien_tuc(tao_mang_chuoi(), 1.0, 0.0, [0], 42)

    assert kq.tong_so_nhiem == 3
    assert kq.thoi_gian_ket_thuc > 0.0


def test_sir_lien_tuc_mang_khong_co_canh():
    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    kq = chay_sir_lien_tuc(mang, 1.0, 1.0, [0], 42)

    assert kq.tong_so_nhiem == 1
    assert kq.thoi_gian_ket_thuc > 0.0


def test_sir_lien_tuc_tat_ca_dinh_ban_dau_deu_nhiem():
    kq = chay_sir_lien_tuc(tao_mang_chuoi(), 1.0, 1.0, [0, 1, 2], 42)

    assert kq.tong_so_nhiem == 3
    assert kq.thoi_gian_ket_thuc > 0.0


def test_sir_lien_tuc_khong_co_dinh_nhiem_ban_dau():
    kq = chay_sir_lien_tuc(tao_mang_chuoi(), 1.0, 1.0, [], 42)

    assert kq.tong_so_nhiem == 0
    assert kq.thoi_gian_ket_thuc == 0.0


def test_sir_lien_tuc_tinh_deterministic():
    kq_1 = chay_sir_lien_tuc(tao_mang_chuoi(), 0.5, 0.3, [0], 123)
    kq_2 = chay_sir_lien_tuc(tao_mang_chuoi(), 0.5, 0.3, [0], 123)

    assert kq_1 == kq_2


@pytest.mark.parametrize(
    ("beta", "gamma"),
    [
        (-0.1, 0.5),
        (0.5, -0.1),
        (float("inf"), 0.5),
        (0.5, float("inf")),
        (float("nan"), 0.5),
        (0.5, float("nan")),
    ],
)
def test_sir_lien_tuc_tu_choi_toc_do_khong_hop_le(
    beta: float,
    gamma: float,
) -> None:
    with pytest.raises(ValueError):
        chay_sir_lien_tuc(tao_mang_chuoi(), beta, gamma, [0], 42)


def test_sir_lien_tuc_tu_choi_dinh_nhiem_khong_hop_le():
    with pytest.raises(ValueError):
        chay_sir_lien_tuc(tao_mang_chuoi(), 0.5, 0.5, [3], 42)


def test_sir_lien_tuc_tu_choi_dinh_nhiem_trung_lap():
    with pytest.raises(ValueError):
        chay_sir_lien_tuc(tao_mang_chuoi(), 0.5, 0.5, [0, 0], 42)
