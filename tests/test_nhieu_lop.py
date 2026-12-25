from __future__ import annotations

import numpy as np
import pytest

from core.nhieu_lop import (
    chay_sir_nhieu_lop,
    sinh_mang_nhieu_lop,
    thong_ke_nhieu_lop,
    xac_suat_lay_gop,
)
from core.sir import chay_sir


def test_xac_suat_lay_gop() -> None:
    assert xac_suat_lay_gop([]) == 0.0
    assert xac_suat_lay_gop([0.3]) == pytest.approx(0.3)
    assert xac_suat_lay_gop([0.2, 0.5]) == pytest.approx(1.0 - 0.8 * 0.5)
    assert xac_suat_lay_gop([0.1, 0.2, 0.3]) == pytest.approx(1.0 - 0.9 * 0.8 * 0.7)
    assert xac_suat_lay_gop([0.0, 1.0, 0.4]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="beta"):
        xac_suat_lay_gop([0.2, 1.2])
    with pytest.raises(ValueError, match="beta"):
        xac_suat_lay_gop([-0.1])


def test_sinh_mang_nhieu_lop_tai_lap_va_khong_khuyen() -> None:
    m1 = sinh_mang_nhieu_lop(48, seed=7)
    m2 = sinh_mang_nhieu_lop(48, seed=7)

    for lop1, lop2 in (
        (m1.gia_dinh, m2.gia_dinh),
        (m1.truong_hoc, m2.truong_hoc),
        (m1.noi_lam_viec, m2.noi_lam_viec),
    ):
        assert lop1.so_dinh == 48
        assert np.array_equal(lop1.dau, lop2.dau)
        assert np.array_equal(lop1.ke, lop2.ke)
        for u in range(lop1.so_dinh):
            hang_xom = lop1.ke[lop1.dau[u] : lop1.dau[u + 1]]
            assert u not in hang_xom
            assert len(set(hang_xom.tolist())) == len(hang_xom)

    tk = thong_ke_nhieu_lop(m1)
    assert tk["canh_gia_dinh"] == 12 * 6  # 12 nhom x C(4, 2)
    assert tk["canh_hop_nhat"] <= (
        tk["canh_gia_dinh"] + tk["canh_truong_hoc"] + tk["canh_noi_lam_viec"]
    )
    assert tk["canh_chong_lop"] >= 0


def test_mot_lop_khop_het_chay_sir() -> None:
    mang_nl = sinh_mang_nhieu_lop(60, seed=123)
    beta = 0.35
    gamma = 0.25
    nguon = [0, 5]
    so_buoc = 25
    seed = 99

    # Chi bat lop gia dinh
    kq_gd_nl = chay_sir_nhieu_lop(
        mang_nl, beta, 0.0, 0.0, gamma, nguon, so_buoc, seed
    )
    kq_gd = chay_sir(mang_nl.gia_dinh, beta, gamma, nguon, so_buoc, seed)
    assert np.array_equal(kq_gd_nl.S, kq_gd.S)
    assert np.array_equal(kq_gd_nl.I, kq_gd.I)
    assert np.array_equal(kq_gd_nl.R, kq_gd.R)

    # Chi bat lop truong hoc
    kq_th_nl = chay_sir_nhieu_lop(
        mang_nl, 0.0, beta, 0.0, gamma, nguon, so_buoc, seed
    )
    kq_th = chay_sir(mang_nl.truong_hoc, beta, gamma, nguon, so_buoc, seed)
    assert np.array_equal(kq_th_nl.S, kq_th.S)
    assert np.array_equal(kq_th_nl.I, kq_th.I)
    assert np.array_equal(kq_th_nl.R, kq_th.R)

    # Chi bat lop noi lam viec
    kq_nlv_nl = chay_sir_nhieu_lop(
        mang_nl, 0.0, 0.0, beta, gamma, nguon, so_buoc, seed
    )
    kq_nlv = chay_sir(mang_nl.noi_lam_viec, beta, gamma, nguon, so_buoc, seed)
    assert np.array_equal(kq_nlv_nl.S, kq_nlv.S)
    assert np.array_equal(kq_nlv_nl.I, kq_nlv.I)
    assert np.array_equal(kq_nlv_nl.R, kq_nlv.R)


def test_tiem_chung_va_bao_toan_nhieu_lop() -> None:
    mang_nl = sinh_mang_nhieu_lop(40, seed=11)
    ds_tiem = [1, 2, 3, 4]
    kq = chay_sir_nhieu_lop(
        mang_nl, 0.4, 0.2, 0.15, 0.2, [0], 20, seed=5, dinh_da_tiem=ds_tiem
    )
    assert np.all(kq.S + kq.I + kq.R == 40 - len(ds_tiem))


def test_nhieu_lop_dau_vao_sai() -> None:
    with pytest.raises(ValueError, match="so_dinh"):
        sinh_mang_nhieu_lop(0, seed=1)
    with pytest.raises(ValueError, match="Kich thuoc"):
        sinh_mang_nhieu_lop(10, seed=1, co_gia_dinh=0)
    with pytest.raises(ValueError, match="Xac suat"):
        sinh_mang_nhieu_lop(10, seed=1, p_truong=1.5)

    mang_nl = sinh_mang_nhieu_lop(12, seed=1)
    with pytest.raises(ValueError, match="beta_gia_dinh"):
        chay_sir_nhieu_lop(mang_nl, -0.1, 0.1, 0.1, 0.2, [0], 5, seed=1)
    with pytest.raises(ValueError, match="so_buoc"):
        chay_sir_nhieu_lop(mang_nl, 0.1, 0.1, 0.1, 0.2, [0], -1, seed=1)
    with pytest.raises(ValueError, match="dong thoi"):
        chay_sir_nhieu_lop(
            mang_nl, 0.1, 0.1, 0.1, 0.2, [0], 5, seed=1, dinh_da_tiem=[0]
        )
