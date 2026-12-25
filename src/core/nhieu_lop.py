from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.kieu import KetQuaSir, Mang


@dataclass(frozen=True)
class MangNhieuLop:
    so_dinh: int
    gia_dinh: Mang
    truong_hoc: Mang
    noi_lam_viec: Mang


def xac_suat_lay_gop(cac_beta: Sequence[float]) -> float:
    """Tinh xac suat lay nhiem gop 1 - prod(1 - beta_i)."""
    for b in cac_beta:
        if not 0.0 <= b <= 1.0:
            raise ValueError("Moi beta phai nam trong [0, 1]")
    if not cac_beta:
        return 0.0
    return 1.0 - math.prod(1.0 - b for b in cac_beta)


def _tao_mang_tu_tap_canh(n: int, tap_canh: set[tuple[int, int]]) -> Mang:
    ke_list: list[list[int]] = [[] for _ in range(n)]
    for u, v in tap_canh:
        if u == v:
            continue
        ke_list[u].append(v)
        ke_list[v].append(u)

    dau = np.zeros(n + 1, dtype=np.int64)
    cac_ke: list[int] = []
    for u in range(n):
        hang_xom = sorted(ke_list[u])
        cac_ke.extend(hang_xom)
        dau[u + 1] = len(cac_ke)

    ke = np.array(cac_ke, dtype=np.int64)
    return Mang(so_dinh=n, dau=dau, ke=ke)


def _trich_tap_canh(mang: Mang) -> set[tuple[int, int]]:
    tap_canh: set[tuple[int, int]] = set()
    for u in range(mang.so_dinh):
        bat_dau = int(mang.dau[u])
        ket_thuc = int(mang.dau[u + 1])
        for v_raw in mang.ke[bat_dau:ket_thuc]:
            v = int(v_raw)
            if u < v:
                tap_canh.add((u, v))
    return tap_canh


def _sinh_lop_nhom(
    so_dinh: int,
    co_nhom: int,
    xac_suat: float,
    rng: np.random.Generator,
) -> Mang:
    hoan_vi = rng.permutation(so_dinh)
    tap_canh: set[tuple[int, int]] = set()

    for bat_dau in range(0, so_dinh, co_nhom):
        nhom = [int(x) for x in hoan_vi[bat_dau : bat_dau + co_nhom]]
        k = len(nhom)
        for i in range(k):
            u = nhom[i]
            for j in range(i + 1, k):
                v = nhom[j]
                if xac_suat == 1.0 or rng.random() < xac_suat:
                    tap_canh.add((u, v) if u < v else (v, u))

    return _tao_mang_tu_tap_canh(so_dinh, tap_canh)


def sinh_mang_nhieu_lop(
    so_dinh: int,
    seed: int,
    *,
    co_gia_dinh: int = 4,
    co_lop_hoc: int = 20,
    co_nhom_lam_viec: int = 12,
    p_truong: float = 0.25,
    p_cong_ty: float = 0.20,
) -> MangNhieuLop:
    """Sinh mang tiep xuc 3 lop: gia dinh, truong hoc, noi lam viec."""
    if so_dinh < 1:
        raise ValueError("so_dinh phai lon hon hoac bang 1")
    if co_gia_dinh < 1 or co_lop_hoc < 1 or co_nhom_lam_viec < 1:
        raise ValueError("Kich thuoc nhom phai lon hon hoac bang 1")
    if not (0.0 <= p_truong <= 1.0 and 0.0 <= p_cong_ty <= 1.0):
        raise ValueError("Xac suat noi canh phai nam trong [0, 1]")

    rng = np.random.default_rng(seed)

    lop_gia_dinh = _sinh_lop_nhom(so_dinh, co_gia_dinh, 1.0, rng)
    lop_truong = _sinh_lop_nhom(so_dinh, co_lop_hoc, p_truong, rng)
    lop_cong_ty = _sinh_lop_nhom(so_dinh, co_nhom_lam_viec, p_cong_ty, rng)

    return MangNhieuLop(
        so_dinh=so_dinh,
        gia_dinh=lop_gia_dinh,
        truong_hoc=lop_truong,
        noi_lam_viec=lop_cong_ty,
    )


def thong_ke_nhieu_lop(mang_nl: MangNhieuLop) -> dict[str, int]:
    """Thong ke so canh tung lop, canh hop nhat va so canh chong lop."""
    c_gd = _trich_tap_canh(mang_nl.gia_dinh)
    c_th = _trich_tap_canh(mang_nl.truong_hoc)
    c_nlv = _trich_tap_canh(mang_nl.noi_lam_viec)

    hop_nhat = c_gd | c_th | c_nlv
    chong_lop = (c_gd & c_th) | (c_gd & c_nlv) | (c_th & c_nlv)

    return {
        "canh_gia_dinh": len(c_gd),
        "canh_truong_hoc": len(c_th),
        "canh_noi_lam_viec": len(c_nlv),
        "canh_hop_nhat": len(hop_nhat),
        "canh_chong_lop": len(chong_lop),
    }


def chay_sir_nhieu_lop(
    mang_nl: MangNhieuLop,
    beta_gia_dinh: float,
    beta_truong_hoc: float,
    beta_noi_lam_viec: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    so_buoc: int,
    seed: int,
    dinh_da_tiem: list[int] | None = None,
) -> KetQuaSir:
    """Mo phong SIR roi rac tren mang 3 lop voi xac suat lay gop."""
    for ten, gia_tri in (
        ("beta_gia_dinh", beta_gia_dinh),
        ("beta_truong_hoc", beta_truong_hoc),
        ("beta_noi_lam_viec", beta_noi_lam_viec),
        ("gamma", gamma),
    ):
        if not 0.0 <= gia_tri <= 1.0:
            raise ValueError(f"{ten} phai nam trong [0, 1]")

    if so_buoc < 0:
        raise ValueError("so_buoc phai khong am")

    n = mang_nl.so_dinh
    if len(set(dinh_nhiem_ban_dau)) != len(dinh_nhiem_ban_dau):
        raise ValueError("Danh sach dinh nhiem ban dau khong duoc trung")
    if any(u < 0 or u >= n for u in dinh_nhiem_ban_dau):
        raise ValueError("Dinh nhiem ban dau khong hop le")

    ds_tiem = [] if dinh_da_tiem is None else dinh_da_tiem
    if len(set(ds_tiem)) != len(ds_tiem):
        raise ValueError("Danh sach dinh da tiem khong duoc trung")
    if any(u < 0 or u >= n for u in ds_tiem):
        raise ValueError("Dinh da tiem khong hop le")
    if set(dinh_nhiem_ban_dau) & set(ds_tiem):
        raise ValueError("Dinh nhiem ban dau khong the dong thoi da tiem")

    cac_lop_hoat_dong = [
        (lop, beta)
        for lop, beta in (
            (mang_nl.gia_dinh, beta_gia_dinh),
            (mang_nl.truong_hoc, beta_truong_hoc),
            (mang_nl.noi_lam_viec, beta_noi_lam_viec),
        )
        if beta > 0.0
    ]

    ke_gop: list[NDArray[np.int64]] = []
    p_gop: list[NDArray[np.float64]] = []

    for u in range(n):
        thu_tu_v: list[int] = []
        vi_tri_v: dict[int, int] = {}
        xac_suat_v: list[float] = []

        for lop, beta in cac_lop_hoat_dong:
            bat_dau = int(lop.dau[u])
            ket_thuc = int(lop.dau[u + 1])
            for v_raw in lop.ke[bat_dau:ket_thuc]:
                v = int(v_raw)
                idx = vi_tri_v.get(v)
                if idx is None:
                    vi_tri_v[v] = len(thu_tu_v)
                    thu_tu_v.append(v)
                    xac_suat_v.append(beta)
                else:
                    xac_suat_v[idx] = 1.0 - (1.0 - xac_suat_v[idx]) * (1.0 - beta)

        ke_gop.append(np.array(thu_tu_v, dtype=np.int64))
        p_gop.append(np.array(xac_suat_v, dtype=np.float64))

    rng = np.random.default_rng(seed)

    # 0: S, 1: I, 2: R, 3: V (da tiem, khong tinh vao S/I/R)
    trang_thai = np.zeros(n, dtype=np.int8)
    trang_thai[dinh_nhiem_ban_dau] = 1
    if ds_tiem:
        trang_thai[ds_tiem] = 3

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
        moi_nhiem = np.zeros(n, dtype=bool)

        for u_raw in dang_nhiem:
            u = int(u_raw)
            hang_xom = ke_gop[u]
            if len(hang_xom) == 0:
                continue
            mat_na = trang_thai[hang_xom] == 0
            nhay_cam = hang_xom[mat_na]
            if len(nhay_cam) > 0:
                xs = p_gop[u][mat_na]
                bi_lay = rng.random(len(nhay_cam)) < xs
                moi_nhiem[nhay_cam[bi_lay]] = True

        if len(dang_nhiem) > 0:
            hoi_phuc = rng.random(len(dang_nhiem)) < gamma
            trang_thai[dang_nhiem[hoi_phuc]] = 2

        trang_thai[moi_nhiem] = 1
        ghi_nhan(buoc)

    return KetQuaSir(S=S, I=I, R=R)
