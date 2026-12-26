from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from app.chi_so import tinh_chi_so_mang
from app.mang_that import chuyen_sang_mang, doc_canh_tu_van_ban, doc_danh_sach_canh
from core.dinh_cat import chon_dinh_cat_va_bo_sung
from core.kieu import Mang
from core.mang import sinh_ba, sinh_er, sinh_ws
from core.nhieu_lop import (
    chay_sir_nhieu_lop,
    sinh_mang_nhieu_lop,
    thong_ke_nhieu_lop,
)
from core.tiem import chon_nguoi_tiem
from core.trung_gian import tinh_do_trung_gian

router = APIRouter()

ROOT_DIR = Path(__file__).resolve().parents[2]
LoaiMang = Literal["ER", "WS", "BA", "HOSPITAL"]
MoHinh = Literal["SIR", "SEIR"]
ChienLuocApi = Literal[
    "none",
    "random",
    "degree",
    "betweenness",
    "articulation",
    "acquaintance",
]


class CauHinhMang(BaseModel):
    loai: LoaiMang = "BA"
    n: int = Field(default=120, ge=3, le=2000)
    seed: int = 42
    p: float = Field(default=0.04, ge=0.0, le=1.0)
    m: int = Field(default=2, ge=1)
    k_ws: int = Field(default=4, ge=2)

    @model_validator(mode="after")
    def kiem_tra_tham_so(self) -> CauHinhMang:
        if self.loai == "HOSPITAL":
            self.n = _tai_mang_benh_vien().so_dinh
            return self
        if self.loai == "BA" and self.n < self.m + 1:
            raise ValueError("Mang BA yeu cau n >= m + 1")
        if self.loai == "WS" and (self.k_ws % 2 != 0 or self.k_ws >= self.n):
            raise ValueError("Mang WS yeu cau k_ws chan va 2 <= k_ws < n")
        return self


class YeuCauTiem(BaseModel):
    mang: CauHinhMang
    chien_luoc: ChienLuocApi = "degree"
    k: int = Field(default=10, ge=0)
    seed: int = 42

    @model_validator(mode="after")
    def kiem_tra_k(self) -> YeuCauTiem:
        if self.k >= self.mang.n:
            raise ValueError("k phai nho hon n")
        return self


class YeuCauMoPhong(BaseModel):
    mang: CauHinhMang
    mo_hinh: MoHinh = "SIR"
    beta: float = Field(default=0.3, ge=0.0, le=1.0)
    gamma: float = Field(default=0.2, gt=0.0, le=1.0)
    sigma: float = Field(default=0.45, gt=0.0, le=1.0)
    chien_luoc: ChienLuocApi = "degree"
    k: int = Field(default=10, ge=0)
    so_lan_chay: int = Field(default=100, ge=1, le=1000)
    seed: int = 42

    @model_validator(mode="after")
    def kiem_tra_k(self) -> YeuCauMoPhong:
        if self.k >= self.mang.n:
            raise ValueError("k phai nho hon n")
        return self


class YeuCauMangNhieuLop(BaseModel):
    so_dinh: int = Field(default=120, ge=10, le=2000)
    beta_gia_dinh: float = Field(default=0.35, ge=0.0, le=1.0)
    beta_truong_hoc: float = Field(default=0.15, ge=0.0, le=1.0)
    beta_noi_lam_viec: float = Field(default=0.10, ge=0.0, le=1.0)
    gamma: float = Field(default=0.2, gt=0.0, le=1.0)
    co_gia_dinh: int = Field(default=4, ge=2, le=20)
    co_lop_hoc: int = Field(default=20, ge=2, le=100)
    co_nhom_lam_viec: int = Field(default=12, ge=2, le=100)
    so_lan_chay: int = Field(default=100, ge=1, le=500)
    seed: int = 42


class YeuCauDanhSachCanh(BaseModel):
    noi_dung: str = Field(min_length=1)
    bo_dong_dau: bool = False
    dau_phan_cach: str | None = None
    cot_u: int = Field(default=0, ge=0)
    cot_v: int = Field(default=1, ge=0)


class KetQuaMang(BaseModel):
    so_dinh: int
    so_canh: int
    canh: list[tuple[int, int]]
    bac_trung_binh: float
    phan_bo_bac: dict[int, int]
    he_so_phan_cum: float
    duong_kinh: int
    lien_thong: bool
    duong_kinh_tren_thanh_phan_lon_nhat: bool
    kich_thuoc_thanh_phan_lon_nhat: int
    nguong_dich_tc: float | None


class KetQuaTiem(BaseModel):
    dinh_da_tiem: list[int]
    so_dinh_da_tiem: int


class KetQuaMoPhong(BaseModel):
    thoi_gian: list[int]
    S_tb: list[float]
    E_tb: list[float]
    I_tb: list[float]
    R_tb: list[float]
    S_ci: list[float]
    E_ci: list[float]
    I_ci: list[float]
    R_ci: list[float]
    so_da_tiem: int
    tong_nhiem_tb: float
    tong_nhiem_ci: float
    so_lan_chay: int


class KetQuaMangNhieuLop(BaseModel):
    thong_ke_lop: dict[str, int]
    thoi_gian: list[int]
    S_tb: list[float]
    I_tb: list[float]
    R_tb: list[float]
    I_ci: list[float]
    tong_nhiem_tb: float
    tong_nhiem_ci: float
    so_lan_chay: int


class KetQuaDanhSachCanh(BaseModel):
    so_dinh: int
    so_canh: int
    bac_trung_binh: float
    phan_bo_bac: dict[int, int]
    he_so_phan_cum: float
    duong_kinh: int
    lien_thong: bool
    duong_kinh_tren_thanh_phan_lon_nhat: bool
    kich_thuoc_thanh_phan_lon_nhat: int


@lru_cache(maxsize=1)
def _tai_mang_benh_vien() -> Mang:
    duong_dan = ROOT_DIR / "data" / "sociopatterns_hospital.txt"
    du_lieu = doc_danh_sach_canh(duong_dan, cot_u=1, cot_v=2)
    return chuyen_sang_mang(du_lieu)


def _sinh_mang(cau_hinh: CauHinhMang) -> Mang:
    if cau_hinh.loai == "HOSPITAL":
        return _tai_mang_benh_vien()
    if cau_hinh.loai == "ER":
        return sinh_er(cau_hinh.n, cau_hinh.p, cau_hinh.seed)
    if cau_hinh.loai == "WS":
        return sinh_ws(cau_hinh.n, cau_hinh.k_ws, cau_hinh.p, cau_hinh.seed)
    return sinh_ba(cau_hinh.n, cau_hinh.m, cau_hinh.seed)


def _trich_canh(mang: Mang) -> list[tuple[int, int]]:
    canh: list[tuple[int, int]] = []
    for u in range(mang.so_dinh):
        bat_dau = int(mang.dau[u])
        ket_thuc = int(mang.dau[u + 1])
        for v_raw in mang.ke[bat_dau:ket_thuc]:
            v = int(v_raw)
            if u < v:
                canh.append((u, v))
    return canh


def _tinh_tc(mang: Mang) -> float | None:
    if mang.so_dinh == 0:
        return None
    bac = mang.dau[1:] - mang.dau[:-1]
    avg_k = float(np.mean(bac))
    avg_k2 = float(np.mean(bac * bac))
    mau = avg_k2 - avg_k
    if mau <= 0.0:
        return None
    return float(avg_k / mau)


def _chon_tiem(
    mang: Mang,
    chien_luoc: ChienLuocApi,
    k: int,
    seed: int,
    *,
    cache_betweenness: list[int] | None = None,
    cache_articulation: list[int] | None = None,
) -> list[int]:
    if chien_luoc == "none" or k <= 0:
        return []
    if chien_luoc == "random":
        return chon_nguoi_tiem(mang, "random", k, seed)
    if chien_luoc == "degree":
        return chon_nguoi_tiem(mang, "degree", k, seed)
    if chien_luoc == "acquaintance":
        return chon_nguoi_tiem(mang, "acquaintance", k, seed)
    if chien_luoc == "betweenness":
        if cache_betweenness is not None:
            return cache_betweenness[:k]
        diem = tinh_do_trung_gian(mang)
        thu_tu = sorted(
            range(mang.so_dinh),
            key=lambda u: (-float(diem[u]), u),
        )
        return thu_tu[:k]
    if cache_articulation is not None:
        return cache_articulation[:k]
    return chon_dinh_cat_va_bo_sung(mang, k)


def _chay_mot_lan(
    mang: Mang,
    mo_hinh: MoHinh,
    beta: float,
    gamma: float,
    sigma: float,
    da_tiem: list[int],
    seed: int,
    so_buoc_toi_da: int = 500,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    int,
]:
    rng = np.random.default_rng(seed)
    n = mang.so_dinh

    # 0: S, 1: E, 2: I, 3: R, 4: V
    trang_thai = np.zeros(n, dtype=np.int8)
    if da_tiem:
        trang_thai[da_tiem] = 4

    ung_vien = np.flatnonzero(trang_thai == 0)
    if len(ung_vien) > 0:
        nguon = int(ung_vien[int(rng.integers(len(ung_vien)))])
        trang_thai[nguon] = 2

    s_list: list[int] = [int(np.count_nonzero(trang_thai == 0))]
    e_list: list[int] = [int(np.count_nonzero(trang_thai == 1))]
    i_list: list[int] = [int(np.count_nonzero(trang_thai == 2))]
    r_list: list[int] = [int(np.count_nonzero(trang_thai == 3))]

    for _ in range(so_buoc_toi_da):
        dang_nhiem = np.flatnonzero(trang_thai == 2)
        dang_u_benh = np.flatnonzero(trang_thai == 1)
        if len(dang_nhiem) == 0 and len(dang_u_benh) == 0:
            break

        moi_lay = np.zeros(n, dtype=bool)
        for u_raw in dang_nhiem:
            u = int(u_raw)
            hang_xom = mang.ke[mang.dau[u] : mang.dau[u + 1]]
            nhay_cam = hang_xom[trang_thai[hang_xom] == 0]
            if len(nhay_cam) > 0:
                bi_lay = rng.random(len(nhay_cam)) < beta
                moi_lay[nhay_cam[bi_lay]] = True

        if mo_hinh == "SEIR" and len(dang_u_benh) > 0:
            chuyen_i = rng.random(len(dang_u_benh)) < sigma
            trang_thai[dang_u_benh[chuyen_i]] = 2

        if len(dang_nhiem) > 0:
            hoi_phuc = rng.random(len(dang_nhiem)) < gamma
            trang_thai[dang_nhiem[hoi_phuc]] = 3

        if mo_hinh == "SEIR":
            trang_thai[moi_lay] = 1
        else:
            trang_thai[moi_lay] = 2

        s_list.append(int(np.count_nonzero(trang_thai == 0)))
        e_list.append(int(np.count_nonzero(trang_thai == 1)))
        i_list.append(int(np.count_nonzero(trang_thai == 2)))
        r_list.append(int(np.count_nonzero(trang_thai == 3)))

    tong_nhiem = e_list[-1] + i_list[-1] + r_list[-1]
    return (
        np.array(s_list, dtype=np.int64),
        np.array(e_list, dtype=np.int64),
        np.array(i_list, dtype=np.int64),
        np.array(r_list, dtype=np.int64),
        tong_nhiem,
    )


def _tong_hop_duong(
    cac_duong: list[NDArray[np.int64]],
) -> tuple[list[float], list[float]]:
    m = len(cac_duong)
    do_dai_max = max(len(d) for d in cac_duong)
    ma_tran = np.empty((m, do_dai_max), dtype=np.float64)

    for idx, duong in enumerate(cac_duong):
        dai = len(duong)
        ma_tran[idx, :dai] = duong
        if dai < do_dai_max:
            ma_tran[idx, dai:] = float(duong[-1])

    tb = ma_tran.mean(axis=0)
    if m > 1:
        do_lech = ma_tran.std(axis=0, ddof=1)
        ci = 1.96 * do_lech / math.sqrt(m)
    else:
        ci = np.zeros(do_dai_max, dtype=np.float64)

    return (
        [round(float(x), 4) for x in tb],
        [round(float(x), 4) for x in ci],
    )


def _tong_hop_so(gia_tri: list[int]) -> tuple[float, float]:
    mang_gt = np.array(gia_tri, dtype=np.float64)
    m = len(mang_gt)
    tb = float(mang_gt.mean())
    if m > 1:
        do_lech = float(mang_gt.std(ddof=1))
        ci = 1.96 * do_lech / math.sqrt(m)
    else:
        ci = 0.0
    return round(tb, 4), round(ci, 4)


@router.post("/network", response_model=KetQuaMang)
def tao_mang(cau_hinh: CauHinhMang) -> KetQuaMang:
    mang = _sinh_mang(cau_hinh)
    canh = _trich_canh(mang)
    chi_so = tinh_chi_so_mang(mang.so_dinh, canh)
    tc = _tinh_tc(mang)
    return KetQuaMang(
        so_dinh=chi_so.so_dinh,
        so_canh=chi_so.so_canh,
        canh=canh,
        bac_trung_binh=round(chi_so.bac_trung_binh, 4),
        phan_bo_bac=chi_so.phan_bo_bac,
        he_so_phan_cum=round(chi_so.he_so_phan_cum, 4),
        duong_kinh=chi_so.duong_kinh,
        lien_thong=chi_so.lien_thong,
        duong_kinh_tren_thanh_phan_lon_nhat=(
            chi_so.duong_kinh_tren_thanh_phan_lon_nhat
        ),
        kich_thuoc_thanh_phan_lon_nhat=chi_so.kich_thuoc_thanh_phan_lon_nhat,
        nguong_dich_tc=None if tc is None else round(tc, 4),
    )


@router.post("/vaccinate", response_model=KetQuaTiem)
def chon_tiem(yeu_cau: YeuCauTiem) -> KetQuaTiem:
    mang = _sinh_mang(yeu_cau.mang)
    ds_tiem = _chon_tiem(mang, yeu_cau.chien_luoc, yeu_cau.k, yeu_cau.seed)
    return KetQuaTiem(dinh_da_tiem=ds_tiem, so_dinh_da_tiem=len(ds_tiem))


@router.post("/simulate", response_model=KetQuaMoPhong)
def mo_phong(yeu_cau: YeuCauMoPhong) -> KetQuaMoPhong:
    mang = _sinh_mang(yeu_cau.mang)

    cache_bc: list[int] | None = None
    cache_ap: list[int] | None = None
    if yeu_cau.chien_luoc == "betweenness" and yeu_cau.k > 0:
        diem = tinh_do_trung_gian(mang)
        cache_bc = sorted(
            range(mang.so_dinh),
            key=lambda u: (-float(diem[u]), u),
        )
    elif yeu_cau.chien_luoc == "articulation" and yeu_cau.k > 0:
        cache_ap = chon_dinh_cat_va_bo_sung(mang, yeu_cau.k)

    duong_s: list[NDArray[np.int64]] = []
    duong_e: list[NDArray[np.int64]] = []
    duong_i: list[NDArray[np.int64]] = []
    duong_r: list[NDArray[np.int64]] = []
    tong_nhiem_list: list[int] = []
    so_da_tiem = yeu_cau.k if yeu_cau.chien_luoc != "none" else 0

    for idx in range(yeu_cau.so_lan_chay):
        seed_lan = yeu_cau.seed + idx
        da_tiem = _chon_tiem(
            mang,
            yeu_cau.chien_luoc,
            yeu_cau.k,
            seed_lan,
            cache_betweenness=cache_bc,
            cache_articulation=cache_ap,
        )
        so_da_tiem = len(da_tiem)
        s_arr, e_arr, i_arr, r_arr, tong = _chay_mot_lan(
            mang,
            yeu_cau.mo_hinh,
            yeu_cau.beta,
            yeu_cau.gamma,
            yeu_cau.sigma,
            da_tiem,
            seed_lan + 100_000,
        )
        duong_s.append(s_arr)
        duong_e.append(e_arr)
        duong_i.append(i_arr)
        duong_r.append(r_arr)
        tong_nhiem_list.append(tong)

    s_tb, s_ci = _tong_hop_duong(duong_s)
    e_tb, e_ci = _tong_hop_duong(duong_e)
    i_tb, i_ci = _tong_hop_duong(duong_i)
    r_tb, r_ci = _tong_hop_duong(duong_r)
    tong_tb, tong_ci = _tong_hop_so(tong_nhiem_list)

    return KetQuaMoPhong(
        thoi_gian=list(range(len(s_tb))),
        S_tb=s_tb,
        E_tb=e_tb,
        I_tb=i_tb,
        R_tb=r_tb,
        S_ci=s_ci,
        E_ci=e_ci,
        I_ci=i_ci,
        R_ci=r_ci,
        so_da_tiem=so_da_tiem,
        tong_nhiem_tb=tong_tb,
        tong_nhiem_ci=tong_ci,
        so_lan_chay=yeu_cau.so_lan_chay,
    )


@router.post("/simulate/multilayer", response_model=KetQuaMangNhieuLop)
def mo_phong_nhieu_lop(yeu_cau: YeuCauMangNhieuLop) -> KetQuaMangNhieuLop:
    mang_nl = sinh_mang_nhieu_lop(
        yeu_cau.so_dinh,
        yeu_cau.seed,
        co_gia_dinh=yeu_cau.co_gia_dinh,
        co_lop_hoc=yeu_cau.co_lop_hoc,
        co_nhom_lam_viec=yeu_cau.co_nhom_lam_viec,
    )
    thong_ke = thong_ke_nhieu_lop(mang_nl)

    duong_s: list[NDArray[np.int64]] = []
    duong_i: list[NDArray[np.int64]] = []
    duong_r: list[NDArray[np.int64]] = []
    tong_nhiem_list: list[int] = []
    so_buoc = 120

    for idx in range(yeu_cau.so_lan_chay):
        seed_lan = yeu_cau.seed + idx
        rng = np.random.default_rng(seed_lan)
        nguon = int(rng.integers(yeu_cau.so_dinh))
        kq = chay_sir_nhieu_lop(
            mang_nl,
            yeu_cau.beta_gia_dinh,
            yeu_cau.beta_truong_hoc,
            yeu_cau.beta_noi_lam_viec,
            yeu_cau.gamma,
            [nguon],
            so_buoc,
            seed_lan + 100_000,
        )
        ket_thuc = int(np.argmax(kq.I == 0)) if np.any(kq.I == 0) else so_buoc
        cat = ket_thuc + 1
        duong_s.append(kq.S[:cat])
        duong_i.append(kq.I[:cat])
        duong_r.append(kq.R[:cat])
        tong_nhiem_list.append(int(kq.I[-1] + kq.R[-1]))

    s_tb, _ = _tong_hop_duong(duong_s)
    i_tb, i_ci = _tong_hop_duong(duong_i)
    r_tb, _ = _tong_hop_duong(duong_r)
    tong_tb, tong_ci = _tong_hop_so(tong_nhiem_list)

    return KetQuaMangNhieuLop(
        thong_ke_lop=thong_ke,
        thoi_gian=list(range(len(s_tb))),
        S_tb=s_tb,
        I_tb=i_tb,
        R_tb=r_tb,
        I_ci=i_ci,
        tong_nhiem_tb=tong_tb,
        tong_nhiem_ci=tong_ci,
        so_lan_chay=yeu_cau.so_lan_chay,
    )


@router.post("/network/edgelist", response_model=KetQuaDanhSachCanh)
def phan_tich_danh_sach_canh(
    yeu_cau: YeuCauDanhSachCanh,
) -> KetQuaDanhSachCanh:
    try:
        du_lieu = doc_canh_tu_van_ban(
            yeu_cau.noi_dung,
            bo_dong_dau=yeu_cau.bo_dong_dau,
            dau_phan_cach=yeu_cau.dau_phan_cach,
            cot_u=yeu_cau.cot_u,
            cot_v=yeu_cau.cot_v,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    if du_lieu.so_dinh == 0:
        raise HTTPException(
            status_code=422,
            detail="Khong tim thay canh hop le trong du lieu dau vao",
        )

    chi_so = tinh_chi_so_mang(du_lieu.so_dinh, du_lieu.canh)
    return KetQuaDanhSachCanh(
        so_dinh=chi_so.so_dinh,
        so_canh=chi_so.so_canh,
        bac_trung_binh=round(chi_so.bac_trung_binh, 4),
        phan_bo_bac=chi_so.phan_bo_bac,
        he_so_phan_cum=round(chi_so.he_so_phan_cum, 4),
        duong_kinh=chi_so.duong_kinh,
        lien_thong=chi_so.lien_thong,
        duong_kinh_tren_thanh_phan_lon_nhat=(
            chi_so.duong_kinh_tren_thanh_phan_lon_nhat
        ),
        kich_thuoc_thanh_phan_lon_nhat=chi_so.kich_thuoc_thanh_phan_lon_nhat,
    )
