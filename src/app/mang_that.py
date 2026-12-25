from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.kieu import Mang


@dataclass(frozen=True)
class DuLieuMang:
    so_dinh: int
    canh: list[tuple[int, int]]
    anh_xa_dinh: dict[str, int]


def doc_canh_tu_van_ban(
    noi_dung: str,
    *,
    ky_tu_chu_thich: tuple[str, ...] = ("#", "%"),
    bo_dong_dau: bool = False,
    dau_phan_cach: str | None = None,
    cot_u: int = 0,
    cot_v: int = 1,
) -> DuLieuMang:
    if cot_u < 0 or cot_v < 0:
        raise ValueError("Chi so cot phai khong am")
    if cot_u == cot_v:
        raise ValueError("cot_u va cot_v phai khac nhau")

    anh_xa_dinh: dict[str, int] = {}
    tap_canh: set[tuple[int, int]] = set()
    da_bo_header = False
    cot_max = max(cot_u, cot_v)

    for so_dong, dong_tho in enumerate(noi_dung.splitlines(), start=1):
        dong = dong_tho.strip()
        if not dong or dong.startswith(ky_tu_chu_thich):
            continue

        if bo_dong_dau and not da_bo_header:
            da_bo_header = True
            continue

        if dau_phan_cach is None:
            cot = dong.split()
        else:
            cot = [o.strip() for o in dong.split(dau_phan_cach)]

        if len(cot) <= cot_max:
            raise ValueError(f"Dong {so_dong} khong du cot")

        nhan_u = cot[cot_u]
        nhan_v = cot[cot_v]
        if not nhan_u or not nhan_v or nhan_u == nhan_v:
            continue

        if nhan_u not in anh_xa_dinh:
            anh_xa_dinh[nhan_u] = len(anh_xa_dinh)
        if nhan_v not in anh_xa_dinh:
            anh_xa_dinh[nhan_v] = len(anh_xa_dinh)

        u = anh_xa_dinh[nhan_u]
        v = anh_xa_dinh[nhan_v]
        if u > v:
            u, v = v, u
        tap_canh.add((u, v))

    return DuLieuMang(
        so_dinh=len(anh_xa_dinh),
        canh=sorted(tap_canh),
        anh_xa_dinh=anh_xa_dinh,
    )


def doc_danh_sach_canh(
    duong_dan: Path | str,
    *,
    ky_tu_chu_thich: tuple[str, ...] = ("#", "%"),
    bo_dong_dau: bool = False,
    dau_phan_cach: str | None = None,
    cot_u: int = 0,
    cot_v: int = 1,
) -> DuLieuMang:
    noi_dung = Path(duong_dan).read_text(encoding="utf-8")
    return doc_canh_tu_van_ban(
        noi_dung,
        ky_tu_chu_thich=ky_tu_chu_thich,
        bo_dong_dau=bo_dong_dau,
        dau_phan_cach=dau_phan_cach,
        cot_u=cot_u,
        cot_v=cot_v,
    )


def tu_canh(so_dinh: int, canh: Sequence[tuple[int, int]]) -> Mang:
    """Tao cau truc Mang CSR vo huong don tu danh sach canh."""
    if so_dinh < 0:
        raise ValueError("so_dinh phai khong am")

    ke_list: list[set[int]] = [set() for _ in range(so_dinh)]
    for u, v in canh:
        if not (0 <= u < so_dinh and 0 <= v < so_dinh):
            raise ValueError(f"Chi so dinh khong hop le: ({u}, {v})")
        if u != v:
            ke_list[u].add(v)
            ke_list[v].add(u)

    dau = np.zeros(so_dinh + 1, dtype=np.int64)
    cac_ke: list[int] = []
    for u in range(so_dinh):
        hang_xom = sorted(ke_list[u])
        cac_ke.extend(hang_xom)
        dau[u + 1] = len(cac_ke)

    ke = np.array(cac_ke, dtype=np.int64)
    return Mang(so_dinh=so_dinh, dau=dau, ke=ke)


def chuyen_sang_mang(du_lieu: DuLieuMang) -> Mang:
    """Chuyen DuLieuMang da lam sach sang cau truc Mang CSR."""
    return tu_canh(du_lieu.so_dinh, du_lieu.canh)
