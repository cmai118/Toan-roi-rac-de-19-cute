import heapq
from itertools import count

import numpy as np

from core.kieu import KetQuaSirLienTuc, Mang


def chay_sir_lien_tuc(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    seed: int,
) -> KetQuaSirLienTuc:
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("beta phai la so huu han va khong am")

    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma phai la so huu han va khong am")

    if len(set(dinh_nhiem_ban_dau)) != len(dinh_nhiem_ban_dau):
        raise ValueError("Danh sach dinh nhiem ban dau khong duoc trung")

    if any(u < 0 or u >= mang.so_dinh for u in dinh_nhiem_ban_dau):
        raise ValueError("Dinh nhiem ban dau khong hop le")

    rng = np.random.default_rng(seed)

    # 0: S, 1: I, 2: R
    trang_thai = np.zeros(mang.so_dinh, dtype=np.int8)
    trang_thai[dinh_nhiem_ban_dau] = 1

    tong_so_nhiem = len(dinh_nhiem_ban_dau)
    thoi_gian_ket_thuc = 0.0

    # Su kien: (thoi_gian, thu_tu, loai, nguon, dich)
    # loai = 0: lay nhiem; loai = 1: hoi phuc.
    su_kien: list[tuple[float, int, int, int, int]] = []
    bo_dem = count()

    def them_su_kien_cho_dinh(u: int, thoi_gian: float) -> None:
        if gamma > 0.0:
            thoi_gian_hoi_phuc = (
                thoi_gian + rng.exponential(1.0 / gamma)
            )
            heapq.heappush(
                su_kien,
                (
                    float(thoi_gian_hoi_phuc),
                    next(bo_dem),
                    1,
                    u,
                    -1,
                ),
            )

        if beta > 0.0:
            hang_xom = mang.ke[mang.dau[u]:mang.dau[u + 1]]
            hang_xom_nhay_cam = hang_xom[trang_thai[hang_xom] == 0]

            for v in hang_xom_nhay_cam:
                thoi_gian_lay_nhiem = (
                    thoi_gian + rng.exponential(1.0 / beta)
                )
                heapq.heappush(
                    su_kien,
                    (
                        float(thoi_gian_lay_nhiem),
                        next(bo_dem),
                        0,
                        u,
                        int(v),
                    ),
                )

    for u in dinh_nhiem_ban_dau:
        them_su_kien_cho_dinh(u, 0.0)

    while su_kien:
        thoi_gian, _, loai, nguon, dich = heapq.heappop(su_kien)

        if loai == 1:
            if trang_thai[nguon] != 1:
                continue

            trang_thai[nguon] = 2
            thoi_gian_ket_thuc = thoi_gian

        else:
            if trang_thai[nguon] != 1 or trang_thai[dich] != 0:
                continue

            trang_thai[dich] = 1
            tong_so_nhiem += 1
            thoi_gian_ket_thuc = thoi_gian

            them_su_kien_cho_dinh(dich, thoi_gian)

    return KetQuaSirLienTuc(
        tong_so_nhiem=tong_so_nhiem,
        thoi_gian_ket_thuc=thoi_gian_ket_thuc,
    )
