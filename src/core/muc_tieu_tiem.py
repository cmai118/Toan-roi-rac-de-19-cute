from collections.abc import Callable

import numpy as np

from core.kieu import KetQuaSir, Mang


def chay_sir_co_tiem(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    dinh_da_tiem: list[int],
    so_buoc: int,
    seed: int,
) -> KetQuaSir:
    """Mo phong SIR voi cac dinh da tiem vaccine hieu luc 100%."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta phai nam trong [0, 1]")

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma phai nam trong [0, 1]")

    if so_buoc < 0:
        raise ValueError("so_buoc phai khong am")

    if len(set(dinh_nhiem_ban_dau)) != len(dinh_nhiem_ban_dau):
        raise ValueError("Danh sach dinh nhiem ban dau khong duoc trung")

    if len(set(dinh_da_tiem)) != len(dinh_da_tiem):
        raise ValueError("Danh sach dinh da tiem khong duoc trung")

    if any(u < 0 or u >= mang.so_dinh for u in dinh_nhiem_ban_dau):
        raise ValueError("Dinh nhiem ban dau khong hop le")

    if any(u < 0 or u >= mang.so_dinh for u in dinh_da_tiem):
        raise ValueError("Dinh da tiem khong hop le")

    if set(dinh_nhiem_ban_dau) & set(dinh_da_tiem):
        raise ValueError("Dinh nhiem ban dau khong the dong thoi da tiem")

    rng = np.random.default_rng(seed)

    # Moi canh co huong co mot phep thu lay lan co dinh tai moi buoc.
    # Moi dinh co mot phep thu hoi phuc co dinh tai moi buoc.
    # Vi vay, cac mo phong cung seed se dung chung cac phep thu.
    so_ngau_nhien_lay_lan = rng.random((so_buoc, len(mang.ke)))
    so_ngau_nhien_phuc_hoi = rng.random((so_buoc, mang.so_dinh))

    # 0: S, 1: I, 2: R, 3: V (da tiem vaccine)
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
                phep_thu = so_ngau_nhien_lay_lan[
                    buoc - 1, bat_dau:ket_thuc
                ][nhay_cam]
                bi_lay = phep_thu < beta
                moi_nhiem[hang_xom[nhay_cam][bi_lay]] = True

        if len(dang_nhiem) > 0:
            hoi_phuc = (
                so_ngau_nhien_phuc_hoi[buoc - 1, dang_nhiem] < gamma
            )
            trang_thai[dang_nhiem[hoi_phuc]] = 2

        trang_thai[moi_nhiem] = 1
        ghi_nhan(buoc)

    return KetQuaSir(S=S, I=I, R=R)


def tinh_so_dinh_duoc_cuu(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    dinh_da_tiem: list[int],
    so_buoc: int,
    cac_seed: list[int],
) -> float:
    """Tinh so dinh duoc cuu trung binh so voi truong hop khong tiem."""
    if not cac_seed:
        raise ValueError("Danh sach seed khong duoc rong")

    so_dinh_duoc_cuu = []

    for seed in cac_seed:
        khong_tiem = chay_sir_co_tiem(
            mang=mang,
            beta=beta,
            gamma=gamma,
            dinh_nhiem_ban_dau=dinh_nhiem_ban_dau,
            dinh_da_tiem=[],
            so_buoc=so_buoc,
            seed=seed,
        )

        co_tiem = chay_sir_co_tiem(
            mang=mang,
            beta=beta,
            gamma=gamma,
            dinh_nhiem_ban_dau=dinh_nhiem_ban_dau,
            dinh_da_tiem=dinh_da_tiem,
            so_buoc=so_buoc,
            seed=seed,
        )

        tong_nhiem_khong_tiem = int(
            khong_tiem.I[-1] + khong_tiem.R[-1]
        )
        tong_nhiem_co_tiem = int(
            co_tiem.I[-1] + co_tiem.R[-1]
        )

        so_dinh_duoc_cuu.append(
            tong_nhiem_khong_tiem - tong_nhiem_co_tiem
        )

    return float(np.mean(so_dinh_duoc_cuu))


def tao_ham_muc_tieu_tiem(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    so_buoc: int,
    cac_seed: list[int],
) -> Callable[[list[int]], float]:
    """Tao ham muc tieu, tai su dung ket qua mo phong khong tiem."""
    if not cac_seed:
        raise ValueError("Danh sach seed khong duoc rong")

    tong_nhiem_nen: list[int] = []

    for seed in cac_seed:
        ket_qua = chay_sir_co_tiem(
            mang=mang,
            beta=beta,
            gamma=gamma,
            dinh_nhiem_ban_dau=dinh_nhiem_ban_dau,
            dinh_da_tiem=[],
            so_buoc=so_buoc,
            seed=seed,
        )
        tong_nhiem_nen.append(int(ket_qua.I[-1] + ket_qua.R[-1]))

    def muc_tieu(dinh_da_tiem: list[int]) -> float:
        so_dinh_duoc_cuu: list[int] = []

        for seed, nen in zip(cac_seed, tong_nhiem_nen, strict=True):
            ket_qua = chay_sir_co_tiem(
                mang=mang,
                beta=beta,
                gamma=gamma,
                dinh_nhiem_ban_dau=dinh_nhiem_ban_dau,
                dinh_da_tiem=dinh_da_tiem,
                so_buoc=so_buoc,
                seed=seed,
            )
            tong_nhiem_co_tiem = int(ket_qua.I[-1] + ket_qua.R[-1])
            so_dinh_duoc_cuu.append(nen - tong_nhiem_co_tiem)

        return float(np.mean(so_dinh_duoc_cuu))

    return muc_tieu
