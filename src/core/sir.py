import numpy as np

from core.kieu import KetQuaSir, Mang


def chay_sir(
    mang: Mang,
    beta: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    so_buoc: int,
    seed: int,
) -> KetQuaSir:
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta phai nam trong [0, 1]")

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma phai nam trong [0, 1]")

    if so_buoc < 0:
        raise ValueError("so_buoc phai khong am")

    if len(set(dinh_nhiem_ban_dau)) != len(dinh_nhiem_ban_dau):
        raise ValueError("Danh sach dinh nhiem ban dau khong duoc trung")

    if any(u < 0 or u >= mang.so_dinh for u in dinh_nhiem_ban_dau):
        raise ValueError("Dinh nhiem ban dau khong hop le")

    rng = np.random.default_rng(seed)

    trang_thai = np.zeros(mang.so_dinh, dtype=np.int8)
    trang_thai[dinh_nhiem_ban_dau] = 1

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
            hang_xom = mang.ke[mang.dau[u]:mang.dau[u + 1]]
            hang_xom_nhay_cam = hang_xom[trang_thai[hang_xom] == 0]

            if len(hang_xom_nhay_cam) > 0:
                bi_lay = rng.random(len(hang_xom_nhay_cam)) < beta
                moi_nhiem[hang_xom_nhay_cam[bi_lay]] = True

        if len(dang_nhiem) > 0:
            hoi_phuc = rng.random(len(dang_nhiem)) < gamma
            trang_thai[dang_nhiem[hoi_phuc]] = 2

        trang_thai[moi_nhiem] = 1
        ghi_nhan(buoc)

    return KetQuaSir(S=S, I=I, R=R)
