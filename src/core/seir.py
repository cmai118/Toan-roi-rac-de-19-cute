import numpy as np

from core.kieu import KetQuaSeir, Mang


def chay_seir(
    mang: Mang,
    beta: float,
    sigma: float,
    gamma: float,
    dinh_nhiem_ban_dau: list[int],
    so_buoc: int,
    seed: int,
) -> KetQuaSeir:
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta phai nam trong [0, 1]")

    if not 0.0 <= sigma <= 1.0:
        raise ValueError("sigma phai nam trong [0, 1]")

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma phai nam trong [0, 1]")

    if so_buoc < 0:
        raise ValueError("so_buoc phai khong am")

    if len(set(dinh_nhiem_ban_dau)) != len(dinh_nhiem_ban_dau):
        raise ValueError("Danh sach dinh nhiem ban dau khong duoc trung")

    if any(u < 0 or u >= mang.so_dinh for u in dinh_nhiem_ban_dau):
        raise ValueError("Dinh nhiem ban dau khong hop le")

    rng = np.random.default_rng(seed)

    # 0: S, 1: E, 2: I, 3: R
    trang_thai = np.zeros(mang.so_dinh, dtype=np.int8)
    trang_thai[dinh_nhiem_ban_dau] = 2

    S = np.zeros(so_buoc + 1, dtype=np.int64)
    E = np.zeros(so_buoc + 1, dtype=np.int64)
    I = np.zeros(so_buoc + 1, dtype=np.int64)
    R = np.zeros(so_buoc + 1, dtype=np.int64)

    def ghi_nhan(buoc: int) -> None:
        S[buoc] = np.count_nonzero(trang_thai == 0)
        E[buoc] = np.count_nonzero(trang_thai == 1)
        I[buoc] = np.count_nonzero(trang_thai == 2)
        R[buoc] = np.count_nonzero(trang_thai == 3)

    ghi_nhan(0)

    for buoc in range(1, so_buoc + 1):
        dang_nhiem = np.flatnonzero(trang_thai == 2)
        dang_phoi_nhiem = np.flatnonzero(trang_thai == 1)

        moi_phoi_nhiem = np.zeros(mang.so_dinh, dtype=bool)

        # Lây nhi?m: S -> E.
        for u in dang_nhiem:
            hang_xom = mang.ke[mang.dau[u]:mang.dau[u + 1]]
            hang_xom_nhay_cam = hang_xom[trang_thai[hang_xom] == 0]

            if len(hang_xom_nhay_cam) > 0:
                bi_lay = rng.random(len(hang_xom_nhay_cam)) < beta
                moi_phoi_nhiem[hang_xom_nhay_cam[bi_lay]] = True

        # Ti?n tri?n b?nh: E -> I.
        if len(dang_phoi_nhiem) > 0:
            tien_trien = rng.random(len(dang_phoi_nhiem)) < sigma
            moi_nhiem = dang_phoi_nhiem[tien_trien]
            trang_thai[moi_nhiem] = 2

        # H?i ph?c: I -> R.
        if len(dang_nhiem) > 0:
            hoi_phuc = rng.random(len(dang_nhiem)) < gamma
            trang_thai[dang_nhiem[hoi_phuc]] = 3

        # Ngu?i m?i phoi nhi?m ch? chuy?n sang E.
        trang_thai[moi_phoi_nhiem] = 1

        ghi_nhan(buoc)

    return KetQuaSeir(S=S, E=E, I=I, R=R)

