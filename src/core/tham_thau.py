from dataclasses import dataclass

import numpy as np

from core.kieu import Mang


@dataclass(frozen=True)
class KetQuaNewmanZiff:
    so_canh_da_them: list[int]
    kich_thuoc_lon_nhat: list[int]
    do_nhay: list[float]
    nguong: float | None


class _HopTim:
    """Cau truc Union-Find voi nen duong va hop theo hang."""

    def __init__(self, n: int) -> None:
        self.cha = list(range(n))
        self.hang = [0] * n
        self.kich_thuoc = [1] * n
        self.kich_thuoc_lon_nhat = 1
        self.tong_binh_phuong = n

    def tim(self, u: int) -> int:
        """Tim goc cua u va thuc hien nen duong."""
        while self.cha[u] != u:
            self.cha[u] = self.cha[self.cha[u]]
            u = self.cha[u]

        return u

    def hop(self, u: int, v: int) -> None:
        """Gop hai thanh phan theo hang."""
        goc_u = self.tim(u)
        goc_v = self.tim(v)

        if goc_u == goc_v:
            return

        # Dam bao goc_u co hang lon hon hoac bang goc_v.
        if self.hang[goc_u] < self.hang[goc_v]:
            goc_u, goc_v = goc_v, goc_u

        kich_thuoc_u = self.kich_thuoc[goc_u]
        kich_thuoc_v = self.kich_thuoc[goc_v]

        # Gop goc_v vao goc_u.
        self.cha[goc_v] = goc_u
        self.kich_thuoc[goc_u] += kich_thuoc_v

        if self.hang[goc_u] == self.hang[goc_v]:
            self.hang[goc_u] += 1

        kich_thuoc_moi = kich_thuoc_u + kich_thuoc_v

        # Cap nhat tong binh phuong kich thuoc cac thanh phan.
        self.tong_binh_phuong += (
            kich_thuoc_moi**2 - kich_thuoc_u**2 - kich_thuoc_v**2
        )

        self.kich_thuoc_lon_nhat = max(
            self.kich_thuoc_lon_nhat,
            kich_thuoc_moi,
        )


def chay_newman_ziff(mang: Mang, seed: int) -> KetQuaNewmanZiff:
    """Mo phong qua trinh them canh theo thuat toan Newman-Ziff."""
    n = mang.so_dinh

    if n <= 0:
        raise ValueError("Mang phai co it nhat mot dinh")

    # Lay moi canh vo huong dung mot lan.
    canh = [
        (u, int(v))
        for u in range(n)
        for v in mang.ke[mang.dau[u]:mang.dau[u + 1]]
        if u < v
    ]

    so_canh = len(canh)
    rng = np.random.default_rng(seed)

    # Xao tron thu tu them canh.
    if so_canh > 0:
        thu_tu = rng.permutation(so_canh)
        canh = [canh[int(i)] for i in thu_tu]

    hop_tim = _HopTim(n)

    cac_buoc: list[int] = []
    kich_thuoc_lon_nhat: list[int] = []
    do_nhay: list[float] = []

    for i, (u, v) in enumerate(canh, start=1):
        hop_tim.hop(u, v)

        chi = (
            hop_tim.tong_binh_phuong
            - hop_tim.kich_thuoc_lon_nhat**2
        ) / n

        cac_buoc.append(i)
        kich_thuoc_lon_nhat.append(
            hop_tim.kich_thuoc_lon_nhat
        )
        do_nhay.append(float(chi))

    # Uoc luong nguong tai diem do nhay dat cuc dai.
    if do_nhay:
        vi_tri_cuc_dai = max(
            range(len(do_nhay)),
            key=lambda i: do_nhay[i],
        )
        nguong = cac_buoc[vi_tri_cuc_dai] / so_canh
    else:
        nguong = None

    return KetQuaNewmanZiff(
        so_canh_da_them=cac_buoc,
        kich_thuoc_lon_nhat=kich_thuoc_lon_nhat,
        do_nhay=do_nhay,
        nguong=nguong,
    )
