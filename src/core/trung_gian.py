from collections import deque

import numpy as np
from numpy.typing import NDArray

from core.kieu import Mang


def tinh_do_trung_gian(mang: Mang) -> NDArray[np.float64]:
    """Tinh betweenness centrality bang thuat toan Brandes.

    Tra ve do trung gian khong chuan hoa cho mang vo huong.
    Ket qua tuong thich voi NetworkX normalized=False.
    """
    n = mang.so_dinh
    ket_qua = np.zeros(n, dtype=np.float64)

    for nguon in range(n):
        ngan_xep: list[int] = []
        hang_doi: deque[int] = deque([nguon])

        so_duong_di = np.zeros(n, dtype=np.float64)
        so_duong_di[nguon] = 1.0

        khoang_cach = np.full(n, -1, dtype=np.int64)
        khoang_cach[nguon] = 0

        phu_thuoc = np.zeros(n, dtype=np.float64)

        while hang_doi:
            u = hang_doi.popleft()
            ngan_xep.append(u)

            for v_raw in mang.ke[mang.dau[u]:mang.dau[u + 1]]:
                v = int(v_raw)

                if khoang_cach[v] < 0:
                    khoang_cach[v] = khoang_cach[u] + 1
                    hang_doi.append(v)

                if khoang_cach[v] == khoang_cach[u] + 1:
                    so_duong_di[v] += so_duong_di[u]

        while ngan_xep:
            w = ngan_xep.pop()

            if so_duong_di[w] > 0.0:
                ti_le = (1.0 + phu_thuoc[w]) / so_duong_di[w]

                for v_raw in mang.ke[mang.dau[w]:mang.dau[w + 1]]:
                    v = int(v_raw)

                    if khoang_cach[v] == khoang_cach[w] - 1:
                        phu_thuoc[v] += so_duong_di[v] * ti_le

            if w != nguon:
                ket_qua[w] += phu_thuoc[w]

    ket_qua /= 2.0
    return ket_qua
