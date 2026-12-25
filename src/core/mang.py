from __future__ import annotations

import math

import numpy as np

from core.kieu import Mang


def sinh_er(n: int, p: float, seed: int) -> Mang:
    if n < 0:
        raise ValueError("n phai khong am")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p phai nam trong [0, 1]")

    rng = np.random.default_rng(seed)

    u_list: list[int] = []
    v_list: list[int] = []

    if p == 1.0:
        for u in range(n):
            for v in range(u):
                u_list.append(u)
                v_list.append(v)

    elif p > 0.0:
        log_q = math.log1p(-p)
        v = 1
        w = -1

        while v < n:
            r = rng.random()
            skip = math.floor(math.log1p(-r) / log_q)
            w += 1 + skip

            while w >= v and v < n:
                w -= v
                v += 1

            if v < n:
                u_list.append(v)
                v_list.append(w)

    so_canh = len(u_list)

    bac = np.zeros(n, dtype=np.int64)

    for i in range(so_canh):
        bac[u_list[i]] += 1
        bac[v_list[i]] += 1

    dau = np.zeros(n + 1, dtype=np.int64)
    dau[1:] = np.cumsum(bac)

    ke = np.empty(2 * so_canh, dtype=np.int64)
    vi_tri = dau[:-1].copy()

    for i in range(so_canh):
        u = u_list[i]
        v = v_list[i]

        ke[vi_tri[u]] = v
        vi_tri[u] += 1

        ke[vi_tri[v]] = u
        vi_tri[v] += 1

    return Mang(
        so_dinh=n,
        dau=dau,
        ke=ke,
    )
