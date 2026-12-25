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

def _tao_mang_tu_canh(n: int, canh: list[tuple[int, int]]) -> Mang:
    """Chuyen danh sach canh thanh cau truc CSR."""
    bac = np.zeros(n, dtype=np.int64)

    for u, v in canh:
        bac[u] += 1
        bac[v] += 1

    dau = np.zeros(n + 1, dtype=np.int64)
    dau[1:] = np.cumsum(bac)

    ke = np.empty(2 * len(canh), dtype=np.int64)
    vi_tri = dau[:-1].copy()

    for u, v in canh:
        ke[vi_tri[u]] = v
        vi_tri[u] += 1

        ke[vi_tri[v]] = u
        vi_tri[v] += 1

    return Mang(so_dinh=n, dau=dau, ke=ke)

def sinh_ba(n: int, m: int, seed: int) -> Mang:
    """Sinh mang Barabasi-Albert bang uu tien ket noi."""
    if n < 0:
        raise ValueError("n phai khong am")
    if m < 1:
        raise ValueError("m phai lon hon hoac bang 1")
    if n < m + 1:
        raise ValueError("n phai lon hon hoac bang m + 1")

    rng = np.random.default_rng(seed)

    canh: list[tuple[int, int]] = []
    dau_canh: list[int] = []

    # Khoi tao mang day du gom m + 1 dinh.
    for u in range(m + 1):
        for v in range(u):
            canh.append((u, v))
            dau_canh.extend([u, v])

    # Them tung dinh moi vao mang.
    for u in range(m + 1, n):
        muc_tieu: set[int] = set()

        # Boc dinh theo xac suat ti le voi bac.
        while len(muc_tieu) < m:
            vi_tri = int(rng.integers(len(dau_canh)))
            v = dau_canh[vi_tri]
            muc_tieu.add(v)

        # Them m canh moi va cap nhat danh sach dau canh.
        for v in muc_tieu:
            canh.append((u, v))
            dau_canh.extend([u, v])

    return _tao_mang_tu_canh(n, canh)

def sinh_ws(n: int, k: int, p: float, seed: int) -> Mang:
    """Sinh mang Watts-Strogatz bang cach noi lai canh."""
    if n < 3:
        raise ValueError("n phai lon hon hoac bang 3")
    if k < 2 or k >= n or k % 2 != 0:
        raise ValueError("k phai la so chan trong [2, n)")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p phai nam trong [0, 1]")

    rng = np.random.default_rng(seed)
    nua_k = k // 2

    # Tao mang vong deu.
    ke: list[set[int]] = [set() for _ in range(n)]
    canh_goc: list[tuple[int, int]] = []

    for u in range(n):
        for i in range(1, nua_k + 1):
            v = (u + i) % n
            ke[u].add(v)
            ke[v].add(u)
            canh_goc.append((u, v))

    # Noi lai canh voi xac suat p.
    for u, v in canh_goc:
        if rng.random() >= p:
            continue

        # Loai bo canh cu.
        ke[u].remove(v)
        ke[v].remove(u)

        # Chon dinh moi, khong tao khuyen hoac canh trung.
        ung_vien = [
            w for w in range(n)
            if w != u and w not in ke[u]
        ]

        if not ung_vien:
            ke[u].add(v)
            ke[v].add(u)
            continue

        w = int(rng.choice(ung_vien))
        ke[u].add(w)
        ke[w].add(u)

    # Chuyen danh sach ke thanh danh sach canh.
    canh = [
        (u, v)
        for u in range(n)
        for v in sorted(ke[u])
        if u < v
    ]

    return _tao_mang_tu_canh(n, canh)
