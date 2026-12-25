import numpy as np

from core.kieu import ChienLuoc, Mang


def chon_nguoi_tiem(
    mang: Mang, cach: ChienLuoc, k: int, seed: int
) -> list[int]:
    """Chon k dinh de tiem theo mot trong ba chien luoc."""
    n = mang.so_dinh

    if cach not in ("random", "degree", "acquaintance"):
        raise ValueError("Chien luoc khong hop le")

    if not 0 <= k <= n:
        raise ValueError("k phai nam trong [0, so_dinh]")

    if k == 0:
        return []

    rng = np.random.default_rng(seed)

    # Chien luoc 1: Chon ngau nhien k dinh khac nhau.
    if cach == "random":
        cac_dinh_ngau_nhien = rng.choice(n, size=k, replace=False)
        return [int(u) for u in cac_dinh_ngau_nhien]

    # Chien luoc 2: Chon k dinh co bac cao nhat.
    if cach == "degree":
        bac = mang.dau[1:] - mang.dau[:-1]
        thu_tu = sorted(
            range(n),
            key=lambda u: (-int(bac[u]), u),
        )
        return thu_tu[:k]

    # Chien luoc 3: Chon ban be cua cac dinh ngau nhien.
    da_chon: set[int] = set()
    ket_qua: list[int] = []

    gioi_han = max(100, 20 * n)

    for _ in range(gioi_han):
        if len(ket_qua) == k:
            break

        u = int(rng.integers(n))
        hang_xom = mang.ke[mang.dau[u]:mang.dau[u + 1]]

        if len(hang_xom) == 0:
            continue

        v = int(rng.choice(hang_xom))

        if v not in da_chon:
            da_chon.add(v)
            ket_qua.append(v)

    # Du phong: chon ngau nhien cac dinh chua duoc chon.
    if len(ket_qua) < k:
        con_lai = [u for u in range(n) if u not in da_chon]
        so_can_bo_sung = k - len(ket_qua)

        bo_sung = rng.choice(
            con_lai,
            size=so_can_bo_sung,
            replace=False,
        )

        ket_qua.extend(int(u) for u in bo_sung)

    return ket_qua

