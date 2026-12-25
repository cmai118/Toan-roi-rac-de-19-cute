from core.kieu import Mang


def tim_dinh_cat(mang: Mang) -> list[int]:
    """Tim cac dinh khop bang thuat toan Tarjan lap."""
    n = mang.so_dinh
    disc = [-1] * n
    low = [0] * n
    cha = [-1] * n
    so_con = [0] * n
    la_dinh_cat = [False] * n
    thoi_gian = 0

    for goc in range(n):
        if disc[goc] != -1:
            continue

        disc[goc] = low[goc] = thoi_gian
        thoi_gian += 1

        stack: list[tuple[int, int]] = [(goc, 0)]

        while stack:
            u, vi_tri = stack[-1]
            bat_dau = int(mang.dau[u])
            ket_thuc = int(mang.dau[u + 1])

            if bat_dau + vi_tri < ket_thuc:
                v = int(mang.ke[bat_dau + vi_tri])
                stack[-1] = (u, vi_tri + 1)

                if disc[v] == -1:
                    cha[v] = u
                    so_con[u] += 1
                    disc[v] = low[v] = thoi_gian
                    thoi_gian += 1
                    stack.append((v, 0))
                elif v != cha[u]:
                    low[u] = min(low[u], disc[v])

            else:
                stack.pop()
                p = cha[u]

                if p == -1:
                    if so_con[u] > 1:
                        la_dinh_cat[u] = True
                else:
                    low[p] = min(low[p], low[u])

                    if cha[p] != -1 and low[u] >= disc[p]:
                        la_dinh_cat[p] = True

    return [u for u in range(n) if la_dinh_cat[u]]

def chon_dinh_cat_va_bo_sung(mang: Mang, k: int) -> list[int]:
    """Chon dinh khop truoc, bo sung theo bac neu chua du k."""
    n = mang.so_dinh

    if not 0 <= k <= n:
        raise ValueError("k phai nam trong [0, so_dinh]")

    if k == 0:
        return []

    dinh_cat = tim_dinh_cat(mang)
    ket_qua = dinh_cat[:k]

    if len(ket_qua) == k:
        return ket_qua

    da_chon = set(ket_qua)
    bac = mang.dau[1:] - mang.dau[:-1]

    thu_tu = sorted(
        (u for u in range(n) if u not in da_chon),
        key=lambda u: (-int(bac[u]), u),
    )

    ket_qua.extend(thu_tu[:k - len(ket_qua)])
    return ket_qua
