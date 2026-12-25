from collections.abc import Callable


def chon_tiem_greedy(
    muc_tieu: Callable[[list[int]], float],
    so_dinh: int,
    k: int,
    cac_dinh_ung_vien: list[int] | None = None,
) -> list[int]:
    """Chon k dinh tiem bang thuat toan Greedy."""
    if so_dinh < 0:
        raise ValueError("So dinh khong duoc am")
    if not 0 <= k <= 10:
        raise ValueError("k phai nam trong khoang tu 0 den 10")
    if k > so_dinh:
        raise ValueError("k khong duoc lon hon so dinh")

    if cac_dinh_ung_vien is None:
        tap_ung_vien = list(range(so_dinh))
    else:
        tap_ung_vien = cac_dinh_ung_vien.copy()

    if len(set(tap_ung_vien)) != len(tap_ung_vien):
        raise ValueError("Danh sach dinh ung vien khong duoc trung")

    if any(dinh < 0 or dinh >= so_dinh for dinh in tap_ung_vien):
        raise ValueError("Dinh ung vien khong hop le")

    if k > len(tap_ung_vien):
        raise ValueError("k khong duoc lon hon so dinh ung vien")

    tap_da_chon: list[int] = []
    gia_tri_hien_tai = muc_tieu(tap_da_chon)

    for _ in range(k):
        dinh_tot_nhat = -1
        loi_ich_lon_nhat = float("-inf")

        for dinh in tap_ung_vien:
            tap_thu = tap_da_chon + [dinh]
            loi_ich = muc_tieu(tap_thu) - gia_tri_hien_tai

            if loi_ich > loi_ich_lon_nhat:
                loi_ich_lon_nhat = loi_ich
                dinh_tot_nhat = dinh

        tap_da_chon.append(dinh_tot_nhat)
        tap_ung_vien.remove(dinh_tot_nhat)
        gia_tri_hien_tai += loi_ich_lon_nhat

    return tap_da_chon
