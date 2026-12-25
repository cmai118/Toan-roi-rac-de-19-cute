import heapq
from collections.abc import Callable


def chon_tiem_celf(
    muc_tieu: Callable[[list[int]], float],
    so_dinh: int,
    k: int,
    cac_dinh_ung_vien: list[int] | None = None,
) -> list[int]:
    """Chon k dinh tiem bang thuat toan CELF."""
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

    hang_doi: list[tuple[float, int, int]] = []

    for dinh in tap_ung_vien:
        loi_ich = muc_tieu([dinh]) - gia_tri_hien_tai
        heapq.heappush(hang_doi, (-loi_ich, dinh, 0))

    vong = 0

    while len(tap_da_chon) < k:
        loi_ich_am, dinh, vong_cap_nhat = heapq.heappop(hang_doi)

        if vong_cap_nhat == vong:
            tap_da_chon.append(dinh)
            gia_tri_hien_tai -= loi_ich_am
            vong += 1
        else:
            tap_thu = tap_da_chon + [dinh]
            loi_ich = muc_tieu(tap_thu) - gia_tri_hien_tai
            heapq.heappush(hang_doi, (-loi_ich, dinh, vong))

    return tap_da_chon
