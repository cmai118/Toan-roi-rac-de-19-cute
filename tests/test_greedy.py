import pytest

from core.greedy import chon_tiem_greedy


def test_greedy_chon_dinh_co_loi_ich_lon_nhat() -> None:
    loi_ich = [5.0, 10.0, 3.0, 8.0]

    def muc_tieu(tap: list[int]) -> float:
        return sum(loi_ich[dinh] for dinh in tap)

    ket_qua = chon_tiem_greedy(muc_tieu, so_dinh=4, k=2)

    assert ket_qua == [1, 3]


def test_greedy_uu_tien_dinh_co_id_nho_hon_khi_hoa() -> None:
    def muc_tieu(tap: list[int]) -> float:
        return float(len(tap))

    ket_qua = chon_tiem_greedy(muc_tieu, so_dinh=4, k=2)

    assert ket_qua == [0, 1]


def test_greedy_k_bang_khong() -> None:
    def muc_tieu(tap: list[int]) -> float:
        return float(len(tap))

    assert chon_tiem_greedy(muc_tieu, so_dinh=4, k=0) == []


@pytest.mark.parametrize(
    ("so_dinh", "k"),
    [
        (-1, 1),
        (5, -1),
        (5, 11),
        (2, 3),
    ],
)
def test_greedy_tu_choi_tham_so_khong_hop_le(
    so_dinh: int,
    k: int,
) -> None:
    def muc_tieu(tap: list[int]) -> float:
        return float(len(tap))

    with pytest.raises(ValueError):
        chon_tiem_greedy(muc_tieu, so_dinh, k)
