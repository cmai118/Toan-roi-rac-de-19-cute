import networkx as nx
import numpy as np

from core.dinh_cat import tim_dinh_cat
from core.kieu import Mang
from core.mang import sinh_er


def tao_do_thi(mang: Mang) -> nx.Graph:
    do_thi = nx.Graph()
    do_thi.add_nodes_from(range(mang.so_dinh))

    for u in range(mang.so_dinh):
        for v in mang.ke[mang.dau[u]:mang.dau[u + 1]]:
            if u < int(v):
                do_thi.add_edge(u, int(v))

    return do_thi


def test_tarjan_khop_networkx_tren_20_mang_ngau_nhien():
    for seed in range(20):
        mang = sinh_er(30, 0.12, seed)
        do_thi = tao_do_thi(mang)

        assert set(tim_dinh_cat(mang)) == set(
            nx.articulation_points(do_thi)
        )


def test_tarjan_tren_mang_khong_co_canh():
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    assert tim_dinh_cat(mang) == []


def test_tarjan_tren_duong_di():
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 1, 3, 5, 6], dtype=np.int64),
        ke=np.array([1, 0, 2, 1, 3, 2], dtype=np.int64),
    )

    assert tim_dinh_cat(mang) == [1, 2]


def test_tarjan_tren_chu_trinh():
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 2, 4, 6, 8], dtype=np.int64),
        ke=np.array([1, 3, 0, 2, 1, 3, 2, 0], dtype=np.int64),
    )

    assert tim_dinh_cat(mang) == []

def test_chon_dinh_cat_va_bo_sung_du_k():
    from core.dinh_cat import chon_dinh_cat_va_bo_sung

    mang = Mang(
        so_dinh=5,
        dau=np.array([0, 1, 3, 5, 7, 8], dtype=np.int64),
        ke=np.array([1, 0, 2, 1, 3, 2, 4, 3], dtype=np.int64),
    )

    ket_qua = chon_dinh_cat_va_bo_sung(mang, 3)

    assert ket_qua == [1, 2, 3]
    assert len(set(ket_qua)) == 3


def test_chon_dinh_cat_khong_can_bo_sung():
    from core.dinh_cat import chon_dinh_cat_va_bo_sung

    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 1, 3, 5, 6], dtype=np.int64),
        ke=np.array([1, 0, 2, 1, 3, 2], dtype=np.int64),
    )

    assert chon_dinh_cat_va_bo_sung(mang, 2) == [1, 2]


def test_chon_dinh_cat_k_bang_0():
    from core.dinh_cat import chon_dinh_cat_va_bo_sung

    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    assert chon_dinh_cat_va_bo_sung(mang, 0) == []


def test_chon_dinh_cat_khong_hop_le():
    import pytest

    from core.dinh_cat import chon_dinh_cat_va_bo_sung

    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    with pytest.raises(ValueError):
        chon_dinh_cat_va_bo_sung(mang, 4)
