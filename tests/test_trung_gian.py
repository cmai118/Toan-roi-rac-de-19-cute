import networkx as nx
import numpy as np

from core.kieu import Mang
from core.mang import sinh_er
from core.trung_gian import tinh_do_trung_gian


def tao_do_thi(mang: Mang) -> nx.Graph:
    do_thi = nx.Graph()
    do_thi.add_nodes_from(range(mang.so_dinh))

    for u in range(mang.so_dinh):
        for v in mang.ke[mang.dau[u]:mang.dau[u + 1]]:
            if u < int(v):
                do_thi.add_edge(u, int(v))

    return do_thi


def test_brandes_khop_networkx_tren_20_mang_ngau_nhien():
    for seed in range(20):
        mang = sinh_er(30, 0.2, seed)
        do_thi = tao_do_thi(mang)

        thuc_te = tinh_do_trung_gian(mang)
        mong_doi_dict = nx.betweenness_centrality(
            do_thi, normalized=False
        )
        mong_doi = np.array(
            [mong_doi_dict[u] for u in range(mang.so_dinh)]
        )

        assert np.allclose(thuc_te, mong_doi)


def test_brandes_tren_mang_khong_co_canh():
    mang = Mang(
        so_dinh=4,
        dau=np.array([0, 0, 0, 0, 0], dtype=np.int64),
        ke=np.array([], dtype=np.int64),
    )

    assert np.array_equal(
        tinh_do_trung_gian(mang),
        np.zeros(4),
    )


def test_brandes_tren_duong_di():
    mang = Mang(
        so_dinh=3,
        dau=np.array([0, 1, 3, 4], dtype=np.int64),
        ke=np.array([1, 0, 2, 1], dtype=np.int64),
    )

    assert np.allclose(
        tinh_do_trung_gian(mang),
        [0.0, 1.0, 0.0],
    )
