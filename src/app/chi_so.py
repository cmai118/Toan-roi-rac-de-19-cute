from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class ChiSoMang:
    so_dinh: int
    so_canh: int
    bac_trung_binh: float
    phan_bo_bac: dict[int, int]
    he_so_phan_cum: float
    duong_kinh: int
    lien_thong: bool
    duong_kinh_tren_thanh_phan_lon_nhat: bool
    kich_thuoc_thanh_phan_lon_nhat: int


def tinh_chi_so_mang(so_dinh: int, canh: Sequence[tuple[int, int]]) -> ChiSoMang:
    if so_dinh < 0:
        raise ValueError("so_dinh phai khong am")

    if so_dinh == 0:
        return ChiSoMang(
            so_dinh=0,
            so_canh=0,
            bac_trung_binh=0.0,
            phan_bo_bac={},
            he_so_phan_cum=0.0,
            duong_kinh=0,
            lien_thong=True,
            duong_kinh_tren_thanh_phan_lon_nhat=False,
            kich_thuoc_thanh_phan_lon_nhat=0,
        )

    g: nx.Graph[int] = nx.Graph()
    g.add_nodes_from(range(so_dinh))

    for u, v in canh:
        if not (0 <= u < so_dinh and 0 <= v < so_dinh):
            raise ValueError(f"Chi so dinh khong hop le: ({u}, {v})")
        if u != v:
            g.add_edge(u, v)

    dem_bac: dict[int, int] = {}
    for u in range(so_dinh):
        bac = len(g.adj[u])
        dem_bac[bac] = dem_bac.get(bac, 0) + 1
    phan_bo_bac = dict(sorted(dem_bac.items()))

    so_canh = g.number_of_edges()
    bac_trung_binh = (2.0 * so_canh) / so_dinh
    he_so_phan_cum = float(nx.average_clustering(g))

    if nx.is_connected(g):
        lien_thong = True
        duong_kinh_tren_thanh_phan_lon_nhat = False
        kich_thuoc_thanh_phan_lon_nhat = so_dinh
        duong_kinh = int(nx.diameter(g))
    else:
        thanh_phan_lon_nhat = max(nx.connected_components(g), key=len)
        lien_thong = False
        duong_kinh_tren_thanh_phan_lon_nhat = True
        kich_thuoc_thanh_phan_lon_nhat = len(thanh_phan_lon_nhat)
        duong_kinh = int(nx.diameter(g.subgraph(thanh_phan_lon_nhat)))

    return ChiSoMang(
        so_dinh=so_dinh,
        so_canh=so_canh,
        bac_trung_binh=bac_trung_binh,
        phan_bo_bac=phan_bo_bac,
        he_so_phan_cum=he_so_phan_cum,
        duong_kinh=duong_kinh,
        lien_thong=lien_thong,
        duong_kinh_tren_thanh_phan_lon_nhat=duong_kinh_tren_thanh_phan_lon_nhat,
        kich_thuoc_thanh_phan_lon_nhat=kich_thuoc_thanh_phan_lon_nhat,
    )
