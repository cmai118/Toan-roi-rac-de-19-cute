from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import ks_2samp  # type: ignore[import-untyped]

from core.kieu import Mang
from core.mang import sinh_er
from core.sir_lien_tuc import chay_sir_lien_tuc


def chuyen_sang_networkx(mang: Mang) -> nx.Graph[int]:
    do_thi: nx.Graph[int] = nx.Graph()
    do_thi.add_nodes_from(range(mang.so_dinh))

    canh = [
        (u, int(v))
        for u in range(mang.so_dinh)
        for v in mang.ke[mang.dau[u]:mang.dau[u + 1]]
        if u < v
    ]

    do_thi.add_edges_from(canh)
    return do_thi


def main() -> None:
    so_lan_chay = 1000
    beta = 0.3
    gamma = 0.1
    seed_ban_dau = 42
    dinh_nhiem_ban_dau = [0]

    mang = sinh_er(100, 0.08, 123)
    do_thi = chuyen_sang_networkx(mang)

    ket_qua_cua_minh: list[int] = []
    ket_qua_eon: list[int] = []

    eon: Any = __import__("EoN")

    for i in range(so_lan_chay):
        seed = seed_ban_dau + i

        kq_minh = chay_sir_lien_tuc(
            mang,
            beta,
            gamma,
            dinh_nhiem_ban_dau,
            seed,
        )
        ket_qua_cua_minh.append(kq_minh.tong_so_nhiem)

        _, S, _, _ = eon.fast_SIR(
            do_thi,
            tau=beta,
            gamma=gamma,
            initial_infecteds=dinh_nhiem_ban_dau,
            rng=np.random.default_rng(seed),
        )
        ket_qua_eon.append(int(mang.so_dinh - S[-1]))

    ks = ks_2samp(
        ket_qua_cua_minh,
        ket_qua_eon,
        method="asymp",
    )

    print(f"So lan chay moi thuat toan: {so_lan_chay}")
    print(f"Beta: {beta}")
    print(f"Gamma: {gamma}")
    print()
    print(
        f"So ca nhiem trung binh - EpiNet: "
        f"{np.mean(ket_qua_cua_minh):.3f}"
    )
    print(
        f"So ca nhiem trung binh - EoN: "
        f"{np.mean(ket_qua_eon):.3f}"
    )
    print(f"KS statistic: {ks.statistic:.6f}")
    print(f"KS p-value: {ks.pvalue:.6f}")

    if ks.pvalue > 0.05:
        print(
            "Ket luan: Chua co du bang chung de bac bo "
            "gia thuyet hai phan phoi giong nhau."
        )
    else:
        print(
            "Ket luan: Phat hien su khac biet co y nghia "
            "thong ke giua hai phan phoi."
        )


if __name__ == "__main__":
    main()

