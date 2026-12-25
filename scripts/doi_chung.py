from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import ks_2samp  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.kieu import Mang
from core.mang import sinh_er
from core.sir import chay_sir


def chuyen_sang_networkx(mang: Mang) -> nx.Graph[int]:
    do_thi: nx.Graph[int] = nx.Graph()
    do_thi.add_nodes_from(range(mang.so_dinh))
    canh = [
        (u, int(v))
        for u in range(mang.so_dinh)
        for v in mang.ke[mang.dau[u] : mang.dau[u + 1]]
        if u < v
    ]
    do_thi.add_edges_from(canh)
    return do_thi


def main() -> None:
    so_dinh = 300
    p_mang = 0.04
    seed_mang = 123
    beta = 0.35
    gamma = 1.0
    so_lan_chay = 1000
    seed_ban_dau = 42
    dinh_nhiem_ban_dau = [0]

    mang = sinh_er(so_dinh, p_mang, seed_mang)
    do_thi = chuyen_sang_networkx(mang)

    eon: Any = __import__("EoN")
    ket_qua_epinet: list[int] = []
    ket_qua_eon: list[int] = []

    for i in range(so_lan_chay):
        seed = seed_ban_dau + i
        kq_sir = chay_sir(
            mang,
            beta=beta,
            gamma=gamma,
            dinh_nhiem_ban_dau=dinh_nhiem_ban_dau,
            so_buoc=so_dinh,
            seed=seed,
        )
        ket_qua_epinet.append(int(kq_sir.I[-1] + kq_sir.R[-1]))

        _, s_eon, _, _ = eon.basic_discrete_SIR(
            do_thi,
            p=beta,
            initial_infecteds=dinh_nhiem_ban_dau,
            rng=np.random.default_rng(seed),
        )
        ket_qua_eon.append(int(so_dinh - s_eon[-1]))

    ks = ks_2samp(ket_qua_epinet, ket_qua_eon, method="asymp")
    p_value = float(ks.pvalue)
    statistic = float(ks.statistic)
    tb_epinet = float(np.mean(ket_qua_epinet))
    tb_eon = float(np.mean(ket_qua_eon))

    if p_value > 0.05:
        ket_luan = (
            "Chua thay khac biet co y nghia thong ke giua hai phan phoi "
            "(khong phai chung minh hai phan phoi giong het nhau)."
        )
    else:
        ket_luan = (
            "Phat hien khac biet co y nghia thong ke giua hai phan phoi."
        )

    du_lieu = {
        "mo_hinh": "SIR roi rac (gamma = 1.0) vs EoN.basic_discrete_SIR",
        "mang": {"loai": "ER", "n": so_dinh, "p": p_mang, "seed": seed_mang},
        "beta": beta,
        "gamma": gamma,
        "so_lan_chay": so_lan_chay,
        "seed_ban_dau": seed_ban_dau,
        "dinh_nhiem_ban_dau": dinh_nhiem_ban_dau,
        "trung_binh_epinet": round(tb_epinet, 4),
        "trung_binh_eon": round(tb_eon, 4),
        "ks_statistic": round(statistic, 6),
        "ks_pvalue": round(p_value, 6),
        "ket_luan": ket_luan,
    }

    dau_ra = ROOT / "results" / "doi_chung_eon_roi_rac.json"
    dau_ra.parent.mkdir(parents=True, exist_ok=True)
    dau_ra.write_text(
        json.dumps(du_lieu, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"So lan chay: {so_lan_chay} | ER(n={so_dinh}, p={p_mang}, seed={seed_mang})")
    print(f"beta={beta}, gamma={gamma}")
    print(f"Trung binh EpiNet: {tb_epinet:.4f}")
    print(f"Trung binh EoN:    {tb_eon:.4f}")
    print(f"KS statistic:      {statistic:.6f}")
    print(f"KS p-value:        {p_value:.6f}")
    print(f"Ket luan: {ket_luan}")
    print(f"Da luu ket qua tai {dau_ra}")


if __name__ == "__main__":
    main()
