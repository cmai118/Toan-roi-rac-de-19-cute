from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

# Them thu muc src/ vao sys.path de import duoc core.*
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from core.mang import sinh_er
from core.tham_thau import chay_newman_ziff


def tinh_tc_ly_thuyet(dau: np.ndarray) -> tuple[float, float, float]:
    """Tinh <k>, <k^2> va nguong dich ly thuyet Tc = (<k^2> - <k>) / <k>."""
    bac = np.diff(dau).astype(np.float64)
    k_tb = float(np.mean(bac))
    k2_tb = float(np.mean(bac**2))
    if k_tb == 0.0:
        return 0.0, 0.0, 0.0
    tc = (k2_tb - k_tb) / k_tb
    return k_tb, k2_tb, tc


def chay_thi_nghiem(
    cac_co_mang: list[int],
    k_muc_tieu: float = 4.0,
    so_lan_chay: int = 20,
    seed_goc: int = 100,
) -> dict:
    seeds = list(range(seed_goc, seed_goc + so_lan_chay))
    ket_qua_tong_hop: list[dict] = []

    for n in cac_co_mang:
        p = k_muc_tieu / (n - 1)
        print(f"\n=== Dang chay n = {n:,}, p = {p:.6f} ({so_lan_chay} lan) ===")
        t0 = time.perf_counter()

        chi_tiet_runs: list[dict] = []
        ds_tc: list[float] = []
        ds_t_nz: list[float] = []

        for idx, seed in enumerate(seeds, start=1):
            mang = sinh_er(n=n, p=p, seed=seed)
            k_tb, k2_tb, tc = tinh_tc_ly_thuyet(mang.dau)
            kq_nz = chay_newman_ziff(mang, seed=seed + 10_000)

            if kq_nz.nguong is None:
                continue

            t_nz = float(kq_nz.nguong)
            ds_tc.append(tc)
            ds_t_nz.append(t_nz)
            chi_tiet_runs.append(
                {
                    "seed_mang": seed,
                    "seed_nz": seed + 10_000,
                    "k_tb": round(k_tb, 4),
                    "k2_tb": round(k2_tb, 4),
                    "tc_ly_thuyet": round(tc, 6),
                    "t_newman_ziff": round(t_nz, 6),
                }
            )
            print(
                f"  [{idx:02d}/{so_lan_chay}] seed={seed} | "
                f"<k>={k_tb:.3f} | Tc={tc:.4f} | T_NZ={t_nz:.4f}"
            )

        tc_tb = float(np.mean(ds_tc))
        t_nz_tb = float(np.mean(ds_t_nz))
        sai_so_phan_tram = abs(t_nz_tb - tc_tb) / tc_tb * 100.0
        thoi_gian = time.perf_counter() - t0

        print(
            f"--> Xong n = {n:,} trong {thoi_gian:.1f}s | "
            f"Tc_tb = {tc_tb:.4f} | T_NZ_tb = {t_nz_tb:.4f} | "
            f"Sai so = {sai_so_phan_tram:.2f}%"
        )

        ket_qua_tong_hop.append(
            {
                "n": n,
                "p": p,
                "so_lan_chay": len(chi_tiet_runs),
                "tc_trung_binh": round(tc_tb, 6),
                "t_nz_trung_binh": round(t_nz_tb, 6),
                "sai_so_tuong_doi_phan_tram": round(sai_so_phan_tram, 4),
                "dat_nguong_10_phan_tram": bool(sai_so_phan_tram <= 10.0),
                "thoi_gian_giay": round(thoi_gian, 2),
                "chi_tiet": chi_tiet_runs,
            }
        )

    return {
        "mo_ta": "Kiem tra nguong dich Tc tren mang ER voi gamma=1 (N3 - H3)",
        "k_muc_tieu": k_muc_tieu,
        "seed_goc": seed_goc,
        "seeds": seeds,
        "ket_qua": ket_qua_tong_hop,
    }


def main() -> None:
    # Mac dinh chay n = 2000 va n = 10000 (nhanh, du tieu chi >= 10000).
    # Neu may khoe, ban co the them 100_000 vao danh sach duoi day.
    cac_co_mang = [2_000, 10_000]

    du_lieu = chay_thi_nghiem(
        cac_co_mang=cac_co_mang,
        k_muc_tieu=4.0,
        so_lan_chay=20,
        seed_goc=100,
    )

    thu_muc_kq = ROOT_DIR / "results"
    thu_muc_kq.mkdir(parents=True, exist_ok=True)
    duong_dan_json = thu_muc_kq / "thi_nghiem_nguong.json"

    with open(duong_dan_json, "w", encoding="utf-8") as f:
        json.dump(du_lieu, f, ensure_ascii=False, indent=2)

    print(f"\nDa luu ket qua vao: {duong_dan_json}")


if __name__ == "__main__":
    main()