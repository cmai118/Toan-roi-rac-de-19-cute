from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.mang_that import chuyen_sang_mang, doc_danh_sach_canh
from core.dinh_cat import chon_dinh_cat_va_bo_sung
from core.kieu import Mang
from core.mang import sinh_ba, sinh_er, sinh_ws
from core.muc_tieu_tiem import chay_sir_co_tiem
from core.sir import chay_sir
from core.tiem import chon_nguoi_tiem
from core.trung_gian import tinh_do_trung_gian


def benchmark_numba_speedup(
    so_lan_chay: int = 50,
    beta: float = 0.35,
    gamma: float = 0.2,
    so_buoc: int = 60,
    seed_goc: int = 2026,
) -> list[dict[str, Any]]:
    ket_qua: list[dict[str, Any]] = []

    # Warm-up Numba de khong tinh thoi gian bien dich JIT
    mang_warm = sinh_er(50, 0.1, seed_goc)
    _ = chay_sir_co_tiem(mang_warm, beta, gamma, [0], [1], 10, seed_goc)

    for n in (1_000, 5_000):
        mang = sinh_er(n, 4.0 / (n - 1), seed_goc)
        da_tiem = chon_nguoi_tiem(mang, "degree", round(0.1 * n), seed_goc)
        tap_tiem = set(da_tiem)
        nguon = next(u for u in range(n) if u not in tap_tiem)

        t0 = time.perf_counter()
        for i in range(so_lan_chay):
            chay_sir(mang, beta, gamma, [nguon], so_buoc, seed_goc + i)
        t_numpy = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i in range(so_lan_chay):
            chay_sir_co_tiem(
                mang, beta, gamma, [nguon], da_tiem, so_buoc, seed_goc + i
            )
        t_numba = time.perf_counter() - t0

        tang_toc = t_numpy / t_numba if t_numba > 0 else 0.0
        ket_qua.append(
            {
                "n": n,
                "so_canh": int(len(mang.ke) // 2),
                "so_lan_chay": so_lan_chay,
                "thoi_gian_numpy_giay": round(t_numpy, 4),
                "thoi_gian_numba_giay": round(t_numba, 4),
                "he_so_tang_toc": round(tang_toc, 2),
            }
        )
        print(
            f"[Numba] n={n:,}: NumPy={t_numpy:.4f}s | Numba={t_numba:.4f}s "
            f"| nhanh hon {tang_toc:.2f}x"
        )

    return ket_qua


def benchmark_sinh_mang_lon(seed_goc: int = 2026) -> list[dict[str, Any]]:
    ket_qua: list[dict[str, Any]] = []

    for n in (1_000, 10_000, 100_000):
        t0 = time.perf_counter()
        mang_er = sinh_er(n, 4.0 / (n - 1), seed_goc)
        t_er = time.perf_counter() - t0

        t0 = time.perf_counter()
        mang_ba = sinh_ba(n, 2, seed_goc)
        t_ba = time.perf_counter() - t0

        t_ws: float | None = None
        canh_ws: int | None = None
        ghi_chu_ws: str | None = None
        if n <= 10_000:
            t0 = time.perf_counter()
            mang_ws = sinh_ws(n, 4, 0.1, seed_goc)
            t_ws = round(time.perf_counter() - t0, 4)
            canh_ws = int(len(mang_ws.ke) // 2)
        else:
            ghi_chu_ws = (
                "Bo qua n=100000 vi sinh_ws hien quet ung vien O(n) moi lan noi lai."
            )

        t0 = time.perf_counter()
        chay_sir(mang_er, 0.35, 0.2, [0], 40, seed_goc)
        t_sir = time.perf_counter() - t0

        ket_qua.append(
            {
                "n": n,
                "er_so_canh": int(len(mang_er.ke) // 2),
                "er_thoi_gian_giay": round(t_er, 4),
                "ba_so_canh": int(len(mang_ba.ke) // 2),
                "ba_thoi_gian_giay": round(t_ba, 4),
                "ws_so_canh": canh_ws,
                "ws_thoi_gian_giay": t_ws,
                "ws_ghi_chu": ghi_chu_ws,
                "sir_er_40_buoc_giay": round(t_sir, 4),
            }
        )
        print(
            f"[Mang lon] n={n:,}: ER={t_er:.4f}s | BA={t_ba:.4f}s | "
            f"WS={t_ws}s | SIR(ER,40 buoc)={t_sir:.4f}s"
        )

    return ket_qua


def _chay_chien_luoc_mang_that(
    ten: str,
    mang: Mang,
    *,
    chay_betweenness: bool,
    so_lan_chay: int = 50,
    beta: float = 0.25,
    gamma: float = 0.2,
    so_buoc: int = 50,
    seed_goc: int = 2026,
) -> dict[str, Any]:
    n = mang.so_dinh
    m = int(len(mang.ke) // 2)
    k = max(1, round(0.1 * n))
    rng = np.random.default_rng(seed_goc)

    ds_chien_luoc: dict[str, dict[str, Any]] = {}
    cac_cl = ["none", "random", "degree", "acquaintance", "articulation"]
    if chay_betweenness:
        cac_cl.append("betweenness")

    for cl in cac_cl:
        t_chon_0 = time.perf_counter()
        if cl == "none":
            da_tiem: list[int] = []
        elif cl in ("random", "degree", "acquaintance"):
            da_tiem = chon_nguoi_tiem(mang, cl, k, seed_goc)
        elif cl == "articulation":
            da_tiem = chon_dinh_cat_va_bo_sung(mang, k)
        else:
            diem_bt = tinh_do_trung_gian(mang)
            da_tiem = sorted(range(n), key=lambda u: (-float(diem_bt[u]), u))[:k]
        t_chon = time.perf_counter() - t_chon_0

        tap_tiem = set(da_tiem)
        ung_vien = [u for u in range(n) if u not in tap_tiem]
        quy_mo: list[float] = []

        t_sim_0 = time.perf_counter()
        for i in range(so_lan_chay):
            nguon = int(rng.choice(ung_vien))
            kq = chay_sir_co_tiem(
                mang, beta, gamma, [nguon], da_tiem, so_buoc, seed_goc + i
            )
            quy_mo.append(float(kq.I[-1] + kq.R[-1]))
        t_sim = time.perf_counter() - t_sim_0

        arr = np.array(quy_mo, dtype=np.float64)
        ds_chien_luoc[cl] = {
            "k": 0 if cl == "none" else k,
            "tong_nhiem_tb": round(float(arr.mean()), 2),
            "ci95": round(float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr))), 2),
            "thoi_gian_chon_giay": round(t_chon, 4),
            "thoi_gian_mo_phong_giay": round(t_sim, 4),
        }

    ghi_chu: str | None = None
    if not chay_betweenness:
        ghi_chu = (
            "Bo qua Brandes betweenness tren SNAP ego-Facebook "
            f"(n={n:,}, m={m:,}) do do phuc tap O(|V||E|)."
        )

    print(
        f"[Mang that] {ten}: n={n:,}, m={m:,}, k={k} -> "
        + ", ".join(
            f"{cl}={v['tong_nhiem_tb']:.1f}" for cl, v in ds_chien_luoc.items()
        )
    )
    return {
        "ten": ten,
        "so_dinh": n,
        "so_canh": m,
        "k_10_phan_tram": k,
        "so_lan_chay": so_lan_chay,
        "beta": beta,
        "gamma": gamma,
        "so_buoc": so_buoc,
        "chien_luoc": ds_chien_luoc,
        "ghi_chu": ghi_chu,
    }


def benchmark_mang_that() -> list[dict[str, Any]]:
    sp = chuyen_sang_mang(
        doc_danh_sach_canh(
            ROOT_DIR / "data" / "sociopatterns_hospital.txt",
            cot_u=1,
            cot_v=2,
        )
    )
    fb = chuyen_sang_mang(
        doc_danh_sach_canh(
            ROOT_DIR / "data" / "snap_facebook_combined.txt",
            cot_u=0,
            cot_v=1,
        )
    )
    return [
        _chay_chien_luoc_mang_that(
            "SocioPatterns Hospital", sp, chay_betweenness=True, beta=0.15, gamma=0.25
        ),
        _chay_chien_luoc_mang_that(
            "SNAP ego-Facebook", fb, chay_betweenness=False, beta=0.10, gamma=0.25
        ),
    ]


def main() -> None:
    ket_qua = {
        "mo_ta": "Benchmark toc do Numba, sinh mang lon va mang that (N1)",
        "seed_goc": 2026,
        "so_sanh_numba": benchmark_numba_speedup(),
        "mang_lon": benchmark_sinh_mang_lon(),
        "mang_that": benchmark_mang_that(),
    }

    dau_ra = ROOT_DIR / "results" / "benchmark_toc_do.json"
    dau_ra.parent.mkdir(parents=True, exist_ok=True)
    dau_ra.write_text(
        json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nDa luu ket qua benchmark tai: {dau_ra}")


if __name__ == "__main__":
    main()
