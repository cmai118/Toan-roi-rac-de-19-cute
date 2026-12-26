from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Them thu muc src/ vao sys.path de import duoc core.*
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from core.dinh_cat import chon_dinh_cat_va_bo_sung
from core.kieu import Mang
from core.mang import sinh_ba, sinh_er, sinh_ws
from core.muc_tieu_tiem import chay_sir_co_tiem
from core.tiem import chon_nguoi_tiem
from core.trung_gian import tinh_do_trung_gian


def chon_theo_do_trung_gian(diem_bt: np.ndarray, k: int) -> list[int]:
    """Chon k dinh co betweenness centrality cao nhat."""
    if k == 0:
        return []
    thu_tu = sorted(range(len(diem_bt)), key=lambda u: (-float(diem_bt[u]), u))
    return thu_tu[:k]


def ve_bieu_do_mang(
    loai_mang: str,
    ty_le_tiem: list[float],
    du_lieu_mang: dict[str, dict[str, list[float]]],
    duong_dan_anh: Path,
) -> None:
    """Ve bieu do so sanh 5 chien luoc kem dai tin cay 95%."""
    ten_hien_thi = {
        "random": "Ngẫu nhiên (random)",
        "degree": "Theo bậc (degree)",
        "betweenness": "Độ trung gian (betweenness)",
        "articulation": "Đỉnh cắt (articulation)",
        "acquaintance": "Láng giềng (acquaintance)",
    }

    plt.figure(figsize=(8.5, 5.2))
    x = np.array(ty_le_tiem) * 100.0

    for chien_luoc, nhan in ten_hien_thi.items():
        tb = np.array(du_lieu_mang[chien_luoc]["trung_binh"], dtype=np.float64)
        ci95 = np.array(du_lieu_mang[chien_luoc]["ci95"], dtype=np.float64)
        plt.plot(x, tb, marker="o", linewidth=2, markersize=4, label=nhan)
        plt.fill_between(x, np.maximum(0.0, tb - ci95), tb + ci95, alpha=0.18)

    plt.title(f"So sánh 5 chiến lược tiêm chủng trên mạng {loai_mang.upper()}")
    plt.xlabel("Tỷ lệ dân số được tiêm chủng (%)")
    plt.ylabel("Tổng số người từng nhiễm trung bình")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(duong_dan_anh, dpi=180)
    plt.close()


def sinh_mang_theo_loai(loai_mang: str, n: int, seed: int) -> Mang:
    """Sinh mang ER, WS hoac BA voi bac trung binh gan bang 4."""
    if loai_mang == "er":
        return sinh_er(n=n, p=4.0 / (n - 1), seed=seed)
    if loai_mang == "ws":
        return sinh_ws(n=n, k=4, p=0.1, seed=seed)
    if loai_mang == "ba":
        return sinh_ba(n=n, m=2, seed=seed)
    raise ValueError(f"Loai mang khong hop le: {loai_mang}")


def chay_thuc_nghiem(
    n: int = 1_000,
    cac_ty_le_k: list[float] | None = None,
    so_mang: int = 10,
    so_luot_moi_mang: int = 100,
    beta: float = 0.35,
    gamma: float = 0.1,
    so_buoc: int = 60,
    seed_goc: int = 2026,
) -> dict[str, Any]:
    if cac_ty_le_k is None:
        cac_ty_le_k = [0.0, 0.05, 0.10, 0.15, 0.20]

    cac_loai_mang = ["er", "ws", "ba"]
    cac_chien_luoc = ["random", "degree", "betweenness", "articulation", "acquaintance"]
    k_max = round(max(cac_ty_le_k) * n)
    so_lan_chay = so_mang * so_luot_moi_mang

    # Warm-up Numba JIT
    mang_warm = sinh_er(30, 0.2, seed_goc)
    _ = chay_sir_co_tiem(mang_warm, beta, gamma, [0], [1], 5, seed_goc)

    ket_qua: dict[str, Any] = {
        "mo_ta": "So sanh 5 chien luoc tiem chung tren mang ER, WS, BA (N4 - H4)",
        "cau_hinh": {
            "n": n,
            "cac_ty_le_k": cac_ty_le_k,
            "so_mang": so_mang,
            "so_luot_moi_mang": so_luot_moi_mang,
            "so_lan_chay": so_lan_chay,
            "beta": beta,
            "gamma": gamma,
            "so_buoc": so_buoc,
            "seed_goc": seed_goc,
        },
        "mang": {},
    }

    for loai_mang in cac_loai_mang:
        print(
            f"\n=== Mang {loai_mang.upper()} "
            f"(n={n}, {so_mang} mang x {so_luot_moi_mang} luot = {so_lan_chay}) ==="
        )
        t0 = time.perf_counter()

        # Tinh dung Brandes, Tarjan va Degree tren TUNG mang trong tap so_mang
        cac_mang_info: list[
            tuple[int, Mang, list[int], list[int], list[int]]
        ] = []
        for idx_mang in range(so_mang):
            seed_mang = seed_goc + idx_mang * 1_000
            mang = sinh_mang_theo_loai(loai_mang, n, seed=seed_mang)
            deg_rank = chon_nguoi_tiem(mang, "degree", k_max, seed=seed_mang)
            bt_rank = chon_theo_do_trung_gian(tinh_do_trung_gian(mang), k_max)
            ap_rank = chon_dinh_cat_va_bo_sung(mang, k_max)
            cac_mang_info.append((seed_mang, mang, deg_rank, bt_rank, ap_rank))
        print(f"  Da chuan bi {so_mang} mang + tinh rank ({time.perf_counter() - t0:.1f}s)")

        du_lieu_mang: dict[str, dict[str, list[float]]] = {
            cl: {"trung_binh": [], "do_lech_chuan": [], "ci95": []}
            for cl in cac_chien_luoc
        }

        for ty_le in cac_ty_le_k:
            k = round(ty_le * n)
            print(f"  -> Ty le tiem: {ty_le * 100:.0f}% (k={k})")

            for cl in cac_chien_luoc:
                quy_mo_dich: list[float] = []

                for idx_mang, (seed_mang, mang, deg_rank, bt_rank, ap_rank) in (
                    enumerate(cac_mang_info)
                ):
                    if cl == "degree":
                        da_tiem_co_dinh = deg_rank[:k]
                    elif cl == "betweenness":
                        da_tiem_co_dinh = bt_rank[:k]
                    elif cl == "articulation":
                        da_tiem_co_dinh = ap_rank[:k]
                    else:
                        da_tiem_co_dinh = []

                    tap_tiem_co_dinh = set(da_tiem_co_dinh)
                    ung_vien_co_dinh = [
                        u for u in range(n) if u not in tap_tiem_co_dinh
                    ]

                    for r in range(so_luot_moi_mang):
                        seed_run = seed_mang + r * 13 + int(ty_le * 1000)
                        rng = np.random.default_rng(seed_run)

                        if cl in ("random", "acquaintance"):
                            da_tiem = chon_nguoi_tiem(
                                mang, cl, k, seed=seed_run + 1
                            )
                            tap_tiem = set(da_tiem)
                            ung_vien = [u for u in range(n) if u not in tap_tiem]
                            nguon = int(rng.choice(ung_vien))
                        else:
                            da_tiem = da_tiem_co_dinh
                            nguon = int(rng.choice(ung_vien_co_dinh))

                        kq_sir = chay_sir_co_tiem(
                            mang=mang,
                            beta=beta,
                            gamma=gamma,
                            dinh_nhiem_ban_dau=[nguon],
                            dinh_da_tiem=da_tiem,
                            so_buoc=so_buoc,
                            seed=seed_run + 2,
                        )
                        quy_mo_dich.append(float(kq_sir.I[-1] + kq_sir.R[-1]))

                arr = np.array(quy_mo_dich, dtype=np.float64)
                tb = float(np.mean(arr))
                std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                ci95 = (
                    float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
                )

                du_lieu_mang[cl]["trung_binh"].append(round(tb, 4))
                du_lieu_mang[cl]["do_lech_chuan"].append(round(std, 4))
                du_lieu_mang[cl]["ci95"].append(round(ci95, 4))

        print(f"--> Xong mang {loai_mang.upper()} trong {time.perf_counter() - t0:.1f}s")
        ket_qua["mang"][loai_mang] = du_lieu_mang

    return ket_qua


def main() -> None:
    thu_muc_kq = ROOT_DIR / "results"
    thu_muc_kq.mkdir(parents=True, exist_ok=True)

    du_lieu = chay_thuc_nghiem(
        n=1_000,
        cac_ty_le_k=[0.0, 0.05, 0.10, 0.15, 0.20],
        so_mang=10,
        so_luot_moi_mang=100,
        beta=0.35,
        gamma=0.1,
        so_buoc=60,
        seed_goc=2026,
    )

    duong_dan_json = thu_muc_kq / "so_sanh_chien_luoc.json"
    with open(duong_dan_json, "w", encoding="utf-8") as f:
        json.dump(du_lieu, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu du lieu JSON: {duong_dan_json}")

    for loai_mang in ("er", "ws", "ba"):
        duong_dan_png = thu_muc_kq / f"so_sanh_{loai_mang}.png"
        ve_bieu_do_mang(
            loai_mang=loai_mang,
            ty_le_tiem=du_lieu["cau_hinh"]["cac_ty_le_k"],
            du_lieu_mang=du_lieu["mang"][loai_mang],
            duong_dan_anh=duong_dan_png,
        )
        print(f"Da ve bieu do: {duong_dan_png}")


if __name__ == "__main__":
    main()
