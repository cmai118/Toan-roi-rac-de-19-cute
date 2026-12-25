from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Them thu muc src/ vao sys.path de import duoc core.*
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from core.dinh_cat import chon_dinh_cat_va_bo_sung
from core.kieu import Mang
from core.mang import sinh_ba, sinh_er, sinh_ws
from core.sir import chay_sir
from core.tiem import chon_nguoi_tiem
from core.trung_gian import tinh_do_trung_gian


def loai_bo_dinh(mang: Mang, dinh_tiem: set[int]) -> Mang:
    """Tao mang moi sau khi loai bo cac canh noi toi dinh da tiem."""
    if not dinh_tiem:
        return mang

    n = mang.so_dinh
    u_list: list[int] = []
    v_list: list[int] = []

    for u in range(n):
        if u in dinh_tiem:
            continue
        for v_raw in mang.ke[mang.dau[u] : mang.dau[u + 1]]:
            v = int(v_raw)
            if v > u and v not in dinh_tiem:
                u_list.append(u)
                v_list.append(v)

    bac = np.zeros(n, dtype=np.int64)
    for u, v in zip(u_list, v_list, strict=True):
        bac[u] += 1
        bac[v] += 1

    dau = np.zeros(n + 1, dtype=np.int64)
    dau[1:] = np.cumsum(bac)

    ke = np.empty(2 * len(u_list), dtype=np.int64)
    vi_tri = dau[:-1].copy()
    for u, v in zip(u_list, v_list, strict=True):
        ke[vi_tri[u]] = v
        vi_tri[u] += 1
        ke[vi_tri[v]] = u
        vi_tri[v] += 1

    return Mang(so_dinh=n, dau=dau, ke=ke)


def chon_theo_do_trung_gian(diem_bt: np.ndarray, k: int) -> list[int]:
    """Chon k dinh co betweenness centrality cao nhat."""
    if k == 0:
        return []
    thu_tu = sorted(range(len(diem_bt)), key=lambda u: (-float(diem_bt[u]), u))
    return thu_tu[:k]


def ve_bieu_do_mang(
    loai_mang: str,
    ty_le_tiem: list[float],
    du_lieu_mang: dict,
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
        plt.fill_between(x, tb - ci95, tb + ci95, alpha=0.18)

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
    so_lan_chay: int = 100,
    beta: float = 0.35,
    gamma: float = 0.1,
    so_buoc: int = 60,
    seed_goc: int = 2026,
) -> dict:
    if cac_ty_le_k is None:
        cac_ty_le_k = [0.0, 0.05, 0.10, 0.15, 0.20]

    cac_loai_mang = ["er", "ws", "ba"]
    cac_chien_luoc = ["random", "degree", "betweenness", "articulation", "acquaintance"]

    ket_qua: dict = {
        "mo_ta": "So sanh 5 chien luoc tiem chung tren mang ER, WS, BA (N4 - H4)",
        "cau_hinh": {
            "n": n,
            "cac_ty_le_k": cac_ty_le_k,
            "so_lan_chay": so_lan_chay,
            "beta": beta,
            "gamma": gamma,
            "so_buoc": so_buoc,
            "seed_goc": seed_goc,
        },
        "mang": {},
    }

    for loai_mang in cac_loai_mang:
        print(f"\n=== Mang {loai_mang.upper()} (n={n}, {so_lan_chay} lan chay) ===")
        t0 = time.perf_counter()

        # Tinh truoc 1 mang dai dien cho betweenness de tranh Brandes qua cham
        mang_mau = sinh_mang_theo_loai(loai_mang, n, seed=seed_goc)
        diem_bt_mau = tinh_do_trung_gian(mang_mau)
        dinh_cat_mau = chon_dinh_cat_va_bo_sung(mang_mau, int(max(cac_ty_le_k) * n))

        du_lieu_mang: dict[str, dict[str, list[float]]] = {
            cl: {"trung_binh": [], "do_lech_chuan": [], "ci95": []}
            for cl in cac_chien_luoc
        }

        for ty_le in cac_ty_le_k:
            k = round(ty_le * n)
            print(f"  -> Ty le tiem: {ty_le * 100:.0f}% (k={k})")

            for cl in cac_chien_luoc:
                quy_mo_dich: list[float] = []

                for r in range(so_lan_chay):
                    seed_run = seed_goc + r * 100 + int(ty_le * 1000)
                    rng = np.random.default_rng(seed_run)
                    mang = sinh_mang_theo_loai(loai_mang, n, seed=seed_run)

                    if cl in ("random", "degree", "acquaintance"):
                        da_tiem = set(chon_nguoi_tiem(mang, cl, k, seed=seed_run + 1))
                    elif cl == "betweenness":
                        da_tiem = set(chon_theo_do_trung_gian(diem_bt_mau, k))
                    else:  # articulation
                        da_tiem = set(dinh_cat_mau[:k])

                    mang_sau_tiem = loai_bo_dinh(mang, da_tiem)

                    # Chon ngau nhien 1 dinh nguon chua bi tiem
                    ung_vien = [u for u in range(n) if u not in da_tiem]
                    nguon = int(rng.choice(ung_vien))

                    kq_sir = chay_sir(
                        mang=mang_sau_tiem,
                        beta=beta,
                        gamma=gamma,
                        dinh_nhiem_ban_dau=[nguon],
                        so_buoc=so_buoc,
                        seed=seed_run + 2,
                    )
                    tong_nhiem = float(kq_sir.I[-1] + kq_sir.R[-1])
                    quy_mo_dich.append(tong_nhiem)

                arr = np.array(quy_mo_dich, dtype=np.float64)
                tb = float(np.mean(arr))
                std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                ci95 = float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0

                du_lieu_mang[cl]["trung_binh"].append(round(tb, 4))
                du_lieu_mang[cl]["do_lech_chuan"].append(round(std, 4))
                du_lieu_mang[cl]["ci95"].append(round(ci95, 4))

        print(f"--> Xong mang {loai_mang.upper()} trong {time.perf_counter() - t0:.1f}s")
        ket_qua["mang"][loai_mang] = du_lieu_mang

    return ket_qua


def main() -> None:
    thu_muc_kq = ROOT_DIR / "results"
    thu_muc_kq.mkdir(parents=True, exist_ok=True)

    # Mac dinh de so_lan_chay=100 de ban chay thu nhanh va on dinh.
    # Khi chot bao cao cuoi, neu may du nhanh ban co the tang len 1000.
    du_lieu = chay_thuc_nghiem(
        n=1_000,
        cac_ty_le_k=[0.0, 0.05, 0.10, 0.15, 0.20],
        so_lan_chay=100,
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