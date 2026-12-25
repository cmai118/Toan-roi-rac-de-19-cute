import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


from core.celf import chon_tiem_celf
from core.greedy import chon_tiem_greedy
from core.mang import sinh_ba
from core.muc_tieu_tiem import tao_ham_muc_tieu_tiem
from core.tiem import chon_nguoi_tiem


def main() -> None:
    so_dinh = 200
    m = 3
    beta = 0.15
    gamma = 0.3
    so_buoc = 30
    seed_mang = 42
    cac_seed = list(range(100, 130))

    mang = sinh_ba(n=so_dinh, m=m, seed=seed_mang)
    cac_dinh_ung_vien = list(range(1, so_dinh))

    muc_tieu = tao_ham_muc_tieu_tiem(
        mang=mang,
        beta=beta,
        gamma=gamma,
        dinh_nhiem_ban_dau=[0],
        so_buoc=so_buoc,
        cac_seed=cac_seed,
    )

    print("Dang chay Greedy...")
    bat_dau = time.perf_counter()
    tap_greedy = chon_tiem_greedy(
        muc_tieu, so_dinh, 10, cac_dinh_ung_vien
    )
    thoi_gian_greedy = time.perf_counter() - bat_dau

    print("Dang chay CELF...")
    bat_dau = time.perf_counter()
    tap_celf = chon_tiem_celf(
        muc_tieu, so_dinh, 10, cac_dinh_ung_vien
    )
    thoi_gian_celf = time.perf_counter() - bat_dau

    print("Dang chay Degree...")
    bat_dau = time.perf_counter()
    tap_degree = [
        dinh
        for dinh in chon_nguoi_tiem(
            mang=mang, cach="degree", k=11, seed=seed_mang
        )
        if dinh != 0
    ][:10]
    thoi_gian_degree = time.perf_counter() - bat_dau

    ket_qua: list[dict[str, object]] = []

    for k in range(1, 11):
        print(f"Dang danh gia k={k}...")

        cac_phuong_phap = [
            ("Greedy", tap_greedy[:k]),
            ("CELF", tap_celf[:k]),
            ("Degree", tap_degree[:k]),
        ]

        for ten, tap_dinh in cac_phuong_phap:
            diem = muc_tieu(tap_dinh)
            ket_qua.append(
                {
                    "k": k,
                    "phuong_phap": ten,
                    "tap_dinh": tap_dinh,
                    "so_dinh_duoc_cuu": diem,
                }
            )
            print(f"  {ten}: {diem:.3f}")

    du_lieu = {
        "cau_hinh": {
            "loai_mang": "Barabasi-Albert",
            "so_dinh": so_dinh,
            "m": m,
            "beta": beta,
            "gamma": gamma,
            "so_buoc": so_buoc,
            "seed_mang": seed_mang,
            "cac_seed": cac_seed,
        },
        "thoi_gian_chon_giay": {
            "Greedy": thoi_gian_greedy,
            "CELF": thoi_gian_celf,
            "Degree": thoi_gian_degree,
        },
        "ket_qua": ket_qua,
    }

    duong_dan = Path("results")
    duong_dan.mkdir(exist_ok=True)

    tep_ket_qua = duong_dan / "thi_nghiem_celf.json"
    tep_ket_qua.write_text(
        json.dumps(du_lieu, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nDa luu ket qua tai: {tep_ket_qua}")
    print("\nThoi gian chon tap dinh:")
    for ten, thoi_gian in du_lieu["thoi_gian_chon_giay"].items():
        print(f"  {ten}: {thoi_gian:.3f} giay")


if __name__ == "__main__":
    main()


