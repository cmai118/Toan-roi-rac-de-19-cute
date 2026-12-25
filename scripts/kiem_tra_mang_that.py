from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.chi_so import tinh_chi_so_mang
from app.mang_that import chuyen_sang_mang, doc_danh_sach_canh
from core.sir import chay_sir


def phan_tich_mang(
    ten: str,
    duong_dan: Path,
    *,
    cot_u: int = 0,
    cot_v: int = 1,
    bo_dong_dau: bool = False,
    dau_phan_cach: str | None = None,
) -> dict[str, object]:
    du_lieu = doc_danh_sach_canh(
        duong_dan,
        cot_u=cot_u,
        cot_v=cot_v,
        bo_dong_dau=bo_dong_dau,
        dau_phan_cach=dau_phan_cach,
    )
    mang = chuyen_sang_mang(du_lieu)
    chi_so = tinh_chi_so_mang(du_lieu.so_dinh, du_lieu.canh)
    sir = chay_sir(
        mang,
        beta=0.25,
        gamma=0.2,
        dinh_nhiem_ban_dau=[0],
        so_buoc=50,
        seed=42,
    )
    return {
        "ten": ten,
        "tep": str(duong_dan.relative_to(ROOT)).replace("\\", "/"),
        "so_dinh": chi_so.so_dinh,
        "so_canh": chi_so.so_canh,
        "bac_trung_binh": round(chi_so.bac_trung_binh, 4),
        "he_so_phan_cum": round(chi_so.he_so_phan_cum, 4),
        "duong_kinh": chi_so.duong_kinh,
        "lien_thong": chi_so.lien_thong,
        "duong_kinh_tren_thanh_phan_lon_nhat": (
            chi_so.duong_kinh_tren_thanh_phan_lon_nhat
        ),
        "kich_thuoc_thanh_phan_lon_nhat": chi_so.kich_thuoc_thanh_phan_lon_nhat,
        "thu_nghiem_sir_buoc_50_tong_nhiem": int(sir.I[-1] + sir.R[-1]),
    }


def main() -> None:
    ket_qua = [
        phan_tich_mang(
            "SocioPatterns Hospital",
            ROOT / "data" / "sociopatterns_hospital.txt",
            cot_u=1,
            cot_v=2,
        ),
        phan_tich_mang(
            "SNAP ego-Facebook",
            ROOT / "data" / "snap_facebook_combined.txt",
            cot_u=0,
            cot_v=1,
        ),
    ]
    dau_ra = ROOT / "results" / "mang_that.json"
    dau_ra.parent.mkdir(parents=True, exist_ok=True)
    dau_ra.write_text(
        json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Da luu ket qua mang that tai {dau_ra}")
    for muc in ket_qua:
        print(
            f"- {muc['ten']}: n={muc['so_dinh']}, m={muc['so_canh']}, "
            f"<k>={muc['bac_trung_binh']}, C={muc['he_so_phan_cum']}, "
            f"D={muc['duong_kinh']}, lien_thong={muc['lien_thong']}"
        )


if __name__ == "__main__":
    main()
