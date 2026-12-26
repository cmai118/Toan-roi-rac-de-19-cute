from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_api_network_hop_le_va_loi() -> None:
    for payload in (
        {"loai": "ER", "n": 30, "p": 0.15, "seed": 42},
        {"loai": "BA", "n": 30, "m": 2, "seed": 42},
        {"loai": "WS", "n": 30, "k_ws": 4, "p": 0.2, "seed": 42},
    ):
        res = client.post("/network", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["so_dinh"] == 30
        assert data["so_canh"] == len(data["canh"])
        assert "nguong_dich_tc" in data

    assert client.post("/network", json={"loai": "ER", "n": 2001}).status_code == 422
    assert (
        client.post("/network", json={"loai": "WS", "n": 20, "k_ws": 3}).status_code
        == 422
    )
    assert (
        client.post("/network", json={"loai": "BA", "n": 5, "m": 5}).status_code == 422
    )


@pytest.mark.parametrize(
    "chien_luoc",
    ["none", "random", "degree", "betweenness", "articulation", "acquaintance"],
)
def test_api_vaccinate_hop_le(chien_luoc: str) -> None:
    res = client.post(
        "/vaccinate",
        json={
            "mang": {"loai": "BA", "n": 30, "m": 2, "seed": 7},
            "chien_luoc": chien_luoc,
            "k": 5,
            "seed": 11,
        },
    )
    assert res.status_code == 200
    data = res.json()
    expected = 0 if chien_luoc == "none" else 5
    assert data["so_dinh_da_tiem"] == expected
    assert len(set(data["dinh_da_tiem"])) == expected


def test_api_vaccinate_loi() -> None:
    res_k = client.post(
        "/vaccinate",
        json={
            "mang": {"loai": "BA", "n": 10, "m": 2, "seed": 1},
            "chien_luoc": "degree",
            "k": 10,
        },
    )
    assert res_k.status_code == 422

    res_cl = client.post(
        "/vaccinate",
        json={
            "mang": {"loai": "BA", "n": 10, "m": 2, "seed": 1},
            "chien_luoc": "khong_ton_tai",
            "k": 2,
        },
    )
    assert res_cl.status_code == 422


def test_api_simulate_sir_va_seir() -> None:
    for mo_hinh in ("SIR", "SEIR"):
        res = client.post(
            "/simulate",
            json={
                "mang": {"loai": "BA", "n": 40, "m": 2, "seed": 42},
                "mo_hinh": mo_hinh,
                "beta": 0.35,
                "gamma": 0.2,
                "chien_luoc": "degree",
                "k": 4,
                "so_lan_chay": 10,
                "seed": 100,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["so_lan_chay"] == 10
        assert data["so_da_tiem"] == 4
        assert data["tong_nhiem_ci"] >= 0.0
        assert len(data["thoi_gian"]) == len(data["I_tb"])
        for t in range(len(data["thoi_gian"])):
            tong = (
                data["S_tb"][t]
                + data["E_tb"][t]
                + data["I_tb"][t]
                + data["R_tb"][t]
                + data["so_da_tiem"]
            )
            assert tong == pytest.approx(40.0, abs=1e-2)
            assert data["I_ci"][t] >= 0.0


def test_api_simulate_loi() -> None:
    goc = {"mang": {"loai": "BA", "n": 30, "m": 2, "seed": 1}, "k": 2}
    assert client.post("/simulate", json={**goc, "beta": 1.2}).status_code == 422
    assert client.post("/simulate", json={**goc, "gamma": 0.0}).status_code == 422
    assert client.post("/simulate", json={**goc, "k": 30}).status_code == 422
    assert (
        client.post(
            "/simulate",
            json={"mang": {"loai": "ER", "n": 2500}, "k": 2},
        ).status_code
        == 422
    )


def test_api_multilayer_hop_le_va_loi() -> None:
    res = client.post(
        "/simulate/multilayer",
        json={
            "so_dinh": 36,
            "beta_gia_dinh": 0.4,
            "beta_truong_hoc": 0.15,
            "beta_noi_lam_viec": 0.1,
            "gamma": 0.25,
            "so_lan_chay": 10,
            "seed": 7,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["so_lan_chay"] == 10
    assert data["thong_ke_lop"]["canh_gia_dinh"] > 0
    assert data["tong_nhiem_ci"] >= 0.0
    assert len(data["thoi_gian"]) == len(data["I_tb"])

    assert (
        client.post("/simulate/multilayer", json={"gamma": 0.0}).status_code == 422
    )
    assert (
        client.post("/simulate/multilayer", json={"beta_gia_dinh": 1.5}).status_code
        == 422
    )


def test_api_edgelist_hop_le_va_loi() -> None:
    res = client.post(
        "/network/edgelist",
        json={"noi_dung": "1 2\n2 3\n3 1\n1 1\n"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["so_dinh"] == 3
    assert data["so_canh"] == 3
    assert data["he_so_phan_cum"] == pytest.approx(1.0)

    assert (
        client.post("/network/edgelist", json={"noi_dung": "1 1\n"}).status_code == 422
    )
    assert (
        client.post("/network/edgelist", json={"noi_dung": "1\n"}).status_code == 422
    )


def test_api_mang_that_hospital() -> None:
    res_net = client.post("/network", json={"loai": "HOSPITAL"})
    assert res_net.status_code == 200
    data_net = res_net.json()
    assert data_net["so_dinh"] == 75
    assert data_net["so_canh"] == 1139

    res_sim = client.post(
        "/simulate",
        json={
            "mang": {"loai": "HOSPITAL"},
            "beta": 0.15,
            "gamma": 0.25,
            "chien_luoc": "degree",
            "k": 8,
            "so_lan_chay": 10,
            "seed": 42,
        },
    )
    assert res_sim.status_code == 200
    data_sim = res_sim.json()
    assert data_sim["so_da_tiem"] == 8
    assert data_sim["tong_nhiem_tb"] > 0
