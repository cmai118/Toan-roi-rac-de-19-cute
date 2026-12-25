from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
ChienLuoc = Literal["random", "degree", "acquaintance"]


@dataclass(frozen=True)
class Mang:
    so_dinh: int
    dau: IntArray
    ke: IntArray


@dataclass(frozen=True)
class KetQuaSir:
    S: IntArray
    I: IntArray
    R: IntArray

@dataclass(frozen=True)
class KetQuaSeir:
    S: IntArray
    E: IntArray
    I: IntArray
    R: IntArray


@dataclass(frozen=True)
class KetQuaSirLienTuc:
    tong_so_nhiem: int
    thoi_gian_ket_thuc: float
