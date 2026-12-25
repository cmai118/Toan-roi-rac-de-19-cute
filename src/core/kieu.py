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
