from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GBM:
    spot: float
    rate: float
    vol: float
    div: float = 0.0

    def forward(self, t):
        raise NotImplementedError

    def discount(self, t):
        raise NotImplementedError

    def terminal(self, t, z):
        raise NotImplementedError
