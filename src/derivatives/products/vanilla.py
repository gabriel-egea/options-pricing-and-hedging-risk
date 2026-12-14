from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EuropeanOption:
    strike: float
    maturity: float
    kind: str = "call"

    def payoff(self, spot):
        raise NotImplementedError
