import numpy as np
from scipy.stats import norm

from derivatives.models.gbm import GBM
from derivatives.products.vanilla import EuropeanOption


def d1_d2(option: EuropeanOption, model: GBM):
    raise NotImplementedError


def price(option: EuropeanOption, model: GBM) -> float:
    raise NotImplementedError


def greeks(option: EuropeanOption, model: GBM) -> dict:
    raise NotImplementedError
