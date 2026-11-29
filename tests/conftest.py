import numpy as np
import pytest


@pytest.fixture
def flat_grid():
    """40x40 grid, flat ground at z=0, res 0.5 m."""
    n = 40
    zeros = np.zeros((n, n))
    return {
        "dsm": zeros.copy(),
        "dtm": zeros.copy(),
        "height": zeros.copy(),
        "x0": 445000.0,
        "y0": 4147000.0,
        "res": 0.5,
        "radius": 10.0,
    }


@pytest.fixture
def wall_dsm():
    """20x20 DSM, res 1.0 m: flat ground with a 10 m wall at column 10."""
    dsm = np.zeros((20, 20))
    dsm[:, 10] = 10.0
    return dsm
