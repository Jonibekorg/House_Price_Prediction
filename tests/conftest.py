import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from synthetic import make_synthetic  # noqa: E402

from house_price import prepare, remove_outliers  # noqa: E402


@pytest.fixture(scope="session")
def raw_train():
    return make_synthetic(240, seed=0)


@pytest.fixture(scope="session")
def raw_test():
    return make_synthetic(60, seed=1, with_target=False)


@pytest.fixture(scope="session")
def xy(raw_train):
    train = prepare(remove_outliers(raw_train))
    y = np.log1p(train.pop("SalePrice"))
    return train, y
