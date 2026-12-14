import pytest

from winebench.data import load_combined


@pytest.fixture(scope="session")
def df():
    return load_combined("data/raw")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains a TensorFlow model")
