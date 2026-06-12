import numpy as np
from concurrent.futures import ThreadPoolExecutor
from core_transformer import tiled_matmul

def test_tiled_matmul():
    executor = ThreadPoolExecutor(max_workers=4)

    # Test standard 2D
    a = np.random.randn(100, 1000, 10)
    b = np.random.randn(10, 1500)

    out1 = np.matmul(a, b)
    out2 = tiled_matmul(a, b, executor=executor)
    assert np.allclose(out1, out2)

    # Test batched
    a2 = np.random.randn(2, 10, 100, 50)
    b2 = np.random.randn(2, 10, 50, 100)

    out3 = np.matmul(a2, b2)
    out4 = tiled_matmul(a2, b2, executor=executor)
    assert np.allclose(out3, out4)

def test_tiled_matmul_1d():
    executor = ThreadPoolExecutor(max_workers=4)
    a = np.random.randn(50)
    b = np.random.randn(50, 100)

    out1 = np.matmul(a, b)
    out2 = tiled_matmul(a, b, executor=executor)
    assert np.allclose(out1, out2)
