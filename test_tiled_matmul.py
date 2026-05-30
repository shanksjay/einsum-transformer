import numpy as np
import pytest
from core_transformer import tiled_matmul
from concurrent.futures import ThreadPoolExecutor

def test_tiled_matmul_batched():
    # b.ndim > 2
    a = np.random.rand(2, 4, 3)
    b = np.random.rand(2, 3, 5)
    with ThreadPoolExecutor() as executor:
        c1 = tiled_matmul(a, b, executor=executor)
        c2 = np.matmul(a, b)
    np.testing.assert_allclose(c1, c2)

def test_tiled_matmul_1d_a():
    a = np.random.rand(3)
    b = np.random.rand(2, 4, 3, 5)
    with ThreadPoolExecutor() as executor:
        c1 = tiled_matmul(a, b, executor=executor)
        c2 = np.matmul(a, b)
    np.testing.assert_allclose(c1, c2)

def test_tiled_matmul_out_non_contiguous():
    a = np.random.rand(2, 4, 3)
    b = np.random.rand(2, 3, 5)
    out = np.zeros((2, 5, 4)).transpose(0, 2, 1) # Non-contiguous view, shape (2, 4, 5)
    with ThreadPoolExecutor() as executor:
        c1 = tiled_matmul(a, b, executor=executor, out=out)
    c2 = np.matmul(a, b)
    np.testing.assert_allclose(c1, c2)
    np.testing.assert_allclose(out, c2)
