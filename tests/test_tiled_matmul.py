import numpy as np
import pytest
from concurrent.futures import ThreadPoolExecutor
from core_transformer import tiled_matmul

def test_tiled_matmul_basic():
    a = np.random.rand(4, 5)
    b = np.random.rand(5, 6)
    res = tiled_matmul(a, b)
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)

def test_tiled_matmul_batched():
    a = np.random.rand(2, 3, 4, 5)
    b = np.random.rand(2, 3, 5, 6)
    executor = ThreadPoolExecutor(max_workers=2)
    res = tiled_matmul(a, b, executor=executor)
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)

def test_tiled_matmul_batched_no_executor():
    a = np.random.rand(2, 3, 4, 5)
    b = np.random.rand(2, 3, 5, 6)
    res = tiled_matmul(a, b)
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)

def test_tiled_matmul_batched_with_out():
    a = np.random.rand(2, 3, 4, 5)
    b = np.random.rand(2, 3, 5, 6)
    out = np.zeros((2, 3, 4, 6))
    executor = ThreadPoolExecutor(max_workers=2)
    res = tiled_matmul(a, b, executor=executor, out=out)
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)
    np.testing.assert_allclose(out, expected)

def test_tiled_matmul_1d_a():
    a = np.random.rand(5)
    b = np.random.rand(2, 3, 5, 6)
    res = tiled_matmul(a, b)
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)

def test_tiled_matmul_cupy_auto_fallback():
    # If cupy is not installed, it should fallback to numpy seamlessly without failing
    a = np.random.rand(4, 5)
    b = np.random.rand(5, 6)
    res = tiled_matmul(a, b, backend="cupy")
    expected = np.matmul(a, b)
    np.testing.assert_allclose(res, expected)
