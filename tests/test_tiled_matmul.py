import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from concurrent.futures import ThreadPoolExecutor

from core_transformer import tiled_matmul, HAS_CUPY

# A dummy mock cupy array class that mimics the expected interface.
class MockCuPyArray:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.dtype = data.dtype
        self.ndim = data.ndim

    def get(self, out=None):
        if out is not None:
            np.copyto(out, self.data)
            return out
        return self.data.copy()

def test_tiled_matmul_basic():
    a = np.random.randn(128, 64).astype(np.float32)
    b = np.random.randn(64, 32).astype(np.float32)
    expected = np.matmul(a, b)
    result = tiled_matmul(a, b)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

def test_tiled_matmul_batched_3d():
    # M=64 to ensure it doesn't fallback due to M < 32
    a = np.random.randn(4, 64, 32).astype(np.float32)
    b = np.random.randn(4, 32, 16).astype(np.float32)
    expected = np.matmul(a, b)
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = tiled_matmul(a, b, executor=executor)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

def test_tiled_matmul_batched_1d_a():
    a = np.random.randn(32).astype(np.float32)
    b = np.random.randn(4, 32, 16).astype(np.float32)
    expected = np.matmul(a, b)
    result = tiled_matmul(a, b)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

def test_tiled_matmul_small_m_fallback():
    # M < 32, should disable parallel execution in heuristic
    a = np.random.randn(16, 64).astype(np.float32)
    b = np.random.randn(64, 32).astype(np.float32)
    expected = np.matmul(a, b)
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = tiled_matmul(a, b, executor=executor)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

def test_tiled_matmul_large_ops_parallel():
    # Operations > 1.5e8 to trigger parallel chunking
    # 2048 * 2048 * 128 = 5.36e8
    a = np.random.randn(2048, 2048).astype(np.float32)
    b = np.random.randn(2048, 128).astype(np.float32)
    expected = np.matmul(a, b)
    with ThreadPoolExecutor(max_workers=4) as executor:
        result = tiled_matmul(a, b, block_size=512, executor=executor)
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)

def test_tiled_matmul_non_contiguous_out():
    a = np.random.randn(64, 32).astype(np.float32)
    b = np.random.randn(32, 16).astype(np.float32)
    # Create non-contiguous output array via transpose
    base_out = np.zeros((16, 64), dtype=np.float32)
    out = base_out.T
    expected = np.matmul(a, b)
    result = tiled_matmul(a, b, out=out)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

def test_tiled_matmul_cupy_mock():
    # Mock cupy to test GPU path dispatch
    mock_cp = MagicMock()
    mock_cp.ndarray = MockCuPyArray
    mock_cp.asarray = lambda x: MockCuPyArray(x)

    def mock_matmul(x, y, out=None):
        res_data = np.matmul(x.data, y.data)
        if out is not None:
            np.copyto(out.data, res_data)
            return out
        return MockCuPyArray(res_data)

    mock_cp.matmul = mock_matmul

    import sys
    sys.modules['cupy'] = mock_cp

    import core_transformer
    # Manually patch HAS_CUPY and cp for the test
    setattr(core_transformer, 'HAS_CUPY', True)
    setattr(core_transformer, 'cp', mock_cp)

    a = np.random.randn(64, 32).astype(np.float32)
    b = np.random.randn(32, 16).astype(np.float32)
    expected = np.matmul(a, b)

    # Test auto backend with cupy arrays
    a_cp = MockCuPyArray(a)
    b_cp = MockCuPyArray(b)

    # Auto backend
    res1 = core_transformer.tiled_matmul(a_cp, b_cp, backend="auto")
    assert isinstance(res1, MockCuPyArray)
    np.testing.assert_allclose(res1.get(), expected, rtol=1e-5, atol=1e-5)

    # Forced cupy backend
    res2 = core_transformer.tiled_matmul(a, b, backend="cupy")
    assert isinstance(res2, MockCuPyArray)
    np.testing.assert_allclose(res2.get(), expected, rtol=1e-5, atol=1e-5)

    # Forced cupy backend with out
    out = MockCuPyArray(np.zeros((64, 16), dtype=np.float32))
    res3 = core_transformer.tiled_matmul(a, b, backend="cupy", out=out)
    assert res3 is out
    np.testing.assert_allclose(out.get(), expected, rtol=1e-5, atol=1e-5)

    del sys.modules['cupy']
