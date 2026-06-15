import numpy as np
import pytest
from core_transformer import tiled_matmul
import concurrent.futures

class MockCuPyArray:
    def __init__(self, data):
        self.data = np.array(data)
        self.shape = self.data.shape
        self.dtype = self.data.dtype
        self.ndim = self.data.ndim

    def get(self, out=None):
        if out is not None:
            np.copyto(out, self.data)
            return out
        return self.data.copy()

class MockCuPy:
    @staticmethod
    def array(x):
        return MockCuPyArray(x)

    @staticmethod
    def matmul(a, b, out=None):
        a_data = a.data if hasattr(a, 'data') else a
        b_data = b.data if hasattr(b, 'data') else b
        res = np.matmul(a_data, b_data)
        if out is not None:
            if hasattr(out, 'data'):
                np.copyto(out.data, res)
                return out
            else:
                np.copyto(out, res)
                return out
        return MockCuPyArray(res)

@pytest.fixture(autouse=True)
def mock_cupy(monkeypatch):
    import core_transformer
    monkeypatch.setattr(core_transformer, 'cp', MockCuPy)
    monkeypatch.setattr(core_transformer, 'HAS_CUPY', True)

def test_tiled_matmul_standard():
    a = np.random.randn(10, 20).astype(np.float32)
    b = np.random.randn(20, 30).astype(np.float32)
    res_native = np.matmul(a, b)
    res_tiled = tiled_matmul(a, b, backend="numpy")
    np.testing.assert_allclose(res_tiled, res_native, rtol=1e-5)

def test_tiled_matmul_1d_fallback():
    a = np.random.randn(20).astype(np.float32)
    b = np.random.randn(10, 20, 30).astype(np.float32)
    res_native = np.matmul(a, b)
    res_tiled = tiled_matmul(a, b, backend="numpy")
    np.testing.assert_allclose(res_tiled, res_native, rtol=1e-5)

def test_tiled_matmul_2d_tiling():
    a = np.random.randn(128, 64).astype(np.float32)
    b = np.random.randn(64, 256).astype(np.float32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        # Force parallel by passing large total_ops threshold dummy or just test if it runs
        res_tiled = tiled_matmul(a, b, block_size=32, executor=executor, backend="numpy")
    res_native = np.matmul(a, b)
    np.testing.assert_allclose(res_tiled, res_native, rtol=1e-5)

def test_tiled_matmul_batched_parallel():
    # Make it large enough to trigger > 1.5e8 ops (e.g., 20 * 1024 * 512 * 256 = 2.6e9 ops)
    # We can use slightly smaller but still > 1.5e8. Wait, 10 * 1024 * 512 * 64 = 3.3e8
    a = np.random.randn(10, 1024, 512).astype(np.float32)
    b = np.random.randn(10, 512, 64).astype(np.float32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        res_tiled = tiled_matmul(a, b, executor=executor, backend="numpy")
    res_native = np.matmul(a, b)
    np.testing.assert_allclose(res_tiled, res_native, rtol=1e-5)

def test_tiled_matmul_cupy_mock():
    a = np.random.randn(10, 20).astype(np.float32)
    b = np.random.randn(20, 30).astype(np.float32)

    # Test cupy backend returning cupy array
    res1 = tiled_matmul(a, b, backend="cupy")
    assert hasattr(res1, 'get')
    np.testing.assert_allclose(res1.get(), np.matmul(a, b), rtol=1e-5)

    # Test cupy backend with numpy out array
    out = np.zeros((10, 30), dtype=np.float32)
    res2 = tiled_matmul(a, b, backend="cupy", out=out)
    assert not hasattr(res2, 'get')  # it returned the numpy out array
    np.testing.assert_allclose(out, np.matmul(a, b), rtol=1e-5)

    # Test auto backend taking cupy inputs
    a_cp = MockCuPyArray(a)
    b_cp = MockCuPyArray(b)
    res3 = tiled_matmul(a_cp, b_cp, backend="auto")
    assert hasattr(res3, 'get')
    np.testing.assert_allclose(res3.get(), np.matmul(a, b), rtol=1e-5)
