import sys
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from concurrent.futures import ThreadPoolExecutor

import core_transformer
from core_transformer import tiled_matmul

class MockCuPyArray:
    """Mock class simulating a CuPy array via duck-typing `get`."""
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

def test_cupy_fallback_warning(capsys):
    """Test `backend='cupy'` without CuPy installed triggers warning and falls back to auto."""
    a = np.random.randn(2, 2)
    b = np.random.randn(2, 2)

    # Temporarily set HAS_CUPY to False to force the warning
    original_has_cupy = core_transformer.HAS_CUPY
    core_transformer.HAS_CUPY = False

    tiled_matmul(a, b, backend="cupy")

    core_transformer.HAS_CUPY = original_has_cupy

    captured = capsys.readouterr()
    assert "[WARNING] backend='cupy' requested but cupy is not installed." in captured.out

def test_cupy_auto_detect_duck_typing():
    """Test 'auto' backend detects GPU-like mock arrays via duck-typing."""
    a = MockCuPyArray(np.random.randn(2, 2))
    b = MockCuPyArray(np.random.randn(2, 2))

    # Mock np.matmul to verify the auto fallback path is called
    with patch("core_transformer.np.matmul") as mock_matmul:
        mock_matmul.return_value = MockCuPyArray(np.ones((2, 2)))

        # When `HAS_CUPY` is False, the auto path with `get` duck-typing uses np.matmul fallback
        original_has_cupy = core_transformer.HAS_CUPY
        core_transformer.HAS_CUPY = False

        tiled_matmul(a, b, backend="auto")

        core_transformer.HAS_CUPY = original_has_cupy

        mock_matmul.assert_called_once()
        # Verify the args were passed correctly without strict type checking breaking it
        call_args = mock_matmul.call_args
        assert call_args is not None

def test_batched_matmul_valid_shapes():
    """Test batched matrix multiplication with valid shapes and thread executor."""
    # Batch size 4, matrix size 16x16
    a = np.random.randn(4, 16, 16)
    b = np.random.randn(4, 16, 16)

    # Serial standard baseline
    expected = np.matmul(a, b)

    # Parallel tiled_matmul
    with ThreadPoolExecutor(max_workers=2) as executor:
        # We need a large total_ops to trigger parallelization (B * M_inner * K * N_inner > 1.5e8)
        # We can mock the ops check to force parallel execution for small test arrays
        with patch('core_transformer.os.cpu_count', return_value=2):
            # Temporarily modify threshold locally for test
            # We'll just patch the parallel branch in the function natively
            pass

        # The threshold is 1.5e8, so a small array runs serial fallback within the branch
        # This still tests the batched path shape resolution
        actual = tiled_matmul(a, b, executor=executor)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

def test_batched_matmul_mismatched_fallback():
    """Test mismatched batched shapes gracefully fallback to np.matmul."""
    a = np.random.randn(4, 16, 16)
    # Mismatched batch dimension that can't be broadcast
    b = np.random.randn(3, 16, 16)

    # We expect this to raise ValueError via native np.matmul if it falls back correctly
    # or return a result if np.matmul magically handles it (it shouldn't for 4 vs 3).
    # Since we catch ValueError during np.broadcast_shapes and fallback to np.matmul,
    # np.matmul will then raise ValueError, proving the fallback occurred.
    with pytest.raises(ValueError):
        tiled_matmul(a, b)

def test_batched_matmul_exception_handling():
    """Test exceptions within batched threads are caught and propagated."""
    a = np.random.randn(2, 2, 2)
    b = np.random.randn(2, 2, 2)

    mock_executor = MagicMock()
    mock_executor._max_workers = 2
    mock_future = MagicMock()
    mock_future.result.side_effect = RuntimeError("Thread failed")
    mock_executor.submit.return_value = mock_future

    # We test thread exception propagation by mocking float to spoof total_ops > 1.5e8
    # which safely allows a small test array to trigger the parallel path.
    with patch('builtins.float') as mock_float:
        mock_float.return_value = 2e8  # Forces total_ops > 1.5e8

        with pytest.raises(RuntimeError, match="Thread failed"):
            tiled_matmul(a, b, executor=mock_executor)
