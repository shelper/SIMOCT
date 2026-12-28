"""Disk budget, invalidation and failure behavior of SIMOCT's OCTLAB result cache."""
import os

import numpy as np

from octsim.recon.provider import FlowReconstructionResult
from octsim.recon.result_cache import ResultCache, fingerprint, result_key


def sample(rows=400):
    return FlowReconstructionResult(
        values=np.ones((rows, 256), dtype=np.float32), algorithm="pim", label="PIM", unit="rad",
        signed=True, suggested_vmin=-1, suggested_vmax=1, elapsed_ms=29, provider_id="pimlab_grpc",
        config={"sx": 1.25}, metrics={"n_regions": 2},
    )


def test_hash_all_samples_and_request_identity():
    arr = np.ones((3, 128, 256), dtype=np.complex64)
    assert fingerprint(arr) == fingerprint(np.asfortranarray(arr))
    assert fingerprint(arr) != fingerprint(arr.reshape(128, -1))
    assert fingerprint(arr) != fingerprint(arr.astype(np.complex128))
    other = arr.copy()
    other[1, 120, 19] += 1j
    assert fingerprint(arr) != fingerprint(other)
    key = result_key("data", "server", "v1", {"lag": 1, "sx": 2})
    assert key == result_key("data", "server", "v1", {"sx": 2, "lag": 1})
    assert key != result_key("data", "other", "v1", {"lag": 1, "sx": 2})


def test_fifo_size_corruption_and_recovery(tmp_path):
    cache = ResultCache(1, tmp_path)
    result = sample()
    shape = result.values.shape
    cache.put("a", result)
    os.utime(tmp_path / "result-a.npz", (1000, 1000))
    cache.put("b", result)
    hit = cache.get("a", shape)
    assert hit.cached and hit.metrics == result.metrics and hit.config == result.config
    cache.put("large", sample(1025))
    assert cache.get("a", shape) is not None
    cache.put("c", result)
    assert cache.get("a", shape) is None
    assert cache.get("b", shape) is not None and cache.get("c", shape) is not None
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= 1024**2
    (tmp_path / "result-b.npz").write_bytes(b"truncated")
    assert cache.get("b", shape) is None
    cache.put("b", result)
    assert cache.get("b", shape).cached
    cache.set_limit(0)
    assert cache.get("b", shape) is None
    cache.clear()
    assert not list(tmp_path.glob("*.npz"))


def test_shrink_and_read_only_fallback(tmp_path):
    cache = ResultCache(2, tmp_path)
    for key in ("a", "b", "c"):
        cache.put(key, sample())
    assert len(list(tmp_path.glob("*.npz"))) == 3
    cache.set_limit(1)
    assert len(list(tmp_path.glob("*.npz"))) == 2
    blocked = tmp_path / "file"
    blocked.touch()
    cache = ResultCache(1, blocked)
    cache.put("b", sample())
    assert cache.get("b", sample().values.shape) is None
