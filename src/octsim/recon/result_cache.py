"""Bounded, per-user FIFO storage for completed OCTLAB results."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from octsim.recon.provider import FlowReconstructionResult

DEFAULT_MIB = 512
_MIB = 1024 * 1024


def cache_directory() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "simoct" / "reconstruction-v1"


def fingerprint(arr: np.ndarray) -> str:
    """Hash every sample in logical C order, including noncontiguous volumes."""
    h = hashlib.blake2b(digest_size=32)
    h.update(str((arr.shape, arr.dtype.str)).encode())
    if arr.flags.c_contiguous:
        h.update(memoryview(arr).cast("B"))
    else:
        for row in arr:
            h.update(np.ascontiguousarray(row))
    return h.hexdigest()


def result_key(data_id, endpoint, revision, request) -> str:
    payload = json.dumps([data_id, endpoint, revision, request], sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(payload.encode(), digest_size=32).hexdigest()


class ResultCache:
    def __init__(self, limit_mib=DEFAULT_MIB, directory=None):
        self.root = cache_directory() if directory is None else Path(directory)
        self.limit = max(0, int(limit_mib)) * _MIB

    def set_limit(self, limit_mib):
        self.limit = max(0, int(limit_mib)) * _MIB
        if self.limit and self.root.is_dir():
            with suppress(OSError), self._locked():
                self._trim(self.limit)

    @contextmanager
    def _locked(self):
        # Contention bypasses caching instead of blocking the UI or reconstruction.
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / ".lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for orphan in self.root.glob("pending-*.tmp"):
                orphan.unlink(missing_ok=True)
            yield

    def _trim(self, budget):
        entries = []
        total = 0
        for path in self.root.glob("result-*.npz"):
            stat = path.stat()
            entries.append((stat.st_mtime_ns, path, stat.st_size))
            total += stat.st_size
        for _, path, size in sorted(entries):
            if budget and total <= budget:
                break
            path.unlink(missing_ok=True)
            total -= size

    def clear(self):
        if self.root.is_dir():
            with self._locked():
                self._trim(0)

    def get(self, key, shape):
        path = self.root / f"result-{key}.npz"
        if not self.limit or not path.is_file():
            return None
        try:
            with self._locked():
                if path.stat().st_size > self.limit:
                    return None
                try:
                    with np.load(path, allow_pickle=False) as archive:
                        meta = json.loads(archive["meta"].tobytes())
                        values = archive["values"]
                    if meta.pop("key") != key or values.shape != shape or values.dtype != np.float32:
                        raise ValueError("Invalid cached array")
                    return FlowReconstructionResult(values=values, cached=True, **meta)
                except (BadZipFile, EOFError, ValueError, KeyError, TypeError, AttributeError):
                    path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    def put(self, key, result):
        if not self.limit or result.values.nbytes > self.limit:
            return
        try:
            fields = {k: v for k, v in vars(result).items() if k not in ("values", "cached")}
            meta = json.dumps(dict(fields, key=key)).encode()
            # Two uncompressed NPY members and their ZIP headers use less than 1 KiB.
            reserve = result.values.nbytes + len(meta) + 1024
            if reserve > self.limit:
                return
            with self._locked():
                path = self.root / f"result-{key}.npz"
                if path.exists() or shutil.disk_usage(self.root).free < reserve + 64 * _MIB:
                    return
                self._trim(self.limit - reserve)
                with tempfile.NamedTemporaryFile(dir=self.root, prefix="pending-", suffix=".tmp", delete=False) as f:
                    tmp = Path(f.name)
                try:
                    with tmp.open("wb") as f:
                        np.savez(f, meta=np.frombuffer(meta, dtype=np.uint8), values=result.values)
                    if tmp.stat().st_size <= reserve:
                        tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            # A read-only or full cache must never turn a successful RPC into a failure.
            return
