"""Decoupled gRPC client provider for OCTLAB / PIMLab-2.0 ``octlab.v1.ReconstructionService``.

Follows the canonical Draft 2020-12 JSON Schema wire contract (``octlab.proto``):
  - All structured payloads (``HealthInfo``, ``AlgorithmCatalog``, ``DataSpec``,
    ``ReconstructRequestMeta``, ``AlgorithmResultMeta``, ``ProgressUpdate``,
    ``VolumeHeaderSpec``, ``VolumeSliceMeta``) travel as JSON strings.
  - 2D OCT inputs and reconstructed outputs travel as raw little-endian C-contiguous
    ``BinaryTensor { layout_json, data }`` conforming to ``$defs/ArrayLayout``.
  - Zero server source imports.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import grpc
import numpy as np

from octsim.recon.provider import (
    AlgorithmDescriptor,
    AlgorithmParam,
    FlowReconstructionResult,
    ProviderStatus,
    ProviderUnavailableError,
    ReconstructionCancelled,
    ReconstructionProvider,
)
from octsim.recon.providers._pimlab_proto import octlab_pb2 as pb
from octsim.recon.providers._pimlab_proto import octlab_pb2_grpc as pb_grpc
from octsim.recon.result_cache import DEFAULT_MIB, ResultCache, fingerprint, result_key

DEFAULT_MAX_MB = 256
_STEP_8_ALGORITHMS = frozenset({"state", "gate", "head"})
_BM_OCTA_PARAM_KEYS = frozenset({"sz", "sx", "snr_floor", "register_bulk", "reg_smooth_x", "dynamic"})

WIRE_DTYPES: dict[str, np.dtype] = {
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "complex64": np.dtype("<c8"),
    "complex128": np.dtype("<c16"),
    "int16": np.dtype("<i2"),
    "uint16": np.dtype("<u2"),
    "int32": np.dtype("<i4"),
    "uint32": np.dtype("<u4"),
}
_NP_TO_WIRE: dict[np.dtype, str] = {dt: name for name, dt in WIRE_DTYPES.items()}


def _encode_tensor(arr: np.ndarray) -> pb.BinaryTensor:
    """Pack a 2D NumPy array into ``octlab.v1.BinaryTensor`` conforming to ``$defs/ArrayLayout``."""
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}.")
    le_dt = a.dtype.newbyteorder("<")
    if le_dt not in _NP_TO_WIRE:
        le_dt = np.dtype("<c8") if np.iscomplexobj(a) else np.dtype("<f4")
    buf = np.ascontiguousarray(a, dtype=le_dt)
    raw = buf.tobytes(order="C")
    layout = {
        "dtype": _NP_TO_WIRE[le_dt],
        "shape": [int(buf.shape[0]), int(buf.shape[1])],
        "order": "C",
        "byteorder": "<",
        "nbytes": int(len(raw)),
    }
    return pb.BinaryTensor(layout_json=json.dumps(layout), data=raw)


def _decode_tensor(msg: pb.BinaryTensor) -> np.ndarray:
    """Validate ``BinaryTensor.layout_json`` against ``$defs/ArrayLayout`` and unpack to 2D NumPy array."""
    if not msg.layout_json:
        return np.empty((0, 0), dtype=np.float32)
    layout = json.loads(msg.layout_json)
    if not isinstance(layout, dict) or layout.get("order", "C") != "C" or layout.get("byteorder", "<") != "<":
        raise ValueError(f"Unsupported wire tensor layout: {layout!r}")
    dtype_name = layout.get("dtype")
    if dtype_name not in WIRE_DTYPES:
        raise ValueError(f"Unsupported wire tensor dtype: {dtype_name!r}")
    dt = WIRE_DTYPES[dtype_name]
    raw_shape = layout.get("shape")
    if not isinstance(raw_shape, list) or len(raw_shape) != 2:
        raise ValueError(f"Invalid 2D ArrayLayout shape: {raw_shape!r}")
    shape = (int(raw_shape[0]), int(raw_shape[1]))
    if shape[0] < 0 or shape[1] < 0:
        raise ValueError(f"ArrayLayout shape must be non-negative: {shape}")
    expected = shape[0] * shape[1] * dt.itemsize
    if int(layout.get("nbytes", -1)) != expected or len(msg.data) != expected:
        raise ValueError(
            f"BinaryTensor byte length mismatch: expected {expected}, "
            f"layout.nbytes={layout.get('nbytes')}, len(data)={len(msg.data)}."
        )
    if expected == 0:
        return np.empty(shape, dtype=dt)
    return np.frombuffer(msg.data, dtype=dt).reshape(shape).copy()


def _decode_tensor_result(msg: pb.TensorResult) -> tuple[dict[str, Any], np.ndarray]:
    """Decode ``octlab.v1.TensorResult`` into ``(AlgorithmResultMeta dict, 2D float32 array)``."""
    meta = json.loads(msg.meta_json) if msg.meta_json else {}
    values = _decode_tensor(msg.tensor) if msg.HasField("tensor") and msg.tensor.layout_json else np.empty((0, 0), dtype=np.float32)
    return meta, values


def _catalog_json_to_descriptors(catalog: dict[str, Any]) -> list[AlgorithmDescriptor]:
    """Convert an ``AlgorithmCatalog`` JSON dict into ``list[AlgorithmDescriptor]``."""
    out: list[AlgorithmDescriptor] = []
    for a in catalog.get("algorithms", []):
        params: list[AlgorithmParam] = []
        for p in a.get("parameters", []):
            min_v = p.get("min_val")
            max_v = p.get("max_val")
            step_v = p.get("step_val")
            params.append(
                AlgorithmParam(
                    key=str(p["key"]),
                    label=str(p.get("label", p["key"])),
                    kind=str(p.get("kind", "float")),
                    default=p.get("default"),
                    min_val=float(min_v) if min_v is not None else None,
                    max_val=float(max_v) if max_v is not None else None,
                    step_val=float(step_v) if step_v is not None else None,
                    choices=dict(p.get("choices") or {}),
                    tip=str(p.get("tip", "")),
                )
            )
        out.append(
            AlgorithmDescriptor(
                id=str(a["id"]),
                label=str(a.get("label", a["id"])),
                description=str(a.get("description", "")),
                parameters=params,
                defaults=dict(a.get("defaults") or {}),
                multi_bscan=bool(a.get("multi_bscan", False)),
                revision=str(catalog.get("revision") or ""),
            )
        )
    return out


def _input_shape(n_z, n_x, step):
    # OCTLAB reserves seven trailing samples internally. Never append
    # synthetic endpoints to an already admissible acquisition.
    width = max(128, n_x)
    return max(16, n_z), ((width + step - 1) // step) * step


def _align_output_shape(values, n_z, n_x, step, algorithm, params):
    """Scatter native samples onto acquisition indices. NaN denotes no observation."""
    height, width = _input_shape(n_z, n_x, step)
    anchors = np.arange(0, width - 7, step)
    if values.shape != (height, len(anchors)):
        raise ValueError(f"Unexpected OCTLAB grid {values.shape}, expected {(height, len(anchors))}")
    support = 0
    if algorithm in {"psm", "pim", "adaptive", "decorrelation", "state", "gate", "head"}:
        support = int(params.get("lag", 1))
        if algorithm == "pim":
            support *= int(params.get("order", 1))
    valid = anchors + support < n_x
    out = np.full((n_z, n_x), np.nan, dtype=np.float32)
    out[:, anchors[valid]] = values[:n_z, valid]
    return out


def _pad_bscan(arr, step=1):
    n_z, n_x = arr.shape
    target_nz, target_nx = _input_shape(n_z, n_x, step)
    if target_nz != n_z or target_nx != n_x:
        padded = np.pad(arr, ((0, target_nz - n_z), (0, target_nx - n_x)), mode="edge")
    else:
        padded = arr
    return np.ascontiguousarray(padded, dtype=np.complex64), target_nz, target_nx


def _normalize_endpoint(endpoint: str) -> str:
    ep = str(endpoint).strip()
    if not ep:
        return "127.0.0.1:50051"
    low = ep.lower()
    for prefix in ("grpc://", "http://", "https://"):
        if low.startswith(prefix):
            return ep[len(prefix) :].rstrip("/") or "127.0.0.1:50051"
    return ep


class PimlabGrpcProvider(ReconstructionProvider):
    """Decoupled gRPC client provider for OCTLAB / PIMLab-2.0 ``octlab.v1.ReconstructionService``."""

    provider_id = "pimlab_grpc"
    display_name = "PIMLab / OCTLAB gRPC"
    _supports_session_hint = True

    def __init__(
        self,
        endpoint: str = "127.0.0.1:50051",
        timeout_s: float = 60.0,
        *,
        max_mb: int = DEFAULT_MAX_MB,
        max_cached_sessions: int = 4,
        compress: bool = False,
        result_cache_mib: int = DEFAULT_MIB,
    ) -> None:
        self.endpoint = _normalize_endpoint(endpoint)
        self.timeout_s = float(timeout_s)
        self._max_cached_sessions = max(1, int(max_cached_sessions))
        max_bytes = int(max_mb) * 1024 * 1024
        options = [
            ("grpc.max_send_message_length", max_bytes),
            ("grpc.max_receive_message_length", max_bytes),
        ]
        compression = grpc.Compression.Gzip if compress else grpc.Compression.NoCompression
        self._channel = grpc.insecure_channel(self.endpoint, options=options, compression=compression)
        self._stub = pb_grpc.ReconstructionServiceStub(self._channel)
        self._lock = threading.RLock()
        self._catalog_cache: list[AlgorithmDescriptor] | None = None
        self._schema_cache: dict[str, Any] | None = None
        self._sessions: OrderedDict[tuple[str, int, int, int], str] = OrderedDict()
        self._closed = False
        self._results = ResultCache(result_cache_mib)

    def get_schema(self, timeout: float = 5.0, *, refresh: bool = False) -> dict[str, Any]:
        """Fetch the live Draft 2020-12 wire and algorithm parameter JSON Schemas."""
        with self._lock:
            if self._schema_cache is not None and not refresh:
                return dict(self._schema_cache)
        try:
            resp = self._stub.GetSchema(pb.GetSchemaRequest(), timeout=timeout)
            info = {
                "schema_version": resp.schema_version,
                "protocol_schema": json.loads(resp.protocol_schema_json) if resp.protocol_schema_json else {},
                "algorithms_schema": json.loads(resp.algorithms_schema_json) if resp.algorithms_schema_json else {},
            }
            with self._lock:
                self._schema_cache = info
            return dict(info)
        except grpc.RpcError as exc:
            if exc.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                raise ProviderUnavailableError(
                    f"OCTLAB service unavailable at {self.endpoint}: {exc.details() or exc.code()}"
                ) from exc
            raise RuntimeError(f"OCTLAB GetSchema failed: {exc.details() or exc.code()}") from exc

    def health(self, timeout: float = 2.0) -> ProviderStatus:
        try:
            resp = self._stub.Health(pb.HealthRequest(), timeout=timeout)
            info = json.loads(resp.health_json) if resp.health_json else {}
            status_str = str(info.get("status", "UNKNOWN"))
            svc_name = str(info.get("service", "")).upper() or self.display_name
            active = int(info.get("active_sessions", 0))
            max_sess = int(info.get("max_sessions", 0))
            sch_ver = str(info.get("schema_version", ""))
            detail = f"{status_str} ({active}/{max_sess} sessions)"
            if sch_ver:
                detail = f"{detail} · schema v{sch_ver}"
            return ProviderStatus(
                provider_id=self.provider_id,
                name=f"{svc_name} gRPC" if svc_name != self.display_name else self.display_name,
                connected=(status_str == "SERVING"),
                endpoint=self.endpoint,
                version=str(info.get("version", "")),
                algorithm_count=int(info.get("algorithm_count", 0)),
                detail=detail,
                schema_version=sch_ver,
            )
        except grpc.RpcError as exc:
            detail = exc.details() or str(exc.code())
            return ProviderStatus(
                provider_id=self.provider_id,
                name=self.display_name,
                connected=False,
                endpoint=self.endpoint,
                detail=detail,
            )

    def list_algorithms(self, timeout: float = 5.0, *, refresh: bool = False) -> list[AlgorithmDescriptor]:
        with self._lock:
            if self._catalog_cache is not None and not refresh:
                return list(self._catalog_cache)
        try:
            resp = self._stub.ListAlgorithms(pb.ListAlgorithmsRequest(), timeout=timeout)
            catalog_dict = json.loads(resp.catalog_json) if resp.catalog_json else {}
            catalog = _catalog_json_to_descriptors(catalog_dict)
            with self._lock:
                self._catalog_cache = catalog
            return list(catalog)
        except grpc.RpcError as exc:
            if exc.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                raise ProviderUnavailableError(
                    f"OCTLAB service unavailable at {self.endpoint}: {exc.details() or exc.code()}"
                ) from exc
            raise RuntimeError(f"OCTLAB ListAlgorithms failed: {exc.details() or exc.code()}") from exc

    def _find_descriptor(self, algorithm: str) -> AlgorithmDescriptor | None:
        catalog = self._catalog_cache
        if catalog is None:
            try:
                catalog = self.list_algorithms(timeout=2.0)
            except Exception:
                catalog = None
        if not catalog:
            return None
        return next((d for d in catalog if d.id == algorithm), None)

    def _normalize_params(self, algorithm: str, params: dict[str, Any] | None) -> dict[str, Any]:
        raw = dict(params or {})
        if "motion_corr" in raw and "motion" not in raw:
            raw["motion"] = raw.pop("motion_corr")
        else:
            raw.pop("motion_corr", None)
        if raw.get("motion") == "off":
            raw["motion"] = "raw"

        desc = self._find_descriptor(algorithm)
        if desc is not None:
            allowed = {p.key for p in desc.parameters}
            if unknown := raw.keys() - allowed:
                raise ValueError(f"Unsupported {algorithm} parameters: {sorted(unknown)}")
        return raw

    def _get_or_create_session(
        self,
        padded: np.ndarray,
        spec: dict[str, Any],
        cache_key: tuple[str, int, int, int],
    ) -> str:
        with self._lock:
            sid = self._sessions.get(cache_key)
            if sid is not None:
                self._sessions.move_to_end(cache_key)
                return sid

        req = pb.CreateSessionRequest(
            data=_encode_tensor(padded),
            spec_json=json.dumps(spec),
            include_structure=False,
        )
        resp = self._stub.CreateSession(req, timeout=self.timeout_s)
        sid = resp.session_id
        evicted_sid: str | None = None
        with self._lock:
            self._sessions[cache_key] = sid
            while len(self._sessions) > self._max_cached_sessions:
                _, evicted_sid = self._sessions.popitem(last=False)
        if evicted_sid is not None:
            with contextlib.suppress(Exception):
                self._stub.DeleteSession(pb.DeleteSessionRequest(session_id=evicted_sid), timeout=2.0)
        return sid

    def _drop_session(self, cache_key: tuple[str, int, int, int]) -> None:
        with self._lock:
            sid = self._sessions.pop(cache_key, None)
        if sid is not None:
            with contextlib.suppress(Exception):
                self._stub.DeleteSession(pb.DeleteSessionRequest(session_id=sid), timeout=2.0)

    def _build_flow_result(
        self,
        meta: dict[str, Any],
        values: np.ndarray,
        *,
        algorithm: str,
        fallback_params: dict[str, Any],
        total_ms: int,
    ) -> FlowReconstructionResult:
        err = str(meta.get("error") or "")
        if err:
            raise RuntimeError(f"OCTLAB error in '{algorithm}': {err}")
        raw_metrics = meta.get("metrics")
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) and raw_metrics.get("n_regions", 0) > 0 else None
        return FlowReconstructionResult(
            values=values,
            algorithm=str(meta.get("alg") or algorithm),
            label=str(meta.get("label") or algorithm),
            unit=str(meta.get("unit") or ""),
            signed=bool(meta.get("signed", True)),
            suggested_vmin=float(meta.get("suggested_vmin", -1.0)),
            suggested_vmax=float(meta.get("suggested_vmax", 1.0)),
            elapsed_ms=int(meta.get("elapsed_ms") or total_ms),
            provider_id=self.provider_id,
            config=dict(meta.get("config") or fallback_params),
            metrics=metrics,
        )

    def set_result_cache_limit(self, limit_mib: int) -> None:
        self._results.set_limit(limit_mib)

    def _published_algorithm(self, algorithm, cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise ReconstructionCancelled("Reconstruction cancelled by user.")
        # Check publication on every lookup, including after a server restart.
        catalog = self.list_algorithms(timeout=self.timeout_s, refresh=True)
        desc = next((a for a in catalog if a.id == algorithm), None)
        if desc is None:
            raise ProviderUnavailableError(f"OCTLAB has not published '{algorithm}'. Refresh the algorithm list.")
        return desc

    def _result_revision(self, desc):
        if not self._results.limit:
            return None
        if desc.revision:
            return desc.revision
        # Compatibility with servers predating revision fingerprints.
        status = self.health()
        if status.connected:
            return [status.version, status.schema_version, desc.defaults]
        return None

    def _lookup(self, revision, data_id, request, shape, progress_cb, cancel_event):
        if revision is None:
            return None, None
        key = result_key(data_id, self.endpoint, revision, ["native-grid-v2", request])
        hit = self._results.get(key, shape)
        if cancel_event is not None and cancel_event.is_set():
            raise ReconstructionCancelled("Reconstruction cancelled by user.")
        if hit is not None and progress_cb is not None:
            progress_cb(1.0, f"Loaded {hit.algorithm} from local result cache")
        return key, hit

    def reconstruct_bscan(
        self,
        complex_oct_2d: np.ndarray,
        *,
        algorithm: str,
        params: dict[str, Any] | None = None,
        interferogram_2d: np.ndarray | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: Any | None = None,
        use_session: bool = True,
    ) -> FlowReconstructionResult:
        _ = interferogram_2d
        arr = np.asarray(complex_oct_2d)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D B-scan array (N_z, N_x), got shape {arr.shape}.")
        n_z, n_x = arr.shape
        step = 8 if algorithm in _STEP_8_ALGORITHMS else 1
        revision = self._result_revision(self._published_algorithm(algorithm, cancel_event))
        target_nz, target_nx = _input_shape(n_z, n_x, step)

        spec = {
            "name": "octsim_bscan",
            "domain": "field",
            "x0": 0,
            "n": target_nx,
            "z0": 0,
            "nz": target_nz,
            "stride": 1,
            "offset": 0,
            "step": step,
            "normalize": True,
        }
        clean_params = self._normalize_params(algorithm, params)
        req_meta = {
            "algorithms": [{"alg": str(algorithm), "params": clean_params, "tag": str(algorithm)}],
            "compute_metrics": False,
            "continue_on_error": False,
        }
        data_id = fingerprint(arr)
        disk_key, hit = self._lookup(revision, data_id, [spec, req_meta], arr.shape, progress_cb, cancel_event)
        if hit is not None:
            return hit
        cache_key = (data_id, target_nz, target_nx, step)
        padded, _, _ = _pad_bscan(arr, step)

        for attempt in range(2):
            try:
                if use_session:
                    sid = self._get_or_create_session(padded, spec, cache_key)
                    req = pb.ReconstructRequest(session_id=sid, request_json=json.dumps(req_meta))
                else:
                    req = pb.ReconstructRequest(
                        data=_encode_tensor(padded),
                        spec_json=json.dumps(spec),
                        request_json=json.dumps(req_meta),
                    )

                stream = self._stub.ReconstructStream(req, timeout=self.timeout_s)
                res_pair: tuple[dict[str, Any], np.ndarray] | None = None
                total_ms = 0
                for ev in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        stream.cancel()
                        raise ReconstructionCancelled("Reconstruction cancelled by user.")
                    which = ev.WhichOneof("payload")
                    if which == "progress_json" and progress_cb is not None:
                        p = json.loads(ev.progress_json)
                        progress_cb(float(p.get("fraction", 0.0)), str(p.get("message") or f"Running {algorithm}..."))
                    elif which == "result":
                        res_pair = _decode_tensor_result(ev.result)
                    elif which == "total_elapsed_ms":
                        total_ms = int(ev.total_elapsed_ms)

                if res_pair is None:
                    raise RuntimeError(f"OCTLAB stream ended without returning a result for '{algorithm}'.")
                meta, raw_vals = res_pair
                aligned = _align_output_shape(raw_vals, n_z, n_x, step, algorithm, clean_params)
                result = self._build_flow_result(
                    meta,
                    aligned,
                    algorithm=algorithm,
                    fallback_params=clean_params,
                    total_ms=total_ms,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise ReconstructionCancelled("Reconstruction cancelled by user.")
                if disk_key is not None:
                    self._results.put(disk_key, result)
                return result
            except grpc.RpcError as exc:
                code = exc.code()
                if code == grpc.StatusCode.NOT_FOUND and use_session and attempt == 0:
                    self._drop_session(cache_key)
                    continue
                if code == grpc.StatusCode.CANCELLED:
                    raise ReconstructionCancelled("Reconstruction cancelled.") from exc
                if code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                    raise ProviderUnavailableError(
                        f"OCTLAB service unavailable at {self.endpoint}: {exc.details() or code}"
                    ) from exc
                raise RuntimeError(f"OCTLAB reconstruction failed ({code}): {exc.details()}") from exc

        raise RuntimeError(f"OCTLAB reconstruction failed after retry for '{algorithm}'.")

    def reconstruct_volume(
        self,
        complex_oct_3d: np.ndarray,
        *,
        algorithm: str,
        params: dict[str, Any] | None = None,
        scan_mode: str = "bscan_doppler",
        n_bscan_repeats: int = 1,
        interferogram_3d: np.ndarray | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: Any | None = None,
    ) -> FlowReconstructionResult | None:
        """Reconstruct a 3D C-scan or repeated BM-scan OCTA stack via ``octlab.v1``."""
        _ = interferogram_3d
        arr = np.asarray(complex_oct_3d)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n_b, n_z, n_x = arr.shape
        if n_b == 0:
            return None

        # Single B-scan (non-BM): reuse interactive session cache via ReconstructStream
        if n_b == 1 and not algorithm.startswith("bm_"):
            res = self.reconstruct_bscan(
                arr[0],
                algorithm=algorithm,
                params=params,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                use_session=True,
            )
            res.values = res.values[None, :, :]
            descriptor = self._find_descriptor(algorithm)
            res.config = {
                "slices": [res.config], "repeat_b": 1,
                "step": 8 if algorithm in _STEP_8_ALGORITHMS else 1,
                "revision": descriptor.revision if descriptor else "",
            }
            return res

        desc = self._published_algorithm(algorithm, cancel_event)
        is_bm_alg = desc.multi_bscan
        revision = self._result_revision(desc)
        # Determine (n_y, repeat_b) grouping
        if is_bm_alg:
            repeat_b = int(n_bscan_repeats)
            if scan_mode not in {"bm_scan_octa", "cscan_3d"} or repeat_b < 2 or n_b % repeat_b:
                raise ValueError(f"{algorithm} requires complete groups of repeated B-scans at each position")
            n_y = n_b // repeat_b
        else:
            repeat_b = 1
            n_y = n_b

        step = 8 if algorithm in _STEP_8_ALGORITHMS else 1
        target_nz, target_nx = _input_shape(n_z, n_x, step)
        clean_params = self._normalize_params(algorithm, params)
        bm_octa_opts = {k: v for k, v in clean_params.items() if k in _BM_OCTA_PARAM_KEYS} if is_bm_alg else {}
        alg_params = {k: v for k, v in clean_params.items() if k not in bm_octa_opts}

        header: dict[str, Any] = {
            "spec": {
                "name": "octsim_volume",
                "domain": "field",
                "x0": 0,
                "n": target_nx,
                "z0": 0,
                "nz": target_nz,
                "stride": 1,
                "offset": 0,
                "step": step,
                "normalize": True,
            },
            "algorithms": [{"alg": str(algorithm), "params": alg_params, "tag": str(algorithm)}],
            "repeat_b": int(repeat_b),
            "total_y": int(n_y),
            "compute_metrics": False,
            "continue_on_error": False,
            "compute_enface": False,
        }
        if bm_octa_opts:
            header["bm_octa"] = bm_octa_opts

        disk_key, hit = self._lookup(
            revision, fingerprint(arr) if revision is not None else None,
            [header, scan_mode], (n_y, n_z, n_x), progress_cb, cancel_event,
        )
        if hit is not None:
            return hit

        def _chunk_iter():
            yield pb.VolumeChunk(header_json=json.dumps(header))
            for y_i in range(n_y):
                for r_i in range(repeat_b):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    padded, _, _ = _pad_bscan(arr[y_i * repeat_b + r_i], step)
                    yield pb.VolumeChunk(
                        frame=pb.VolumeFrame(
                            y_index=y_i,
                            repeat_index=r_i,
                            data=_encode_tensor(padded),
                        )
                    )

        configs = [None] * n_y
        out = np.empty((n_y, n_z, n_x), dtype=np.float32)
        last_meta: dict[str, Any] | None = None
        total_ms = 0
        received_slices = set()

        try:
            stream = self._stub.ReconstructVolume(_chunk_iter(), timeout=self.timeout_s)
            for ev in stream:
                if cancel_event is not None and cancel_event.is_set():
                    stream.cancel()
                    raise ReconstructionCancelled("Reconstruction cancelled by user.")
                which = ev.WhichOneof("payload")
                if which == "progress_json" and progress_cb is not None:
                    p = json.loads(ev.progress_json)
                    progress_cb(
                        float(p.get("fraction", 0.0)),
                        f"[{self.display_name}] {p.get('message') or algorithm}",
                    )
                elif which == "slice":
                    y_idx = int(ev.slice.y_index)
                    if not 0 <= y_idx < n_y or y_idx in received_slices:
                        raise RuntimeError(f"Invalid or duplicate volume slice {y_idx}")
                    if not ev.slice.results:
                        continue
                    meta, raw_vals = _decode_tensor_result(ev.slice.results[0])
                    err = str(meta.get("error") or "")
                    if err:
                        raise RuntimeError(f"OCTLAB error in '{algorithm}' at slice y={y_idx}: {err}")
                    aligned = _align_output_shape(raw_vals, n_z, n_x, step, algorithm, clean_params)
                    out[y_idx] = aligned
                    configs[y_idx] = meta.get("config") or clean_params
                    last_meta = meta
                    received_slices.add(y_idx)
                elif which == "total_elapsed_ms":
                    total_ms = int(ev.total_elapsed_ms)
        except grpc.RpcError as exc:
            code = exc.code()
            if code == grpc.StatusCode.CANCELLED:
                raise ReconstructionCancelled("Reconstruction cancelled.") from exc
            if code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                raise ProviderUnavailableError(
                    f"OCTLAB service unavailable at {self.endpoint}: {exc.details() or code}"
                ) from exc
            raise RuntimeError(f"OCTLAB volume reconstruction failed ({code}): {exc.details()}") from exc

        if cancel_event is not None and cancel_event.is_set():
            raise ReconstructionCancelled("Reconstruction cancelled by user.")
        if last_meta is None or len(received_slices) != n_y:
            raise RuntimeError(
                f"OCTLAB volume stream returned {len(received_slices)}/{n_y} slices for '{algorithm}'."
            )

        result = self._build_flow_result(
            last_meta,
            out,
            algorithm=algorithm,
            fallback_params=clean_params,
            total_ms=total_ms,
        )

        result.config = {"slices": configs, "repeat_b": repeat_b, "step": step, "revision": desc.revision}
        if disk_key is not None:
            self._results.put(disk_key, result)
        return result

    def clear_cache(self) -> None:
        self._results.clear()
        with self._lock:
            sids = list(self._sessions.values())
            self._sessions.clear()
            self._catalog_cache = None
            self._schema_cache = None
        for sid in sids:
            with contextlib.suppress(Exception):
                self._stub.DeleteSession(pb.DeleteSessionRequest(session_id=sid), timeout=2.0)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sids = list(self._sessions.values())
            self._sessions.clear()
        for sid in sids:
            with contextlib.suppress(Exception):
                self._stub.DeleteSession(pb.DeleteSessionRequest(session_id=sid), timeout=1.0)
        with contextlib.suppress(Exception):
            self._channel.close()
