"""Pluggable reconstruction service provider interface and registry.

octsim focuses purely on physics-based OCT/Doppler/OCTA simulation and ground truth.
All flow reconstruction is delegated to registered ``ReconstructionProvider`` backends
(e.g. ``pimlab_grpc`` for PIMLab-2.0's gRPC service, or ``none`` for simulation-only mode).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from octsim.config.schema import ReconConfig


class ProviderUnavailableError(ConnectionError):
    """Raised when a configured reconstruction service provider cannot be reached."""


class ReconstructionCancelled(RuntimeError):
    """Raised when an in-flight reconstruction request is cancelled."""


@dataclass(frozen=True)
class ProviderStatus:
    """Health and capability snapshot returned by a reconstruction provider."""

    provider_id: str
    name: str
    connected: bool
    endpoint: str
    version: str = ""
    algorithm_count: int = 0
    detail: str = ""
    schema_version: str = ""


@dataclass(frozen=True)
class AlgorithmParam:
    """Typed parameter descriptor used to build dynamic UI controls and validate inputs."""

    key: str
    label: str
    kind: str  # "choice", "bool", "int", "float", "bank"
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step_val: float | None = None
    choices: dict[str, str] = field(default_factory=dict)
    tip: str = ""


@dataclass(frozen=True)
class AlgorithmDescriptor:
    """Metadata describing a single algorithm exposed by a reconstruction provider."""

    id: str
    label: str
    description: str
    parameters: list[AlgorithmParam] = field(default_factory=list)
    defaults: dict[str, Any] = field(default_factory=dict)
    multi_bscan: bool = False
    revision: str = ""


@dataclass
class FlowReconstructionResult:
    """Standardized 2D or 3D flow reconstruction output from any provider."""

    values: np.ndarray  # float32 (N_z, N_x) or (N_b, N_z, N_x)
    algorithm: str
    label: str
    unit: str
    signed: bool
    suggested_vmin: float
    suggested_vmax: float
    elapsed_ms: int
    provider_id: str
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] | None = None
    cached: bool = False


class ReconstructionProvider(ABC):
    """Abstract base class for external or pluggable flow reconstruction services."""

    provider_id: str = ""
    display_name: str = ""

    @abstractmethod
    def health(self, timeout: float = 2.0) -> ProviderStatus:
        """Check provider readiness without raising on unreachable endpoints."""

    @abstractmethod
    def list_algorithms(self, timeout: float = 5.0) -> list[AlgorithmDescriptor]:
        """Discover all algorithms and parameter schemas exposed by the provider."""

    @abstractmethod
    def reconstruct_bscan(
        self,
        complex_oct_2d: np.ndarray,
        *,
        algorithm: str,
        params: dict[str, Any] | None = None,
        interferogram_2d: np.ndarray | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: Any | None = None,
    ) -> FlowReconstructionResult:
        """Reconstruct a single 2D B-scan ``(N_z, N_x)`` complex OCT field."""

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
        """Reconstruct a 3D stack ``(N_b, N_z, N_x)`` by delegating each B-scan."""
        _ = (scan_mode, n_bscan_repeats)
        arr = np.asarray(complex_oct_3d)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n_b, n_z, n_x = arr.shape
        out = np.empty((n_b, n_z, n_x), dtype=np.float32)
        total_ms = 0
        configs = []
        last_res: FlowReconstructionResult | None = None
        use_session = n_b <= 4
        for b in range(n_b):
            if cancel_event is not None and cancel_event.is_set():
                raise ReconstructionCancelled("Reconstruction cancelled.")
            ig_b = interferogram_3d[b] if interferogram_3d is not None else None

            def _b_prog(frac: float, msg: str, _b: int = b) -> None:
                if progress_cb is not None:
                    overall = (_b + float(np.clip(frac, 0.0, 1.0))) / max(n_b, 1)
                    progress_cb(overall, f"[{self.display_name}] B-scan {_b + 1}/{n_b}: {msg}")

            kwargs: dict[str, Any] = dict(
                algorithm=algorithm,
                params=params,
                interferogram_2d=ig_b,
                progress_cb=_b_prog,
                cancel_event=cancel_event,
            )
            # Pass use_session hint if supported by the concrete provider
            if hasattr(self, "_supports_session_hint") and self._supports_session_hint:
                kwargs["use_session"] = use_session
            res = self.reconstruct_bscan(arr[b], **kwargs)
            out[b] = res.values
            total_ms += int(res.elapsed_ms)
            configs.append(dict(res.config))
            last_res = res
            if progress_cb is not None and n_b > 1:
                progress_cb(
                    (b + 1) / n_b,
                    f"[{self.display_name}] {algorithm} B-scan {b + 1}/{n_b} complete",
                )

        if last_res is None:
            return None
        return FlowReconstructionResult(
            values=out,
            algorithm=last_res.algorithm,
            label=last_res.label,
            unit=last_res.unit,
            signed=last_res.signed,
            suggested_vmin=float(last_res.suggested_vmin),
            suggested_vmax=float(last_res.suggested_vmax),
            elapsed_ms=total_ms,
            provider_id=last_res.provider_id or self.provider_id,
            config={"slices": configs, "repeat_b": 1},
            metrics=last_res.metrics,
        )

    def set_result_cache_limit(self, limit_mib: int) -> None:
        """Set the optional disk budget for providers that store reconstruction results."""
        return None

    def clear_cache(self) -> None:
        """Release any cached server-side sessions or metadata."""
        return None

    def close(self) -> None:
        """Close underlying network resources."""
        return None

    def __enter__(self) -> ReconstructionProvider:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class NullReconstructionProvider(ReconstructionProvider):
    """No-op provider used when octsim runs in pure simulation mode without flow reconstruction."""

    provider_id = "none"
    display_name = "None (Simulation Only)"

    def __init__(self, endpoint: str = "", timeout_s: float = 10.0) -> None:
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def health(self, timeout: float = 2.0) -> ProviderStatus:
        return ProviderStatus(
            provider_id=self.provider_id,
            name=self.display_name,
            connected=True,
            endpoint="",
            version="",
            algorithm_count=0,
            detail="Flow reconstruction disabled",
        )

    def list_algorithms(self, timeout: float = 5.0) -> list[AlgorithmDescriptor]:
        return []

    def reconstruct_bscan(
        self,
        complex_oct_2d: np.ndarray,
        *,
        algorithm: str,
        params: dict[str, Any] | None = None,
        interferogram_2d: np.ndarray | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: Any | None = None,
    ) -> FlowReconstructionResult:
        raise ProviderUnavailableError("No reconstruction provider enabled (provider='none').")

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
        _ = (complex_oct_3d, algorithm, params, scan_mode, n_bscan_repeats, interferogram_3d, cancel_event)
        if progress_cb is not None:
            progress_cb(1.0, "Flow reconstruction skipped (provider='none')")
        return None


ProviderFactory = Callable[[str, float], ReconstructionProvider]
_PROVIDERS: dict[str, ProviderFactory] = {}
_BUILTINS_REGISTERED = False


def register_provider(provider_id: str, factory: ProviderFactory) -> None:
    """Register a custom reconstruction service provider factory ``(endpoint, timeout_s) -> provider``."""
    _PROVIDERS[str(provider_id)] = factory


def _ensure_builtins() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    _BUILTINS_REGISTERED = True

    def _make_pimlab(endpoint: str, timeout_s: float) -> ReconstructionProvider:
        from octsim.recon.providers.pimlab_grpc import PimlabGrpcProvider

        return PimlabGrpcProvider(endpoint=endpoint, timeout_s=timeout_s)

    register_provider("pimlab_grpc", _make_pimlab)
    register_provider("none", lambda endpoint, timeout_s: NullReconstructionProvider(endpoint=endpoint, timeout_s=timeout_s))


def list_providers() -> list[str]:
    """Return IDs of all registered reconstruction service providers."""
    _ensure_builtins()
    return list(_PROVIDERS.keys())


def create_provider(recon_cfg: ReconConfig) -> ReconstructionProvider:
    """Instantiate the provider configured by ``recon_cfg``."""
    _ensure_builtins()
    pid = str(recon_cfg.provider)
    if pid not in _PROVIDERS:
        raise ValueError(f"Unknown reconstruction provider '{pid}'. Available: {list(_PROVIDERS.keys())}")
    provider = _PROVIDERS[pid](recon_cfg.provider_endpoint, float(recon_cfg.provider_timeout_s))
    provider.set_result_cache_limit(recon_cfg.result_cache_mib)
    return provider
