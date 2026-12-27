"""OCT FFT reconstruction, pluggable flow reconstruction providers, and validation metrics."""

from octsim.recon.metrics import binned_velocity_curve, evaluate_flow_metrics, roc_auc_binary
from octsim.recon.oct import reconstruct_complex_field, reconstruct_oct
from octsim.recon.provider import (
    AlgorithmDescriptor,
    AlgorithmParam,
    FlowReconstructionResult,
    NullReconstructionProvider,
    ProviderStatus,
    ProviderUnavailableError,
    ReconstructionCancelled,
    ReconstructionProvider,
    create_provider,
    list_providers,
    register_provider,
)
from octsim.recon.psm_fallback import compute_psm_fallback


def __getattr__(name: str):
    if name == "PimlabGrpcProvider":
        from octsim.recon.providers.pimlab_grpc import PimlabGrpcProvider

        return PimlabGrpcProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AlgorithmDescriptor",
    "AlgorithmParam",
    "FlowReconstructionResult",
    "NullReconstructionProvider",
    "PimlabGrpcProvider",
    "ProviderStatus",
    "ProviderUnavailableError",
    "ReconstructionCancelled",
    "ReconstructionProvider",
    "binned_velocity_curve",
    "compute_psm_fallback",
    "create_provider",
    "evaluate_flow_metrics",
    "list_providers",
    "reconstruct_complex_field",
    "reconstruct_oct",
    "register_provider",
    "roc_auc_binary",
]
