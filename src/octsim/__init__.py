"""octsim: Physics-based synthetic OCT, Doppler OCT, OCTA, and 3D C-scan simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = [
    "SimulationCancelled",
    "SimulationConfig",
    "SimulationResult",
    "__version__",
    "get_preset",
    "list_presets",
    "load_dataset_h5",
    "run_simulation",
    "save_dataset_h5",
    "save_dataset_npz",
]

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "SimulationConfig": ("octsim.config.schema", "SimulationConfig"),
    "get_preset": ("octsim.config.presets", "get_preset"),
    "list_presets": ("octsim.config.presets", "list_presets"),
    "SimulationCancelled": ("octsim.simulation", "SimulationCancelled"),
    "SimulationResult": ("octsim.simulation", "SimulationResult"),
    "run_simulation": ("octsim.simulation", "run_simulation"),
    "load_dataset_h5": ("octsim.io.dataset", "load_dataset_h5"),
    "save_dataset_h5": ("octsim.io.dataset", "save_dataset_h5"),
    "save_dataset_npz": ("octsim.io.dataset", "save_dataset_npz"),
}

if TYPE_CHECKING:
    from octsim.config.presets import get_preset, list_presets
    from octsim.config.schema import SimulationConfig
    from octsim.io.dataset import load_dataset_h5, save_dataset_h5, save_dataset_npz
    from octsim.simulation import SimulationCancelled, SimulationResult, run_simulation


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = __import__(mod_name, fromlist=[attr_name])
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
