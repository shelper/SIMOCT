"""3D phantom generation, stochastic vessels, Murray's-law trees, and model importers."""

from octsim.phantom.importer import load_centerline_json, load_centerline_swc, load_labeled_volume
from octsim.phantom.scene import (
    MaterialTable,
    Phantom3D,
    ScattererCloud,
    advance_dynamic_particles,
    build_phantom,
    extract_bscan_ground_truth,
)
from octsim.phantom.tissue import BG_LABEL, BLOOD_LABEL, WALL_LABEL, build_layered_tissue, generate_grf_3d
from octsim.phantom.vessels import (
    VesselSegment,
    build_explicit_vessels,
    generate_stochastic_vessels,
    generate_vascular_tree,
    rasterize_segments_to_volume,
)

__all__ = [
    "BG_LABEL",
    "BLOOD_LABEL",
    "MaterialTable",
    "Phantom3D",
    "ScattererCloud",
    "VesselSegment",
    "WALL_LABEL",
    "advance_dynamic_particles",
    "build_explicit_vessels",
    "build_layered_tissue",
    "build_phantom",
    "extract_bscan_ground_truth",
    "generate_grf_3d",
    "generate_stochastic_vessels",
    "generate_vascular_tree",
    "load_centerline_json",
    "load_centerline_swc",
    "load_labeled_volume",
    "rasterize_segments_to_volume",
]
