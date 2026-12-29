"""Portable material manifests and optional offline mesh voxelization."""

from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from octsim.config import SimulationConfig, TissueLayerConfig
from octsim.phantom.tissue import BLOOD_LABEL, WALL_LABEL


class Region(TissueLayerConfig):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    dynamics: Literal["static", "blood", "wall"] = "static"
    mu_s_reduced_mm_inv: float | None = Field(None, ge=0)

    def optical_layer(self):
        args = self.model_dump(exclude={"dynamics", "mu_s_reduced_mm_inv"})
        if self.mu_s_reduced_mm_inv is not None:
            if self.g_override is None or self.mu_s_override_mm_inv is not None:
                raise ValueError("Reduced scattering requires g_override and no other scattering coefficient")
            args["mu_s_override_mm_inv"] = self.mu_s_reduced_mm_inv / (1 - self.g_override)
        return TissueLayerConfig(**args)


class PhantomManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    volume: str
    axes: Literal["zyx"]
    velocity_units: Literal["mm/s"]
    origin_xyz_um: tuple[float, float, float]
    spacing_zyx_um: tuple[float, float, float]
    regions: dict[int, Region]
    background_index: float = Field(1.33, ge=1.0, le=2.0)

    @model_validator(mode="after")
    def validate_regions(self):
        if min(self.spacing_zyx_um) <= 0 or not self.regions or min(self.regions) <= 0:
            raise ValueError("Use positive spacing and positive region IDs. Zero is background.")
        kinds = [r.dynamics for r in self.regions.values()]
        if kinds.count("blood") > 1 or kinds.count("wall") > 1 or kinds.count("static") >= WALL_LABEL:
            raise ValueError("At most one blood and wall class and 199 static classes are supported")
        return self

    def save(self, path, labels, velocity_mm_s=None, dn=None, inlet=None, outlet=None):
        """Write the sidecar and its named HDF5 arrays. Refuse overwrites."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        with h5py.File(path.parent / self.volume, "x") as f:
            for name, data in (
                ("labels", labels),
                ("velocity", velocity_mm_s),
                ("dn", dn),
                ("inlet", inlet),
                ("outlet", outlet),
            ):
                if data is not None:
                    f.create_dataset(name, data=data, compression="gzip")
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")


def load_manifest(config: SimulationConfig):
    path = Path(config.flow.external.path)
    manifest = PhantomManifest.model_validate_json(path.read_text(encoding="utf-8"))
    cfg = config.model_copy(deep=True)
    cfg.tissue.n_background = manifest.background_index
    cfg.tissue.voxel_size_um = manifest.spacing_zyx_um
    cfg.tissue.layers = []
    mapping = {0: 0}
    wall = None
    for key, region in manifest.regions.items():
        layer = region.optical_layer()
        if region.dynamics == "blood":
            mapping[key] = BLOOD_LABEL
            cfg.flow.blood_density_um3 = layer.number_density_um3
            cfg.flow.blood_n_medium = layer.n_medium
            cfg.flow.blood_particle_diameter_um = layer.particle_diameter_um
            cfg.flow.blood_particle_n = layer.particle_n
            cfg.flow.blood_mu_a_mm_inv = layer.mu_a_mm_inv
            cfg.flow.blood_mu_s_override_mm_inv = layer.mu_s_override_mm_inv
            cfg.flow.blood_g_override = layer.g_override
        elif region.dynamics == "wall":
            mapping[key] = WALL_LABEL
            wall = layer
        else:
            cfg.tissue.layers.append(layer)
            mapping[key] = len(cfg.tissue.layers)
    if wall is not None:
        # Reuse the wall slot, which inherits the last layer's optical properties.
        cfg.tissue.layers.append(wall)
        cfg.flow.wall_mu_s_factor = 1.0
    if not cfg.tissue.layers:
        cfg.tissue.layers = [TissueLayerConfig(n_medium=cfg.flow.blood_n_medium, number_density_um3=0.0)]
    with h5py.File(path.parent / manifest.volume, "r") as f:
        ids = np.asarray(f["labels"])
        if ids.ndim != 3 or not ids.size or ids.dtype.kind not in "iu":
            raise ValueError("labels must be a nonempty integer [z,y,x] volume")
        unknown = set(np.unique(ids)) - mapping.keys()
        if unknown:
            raise ValueError(f"Unknown region IDs {unknown}")
        cfg.tissue.grid_shape = ids.shape
        labels = np.zeros(ids.shape, dtype=np.uint8)
        for key, label in mapping.items():
            labels[ids == key] = label

        def dataset(key, shape):
            a = np.asarray(f[key], dtype=np.float32) if key in f else np.zeros(shape, dtype=np.float32)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"{key} must be finite with shape {shape}")
            return a

        velocity = dataset("velocity", (3, *ids.shape)) * 1000
        if np.any(velocity[:, labels != BLOOD_LABEL]):
            raise ValueError("Nonzero velocities require a blood region")
        dn = dataset("dn", ids.shape)
        indices = np.full(256, manifest.background_index)
        for key, region in manifest.regions.items():
            indices[mapping[key]] = region.n_medium
        if np.any(indices[labels] + dn <= 0):
            raise ValueError("Index fluctuations must leave a positive refractive index")
        inlet = dataset("inlet", ids.shape).astype(bool) if "inlet" in f else None
        outlet = dataset("outlet", ids.shape).astype(bool) if "outlet" in f else None
        if (inlet is None) != (outlet is None):
            raise ValueError("Specify both inlet and outlet masks")
        if inlet is not None and (
            not inlet.any()
            or not outlet.any()
            or np.any((inlet | outlet) & (labels != BLOOD_LABEL))
            or np.any(inlet & outlet)
        ):
            raise ValueError("Inlet and outlet must be disjoint nonempty masks inside blood")
    return cfg, labels, velocity, dn, manifest.origin_xyz_um, inlet, outlet, mapping


def voxelize_meshes(shape_zyx, spacing_zyx_um, origin_xyz_um, meshes):
    """Closed STL, OBJ or PLY in local µm. List (ID, path) in low-to-high priority order."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    spacing = np.array(spacing_zyx_um)[::-1]
    origin = np.array(origin_xyz_um) + 0.5 * spacing
    nz, ny, nx = shape_zyx
    labels = np.zeros(shape_zyx, dtype=np.uint32)
    readers = {".stl": vtk.vtkSTLReader, ".obj": vtk.vtkOBJReader, ".ply": vtk.vtkPLYReader}
    for key, path in meshes:
        if not 0 < key <= np.iinfo(labels.dtype).max or Path(path).suffix.lower() not in readers:
            raise ValueError("Supply a positive uint32 region ID and an STL, OBJ or PLY path")
        reader = readers[Path(path).suffix.lower()]()
        reader.SetFileName(str(path))
        reader.Update()
        edges = vtk.vtkFeatureEdges()
        edges.SetInputConnection(reader.GetOutputPort())
        edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff()
        edges.Update()
        if not reader.GetOutput().GetNumberOfPolys() or edges.GetOutput().GetNumberOfCells():
            raise ValueError(f"Expected closed manifold mesh at {path}")
        stencil = vtk.vtkPolyDataToImageStencil()
        stencil.SetInputConnection(reader.GetOutputPort())
        stencil.SetOutputOrigin(*origin)
        stencil.SetOutputSpacing(*spacing)
        stencil.SetOutputWholeExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
        image = vtk.vtkImageStencilToImage()
        image.SetInputConnection(stencil.GetOutputPort())
        image.SetInsideValue(1)
        image.SetOutsideValue(0)
        image.Update()
        inside = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(shape_zyx)
        labels[inside != 0] = key
    return labels
