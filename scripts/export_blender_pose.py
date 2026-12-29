"""Optional offline CSV exporter. Run inside Blender, independent of the SIMOCT environment."""

import argparse
import csv
import sys
from pathlib import Path


def export_pose(root, output, substeps=1):
    import bpy
    from mathutils import Matrix

    scene = bpy.context.scene
    if substeps < 1 or scene.frame_end <= scene.frame_start:
        raise ValueError("Choose a positive subdivision count and nonempty frame interval")
    fps = scene.render.fps / scene.render.fps_base
    um = scene.unit_settings.scale_length * 1e6
    axes = Matrix.Diagonal((1.0, -1.0, -1.0))  # Blender +Z up to right-handed +Z depth
    original = scene.frame_current, scene.frame_subframe
    rows = []
    try:
        for j in range((scene.frame_end - scene.frame_start) * substeps + 1):
            scene.frame_set(scene.frame_start + j // substeps, subframe=(j % substeps) / substeps)
            matrix = root.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()
            position, quaternion, scale = matrix.decompose()
            rotation = quaternion.to_matrix()
            rebuilt = rotation @ Matrix.Diagonal(scale)
            if min(scale) <= 0 or max(abs(v) for row in matrix.to_3x3() - rebuilt for v in row) > 1e-5:
                raise ValueError("Root must have positive scale and no shear")
            if j == 0:
                position0, rotation0, scale0 = position, rotation, scale
            if (scale - scale0).length > 1e-6:
                raise ValueError("Animated scale cannot be represented by a rigid pose")
            d = axes @ (position - position0) * um
            q = (axes @ rotation @ rotation0.transposed() @ axes.transposed()).to_quaternion().normalized()
            rows.append([j / (substeps * fps), *d, q.w, q.x, q.y, q.z])
    finally:
        scene.frame_set(original[0], subframe=original[1])
    with Path(output).open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "dx_um", "dy_um", "dz_um", "qw", "qx", "qy", "qz"])
        writer.writerows(rows)


if __name__ == "__main__":
    import bpy

    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("output")
    parser.add_argument("--substeps", type=int, default=1)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    export_pose(bpy.data.objects[args.root], args.output, args.substeps)
