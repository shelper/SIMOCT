"""Integration check for the external Blender script. Run with an isolated bpy Python."""

import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from export_blender_pose import export_pose


def check():
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 3
    scene.render.fps = 100
    scene.render.fps_base = 1
    scene.unit_settings.scale_length = 0.001
    root = bpy.data.objects.new("Rigid phantom", None)
    scene.collection.objects.link(root)
    for frame, x, a in ((1, 0.0, 0.0), (3, 1.0, math.pi / 2)):
        root.location = (x, 0.0, x)
        root.rotation_euler = (0.0, 0.0, a)
        root.keyframe_insert(data_path="location", frame=frame)
        root.keyframe_insert(data_path="rotation_euler", frame=frame)
    scene.frame_set(2)
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "test.csv"
        export_pose(root, file, 2)
        data = np.loadtxt(file, delimiter=",", skiprows=1)
        assert scene.frame_current == 2
        np.testing.assert_allclose(data[:, 0], np.arange(5) * 0.005)
        np.testing.assert_allclose(data[0], [0, 0, 0, 0, 1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(data[-1, 1:4], [1000, 0, -1000], atol=0.001)
        np.testing.assert_allclose(data[-1, 4:], [2**-0.5, 0, 0, -(2**-0.5)], atol=1e-6)
        root.scale = (1, 1, 1)
        root.keyframe_insert(data_path="scale", frame=1)
        root.scale = (1, 2, 1)
        root.keyframe_insert(data_path="scale", frame=3)
        try:
            export_pose(root, Path(tmp) / "invalid.csv")
        except ValueError as error:
            assert "scale" in str(error)
        else:
            raise AssertionError("Animated scale was accepted")
    print("Blender", bpy.app.version_string, "pose export passed")


if __name__ == "__main__":
    check()
