"""Write a new set of downloads without altering the session's source mesh."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

from .mesh_health import mesh_report, prepare_mesh
from .mesh_units import FROM_MM, TO_MM, echo_units, scale_factor, size_to_mm


def export_mesh(source, output: Path, *, keep_largest=True, repair=False,
                real_size=0, size_unit="mm", axis="tallest", obj_unit="mm"):
    mesh = prepare_mesh(source, keep_largest=keep_largest, repair=repair)
    if size_unit not in TO_MM or obj_unit not in TO_MM or axis not in ("X", "Y", "Z", "tallest"):
        raise ValueError("Choose a supported unit and measurement axis.")
    real_mm = size_to_mm(real_size or 0, size_unit)
    if not math.isfinite(real_mm) or real_mm < 0:
        raise ValueError("Enter a positive measurement or leave the size at zero.")
    factor = scale_factor(mesh.extents, real_mm, axis)
    if real_mm and (factor is None or not math.isfinite(factor)):
        raise ValueError("Cannot scale along that axis. Choose one with a nonzero length.")
    if factor is not None:
        mesh.apply_scale(factor)

    report = mesh_report(mesh)
    dims = " × ".join(f"{length:.3f}" for length in mesh.extents)
    output.mkdir(exist_ok=True, parents=True)
    # Each click gets its own files, including repeated resizes in the same session.
    folder = Path(tempfile.mkdtemp(prefix="mesh_", dir=output))
    glb = folder / "mesh.glb"
    if factor is None:
        mesh.export(glb)
        info = f"**{dims}** (XYZ, normalized) · Enter a real size to export STL and OBJ."
        return str(glb), [str(glb)], f"{info}\n\n{report}"

    # glTF units are metres. Slicers expect millimetres. Only OBJ has user-selected units.
    mesh.copy().apply_scale(FROM_MM["m"]).export(glb)
    stl = folder / "mesh.stl"
    mesh.export(stl)
    obj = folder / f"mesh_{obj_unit}.obj"
    mesh.apply_scale(FROM_MM[obj_unit]).export(obj)
    info = f"**{dims} mm** (XYZ) · {axis} = {echo_units(real_mm)} · OBJ ({obj_unit})"
    return str(glb), [str(glb), str(stl), str(obj)], f"{info}\n\n{report}"
