"""Optional cleanup and topology checks for normalized, untextured meshes."""

import numpy as np
import trimesh


def _parts(mesh: trimesh.Trimesh) -> np.ndarray:
    """Label edge-connected faces, including isolated triangles."""
    return trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))


def prepare_mesh(mesh: trimesh.Trimesh, *, keep_largest: bool = True, repair: bool = False) -> trimesh.Trimesh:
    """Return a new mesh. Perform any cleanup before computing export scale.

    Repair can close intentional three- or four-edge openings, so it is opt-in.
    The largest component is selected by triangle count, as in the original GUI.
    """
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not len(mesh.vertices):
        raise ValueError("The model returned no triangles. Try another image or a higher resolution.")
    if not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("The generated mesh contains invalid vertices or face indices.")

    result = mesh.copy()
    if repair:
        result.merge_vertices(merge_norm=True)
        result.update_faces(result.unique_faces() & result.nondegenerate_faces())
        if not len(result.faces):
            raise ValueError("No usable triangles remain after cleanup.")

    if keep_largest:
        labels = _parts(result)
        result.update_faces(labels == np.bincount(labels).argmax())
    result.remove_unreferenced_vertices()

    if repair:
        result.fill_holes()
        # A second, inward-facing shell may describe an intentional cavity.
        # Only choose an outward direction automatically for a single shell.
        trimesh.repair.fix_winding(result)
        if result.is_watertight and _parts(result).max() == 0 and result.volume < 0:
            result.invert()
    return result


def mesh_report(mesh: trimesh.Trimesh) -> str:
    """Summarize exported geometry without promising a successful print."""
    parts = int(_parts(mesh).max()) + 1
    checks = [
        f"{len(mesh.faces):,} triangles",
        f"{parts:,} {'part' if parts == 1 else 'parts'}",
        "watertight" if mesh.is_watertight else "**open or non-manifold edges**",
        "consistent winding" if mesh.is_winding_consistent else "**inconsistent winding**",
    ]
    if parts > 1:
        checks.append("check each part’s orientation")
    elif mesh.is_watertight and mesh.is_winding_consistent and not mesh.is_volume:
        checks.append("**inverted normals or zero volume**")
    return "**Mesh check** · " + " · ".join(checks) + "\n\nCheck wall thickness and self-intersections in your slicer."
