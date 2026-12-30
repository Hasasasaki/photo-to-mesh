"""Mesh preparation and diagnostics without model downloads or a GPU."""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mesh_health import mesh_report, prepare_mesh


def test_hole_repair_is_opt_in_and_preserves_source():
    box = trimesh.creation.box()
    box.update_faces(np.arange(11))
    original = box.faces.copy()
    untouched = prepare_mesh(box)
    assert "open or non-manifold" in mesh_report(untouched)
    assert not untouched.is_watertight
    fixed = prepare_mesh(box, repair=True)
    assert fixed.is_volume
    assert fixed.volume == pytest.approx(1)
    assert "watertight" in mesh_report(fixed)
    assert "wall thickness" in mesh_report(fixed)
    np.testing.assert_array_equal(box.faces, original)


def test_cleanup_merges_vertices_and_removes_bad_faces_before_selecting_parts():
    box = trimesh.creation.box()
    # Every triangle has its own vertices, as in an unprocessed STL.
    vertices = np.vstack((box.triangles.reshape(-1, 3), [99, 99, 99]))
    faces = np.vstack((np.arange(36).reshape(-1, 3), [0, 1, 2], [1, 1, 0]))
    result = prepare_mesh(trimesh.Trimesh(vertices, faces, process=False), repair=True)
    assert result.is_volume
    assert len(result.faces) == 12
    assert len(result.vertices) == 8
    np.testing.assert_allclose(result.extents, [1, 1, 1])


def test_largest_by_face_count_excludes_outlier_from_dimensions():
    sphere = trimesh.creation.icosphere(subdivisions=1)
    box = trimesh.creation.box(extents=[5, 5, 5]).apply_translation([10, 0, 0])
    both = sphere + box
    assert "2 parts" in mesh_report(prepare_mesh(both, keep_largest=False))
    largest = prepare_mesh(both)
    assert "1 part" in mesh_report(largest)
    np.testing.assert_allclose(largest.bounds, sphere.bounds)


def test_winding_and_inversion():
    box = trimesh.creation.box()
    box.faces[0] = box.faces[0, ::-1]
    assert "inconsistent winding" in mesh_report(box)
    assert prepare_mesh(box, repair=True).is_volume
    box = trimesh.creation.box()
    box.invert()
    assert "inverted normals" in mesh_report(box)
    assert prepare_mesh(box, repair=True).is_volume


def test_repair_keeps_an_inward_facing_cavity_when_preserving_parts():
    cavity = trimesh.creation.box()
    cavity.invert()
    hollow = trimesh.creation.box(extents=[2, 2, 2]) + cavity
    repaired = prepare_mesh(hollow, keep_largest=False, repair=True)
    assert repaired.volume == pytest.approx(7)


def test_repair_leaves_large_openings_visible_in_report():
    cylinder = trimesh.creation.cylinder(radius=1, height=1, sections=16)
    cylinder.update_faces(cylinder.face_normals[:, 2] < 0.5)
    repaired = prepare_mesh(cylinder, repair=True)
    assert not repaired.is_watertight
    assert "open or non-manifold" in mesh_report(repaired)


def test_unusable_geometry_is_rejected():
    with pytest.raises(ValueError, match="no triangles"):
        prepare_mesh(trimesh.Trimesh())
    box = trimesh.creation.box()
    box.vertices[0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid vertices"):
        prepare_mesh(box)
    flat = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [2, 0, 0]], faces=[[0, 1, 2]], process=False)
    with pytest.raises(ValueError, match="No usable triangles"):
        prepare_mesh(flat, repair=True)
