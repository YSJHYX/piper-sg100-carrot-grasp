"""The existing open-plane trim without unused Shapely cap dependencies."""
import trimesh


def slice_no_cap(mesh, plane_normal, plane_origin):
    # Same triangle slicing primitive used by trimesh.slice_mesh_plane(cap=False).
    # Only STL collision meshes use this helper; there is no UV or cap generation.
    vertices, faces, _ = trimesh.intersections.slice_faces_plane(
        vertices=mesh.vertices.copy(), faces=mesh.faces.copy(),
        plane_normal=plane_normal, plane_origin=plane_origin)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
