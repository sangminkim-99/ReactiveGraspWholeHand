"""Whole-hand geometric contact estimation via precomputed Warp SDF grid."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.ndimage import map_coordinates

try:
    import warp as wp
except ImportError:
    wp = None


if wp is not None:

    @wp.kernel
    def _mesh_sdf_kernel(
        mesh: wp.uint64,
        points: wp.array1d(dtype=wp.vec3),
        max_dist: float,
        sdf: wp.array1d(dtype=wp.float32),
    ):
        tid = wp.tid()
        face_index = int(0)
        face_u = float(0.0)
        face_v = float(0.0)
        sign = float(0.0)
        res = wp.mesh_query_point_sign_normal(
            mesh, points[tid], max_dist, sign, face_index, face_u, face_v
        )
        if res:
            closest = wp.mesh_eval_position(mesh, face_index, face_u, face_v)
            sdf[tid] = sign * wp.length(points[tid] - closest)
        else:
            sdf[tid] = max_dist


class UDFGrid:
    """Precomputed 3D signed distance grid with trilinear queries."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        resolution: int = 128,
        padding: float = 0.05,
        device: str = "cuda:0",
    ):
        if wp is None:
            raise ImportError(
                "warp-lang is required for GPU UDF precomputation. "
                "Install it with: pip install warp-lang"
            )

        wp.init()
        if device.startswith("cuda") and not wp.is_cuda_available():
            device = "cpu"

        bb_min = mesh.vertices.min(axis=0) - padding
        bb_max = mesh.vertices.max(axis=0) + padding
        self.origin = bb_min.astype(np.float64)
        extent = bb_max - bb_min
        self.spacing = (extent / resolution).astype(np.float64)
        self.resolution = resolution

        axes = [np.linspace(bb_min[i], bb_max[i], resolution) for i in range(3)]
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        grid_points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(
            np.float32
        )

        warp_mesh = wp.Mesh(
            points=wp.array(
                mesh.vertices.astype(np.float32), dtype=wp.vec3, device=device
            ),
            indices=wp.array(
                mesh.faces.astype(np.int32).flatten(), dtype=wp.int32, device=device
            ),
        )

        points_wp = wp.array(grid_points, dtype=wp.vec3, device=device)
        sdf_wp = wp.empty(len(grid_points), dtype=wp.float32, device=device)
        wp.launch(
            kernel=_mesh_sdf_kernel,
            dim=len(grid_points),
            inputs=[warp_mesh.id, points_wp, 1.0, sdf_wp],
            device=device,
        )
        wp.synchronize_device(device)

        self.grid = sdf_wp.numpy().reshape(resolution, resolution, resolution)
        self.grad_x, self.grad_y, self.grad_z = np.gradient(
            self.grid, self.spacing[0], self.spacing[1], self.spacing[2]
        )

    def query(self, points: np.ndarray):
        """Return signed distances and unit outward normals in object frame."""
        grid_coords = (points - self.origin) / self.spacing
        grid_coords = np.clip(grid_coords, 0.0, self.resolution - 1.001)
        coords = grid_coords.T

        distances = map_coordinates(self.grid, coords, order=1, mode="nearest")
        nx = map_coordinates(self.grad_x, coords, order=1, mode="nearest")
        ny = map_coordinates(self.grad_y, coords, order=1, mode="nearest")
        nz = map_coordinates(self.grad_z, coords, order=1, mode="nearest")
        normals = np.stack([nx, ny, nz], axis=-1)

        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = normals / np.maximum(norms, 1e-8)
        return distances, normals


def detect_contacts(
    udf_grid: UDFGrid,
    hand_points_per_link: list[np.ndarray],
    tf_link_to_obj: list[np.ndarray],
    dist_threshold: float,
    max_contacts_per_link: int = 3,
    allowed_link_indices: set[int] | None = None,
):
    """Detect up to ``max_contacts_per_link`` contacts per hand link within ``dist_threshold``."""
    contact_link_indices = []
    contact_points_obj = []
    contact_normals_obj = []
    contact_points_link = []
    contact_distances = []

    for link_idx, pts_link in enumerate(hand_points_per_link):
        if allowed_link_indices is not None and link_idx not in allowed_link_indices:
            continue
        T = tf_link_to_obj[link_idx]
        R = T[:3, :3]
        pts_obj = (R @ pts_link.T).T + T[:3, 3]

        dists, normals = udf_grid.query(pts_obj)

        order = np.argsort(dists)
        selected = []
        for idx in order:
            if dists[idx] >= dist_threshold:
                break
            selected.append(idx)
            if len(selected) >= max_contacts_per_link:
                break

        if selected:
            sel = np.asarray(selected, dtype=np.int64)
            contact_link_indices.append(np.full(len(sel), link_idx, dtype=np.int64))
            contact_points_obj.append(pts_obj[sel])
            contact_normals_obj.append(-normals[sel])
            contact_points_link.append(pts_link[sel])
            contact_distances.append(dists[sel])

    if not contact_link_indices:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    return (
        np.concatenate(contact_link_indices),
        np.concatenate(contact_points_obj),
        np.concatenate(contact_normals_obj),
        np.concatenate(contact_points_link),
        np.concatenate(contact_distances),
    )
