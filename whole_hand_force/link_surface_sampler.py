"""Sample dense surface points on each hand link from its URDF collision geometry."""

from __future__ import annotations

import os
import numpy as np
import trimesh
from yourdfpy import URDF


def _farthest_point_sample(
    points: np.ndarray, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    n_pts = len(points)
    if n_pts <= n_samples:
        return np.arange(n_pts, dtype=np.int64)

    selected = np.zeros(n_samples, dtype=np.int64)
    min_dists = np.full(n_pts, np.inf)
    selected[0] = int(rng.integers(0, n_pts))

    for i in range(1, n_samples):
        last = points[selected[i - 1]]
        dists = np.sum((points - last) ** 2, axis=1)
        min_dists = np.minimum(min_dists, dists)
        selected[i] = int(np.argmax(min_dists))

    return selected


def _collision_geom_to_trimesh(geom, origin, mesh_dir: str):
    T = np.eye(4) if origin is None else np.asarray(origin, dtype=np.float64)

    if geom.box is not None:
        mesh = trimesh.creation.box(extents=np.asarray(geom.box.size, dtype=np.float64))
    elif geom.cylinder is not None:
        mesh = trimesh.creation.cylinder(
            radius=geom.cylinder.radius, height=geom.cylinder.length
        )
    elif geom.sphere is not None:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=geom.sphere.radius)
    elif geom.mesh is not None:
        fn = geom.mesh.filename
        if fn.startswith("package://"):
            parts = fn.split("package://", 1)[-1].split("/")
            fn = "/".join(parts[1:]) if len(parts) > 1 else fn
        path = os.path.join(mesh_dir, fn)
        if not os.path.isfile(path):
            path = os.path.join(mesh_dir, os.path.basename(fn))
        loaded = trimesh.load(path, force="mesh")
        mesh = (
            loaded.dump(concatenate=True)
            if isinstance(loaded, trimesh.Scene)
            else loaded
        )
        if not isinstance(mesh, trimesh.Trimesh):
            return None
        scale = geom.mesh.scale
        if scale is not None:
            s = np.atleast_1d(np.asarray(scale, dtype=np.float64))
            mesh.apply_scale(s.item() if s.size == 1 else s)
    else:
        return None

    mesh.apply_transform(T)
    return mesh


def load_link_surface_samples(
    urdf_path: str,
    mesh_dir: str,
    link_names: list[str],
    n_samples: int = 200,
    seed: int = 0,
) -> list[np.ndarray]:
    """Sample ``n_samples`` surface points per link in link-local coordinates."""
    urdf = URDF.load(
        urdf_path,
        mesh_dir=mesh_dir,
        load_meshes=False,
        build_scene_graph=False,
        load_collision_meshes=False,
        build_collision_scene_graph=False,
        force_mesh=True,
    )

    rng = np.random.default_rng(seed)
    samples_per_link: list[np.ndarray] = []

    for link_name in link_names:
        if link_name not in urdf.link_map:
            raise ValueError(f"Link '{link_name}' not found in URDF '{urdf_path}'")
        link = urdf.link_map[link_name]

        meshes = []
        for coll in link.collisions:
            origin = None if coll.origin is None else np.asarray(coll.origin, dtype=np.float64)
            mesh = _collision_geom_to_trimesh(coll.geometry, origin, mesh_dir)
            if mesh is not None and isinstance(mesh, trimesh.Trimesh) and len(mesh.vertices) >= 4:
                meshes.append(mesh)

        if not meshes:
            raise ValueError(f"Link '{link_name}' has no collision geometry")

        combined = trimesh.util.concatenate(meshes)
        oversample = max(n_samples * 10, 1000)
        pts, _ = trimesh.sample.sample_surface(combined, oversample, seed=int(rng.integers(0, 1_000_000)))
        sel = _farthest_point_sample(pts, n_samples, rng)
        samples_per_link.append(pts[sel].astype(np.float64))

    return samples_per_link
