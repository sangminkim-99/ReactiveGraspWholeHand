#!/usr/bin/env python3
"""Standalone Pinocchio + Warp SDF pregrasp offset generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from whole_hand_force.kinematics import PinocchioKinematics, get_point_jacobian
from whole_hand_force.udf_contact import UDFGrid

DEFAULT_HAND_URDF = REPO_ROOT / "assets/robot/urdf/hx5_d20_hand.urdf"
DEFAULT_SPHERES_YAML = REPO_ROOT / "assets/robot/hx5_d20_collision_spheres.yaml"
DEFAULT_PALM_MESH = (
    REPO_ROOT / "assets/robot/robotis5f/meshes/rh_5_right_2/rh_5_base_unit.stl"
)
PALM_MESH_SCALE = 0.001  # STL is in millimeters


def _load_finger_spheres(spheres_yaml: Path) -> list[tuple[str, np.ndarray, float]]:
    with open(spheres_yaml, "r") as f:
        data = yaml.safe_load(f)
    spheres = []
    for entry in data.get("fingers", []):
        spheres.append(
            (
                str(entry["link"]),
                np.asarray(entry["offset"], dtype=np.float64),
                float(entry["radius"]),
            )
        )
    return spheres


def _load_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    return mesh


def _sample_palm_points(palm_mesh_path: Path, n_samples: int = 800, seed: int = 0) -> np.ndarray:
    mesh = _load_mesh(palm_mesh_path)
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=int(rng.integers(0, 100000)))
    return np.asarray(pts, dtype=np.float64) * PALM_MESH_SCALE


def generate_pregrasp_offsets(
    mesh_path: str | Path,
    grasp_poses: np.ndarray,
    se3_grasp_in_palm: np.ndarray,
    hand_urdf: str | Path = DEFAULT_HAND_URDF,
    spheres_yaml: str | Path = DEFAULT_SPHERES_YAML,
    palm_mesh_path: str | Path = DEFAULT_PALM_MESH,
    finger_clearance: float = 0.020,
    palm_clearance: float = 0.025,
    n_iters: int = 60,
    lr: float = 0.03,
    w_clearance: float = 200.0,
    w_reg: float = 0.5,
    sdf_resolution: int = 128,
    sdf: UDFGrid | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (pregrasp_offset_q_gripper, pregrasp_palm_offset_in_palm_frame)."""
    grasp_poses = np.asarray(grasp_poses, dtype=np.float64)
    se3_palm_in_grasp = np.linalg.inv(np.asarray(se3_grasp_in_palm, dtype=np.float64))
    n_grasps = grasp_poses.shape[0]

    if sdf is None:
        sdf = UDFGrid(_load_mesh(mesh_path), resolution=sdf_resolution, padding=0.10)
    hand_kin = PinocchioKinematics(str(hand_urdf))
    q_lo = hand_kin.model.lowerPositionLimit.copy()
    q_hi = hand_kin.model.upperPositionLimit.copy()

    hand_kin.update(np.zeros(hand_kin.model.nq, dtype=np.float64))
    T_palm_in_urdf_inv = np.linalg.inv(hand_kin.link_pose("palm"))
    R_u2p = T_palm_in_urdf_inv[:3, :3]
    t_u2p = T_palm_in_urdf_inv[:3, 3]

    palm_pts_local = _sample_palm_points(Path(palm_mesh_path))
    finger_spheres = _load_finger_spheres(Path(spheres_yaml))

    palm_offsets_local = np.zeros((n_grasps, 3), dtype=np.float32)
    q_offsets = np.zeros((n_grasps, 20), dtype=np.float32)

    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    for i in range(n_grasps):
        q_grasp = np.clip(grasp_poses[i, :20], q_lo, q_hi)
        T_grasp_cad = np.eye(4, dtype=np.float64)
        T_grasp_cad[:3, 3] = grasp_poses[i, 20:23]
        T_grasp_cad[:3, :3] = grasp_poses[i, 23:32].reshape(3, 3)
        T_palm_cad = T_grasp_cad @ se3_palm_in_grasp
        R_p = T_palm_cad[:3, :3]
        t_p = T_palm_cad[:3, 3]

        # Stage 1: palm retreat along outward SDF normal
        palm_pts_cad = (R_p @ palm_pts_local.T).T + t_p
        d_palm, g_palm = sdf.query(palm_pts_cad)
        min_idx = int(np.argmin(d_palm))
        min_d = float(d_palm[min_idx])
        push_mag = max(0.0, palm_clearance - min_d)
        if push_mag > 1e-6:
            n_out = g_palm[min_idx]
            n_norm = float(np.linalg.norm(n_out))
            if n_norm > 1e-6:
                n_out = n_out / n_norm
            else:
                # Fallback: retreat along palm -x axis
                n_out = -R_p[:, 0]
            delta_cad = push_mag * n_out
            palm_offsets_local[i] = (R_p.T @ delta_cad).astype(np.float32)
            t_p_pre = t_p + delta_cad
        else:
            t_p_pre = t_p

        # Stage 2: finger opening via SDF + Pinocchio Jacobian Adam
        R_u2cad = R_p @ R_u2p
        dq = np.zeros(20, dtype=np.float64)
        m_adam = np.zeros(20, dtype=np.float64)
        v_adam = np.zeros(20, dtype=np.float64)

        for step in range(1, n_iters + 1):
            q = np.clip(q_grasp + dq, q_lo, q_hi)
            hand_kin.update(q)

            pts_cad = np.empty((len(finger_spheres), 3), dtype=np.float64)
            jacs_cad = np.empty((len(finger_spheres), 3, 20), dtype=np.float64)
            radii = np.empty(len(finger_spheres), dtype=np.float64)

            for s_idx, (link_name, offset, radius) in enumerate(finger_spheres):
                T_l = hand_kin.link_pose(link_name)
                J_l = hand_kin.link_jacobian(link_name)
                p_u = T_l[:3, 3] + T_l[:3, :3] @ offset
                J_u = get_point_jacobian(T_l[:3, :3], J_l[3:, :], J_l[:3, :], offset)
                pts_cad[s_idx] = R_p @ (R_u2p @ p_u + t_u2p) + t_p_pre
                jacs_cad[s_idx] = R_u2cad @ J_u
                radii[s_idx] = radius

            d_s, g_s = sdf.query(pts_cad)
            eff = d_s - radii
            viol = np.maximum(0.0, finger_clearance - eff)
            if float(viol.max()) < 1e-4:
                break

            grad = 2.0 * w_reg * dq
            active = np.where(viol > 0.0)[0]
            for s_idx in active:
                g_vec = g_s[s_idx]
                g_norm = float(np.linalg.norm(g_vec))
                if g_norm > 1e-6:
                    g_vec = g_vec / g_norm
                grad -= 2.0 * w_clearance * viol[s_idx] * (g_vec @ jacs_cad[s_idx])

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1 ** step)
            v_hat = v_adam / (1.0 - beta2 ** step)
            dq = dq - lr * m_hat / (np.sqrt(v_hat) + eps_adam)
            dq = np.clip(q_grasp + dq, q_lo, q_hi) - q_grasp

        q_offsets[i] = dq.astype(np.float32)

    return q_offsets, palm_offsets_local


def main():
    parser = argparse.ArgumentParser(
        description="Compute collision-free pregrasp offsets for grasp_predictions/."
    )
    parser.add_argument("--mesh", type=str, required=True, help="Object mesh (.obj/.ply)")
    parser.add_argument(
        "--grasp-dir",
        type=str,
        required=True,
        help="Directory containing grasp_poses.npy (outputs written here)",
    )
    parser.add_argument("--finger-clearance", type=float, default=0.020)
    parser.add_argument("--palm-clearance", type=float, default=0.025)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()

    gdir = Path(args.grasp_dir)
    grasp_poses = np.load(gdir / "grasp_poses.npy")
    se3_path = gdir / "SE3_grasp_pose_in_palm_frame.npy"
    se3_grasp_in_palm = (
        np.load(se3_path) if se3_path.is_file() else np.eye(4, dtype=np.float64)
    )

    q_offsets, palm_offsets = generate_pregrasp_offsets(
        mesh_path=args.mesh,
        grasp_poses=grasp_poses,
        se3_grasp_in_palm=se3_grasp_in_palm,
        finger_clearance=args.finger_clearance,
        palm_clearance=args.palm_clearance,
        n_iters=args.iters,
    )

    np.save(gdir / "pregrasp_offset_q_gripper.npy", q_offsets)
    np.save(gdir / "pregrasp_palm_offset_in_palm_frame.npy", palm_offsets)
    print(f"[generate_pregrasp] Wrote pregrasp offsets for {len(grasp_poses)} grasps to {gdir}")
    print(
        f"  max |delta_q| = {np.abs(q_offsets).max():.3f} rad, "
        f"max |palm_offset| = {np.linalg.norm(palm_offsets, axis=1).max():.4f} m"
    )


if __name__ == "__main__":
    main()
