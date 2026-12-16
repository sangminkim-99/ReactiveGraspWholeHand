"""Online top-down palm target from an object mesh (no offline grasp dataset required)."""

from __future__ import annotations

import numpy as np
import trimesh

from whole_hand_force.kinematics import PinocchioKinematics


class TopDownPalmTarget:
    """Computes standoff (``palm_align``) and descent (``palm_closer``) palm targets."""

    def __init__(
        self,
        object_mesh: trimesh.Trimesh,
        kin: PinocchioKinematics,
        fingertip_links: list[str],
        fingertip_pad_offsets: list[np.ndarray],
        q_open: np.ndarray,
        q_close_ref_gripper: np.ndarray,
        cfg: dict,
        table_surface_z: float,
    ):
        self.cfg = cfg
        self.table_surface_z = float(table_surface_z)

        self.approach_local = self._unit(
            cfg.get("palm_approach_local_axis", [1.0, 0.0, 0.0])
        )
        self.closing_local = self._unit(
            cfg.get("palm_closing_local_axis", [0.0, 0.0, 1.0])
        )
        spread_local = np.cross(self.approach_local, self.closing_local)
        self._local_axes = np.column_stack(
            [self.closing_local, spread_local, self.approach_local]
        )

        n_pts = int(cfg.get("n_obj_surface_samples", 3000))
        pts, _ = trimesh.sample.sample_surface(object_mesh, n_pts, seed=0)
        self.obj_pts_cad = np.asarray(pts, dtype=np.float64)

        self._open_tips_in_palm = self._tips_in_palm(
            kin, q_open, fingertip_links, fingertip_pad_offsets
        )
        q_closed = q_open.copy()
        q_closed[7:] = q_close_ref_gripper
        closed_tips = self._tips_in_palm(
            kin, q_closed, fingertip_links, fingertip_pad_offsets
        )
        self._closed_grasp_center_in_palm = 0.5 * (
            closed_tips[0] + np.mean(closed_tips[1:], axis=0)
        )

    @staticmethod
    def _unit(v) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64)
        return a / max(float(np.linalg.norm(a)), 1e-9)

    @staticmethod
    def _tips_in_palm(
        kin: PinocchioKinematics,
        q: np.ndarray,
        fingertip_links: list[str],
        pad_offsets: list[np.ndarray],
    ) -> np.ndarray:
        poses = kin.fk_poses(q, ["palm"] + fingertip_links)
        R_p, t_p = poses[0][:3, :3], poses[0][:3, 3]
        tips = [
            R_p.T @ (T[:3, 3] + T[:3, :3] @ off - t_p)
            for T, off in zip(poses[1:], pad_offsets)
        ]
        return np.stack(tips, axis=0)

    def _palm_R_from_close_dir(self, close_dir: np.ndarray) -> np.ndarray:
        z_axis = np.array([0.0, 0.0, -1.0])
        x_axis = self._unit(close_dir)
        y_axis = self._unit(np.cross(z_axis, x_axis))
        R_world = np.column_stack([x_axis, y_axis, z_axis])
        return R_world @ self._local_axes.T

    def _choose_close_dir(
        self, P_world: np.ndarray, z_grasp: float, current_palm_pose: np.ndarray | None
    ) -> np.ndarray:
        mode = str(self.cfg.get("closing_direction_mode", "fixed")).lower()
        if mode == "fixed":
            d = np.asarray(
                self.cfg.get("fixed_closing_dir_world", [0.0, 1.0, 0.0]), dtype=np.float64
            ).copy()
            d[2] = 0.0
            return self._unit(d)

        # Horizontal slice 2D PCA (minor axis = narrowest cross-section)
        half = 0.5 * float(self.cfg.get("slice_thickness", 0.02))
        min_pts = int(self.cfg.get("min_slice_pts", 30))
        S = None
        for scale in (1.0, 2.0, 4.0):
            mask = np.abs(P_world[:, 2] - z_grasp) < half * scale
            if int(np.count_nonzero(mask)) >= min_pts:
                S = P_world[mask, :2]
                break
        if S is None or len(S) < min_pts:
            S = P_world[:, :2]

        mu = S.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((S - mu).T))
        lam_min, lam_max = float(w[0]), float(w[1])
        circ_thr = float(self.cfg.get("circularity_thr", 0.85))
        if lam_max <= 1e-12 or (lam_min / lam_max) > circ_thr:
            if current_palm_pose is not None:
                c_w = current_palm_pose[:3, :3] @ self.closing_local
                if np.linalg.norm(c_w[:2]) > 1e-6:
                    return self._unit(np.array([c_w[0], c_w[1], 0.0]))
            return np.array([0.0, 1.0, 0.0])

        axis2d = V[:, 0]
        cands = [
            np.array([axis2d[0], axis2d[1], 0.0]),
            np.array([-axis2d[0], -axis2d[1], 0.0]),
        ]
        if current_palm_pose is not None:
            R_cur = current_palm_pose[:3, :3]
            return min(
                cands,
                key=lambda d: np.arccos(
                    np.clip(0.5 * (np.trace(R_cur.T @ self._palm_R_from_close_dir(d)) - 1.0), -1.0, 1.0)
                ),
            )
        return cands[0]

    def compute(
        self, T_cad2world: np.ndarray, current_palm_pose: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(T_palm_align, T_palm_closer)`` in world frame."""
        P_world = (T_cad2world[:3, :3] @ self.obj_pts_cad.T).T + T_cad2world[:3, 3]
        z_top = float(P_world[:, 2].max())
        z_bot = float(P_world[:, 2].min())
        cen_xy = np.median(P_world[:, :2], axis=0)

        clr = float(self.cfg.get("palm_to_top_clearance", 0.02))
        min_h = float(self.cfg.get("min_palm_height_above_table", 0.05))
        z_palm = max(z_top + clr, self.table_surface_z + min_h)
        p_palm = np.array([cen_xy[0], cen_xy[1], z_palm], dtype=np.float64)

        depth_slice = float(self.cfg.get("grasp_depth_below_palm", 0.05))
        eps = float(self.cfg.get("slice_eps", 0.005))
        z_grasp = float(np.clip(z_palm - depth_slice, z_bot + eps, max(z_top - eps, z_bot + eps)))
        close_dir = self._choose_close_dir(P_world, z_grasp, current_palm_pose)
        R_palm = self._palm_R_from_close_dir(close_dir)

        T_palm = np.eye(4, dtype=np.float64)
        T_palm[:3, :3] = R_palm
        T_palm[:3, 3] = p_palm
        offset = np.asarray(self.cfg.get("palm_local_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        if np.any(offset):
            T_palm[:3, 3] += R_palm @ offset

        standoff = float(self.cfg.get("palm_align_standoff", 0.10))
        T_offset = np.eye(4, dtype=np.float64)
        T_offset[:3, 3] = -standoff * self.approach_local
        T_palm_align = T_palm @ T_offset

        T_palm_closer = T_palm.copy()
        depth_close = self.cfg.get("close_depth_below_object_top", None)
        if depth_close is not None:
            a_world = T_palm_closer[:3, :3] @ self.approach_local
            if abs(a_world[2]) > 1e-6:
                gc_z = (T_palm_closer[:3, :3] @ self._closed_grasp_center_in_palm + T_palm_closer[:3, 3])[2]
                T_palm_closer[:3, 3] += ((z_top - float(depth_close)) - gc_z) / a_world[2] * a_world

        tip_clr = self.cfg.get("min_fingertip_clearance_above_table", 0.01)
        if tip_clr is not None:
            tips_z = (T_palm_closer[:3, :3] @ self._open_tips_in_palm.T).T[:, 2] + T_palm_closer[2, 3]
            lift = (self.table_surface_z + float(tip_clr)) - float(tips_z.min())
            if lift > 0.0:
                T_palm_closer[2, 3] += lift

        return T_palm_align, T_palm_closer
