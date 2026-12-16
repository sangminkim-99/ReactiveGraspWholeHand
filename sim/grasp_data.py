"""Grasp candidate loader, table-feasibility filter, and fingertip targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from whole_hand_force.kinematics import PinocchioKinematics


class GraspCandidateLibrary:
    """Loads candidate grasp poses in object CAD frame and computes live world targets."""

    def __init__(
        self,
        grasp_dir: str | Path,
        hand_urdf: str,
        hand_link_names: list[str],
        fingertip_links: list[str],
        fingertip_pad_offsets: list[np.ndarray],
        table_surface_z: float = -0.030,
        feasibility_margin: float = 0.015,
    ):
        gdir = Path(grasp_dir)
        self.grasp_poses_cad = np.load(gdir / "grasp_poses.npy").astype(np.float64)
        self.se3_grasp_in_palm = np.load(gdir / "SE3_grasp_pose_in_palm_frame.npy").astype(
            np.float64
        )
        self._se3_palm_in_grasp = np.linalg.inv(self.se3_grasp_in_palm)
        self.n_grasps = int(self.grasp_poses_cad.shape[0])

        q_off_path = gdir / "pregrasp_offset_q_gripper.npy"
        if q_off_path.is_file():
            self.pregrasp_q_offsets = np.load(q_off_path).astype(np.float64)
        else:
            self.pregrasp_q_offsets = np.zeros((self.n_grasps, 20), dtype=np.float64)

        palm_off_path = gdir / "pregrasp_palm_offset_in_palm_frame.npy"
        if palm_off_path.is_file():
            self.pregrasp_palm_offsets = np.load(palm_off_path).astype(np.float64)
        else:
            self.pregrasp_palm_offsets = np.tile(
                np.array([-0.04, 0.0, 0.0]), (self.n_grasps, 1)
            )

        nc_path = gdir / "num_contacts.npy"
        if nc_path.is_file():
            self.num_contacts = np.load(nc_path).astype(np.int64)
        else:
            self.num_contacts = np.full(self.n_grasps, 5, dtype=np.int64)

        self.table_surface_z = float(table_surface_z)
        self.feasibility_margin = float(feasibility_margin)
        self.fingertip_links = list(fingertip_links)
        self.fingertip_pad_offsets = [
            np.asarray(o, dtype=np.float64) for o in fingertip_pad_offsets
        ]

        hand_kin = PinocchioKinematics(hand_urdf)
        self._link_offsets_in_grasp = np.zeros(
            (self.n_grasps, len(hand_link_names), 3), dtype=np.float64
        )
        self._ft_pos_in_palm_grasp = np.zeros((self.n_grasps, len(fingertip_links), 3))
        self._ft_rot_in_palm_grasp = np.zeros(
            (self.n_grasps, len(fingertip_links), 3, 3)
        )
        self._ft_pos_in_palm_pre = np.zeros((self.n_grasps, len(fingertip_links), 3))
        self._ft_rot_in_palm_pre = np.zeros((self.n_grasps, len(fingertip_links), 3, 3))

        q_lo = hand_kin.model.lowerPositionLimit
        q_hi = hand_kin.model.upperPositionLimit

        for i in range(self.n_grasps):
            q_g = np.clip(self.grasp_poses_cad[i, :20], q_lo, q_hi)
            q_p = np.clip(q_g + self.pregrasp_q_offsets[i], q_lo, q_hi)

            poses_g = hand_kin.fk_poses(q_g, ["palm"] + hand_link_names)
            T_palm_g = poses_g[0]
            T_palm_inv_g = np.linalg.inv(T_palm_g)
            for j, T_l in enumerate(poses_g[1:]):
                p_in_palm = (T_palm_inv_g @ T_l)[:3, 3]
                p_in_grasp = (
                    self._se3_palm_in_grasp[:3, :3] @ p_in_palm
                    + self._se3_palm_in_grasp[:3, 3]
                )
                self._link_offsets_in_grasp[i, j] = p_in_grasp

            ft_poses_g = hand_kin.fk_poses(q_g, ["palm"] + self.fingertip_links)
            T_pi = np.linalg.inv(ft_poses_g[0])
            for f_idx, T_ft in enumerate(ft_poses_g[1:]):
                T_rel = T_pi @ T_ft
                self._ft_pos_in_palm_grasp[i, f_idx] = (
                    T_rel[:3, 3] + T_rel[:3, :3] @ self.fingertip_pad_offsets[f_idx]
                )
                self._ft_rot_in_palm_grasp[i, f_idx] = T_rel[:3, :3]

            ft_poses_p = hand_kin.fk_poses(q_p, ["palm"] + self.fingertip_links)
            T_pi = np.linalg.inv(ft_poses_p[0])
            for f_idx, T_ft in enumerate(ft_poses_p[1:]):
                T_rel = T_pi @ T_ft
                self._ft_pos_in_palm_pre[i, f_idx] = (
                    T_rel[:3, 3] + T_rel[:3, :3] @ self.fingertip_pad_offsets[f_idx]
                )
                self._ft_rot_in_palm_pre[i, f_idx] = T_rel[:3, :3]

    def candidates_in_world(
        self, T_cad2world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        R_c2w = T_cad2world[:3, :3]
        t_c2w = T_cad2world[:3, 3]
        p_cad = self.grasp_poses_cad[:, 20:23]
        R_cad = self.grasp_poses_cad[:, 23:32].reshape(-1, 3, 3)

        p_world = (R_c2w @ p_cad.T).T + t_c2w
        R_world = np.einsum("ij,njk->nik", R_c2w, R_cad)
        return p_world, R_world

    def check_table_feasibility(
        self, p_world: np.ndarray, R_world: np.ndarray
    ) -> np.ndarray:
        """Boolean mask (N,) of candidates whose hand links stay above the table."""
        min_z = self.table_surface_z + self.feasibility_margin
        link_world = (
            np.einsum("nij,nlj->nli", R_world, self._link_offsets_in_grasp)
            + p_world[:, None, :]
        )
        return link_world[:, :, 2].min(axis=1) >= min_z

    def select_nearest(
        self,
        T_cad2world: np.ndarray,
        current_palm_pose: np.ndarray,
        min_contacts_prefer: int = 8,
    ) -> int:
        """Select the nearest table-feasible grasp candidate to the current hand pose."""
        p_world, R_world = self.candidates_in_world(T_cad2world)

        T_cur_grasp = current_palm_pose @ self.se3_grasp_in_palm
        p_cur = T_cur_grasp[:3, 3]
        R_cur = T_cur_grasp[:3, :3]

        p_err = np.linalg.norm(p_world - p_cur[None, :], axis=1)
        eye_minus = np.eye(3)[None, :, :] - np.einsum("nij,kj->nik", R_world, R_cur)
        R_err = 0.5 * np.sum(eye_minus * eye_minus, axis=(1, 2))
        cost = p_err + 10.0 * R_err

        feasible = self.check_table_feasibility(p_world, R_world)
        if np.any(feasible):
            cost = np.where(feasible, cost, np.inf)

        rich = (self.num_contacts >= min_contacts_prefer) & np.isfinite(cost)
        if np.any(rich):
            cost = np.where(rich, cost, cost + 1e3)
        else:
            cost = cost + np.where(self.num_contacts <= 3, 1e3, 0.0)

        return int(np.argmin(cost))

    def get_targets(
        self,
        idx: int,
        T_cad2world: np.ndarray,
        pregrasp: bool,
        clamp_to_table: bool = True,
    ) -> dict:
        """Compute world-frame palm and fingertip pad targets for grasp candidate ``idx``."""
        R_c2w = T_cad2world[:3, :3]
        t_c2w = T_cad2world[:3, 3]

        T_grasp_cad = np.eye(4, dtype=np.float64)
        T_grasp_cad[:3, 3] = self.grasp_poses_cad[idx, 20:23]
        T_grasp_cad[:3, :3] = self.grasp_poses_cad[idx, 23:32].reshape(3, 3)

        T_grasp_world = T_cad2world @ T_grasp_cad
        T_palm_grasp = T_grasp_world @ self._se3_palm_in_grasp

        T_retreat = np.eye(4, dtype=np.float64)
        T_retreat[:3, 3] = self.pregrasp_palm_offsets[idx]
        T_palm_pre = T_palm_grasp @ T_retreat

        T_palm_target = T_palm_pre if pregrasp else T_palm_grasp
        R_p = T_palm_target[:3, :3]
        t_p = T_palm_target[:3, 3]

        ft_pos_local = (
            self._ft_pos_in_palm_pre[idx]
            if pregrasp
            else self._ft_pos_in_palm_grasp[idx]
        )
        ft_rot_local = (
            self._ft_rot_in_palm_pre[idx]
            if pregrasp
            else self._ft_rot_in_palm_grasp[idx]
        )

        ft_x_world = (R_p @ ft_pos_local.T).T + t_p
        if clamp_to_table:
            z_floor = self.table_surface_z + self.feasibility_margin
            ft_x_world[:, 2] = np.maximum(ft_x_world[:, 2], z_floor)

        ft_R_world = np.einsum("ij,fjk->fik", R_p, ft_rot_local)

        q_grasp = self.grasp_poses_cad[idx, :20].copy()
        q_pre = q_grasp + self.pregrasp_q_offsets[idx]

        return {
            "grasp_idx": int(idx),
            "T_palm_grasp": T_palm_grasp,
            "T_palm_pregrasp": T_palm_pre,
            "T_palm_target": T_palm_target,
            "ft_x_target": ft_x_world,
            "ft_R_target": ft_R_world,
            "q_grasp": q_grasp,
            "q_pregrasp": q_pre,
        }
