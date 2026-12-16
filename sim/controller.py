"""27-DoF reactive grasping & real-time whole-hand force-regulation controller."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sparse
import trimesh
import yaml
from scipy.spatial import Delaunay, QhullError

from sim.grasp_data import GraspCandidateLibrary
from sim.palm_target import TopDownPalmTarget
from sim.sqp_path import compute_sqp_velocities
from whole_hand_force.force_allocator import (
    compute_contact_frame,
    generate_contact_forces,
)
from whole_hand_force.kinematics import (
    PinocchioKinematics,
    get_point_jacobian,
    goto_R_des_clamped_world,
    goto_x_des_clamped,
    so3_logvee,
)
from whole_hand_force.link_surface_sampler import load_link_surface_samples
from whole_hand_force.udf_contact import UDFGrid, detect_contacts


FINGER_NAMES = ["thumb", "index", "middle", "ring", "little"]
FINGERTIP_LINKS = [
    "finger_r_link_1_thumb4",
    "finger_r_link_2_index4",
    "finger_r_link_3_middle4",
    "finger_r_link_4_ring4",
    "finger_r_link_5_little4",
]
HAND_LINK_NAMES = [
    "finger_r_link_1_thumb1",
    "finger_r_link_1_thumb2",
    "finger_r_link_1_thumb3",
    "finger_r_link_1_thumb4",
    "finger_r_link_2_index1",
    "finger_r_link_2_index2",
    "finger_r_link_2_index3",
    "finger_r_link_2_index4",
    "finger_r_link_3_middle1",
    "finger_r_link_3_middle2",
    "finger_r_link_3_middle3",
    "finger_r_link_3_middle4",
    "finger_r_link_4_ring1",
    "finger_r_link_4_ring2",
    "finger_r_link_4_ring3",
    "finger_r_link_4_ring4",
    "finger_r_link_5_little1",
    "finger_r_link_5_little2",
    "finger_r_link_5_little3",
    "finger_r_link_5_little4",
    "palm",
]
FINGERTIP_LINK_INDICES = {3, 7, 11, 15, 19}
PALM_LINK_IDX = len(HAND_LINK_NAMES) - 1


def _weight_tanh(err: float, threshold: float, temperature: float) -> float:
    return float(0.5 * (1.0 + np.tanh((err - threshold) / temperature)))


def _load_collision_spheres(yaml_path: str | None) -> list[dict]:
    if not yaml_path or not Path(yaml_path).is_file():
        return []
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f) or {}
    spheres = []
    for group in ("fingers", "palm"):
        for entry in data.get(group, []):
            spheres.append(
                {
                    "name": entry["name"],
                    "link": entry["link"],
                    "radius": float(entry["radius"]),
                    "offset": np.asarray(entry["offset"], dtype=np.float64),
                }
            )
    return spheres


class ReactiveArmHandController:
    """27-DoF grasp-pose-guided reactive reaching + real-time whole-hand force regulation."""

    def __init__(
        self,
        cfg: dict,
        object_mesh: trimesh.Trimesh,
        object_mass: float,
        grasp_dir: str | Path | None = None,
        fingertip_only: bool = False,
        enable_achievable_force: bool | None = None,
        device: str = "cuda:0",
    ):
        self.cfg = cfg
        self.rcfg = cfg["reaching"]
        self.fcfg = cfg["force_regulation"]
        self.gcfg = cfg["gains"]
        self.sim_cfg = cfg["sim"]

        rob = cfg["robot"]
        self.n_arm = int(rob["num_arm_joints"])
        self.n_hand = int(rob["num_hand_joints"])
        self.n_joints = self.n_arm + self.n_hand
        self.ctrl_dt = 1.0 / float(self.sim_cfg["ctrl_freq"])
        self.plan_dt = 1.0 / float(self.sim_cfg["plan_freq"])
        self.table_surface_z = float(self.sim_cfg["table_surface_z"])

        self.q_nominal = np.asarray(rob["default_q"], dtype=np.float64)
        self.q_nominal_gripper = self.q_nominal[self.n_arm :].copy()
        self.q_close_ref = np.asarray(rob["close_reference_q_gripper"], dtype=np.float64)

        self.default_kp = np.asarray(self.gcfg["default_kp"], dtype=np.float64)
        self.default_kd = np.asarray(self.gcfg["default_kd"], dtype=np.float64)
        self.qd_alpha = float(self.gcfg.get("qd_alpha", 0.5))
        self.grasp_hand_kd = float(self.gcfg.get("grasp_hand_kd", 0.03))
        self.closing_arm_hold = bool(self.gcfg.get("closing_arm_hold", True))

        self.fingertip_pad_offsets = [
            np.asarray(rob["fingertip_pad_offsets"][name], dtype=np.float64)
            for name in FINGER_NAMES
        ]

        self.kin = PinocchioKinematics(rob["urdf"])
        margin = float(self.rcfg.get("joint_limit_margin", 0.05))
        self.q_lower = self.kin.model.lowerPositionLimit + margin
        self.q_upper = self.kin.model.upperPositionLimit - margin
        self.qd_limit = np.full(
            self.n_joints, float(self.rcfg.get("joint_velocity_limit", 2.0))
        )
        self.plan_horizon = float(self.rcfg.get("plan_horizon", 0.3))
        self._J_q_gripper = np.hstack(
            [np.zeros((self.n_hand, self.n_arm)), np.eye(self.n_hand)]
        )

        self.collision_spheres = _load_collision_spheres(rob.get("collision_spheres"))

        self.grasp_lib: GraspCandidateLibrary | None = None
        if grasp_dir is not None and (Path(grasp_dir) / "grasp_poses.npy").is_file():
            self.grasp_lib = GraspCandidateLibrary(
                grasp_dir=grasp_dir,
                hand_urdf=rob["hand_urdf"],
                hand_link_names=HAND_LINK_NAMES,
                fingertip_links=FINGERTIP_LINKS,
                fingertip_pad_offsets=self.fingertip_pad_offsets,
                table_surface_z=self.table_surface_z,
                feasibility_margin=float(
                    self.rcfg.get("grasp_feasibility_height_margin", 0.015)
                ),
            )
            print(
                f"[Controller] Grasp-pose-guided reactive reaching ENABLED "
                f"({self.grasp_lib.n_grasps} Dexonomy candidates loaded)"
            )
        else:
            print(
                "[Controller] No grasp_predictions/ found — falling back to top-down palm approach"
            )

        self.palm_target = TopDownPalmTarget(
            object_mesh=object_mesh,
            kin=self.kin,
            fingertip_links=FINGERTIP_LINKS,
            fingertip_pad_offsets=self.fingertip_pad_offsets,
            q_open=self.q_nominal,
            q_close_ref_gripper=self.q_close_ref,
            cfg=self.rcfg,
            table_surface_z=self.table_surface_z,
        )

        self.udf_grid = UDFGrid(
            object_mesh,
            resolution=int(self.fcfg.get("udf_resolution", 128)),
            padding=float(self.fcfg.get("udf_padding", 0.06)),
            device=device,
        )
        self.object_mass = float(object_mass)
        try:
            com = np.asarray(object_mesh.center_mass, dtype=np.float64)
            if com.shape != (3,) or not np.all(np.isfinite(com)):
                com = object_mesh.bounding_box.centroid.copy()
        except Exception:
            com = object_mesh.bounding_box.centroid.copy()
        self.object_com_cad = com

        hull_pts, _ = trimesh.sample.sample_surface(object_mesh, 500, seed=0)
        self._obj_hull_pts_cad = np.asarray(hull_pts, dtype=np.float64)

        finger_links = [l for l in HAND_LINK_NAMES if l != "palm"]
        finger_samples = load_link_surface_samples(
            rob["hand_urdf"],
            rob["hand_mesh_dir"],
            finger_links,
            n_samples=int(self.fcfg.get("n_samples_per_link", 200)),
            seed=0,
        )
        palm_samples = load_link_surface_samples(
            rob["hand_urdf"],
            rob["hand_mesh_dir"],
            ["palm"],
            n_samples=int(self.fcfg.get("n_samples_palm", 500)),
            seed=1,
        )
        self.hand_samples_per_link = finger_samples + palm_samples

        self.fingertip_only = bool(fingertip_only)
        self.allowed_link_indices = FINGERTIP_LINK_INDICES if self.fingertip_only else None
        self.enable_achievable_force = (
            bool(self.fcfg.get("enable_achievable_force", True))
            if enable_achievable_force is None
            else bool(enable_achievable_force)
        )
        self.torque_limit = np.full(
            self.n_hand, float(self.fcfg.get("torque_limit", 1.0)), dtype=np.float64
        )

        self.reset()

    @property
    def use_grasp_poses(self) -> bool:
        return self.grasp_lib is not None

    def reset(self):
        """Reset FSM and internal filter/memory states."""
        self.state = "reaching" if self.use_grasp_poses else "palm_align"
        self._last_plan_time = -1e9
        self._palm_align_entered_t = 0.0
        self._closing_entered_t = 0.0
        self._last_restart_t = -1e9
        self._closing_arm_q_hold: np.ndarray | None = None
        self._lift_target_pose: np.ndarray | None = None
        self._selected_grasp_idx: int | None = None
        self._selected_q_grasp: np.ndarray | None = None
        self._grasp_trigger_since: float | None = None

        self._qd_des_plan = np.zeros(self.n_joints, dtype=np.float64)
        self._qd_des_filt = np.zeros(self.n_joints, dtype=np.float64)
        self._tau_ff_plan = np.zeros(self.n_joints, dtype=np.float64)
        self._prev_tau_qp = np.zeros(self.n_hand, dtype=np.float64)
        self._force_ramp_start_t: float | None = None
        self._per_finger_contacts = np.zeros(len(FINGER_NAMES), dtype=int)
        self._cached_contacts: dict | None = None

        self.last_contacts_world = np.zeros((0, 3), dtype=np.float64)
        self.last_forces_world = np.zeros((0, 3), dtype=np.float64)
        self.last_net_force_world = np.zeros(3, dtype=np.float64)
        self.last_n_contacts = 0
        self.last_solve_ms = 0.0
        self.restart_count = 0

    def compute_control(
        self, t: float, q: np.ndarray, qd: np.ndarray, T_cad2world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(q_des, qd_des, tau_ff, kp, kd)`` for the 27-DoF robot."""
        if t - self._last_plan_time >= self.plan_dt - 1e-9:
            self._plan(t, q, qd, T_cad2world)
            self._last_plan_time = t

        tau_ff = self.kin.gravity_torque(q) + self.kin.coriolis_torque(q, qd)

        qd_des = (
            self._qd_des_filt * (1.0 - self.qd_alpha)
            + self._qd_des_plan * self.qd_alpha
        )
        self._qd_des_filt = qd_des

        kp = self.default_kp.copy()
        kd = self.default_kd.copy()
        q_des = q + qd_des * self.ctrl_dt

        if self.state in ("closing_gripper", "stable_grasp"):
            self._apply_closing_hand_gains(t, q, kp, kd, q_des)

        if self.state == "closing_gripper" and self.closing_arm_hold:
            if self._closing_arm_q_hold is None:
                self._closing_arm_q_hold = q[: self.n_arm].copy()
            q_des[: self.n_arm] = self._closing_arm_q_hold

        tau_ff = tau_ff + self._tau_ff_plan
        return q_des, qd_des, tau_ff, kp, kd

    def _apply_closing_hand_gains(
        self, t: float, q: np.ndarray, kp: np.ndarray, kd: np.ndarray, q_des: np.ndarray
    ):
        """Force-driven fingers get kp=0; non-contacting fingers keep velocity-approach PD."""
        if not bool(self.fcfg.get("enable_finger_velocity_approach", True)):
            kp[self.n_arm :] = 0.0
            kd[self.n_arm :] = self.grasp_hand_kd
            q_des[self.n_arm :] = q[self.n_arm :]
            return
        jpf = self.n_hand // len(FINGER_NAMES)
        for f in np.flatnonzero(self._per_finger_contacts > 0):
            s = self.n_arm + f * jpf
            kp[s : s + jpf] = 0.0
            kd[s : s + jpf] = self.grasp_hand_kd
            q_des[s : s + jpf] = q[s : s + jpf]

    def _current_fingertip_state(self):
        ft_x = []
        ft_R = []
        ft_J_x = []
        ft_J_R = []
        for link, off in zip(FINGERTIP_LINKS, self.fingertip_pad_offsets):
            T = self.kin.link_pose(link)
            J = self.kin.link_jacobian(link)  # [J_R; J_p]
            ft_x.append(T[:3, 3] + T[:3, :3] @ off)
            ft_R.append(T[:3, :3])
            ft_J_x.append(get_point_jacobian(T[:3, :3], J[3:, :], J[:3, :], off))
            ft_J_R.append(J[:3, :])
        return np.stack(ft_x), np.stack(ft_R), ft_J_x, ft_J_R

    @staticmethod
    def _aggregate_ft_errors(
        ft_x: np.ndarray,
        ft_R: np.ndarray,
        ft_x_target: np.ndarray,
        ft_R_target: np.ndarray,
    ) -> tuple[float, float, float]:
        """Compute midpoint error and thumb + 2-best-others aggregate pos/ori errors."""
        mid_err = float(np.linalg.norm(ft_x.mean(axis=0) - ft_x_target.mean(axis=0)))
        pos_errs = np.linalg.norm(ft_x - ft_x_target, axis=1)
        ori_errs = np.array(
            [
                0.5 * float(np.linalg.norm(so3_logvee(R @ R_t.T)))
                for R, R_t in zip(ft_R, ft_R_target)
            ]
        )
        agg_pos = float(np.mean([pos_errs[0], *np.sort(pos_errs[1:])[:2]]))
        agg_ori = float(np.mean([ori_errs[0], *np.sort(ori_errs[1:])[:2]]))
        return mid_err, agg_pos, agg_ori

    def _plan(self, t: float, q: np.ndarray, qd: np.ndarray, T_cad2world: np.ndarray):
        self.kin.update(q)
        palm_pose = self.kin.link_pose("palm")
        J_palm = self.kin.link_jacobian("palm")  # [J_R; J_p]

        if self.use_grasp_poses:
            self._plan_grasp_guided(t, q, qd, palm_pose, J_palm, T_cad2world)
        else:
            self._plan_topdown_fallback(t, q, qd, palm_pose, J_palm, T_cad2world)

    def _plan_grasp_guided(
        self,
        t: float,
        q: np.ndarray,
        qd: np.ndarray,
        palm_pose: np.ndarray,
        J_palm: np.ndarray,
        T_cad2world: np.ndarray,
    ):
        assert self.grasp_lib is not None
        if self.state == "reaching" or self._selected_grasp_idx is None:
            self._selected_grasp_idx = self.grasp_lib.select_nearest(
                T_cad2world, palm_pose
            )

        targets = self.grasp_lib.get_targets(
            self._selected_grasp_idx,
            T_cad2world,
            pregrasp=(self.state == "reaching"),
        )
        self._selected_q_grasp = targets["q_grasp"]

        ft_x, ft_R, ft_J_x, ft_J_R = self._current_fingertip_state()
        mid_err, agg_pos_err, agg_ori_err = self._aggregate_ft_errors(
            ft_x, ft_R, targets["ft_x_target"], targets["ft_R_target"]
        )

        if self.state in ("pregrasp_to_grasp", "closing_gripper", "stable_grasp"):
            self._update_contacts(T_cad2world)
        else:
            self._clear_contacts()

        self._step_fsm_grasp_guided(
            t, q, palm_pose, agg_pos_err, agg_ori_err, T_cad2world
        )

        if self.state == "pregrasp_to_grasp":
            targets = self.grasp_lib.get_targets(
                self._selected_grasp_idx, T_cad2world, pregrasp=False
            )

        if self.state == "reaching":
            self._qd_des_plan, self._tau_ff_plan = self._plan_hierarchical_reaching(
                q, qd, palm_pose, J_palm, ft_x, ft_R, ft_J_x, ft_J_R, targets, mid_err, T_cad2world
            )
        elif self.state == "pregrasp_to_grasp":
            self._qd_des_plan, self._tau_ff_plan = self._plan_pregrasp_to_grasp(
                q, qd, palm_pose, J_palm, ft_x, ft_J_x, targets
            )
        elif self.state == "closing_gripper":
            self._qd_des_plan, self._tau_ff_plan = self._plan_closing(
                t, q, T_cad2world
            )
        elif self.state == "stable_grasp":
            self._qd_des_plan, self._tau_ff_plan = self._plan_stable_grasp(
                t, q, qd, palm_pose, J_palm, T_cad2world
            )

    def _contact_grasp_trigger(self, t: float) -> bool:
        if not bool(self.rcfg.get("use_contact_grasp_trigger", True)):
            self._grasp_trigger_since = None
            return False
        thumb_min = int(self.rcfg.get("grasp_trigger_thumb_min_contacts", 1))
        other_min = int(self.rcfg.get("grasp_trigger_other_min_contacts", 1))
        min_others = int(self.rcfg.get("grasp_trigger_min_other_fingers", 2))
        hold_time = float(self.rcfg.get("grasp_trigger_hold_time", 0.15))

        counts = self._per_finger_contacts
        satisfied = (counts[0] >= thumb_min) and (
            int(np.sum(counts[1:] >= other_min)) >= min_others
        )
        if not satisfied:
            self._grasp_trigger_since = None
            return False
        if self._grasp_trigger_since is None:
            self._grasp_trigger_since = t
        return (t - self._grasp_trigger_since) >= hold_time

    def _step_fsm_grasp_guided(
        self,
        t: float,
        q: np.ndarray,
        palm_pose: np.ndarray,
        agg_pos_err: float,
        agg_ori_err: float,
        T_cad2world: np.ndarray,
    ):
        if self.state == "reaching":
            if (
                agg_pos_err < float(self.rcfg.get("error_threshold_reaching_ft_position", 0.025))
                and agg_ori_err < float(self.rcfg.get("error_threshold_reaching_ft_orientation", 1.0))
            ):
                self.state = "pregrasp_to_grasp"
                self._grasp_trigger_since = None
                print(
                    f"[FSM t={t:5.2f}s] reaching -> pregrasp_to_grasp "
                    f"(grasp #{self._selected_grasp_idx}, ft_err={agg_pos_err*1e3:.1f}mm)"
                )

        elif self.state == "pregrasp_to_grasp":
            if (
                agg_pos_err > float(self.rcfg.get("error_threshold_back_to_reaching_ft_position", 0.12))
                or agg_ori_err > float(self.rcfg.get("error_threshold_back_to_reaching_ft_orientation", 1.5))
            ):
                self.state = "reaching"
                self._selected_grasp_idx = None
                self._grasp_trigger_since = None
                self.restart_count += 1
                print(f"[FSM t={t:5.2f}s] pregrasp_to_grasp -> reaching (object moved)")
                return

            pose_ready = (
                agg_pos_err < float(self.rcfg.get("error_threshold_pregrasp_to_grasp_ft_position", 0.02))
                and agg_ori_err < float(self.rcfg.get("error_threshold_pregrasp_to_grasp_ft_orientation", 1.0))
            )
            contact_ready = self._contact_grasp_trigger(t)
            if pose_ready or contact_ready:
                self.state = "closing_gripper"
                self._on_enter_closing(t, q)
                why = (
                    f"contact trigger {self._per_finger_contacts.tolist()}"
                    if contact_ready
                    else f"ft_err={agg_pos_err*1e3:.1f}mm"
                )
                print(f"[FSM t={t:5.2f}s] pregrasp_to_grasp -> closing_gripper ({why})")

        elif self.state in ("closing_gripper", "stable_grasp"):
            cooldown = float(self.rcfg.get("restart_cooldown_time", 2.0))
            if t - self._last_restart_t >= cooldown:
                lost_hull = (
                    self.state == "stable_grasp"
                    and self.last_n_contacts == 0
                    and self._object_inside_hand_hull(T_cad2world) is False
                )
                far_and_lost = (
                    agg_pos_err > float(self.rcfg.get("error_threshold_back_to_reaching_ft_position", 0.12))
                    and self.last_n_contacts == 0
                    and self._object_inside_hand_hull(T_cad2world) is False
                )
                if lost_hull or far_and_lost:
                    prev = self.state
                    self.state = "reaching"
                    self._selected_grasp_idx = None
                    self._last_restart_t = t
                    self.restart_count += 1
                    self._clear_contacts()
                    print(f"[FSM t={t:5.2f}s] {prev} -> reaching (object lost; regrasping)")
                    return

            if self.state == "closing_gripper":
                close_dur = float(self.rcfg.get("transition_time_closing_to_stable", 2.0))
                if t - self._closing_entered_t >= close_dur:
                    self.state = "stable_grasp"
                    self._lift_target_pose = palm_pose.copy()
                    self._lift_target_pose[2, 3] += float(self.rcfg.get("lift_height", 0.12))
                    print(
                        f"[FSM t={t:5.2f}s] closing_gripper -> stable_grasp "
                        f"(lifting +{self.rcfg.get('lift_height', 0.12)*100:.0f}cm)"
                    )

    def _object_sphere_avoidance_constraints(self, T_cad2world: np.ndarray):
        if not bool(self.rcfg.get("enable_object_collision_qp", True)) or not self.collision_spheres:
            return None, None, None

        margin = float(self.rcfg.get("collision_margin_to_object_qp", 0.01))
        R_c2w = T_cad2world[:3, :3]
        t_c2w = T_cad2world[:3, 3]
        R_w2c = R_c2w.T

        pts_w = []
        J_pts = []
        radii = []
        for s in self.collision_spheres:
            T_l = self.kin.link_pose(s["link"])
            J_l = self.kin.link_jacobian(s["link"])
            pts_w.append(T_l[:3, 3] + T_l[:3, :3] @ s["offset"])
            J_pts.append(get_point_jacobian(T_l[:3, :3], J_l[3:, :], J_l[:3, :], s["offset"]))
            radii.append(s["radius"])

        pts_w_arr = np.stack(pts_w, axis=0)
        pts_cad = (R_w2c @ (pts_w_arr - t_c2w).T).T
        raw_dists, normals_cad = self.udf_grid.query(pts_cad)
        normals_w = (R_c2w @ normals_cad.T).T
        dists = raw_dists - np.asarray(radii, dtype=np.float64)

        rows_A = []
        rows_lb = []
        rows_ub = []
        for d, gd, J_p in zip(dists, normals_w, J_pts):
            if d < 0.08:
                rows_A.append(gd.reshape(1, 3) @ J_p)
                rows_lb.append(np.array([(-d + margin) / self.plan_horizon], dtype=np.float64))
                rows_ub.append(np.array([np.inf], dtype=np.float64))

        if not rows_A:
            return None, None, None
        return np.vstack(rows_A), np.hstack(rows_lb), np.hstack(rows_ub)

    def _plan_hierarchical_reaching(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        palm_pose: np.ndarray,
        J_palm: np.ndarray,
        ft_x: np.ndarray,
        ft_R: np.ndarray,
        ft_J_x: list[np.ndarray],
        ft_J_R: list[np.ndarray],
        targets: dict,
        mid_err: float,
        T_cad2world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        ft_v_max = float(self.rcfg.get("fingertip_linear_velocity_max", 0.50))
        ft_v_eps = float(self.rcfg.get("fingertip_linear_velocity_eps", 0.10))
        ft_w_max = float(self.rcfg.get("fingertip_angular_velocity_max", 0.50))
        ft_w_eps = float(self.rcfg.get("fingertip_angular_velocity_eps", 0.10))
        palm_v_max = float(self.rcfg.get("palm_linear_velocity_max", 0.35))
        palm_v_eps = float(self.rcfg.get("palm_linear_velocity_eps", 0.10))

        T_palm_tgt = targets["T_palm_target"]

        if bool(self.rcfg.get("enable_sqp_path_planning", True)):
            x_init = np.vstack([ft_x, palm_pose[:3, 3][None, :]])  # (6, 3)
            x_goal = np.vstack([targets["ft_x_target"], T_palm_tgt[:3, 3][None, :]])
            v_max_arr = np.array([ft_v_max] * len(FINGER_NAMES) + [palm_v_max], dtype=np.float64)
            v_eps_arr = np.array([ft_v_eps] * len(FINGER_NAMES) + [palm_v_eps], dtype=np.float64)
            ft_margin = float(self.rcfg.get("collision_margin_to_object_sqp", 0.01))
            palm_margin = float(self.rcfg.get("palm_margin_to_object_sqp", 0.035))
            margins = np.array([ft_margin] * len(FINGER_NAMES) + [palm_margin], dtype=np.float64)
            xd_all, _ = compute_sqp_velocities(
                x_init=x_init,
                x_goal=x_goal,
                udf_grid=self.udf_grid,
                T_cad2world=T_cad2world,
                v_max=v_max_arr,
                v_eps=v_eps_arr,
                dt=self.ctrl_dt,
                margins=margins,
                num_samples=int(self.rcfg.get("sqp_num_samples", 48)),
                traj_length=int(self.rcfg.get("sqp_traj_length", 20)),
                via_length=float(self.rcfg.get("sqp_via_length", 0.08)),
                num_sqp_iters=int(self.rcfg.get("sqp_num_iterations", 3)),
                table_z=self.table_surface_z,
                table_margin=float(self.rcfg.get("sqp_table_margin", 0.015)),
            )
            ft_xd_des = [xd_all[i] for i in range(len(FINGER_NAMES))]
            palm_v_des = xd_all[len(FINGER_NAMES)]
        else:
            ft_xd_des = [
                goto_x_des_clamped(ft_x[i], targets["ft_x_target"][i], ft_v_max, ft_v_eps, self.ctrl_dt)
                for i in range(len(FINGER_NAMES))
            ]
            palm_v_des = goto_x_des_clamped(
                palm_pose[:3, 3],
                T_palm_tgt[:3, 3],
                palm_v_max,
                palm_v_eps,
                self.ctrl_dt,
            )

        ft_wd_des = [
            goto_R_des_clamped_world(ft_R[i], targets["ft_R_target"][i], ft_w_max, ft_w_eps, self.ctrl_dt)
            for i in range(len(FINGER_NAMES))
        ]
        palm_w_des = goto_R_des_clamped_world(
            palm_pose[:3, :3],
            T_palm_tgt[:3, :3],
            float(self.rcfg.get("palm_angular_velocity_max", 1.20)),
            float(self.rcfg.get("palm_angular_velocity_eps", 0.10)),
            self.ctrl_dt,
        )
        qd_grip = goto_x_des_clamped(
            q[self.n_arm :],
            self.q_nominal_gripper,
            float(self.rcfg.get("gripper_linear_velocity_max", 0.80)),
            float(self.rcfg.get("gripper_linear_velocity_eps", 0.10)),
            self.ctrl_dt,
        )

        w_far = _weight_tanh(mid_err, 0.10, 0.01)
        w_near = (1.0 - w_far) * 0.5 + 0.5
        w_ft_x = 1.0 * w_near
        w_ft_R = (
            1.0 * w_near
            if bool(self.rcfg.get("enable_fingertip_orientation_cost", True))
            else 0.0
        )

        tasks = [(w_ft_x, ft_J_x[i], ft_xd_des[i]) for i in range(len(FINGER_NAMES))]
        if w_ft_R > 0.0:
            tasks += [(w_ft_R, ft_J_R[i], ft_wd_des[i]) for i in range(len(FINGER_NAMES))]
        tasks += [
            (1.0 * w_far, self._J_q_gripper, qd_grip),
            (1.0, J_palm[:3, :], palm_w_des),
            (1.0, J_palm[3:, :], palm_v_des),
        ]

        extra_cons = self._object_sphere_avoidance_constraints(T_cad2world)
        qd_des = self._solve_ik_qp(
            q, qd, tasks, use_table_constraints=True, extra_constraints=extra_cons
        )
        self._add_arm_null_space_drift(q, J_palm, qd_des)
        return qd_des, np.zeros(self.n_joints, dtype=np.float64)

    def _plan_pregrasp_to_grasp(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        palm_pose: np.ndarray,
        J_palm: np.ndarray,
        ft_x: np.ndarray,
        ft_J_x: list[np.ndarray],
        targets: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        ft_v_max = float(self.rcfg.get("fingertip_linear_velocity_max", 0.50))
        ft_v_eps = float(self.rcfg.get("fingertip_linear_velocity_eps", 0.10))
        ft_xd_des = [
            goto_x_des_clamped(ft_x[i], targets["ft_x_target"][i], ft_v_max, ft_v_eps, self.ctrl_dt)
            for i in range(len(FINGER_NAMES))
        ]

        T_palm_tgt = targets["T_palm_target"]
        palm_v_des = goto_x_des_clamped(
            palm_pose[:3, 3],
            T_palm_tgt[:3, 3],
            float(self.rcfg.get("palm_linear_velocity_max", 0.35)),
            float(self.rcfg.get("palm_linear_velocity_eps", 0.10)),
            self.ctrl_dt,
        )
        palm_w_des = goto_R_des_clamped_world(
            palm_pose[:3, :3],
            T_palm_tgt[:3, :3],
            float(self.rcfg.get("palm_angular_velocity_max", 1.20)),
            float(self.rcfg.get("palm_angular_velocity_eps", 0.10)),
            self.ctrl_dt,
        )

        tasks = [(1.0, ft_J_x[i], ft_xd_des[i]) for i in range(len(FINGER_NAMES))]
        tasks += [
            (0.2, J_palm[:3, :], palm_w_des),
            (0.2, J_palm[3:, :], palm_v_des),
        ]
        qd_des = self._solve_ik_qp(q, qd, tasks, use_table_constraints=True)
        self._add_arm_null_space_drift(q, J_palm, qd_des)
        return qd_des, np.zeros(self.n_joints, dtype=np.float64)

    def _add_arm_null_space_drift(
        self, q: np.ndarray, J_palm: np.ndarray, qd_des: np.ndarray
    ):
        J_arm = J_palm[:, : self.n_arm]
        proj = np.eye(self.n_arm) - J_arm.T @ np.linalg.inv(
            J_arm @ J_arm.T + 1e-6 * np.eye(6)
        ) @ J_arm
        qd_des[: self.n_arm] += proj @ goto_x_des_clamped(
            q[: self.n_arm],
            self.q_nominal[: self.n_arm],
            float(self.rcfg.get("null_space_arm_velocity_max", 0.10)),
            float(self.rcfg.get("null_space_arm_velocity_eps", 0.01)),
            self.ctrl_dt,
        )

    def _plan_topdown_fallback(
        self,
        t: float,
        q: np.ndarray,
        qd: np.ndarray,
        palm_pose: np.ndarray,
        J_palm: np.ndarray,
        T_cad2world: np.ndarray,
    ):
        T_align, T_closer = self.palm_target.compute(T_cad2world, palm_pose)
        if self.state in ("closing_gripper", "stable_grasp"):
            self._update_contacts(T_cad2world)
        else:
            self._clear_contacts()

        # Simple top-down FSM
        if self.state == "palm_align":
            e_p = float(np.linalg.norm(palm_pose[:3, 3] - T_align[:3, 3]))
            e_R = float(np.linalg.norm(so3_logvee(palm_pose[:3, :3] @ T_align[:3, :3].T)))
            dwell = 1.5 if self.restart_count > 0 else 0.0
            if (t - self._palm_align_entered_t) >= dwell and e_p < 0.02 and e_R < 0.15:
                self.state = "palm_closer"
                print(f"[FSM t={t:5.2f}s] palm_align -> palm_closer")
        elif self.state == "palm_closer":
            e_p = float(np.linalg.norm(palm_pose[:3, 3] - T_closer[:3, 3]))
            e_R = float(np.linalg.norm(so3_logvee(palm_pose[:3, :3] @ T_closer[:3, :3].T)))
            if e_p < 0.015 and e_R < 0.15:
                self.state = "closing_gripper"
                self._on_enter_closing(t, q)
                print(f"[FSM t={t:5.2f}s] palm_closer -> closing_gripper")
        elif self.state in ("closing_gripper", "stable_grasp"):
            if (
                self.state == "stable_grasp"
                and (t - self._last_restart_t) >= 2.0
                and self.last_n_contacts == 0
                and self._object_inside_hand_hull(T_cad2world) is False
            ):
                self.state = "palm_align"
                self._palm_align_entered_t = t
                self._last_restart_t = t
                self.restart_count += 1
                self._clear_contacts()
                print(f"[FSM t={t:5.2f}s] stable_grasp -> palm_align (regrasping)")
            elif self.state == "closing_gripper" and (
                t - self._closing_entered_t >= float(self.rcfg.get("transition_time_closing_to_stable", 2.0))
            ):
                self.state = "stable_grasp"
                self._lift_target_pose = palm_pose.copy()
                self._lift_target_pose[2, 3] += float(self.rcfg.get("lift_height", 0.12))
                print(f"[FSM t={t:5.2f}s] closing_gripper -> stable_grasp (lifting)")

        if self.state in ("palm_align", "palm_closer"):
            tgt = T_align if self.state == "palm_align" else T_closer
            palm_v = goto_x_des_clamped(palm_pose[:3, 3], tgt[:3, 3], 0.30, 0.10, self.ctrl_dt)
            palm_w = goto_R_des_clamped_world(palm_pose[:3, :3], tgt[:3, :3], 1.0, 0.10, self.ctrl_dt)
            qd_g = goto_x_des_clamped(q[self.n_arm :], self.q_nominal_gripper, 2.0, 0.10, self.ctrl_dt)
            tasks = [(1.0, J_palm[3:, :], palm_v), (1.0, J_palm[:3, :], palm_w), (1.0, self._J_q_gripper, qd_g)]
            qd_des = self._solve_ik_qp(q, qd, tasks, use_table_constraints=True)
            self._add_arm_null_space_drift(q, J_palm, qd_des)
            self._qd_des_plan, self._tau_ff_plan = qd_des, np.zeros(self.n_joints)
        elif self.state == "closing_gripper":
            self._qd_des_plan, self._tau_ff_plan = self._plan_closing(t, q, T_cad2world)
        else:
            self._qd_des_plan, self._tau_ff_plan = self._plan_stable_grasp(
                t, q, qd, palm_pose, J_palm, T_cad2world
            )

    def _on_enter_closing(self, t: float, q: np.ndarray):
        self._closing_entered_t = t
        self._closing_arm_q_hold = q[: self.n_arm].copy()

    def _object_inside_hand_hull(self, T_cad2world: np.ndarray) -> bool | None:
        hand_pts = [self.kin.link_pose(name)[:3, 3] for name in HAND_LINK_NAMES]
        for link, off in zip(FINGERTIP_LINKS, self.fingertip_pad_offsets):
            T_tip = self.kin.link_pose(link)
            hand_pts.append(T_tip[:3, 3] + T_tip[:3, :3] @ off)
        hand_pts = np.asarray(hand_pts, dtype=np.float64)
        try:
            delaunay = Delaunay(hand_pts)
        except (QhullError, ValueError):
            return None
        pts_w = (T_cad2world[:3, :3] @ self._obj_hull_pts_cad.T).T + T_cad2world[:3, 3]
        return bool(np.any(delaunay.find_simplex(pts_w) >= 0))

    def _table_avoidance_constraints(self):
        rows_A, rows_lb, rows_ub = [], [], []
        check_items = [("palm", np.zeros(3), 0.02)] + [
            (link, off, 0.01) for link, off in zip(FINGERTIP_LINKS, self.fingertip_pad_offsets)
        ]
        for link, off, margin in check_items:
            T = self.kin.link_pose(link)
            p_w = T[:3, 3] + T[:3, :3] @ off
            dist = p_w[2] - (self.table_surface_z + margin)
            if dist < 0.06:
                J_link = self.kin.link_jacobian(link)
                J_pt = get_point_jacobian(T[:3, :3], J_link[3:, :], J_link[:3, :], off)
                rows_A.append(J_pt[2:3, :])
                rows_lb.append(np.array([-dist / self.plan_horizon], dtype=np.float64))
                rows_ub.append(np.array([np.inf], dtype=np.float64))
        if not rows_A:
            return None, None, None
        return np.vstack(rows_A), np.hstack(rows_lb), np.hstack(rows_ub)

    def _solve_ik_qp(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        tasks: list[tuple[float, np.ndarray, np.ndarray]],
        use_table_constraints: bool = True,
        extra_constraints: tuple | None = None,
    ) -> np.ndarray:
        l_box = np.maximum(-self.qd_limit, (self.q_lower - q) / self.plan_horizon)
        u_box = np.minimum(self.qd_limit, (self.q_upper - q) / self.plan_horizon)
        l_box = np.minimum(l_box, u_box)

        A_blocks = [np.eye(self.n_joints)]
        l_blocks = [l_box]
        u_blocks = [u_box]

        if use_table_constraints:
            A_tbl, l_tbl, u_tbl = self._table_avoidance_constraints()
            if A_tbl is not None:
                A_blocks.append(A_tbl)
                l_blocks.append(l_tbl)
                u_blocks.append(u_tbl)

        if extra_constraints is not None and extra_constraints[0] is not None:
            A_blocks.append(extra_constraints[0])
            l_blocks.append(extra_constraints[1])
            u_blocks.append(extra_constraints[2])

        A = sparse.csc_matrix(np.vstack(A_blocks))
        l = np.hstack(l_blocks)
        u = np.hstack(u_blocks)

        P_np = 1e-3 * np.eye(self.n_joints)
        g_np = np.zeros(self.n_joints)
        for w, J, xd_des in tasks:
            P_np += w * (J.T @ J)
            g_np += -w * (xd_des @ J)

        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(P_np), q=g_np, A=A, l=l, u=u, verbose=False)
        solver.warm_start(x=qd.copy(), y=np.zeros(A.shape[0]))
        res = solver.solve()
        if res.info.status_val in (1, 2) and res.x is not None:
            return res.x
        return np.zeros(self.n_joints, dtype=np.float64)

    def _clear_contacts(self):
        self._cached_contacts = None
        self._per_finger_contacts[:] = 0
        self._force_ramp_start_t = None
        self._prev_tau_qp[:] = 0.0
        self.last_contacts_world = np.zeros((0, 3), dtype=np.float64)
        self.last_forces_world = np.zeros((0, 3), dtype=np.float64)
        self.last_net_force_world = np.zeros(3, dtype=np.float64)
        self.last_n_contacts = 0

    def _update_contacts(self, T_cad2world: np.ndarray):
        world2cad = np.linalg.inv(T_cad2world)
        link_poses = [self.kin.link_pose(name) for name in HAND_LINK_NAMES]
        tf_link_to_obj = [world2cad @ T for T in link_poses]

        link_idx, pts_cad, normals_cad, pts_link, dists = detect_contacts(
            self.udf_grid,
            self.hand_samples_per_link,
            tf_link_to_obj,
            dist_threshold=float(self.fcfg.get("contact_dist_thr", 0.01)),
            max_contacts_per_link=int(self.fcfg.get("max_contacts_per_link", 3)),
            allowed_link_indices=self.allowed_link_indices,
        )
        self._cached_contacts = {
            "link_poses": link_poses,
            "link_idx": link_idx,
            "pts_cad": pts_cad,
            "normals_cad": normals_cad,
            "pts_link": pts_link,
            "dists": dists,
        }
        self.last_n_contacts = int(len(dists))
        trigger_thr = float(
            self.rcfg.get(
                "grasp_trigger_contact_dist_thr",
                self.fcfg.get("contact_dist_thr", 0.01),
            )
        )
        finger_mask = (link_idx < PALM_LINK_IDX) & (dists <= trigger_thr)
        self._per_finger_contacts = np.bincount(
            (link_idx[finger_mask] // 4).astype(int), minlength=len(FINGER_NAMES)
        )[: len(FINGER_NAMES)]

    def _compute_force_ramp(self, t: float) -> float:
        ramp_t = float(self.fcfg.get("force_ramp_time", 0.8))
        if ramp_t <= 0.0:
            return 1.0
        if self._force_ramp_start_t is None:
            self._force_ramp_start_t = t
        return float(np.clip((t - self._force_ramp_start_t) / ramp_t, 0.0, 1.0))

    def _plan_closing(
        self, t: float, q: np.ndarray, T_cad2world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()

        if self._cached_contacts is None:
            self._update_contacts(T_cad2world)
        c = self._cached_contacts
        link_poses = c["link_poses"]
        link_idx = c["link_idx"]
        pts_cad = c["pts_cad"]
        normals_cad = c["normals_cad"]
        pts_link = c["pts_link"]
        n_contacts = int(len(c["dists"]))

        R_c2w = T_cad2world[:3, :3]
        t_c2w = T_cad2world[:3, 3]
        R_w2c = R_c2w.T

        if n_contacts == 0:
            self._prev_tau_qp[:] = 0.0
            tau_qp = np.zeros(self.n_hand, dtype=np.float64)
            self.last_contacts_world = np.zeros((0, 3), dtype=np.float64)
            self.last_forces_world = np.zeros((0, 3), dtype=np.float64)
            self.last_net_force_world = np.zeros(3, dtype=np.float64)
        else:
            J_contact = np.zeros((n_contacts, 3, self.n_hand), dtype=np.float64)
            for i in range(n_contacts):
                lname = HAND_LINK_NAMES[int(link_idx[i])]
                T_l = link_poses[int(link_idx[i])]
                J_l_hand = self.kin.link_jacobian(lname)[:, self.n_arm :]
                J_contact[i] = get_point_jacobian(
                    T_l[:3, :3], J_l_hand[3:, :], J_l_hand[:3, :], pts_link[i]
                )

            J_contact_cad = np.einsum("ij,kjl->kil", R_w2c, J_contact)
            Jo, Jr_contact, n_b, t1_b, t2_b = compute_contact_frame(
                normals_cad[None, :, :],
                pts_cad[None, :, :],
                J_contact_cad[None, :, :, :],
            )
            Jo, Jr_contact = Jo[0], Jr_contact[0]
            n_b, t1_b, t2_b = n_b[0], t1_b[0], t2_b[0]

            mu = float(self.fcfg.get("mu", 0.5))
            min_fn = float(self.fcfg.get("min_fn", 20.0))
            actuated_mask = link_idx != PALM_LINK_IDX

            gravity_wrench = None
            enable_grav = bool(self.fcfg.get("enable_gravity_compensation", True))
            if enable_grav and self.object_mass > 0.0:
                f_grav_cad = R_w2c @ np.array([0.0, 0.0, -9.81 * self.object_mass])
                tau_grav_cad = np.cross(self.object_com_cad, f_grav_cad)
                gravity_wrench = np.concatenate([f_grav_cad, tau_grav_cad])

            f_local, solved = generate_contact_forces(
                Jo=Jo,
                Jr_contact=Jr_contact,
                torque_limit=self.torque_limit,
                min_fn=min_fn,
                mu=mu,
                null_space_margin=float(self.fcfg.get("null_space_margin", 1.0)),
                enable_torque_limit=bool(self.fcfg.get("enable_torque_limit", True)),
                enable_achievable_force=self.enable_achievable_force,
                gravity_wrench=gravity_wrench,
                actuated_mask=actuated_mask,
            )

            if solved:
                f_cad = (
                    f_local[:, 0:1] * n_b
                    + f_local[:, 1:2] * t1_b
                    + f_local[:, 2:3] * t2_b
                )
                f_world = (R_c2w @ f_cad.T).T
                pts_world = (R_c2w @ pts_cad.T).T + t_c2w
                tau_cand = (
                    np.transpose(J_contact, (0, 2, 1)) @ f_world[:, :, None]
                )[:, :, 0].sum(axis=0)
                net_force = f_world.sum(axis=0)

                desired_net = (
                    np.array([0.0, 0.0, 9.81 * self.object_mass])
                    if enable_grav
                    else np.zeros(3)
                )
                residual = float(np.linalg.norm(net_force - desired_net))
                active = f_local[:, 0] > 1.0
                cu_max = (
                    float(
                        (
                            np.linalg.norm(f_local[active, 1:], axis=1)
                            / (mu * f_local[active, 0])
                        ).max()
                    )
                    if np.any(active)
                    else 0.0
                )
                bad = bool(self.fcfg.get("force_quality_gate", True)) and (
                    residual > float(self.fcfg.get("force_residual_reject_thr", 3.0))
                    or cu_max > float(self.fcfg.get("cone_usage_reject_thr", 1.5))
                )
                if bad:
                    tau_qp = self._prev_tau_qp
                else:
                    tau_qp = tau_cand
                    self._prev_tau_qp = tau_qp
                    self.last_contacts_world = pts_world
                    self.last_forces_world = f_world
                    self.last_net_force_world = net_force
            else:
                tau_qp = self._prev_tau_qp

        tau_ff = np.zeros(self.n_joints, dtype=np.float64)
        tau_ff[self.n_arm :] = self._compute_force_ramp(t) * tau_qp

        qd_des = np.zeros(self.n_joints, dtype=np.float64)
        if bool(self.fcfg.get("enable_finger_velocity_approach", True)):
            speed = float(self.fcfg.get("approach_speed", 0.30))
            eps = float(self.fcfg.get("approach_eps", 0.10))
            damping = float(self.fcfg.get("approach_ik_damping", 1e-3))
            jpf = self.n_hand // len(FINGER_NAMES)

            for f_id, (link, off) in enumerate(zip(FINGERTIP_LINKS, self.fingertip_pad_offsets)):
                if self._per_finger_contacts[f_id] > 0:
                    continue
                T_tip = self.kin.link_pose(link)
                tip_w = T_tip[:3, 3] + T_tip[:3, :3] @ off
                tip_cad = R_w2c @ (tip_w - t_c2w)
                dist, normal = self.udf_grid.query(tip_cad.reshape(1, 3))
                surf_w = R_c2w @ (tip_cad - dist[0] * normal[0]) + t_c2w

                xd = goto_x_des_clamped(tip_w, surf_w, speed, eps, self.ctrl_dt)
                J_tip = self.kin.link_jacobian(link)
                J_pt = get_point_jacobian(T_tip[:3, :3], J_tip[3:, :], J_tip[:3, :], off)
                s = self.n_arm + f_id * jpf
                J_f = J_pt[:, s : s + jpf]
                qd_des[s : s + jpf] = J_f.T @ np.linalg.solve(
                    J_f @ J_f.T + damping * np.eye(3), xd
                )

        self.last_solve_ms = 1e3 * (time.perf_counter() - t0)
        return qd_des, tau_ff

    def _plan_stable_grasp(
        self,
        t: float,
        q: np.ndarray,
        qd: np.ndarray,
        palm_pose: np.ndarray,
        J_palm: np.ndarray,
        T_cad2world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        qd_hand, tau_ff = self._plan_closing(t, q, T_cad2world)

        target = self._lift_target_pose if self._lift_target_pose is not None else palm_pose
        palm_v_des = goto_x_des_clamped(
            palm_pose[:3, 3],
            target[:3, 3],
            float(self.rcfg.get("lift_velocity_max", 0.15)),
            float(self.rcfg.get("lift_velocity_eps", 0.02)),
            self.ctrl_dt,
        )
        palm_w_des = goto_R_des_clamped_world(
            palm_pose[:3, :3],
            target[:3, :3],
            float(self.rcfg.get("palm_angular_velocity_max", 1.0)),
            float(self.rcfg.get("palm_angular_velocity_eps", 0.10)),
            self.ctrl_dt,
        )
        tasks = [
            (1.0, J_palm[3:, :], palm_v_des),
            (1.0, J_palm[:3, :], palm_w_des),
        ]
        qd_des = self._solve_ik_qp(q, qd, tasks, use_table_constraints=True)
        qd_des[self.n_arm :] = qd_hand[self.n_arm :]
        return qd_des, tau_ff


class JointPositionBaselineController(ReactiveArmHandController):
    """Joint-position close baseline sharing the exact same grasp-guided approach."""

    def __init__(self, cfg: dict, object_mesh: trimesh.Trimesh, object_mass: float, **kwargs):
        super().__init__(cfg, object_mesh, object_mass, **kwargs)
        bcfg = cfg.get("baseline", {})
        self.close_time = float(bcfg.get("close_time", 1.2))
        self.close_kp = np.full(self.n_hand, float(bcfg.get("close_kp", 1.2)), dtype=np.float64)
        self.close_kd = np.full(self.n_hand, float(bcfg.get("close_kd", 0.05)), dtype=np.float64)
        self._entry_q_hand: np.ndarray | None = None
        self._entry_t: float | None = None

    def _on_enter_closing(self, t: float, q: np.ndarray):
        super()._on_enter_closing(t, q)
        self._entry_q_hand = q[self.n_arm :].copy()
        self._entry_t = t

    def _target_close_q(self) -> np.ndarray:
        if self._selected_q_grasp is not None:
            return self._selected_q_grasp
        return self.q_close_ref

    def _plan_closing(
        self, t: float, q: np.ndarray, T_cad2world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self.last_contacts_world = np.zeros((0, 3), dtype=np.float64)
        self.last_forces_world = np.zeros((0, 3), dtype=np.float64)
        self.last_net_force_world = np.zeros(3, dtype=np.float64)
        self.last_n_contacts = 0
        qd_des = np.zeros(self.n_joints, dtype=np.float64)
        if self._entry_q_hand is not None and self._entry_t is not None:
            if self.close_time > 0.0 and (t - self._entry_t) < self.close_time:
                qd_des[self.n_arm :] = (self._target_close_q() - self._entry_q_hand) / self.close_time
        return qd_des, np.zeros(self.n_joints, dtype=np.float64)

    def _apply_closing_hand_gains(
        self, t: float, q: np.ndarray, kp: np.ndarray, kd: np.ndarray, q_des: np.ndarray
    ):
        if self._entry_q_hand is None or self._entry_t is None:
            self._entry_q_hand = q[self.n_arm :].copy()
            self._entry_t = t
        s = 1.0 if self.close_time <= 0.0 else float(np.clip((t - self._entry_t) / self.close_time, 0.0, 1.0))
        kp[self.n_arm :] = self.close_kp
        kd[self.n_arm :] = self.close_kd
        q_des[self.n_arm :] = self._entry_q_hand + s * (self._target_close_q() - self._entry_q_hand)
