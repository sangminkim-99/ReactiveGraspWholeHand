"""Single-process 27-DoF MuJoCo arm-hand grasping environment."""

from __future__ import annotations

from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
HAND_JOINT_NAMES = [
    "a08_finger_r_joint_1_thumb1",
    "a09_finger_r_joint_1_thumb2",
    "a10_finger_r_joint_1_thumb3",
    "a11_finger_r_joint_1_thumb4",
    "a12_finger_r_joint_2_index1",
    "a13_finger_r_joint_2_index2",
    "a14_finger_r_joint_2_index3",
    "a15_finger_r_joint_2_index4",
    "a16_finger_r_joint_3_middle1",
    "a17_finger_r_joint_3_middle2",
    "a18_finger_r_joint_3_middle3",
    "a19_finger_r_joint_3_middle4",
    "a20_finger_r_joint_4_ring1",
    "a21_finger_r_joint_4_ring2",
    "a22_finger_r_joint_4_ring3",
    "a23_finger_r_joint_4_ring4",
    "a24_finger_r_joint_5_little1",
    "a25_finger_r_joint_5_little2",
    "a26_finger_r_joint_5_little3",
    "a27_finger_r_joint_5_little4",
]
ALL_JOINT_NAMES = ARM_JOINT_NAMES + HAND_JOINT_NAMES


def _load_mesh_bytes(obj_dir: Path) -> tuple[bytes, list[bytes], trimesh.Trimesh]:
    obj_path = obj_dir / "textured_mesh.obj"
    if not obj_path.is_file():
        candidates = sorted(
            [p for p in obj_dir.iterdir() if p.suffix.lower() in (".obj", ".ply")]
        )
        if not candidates:
            raise FileNotFoundError(f"No .obj or .ply mesh found in {obj_dir}")
        obj_path = candidates[0]

    mesh = trimesh.load(str(obj_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    if obj_path.suffix.lower() == ".ply":
        visual_bytes = trimesh.exchange.obj.export_obj(
            mesh, include_color=False, include_normals=False, include_texture=False
        ).encode("utf-8")
    else:
        visual_bytes = obj_path.read_bytes()

    cache_dir = obj_dir / "convexification" / obj_path.stem
    part_paths = sorted(cache_dir.glob("part_*.obj")) if cache_dir.is_dir() else []
    if part_paths:
        collision_parts = [p.read_bytes() for p in part_paths]
    else:
        hull = mesh.convex_hull
        collision_parts = [
            trimesh.exchange.obj.export_obj(
                hull, include_color=False, include_normals=True, include_texture=False
            ).encode("utf-8")
        ]

    return visual_bytes, collision_parts, mesh


def _load_texture_bytes(
    obj_dir: Path, mesh: trimesh.Trimesh, tex_size: tuple[int, int]
) -> bytes:
    w, h = int(tex_size[0]), int(tex_size[1])
    for png in sorted(obj_dir.glob("*.png")):
        img = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            return img.astype(np.uint8).tobytes()

    rgb = np.array([185, 175, 160], dtype=np.uint8)
    visual = getattr(mesh, "visual", None)
    vcols = getattr(visual, "vertex_colors", None)
    if vcols is not None and len(vcols) > 0:
        rgb = np.clip(np.mean(np.asarray(vcols)[:, :3], axis=0), 0, 255).astype(np.uint8)
    else:
        mat = getattr(visual, "material", None)
        main_col = getattr(mat, "main_color", None)
        if main_col is not None and len(main_col) >= 3:
            rgb = np.clip(np.asarray(main_col)[:3], 0, 255).astype(np.uint8)

    solid = np.tile(rgb, (h, w, 1))
    return solid.tobytes()


class ArmHandGraspEnv:
    """Single-process MuJoCo environment for 27-DoF arm-hand grasping."""

    def __init__(
        self,
        scene_xml: str,
        object_dir: str,
        default_q: np.ndarray,
        table_surface_z: float = -0.030,
        object_density: float = 500.0,
        texture_size: tuple[int, int] = (512, 512),
    ):
        self.scene_xml = str(scene_xml)
        self.object_dir = Path(object_dir)
        self.default_q = np.asarray(default_q, dtype=np.float64).copy()
        self.table_surface_z = float(table_surface_z)
        self.object_density = float(object_density)

        visual_bytes, collision_parts, self.object_mesh = _load_mesh_bytes(self.object_dir)
        tex_bytes = _load_texture_bytes(self.object_dir, self.object_mesh, texture_size)

        spec = mj.MjSpec.from_file(self.scene_xml)
        assets = dict(spec.assets) if spec.assets else {}

        vis_mesh = spec.add_mesh()
        vis_mesh.name = "target_obj_visual"
        vis_mesh.file = "target_obj_visual.obj"
        assets["target_obj_visual.obj"] = visual_bytes

        col_mesh_names = []
        for idx, part_bytes in enumerate(collision_parts):
            m = spec.add_mesh()
            m.name = f"target_obj_col_{idx:03d}"
            m.file = f"target_obj_col_{idx:03d}.obj"
            assets[m.file] = part_bytes
            col_mesh_names.append(m.name)

        spec.assets = assets

        tex = spec.add_texture(
            name="target_obj_tex",
            type=mj.mjtTexture.mjTEXTURE_2D,
            width=int(texture_size[0]),
            height=int(texture_size[1]),
        )
        tex.data = tex_bytes
        mat = spec.add_material(name="target_obj_mat")
        mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "target_obj_tex"

        body = spec.worldbody.add_body(
            name="target_object", pos=[0.54, 0.04, 0.05], quat=[1.0, 0.0, 0.0, 0.0]
        )
        body.add_joint(name="target_object_free", type=mj.mjtJoint.mjJNT_FREE)

        for cname in col_mesh_names:
            body.add_geom(
                name=cname,
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=cname,
                material="target_obj_mat",
                density=self.object_density,
                contype=1,
                conaffinity=1,
                condim=6,
                rgba=[0.0, 0.0, 0.0, 0.0],
            )
        body.add_geom(
            name="target_obj_visual_geom",
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname="target_obj_visual",
            material="target_obj_mat",
            contype=0,
            conaffinity=0,
            density=0.0,
        )

        self.model = spec.compile()
        self.data = mj.MjData(self.model)

        self.joint_ids = [
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, name)
            for name in ALL_JOINT_NAMES
        ]
        self.qpos_ids = np.array(
            [self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=int
        )
        self.qvel_ids = np.array(
            [self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=int
        )

        jnt_to_act = {
            int(self.model.actuator_trnid[a, 0]): a for a in range(self.model.nu)
        }
        self.actuator_ids = np.array(
            [jnt_to_act[j] for j in self.joint_ids], dtype=int
        )

        self.obj_body_id = mj.mj_name2id(
            self.model, mj.mjtObj.mjOBJ_BODY, "target_object"
        )
        self.obj_joint_id = mj.mj_name2id(
            self.model, mj.mjtObj.mjOBJ_JOINT, "target_object_free"
        )
        self.obj_qpos_adr = int(self.model.jnt_qposadr[self.obj_joint_id])
        self.obj_qvel_adr = int(self.model.jnt_dofadr[self.obj_joint_id])

        self.object_mass = float(self.model.body_mass[self.obj_body_id])
        self._mesh_centroid = self.object_mesh.bounding_box.centroid.copy()
        self._mesh_z_min = float(self.object_mesh.bounds[0, 2])

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def get_robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.qpos[self.qpos_ids].copy(),
            self.data.qvel[self.qvel_ids].copy(),
        )

    def get_object_pose(self) -> np.ndarray:
        """Return 4x4 homogeneous transform ``T_cad2world`` of the target object."""
        pos = self.data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3]
        quat_wxyz = self.data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7]
        rot = np.zeros(9, dtype=np.float64)
        mj.mju_quat2Mat(rot, quat_wxyz)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot.reshape(3, 3)
        T[:3, 3] = pos
        return T

    def get_object_center_world(self) -> np.ndarray:
        T = self.get_object_pose()
        return T[:3, :3] @ self._mesh_centroid + T[:3, 3]

    def reset(
        self,
        spawn_xy: tuple[float, float] = (0.54, 0.04),
        yaw_rad: float = 0.0,
        settle_time: float = 0.4,
    ):
        """Reset robot to ``default_q`` and place object upright on the table."""
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_ids] = self.default_q
        self.data.qvel[self.qvel_ids] = 0.0
        self.data.ctrl[:] = 0.0

        self.reset_object(spawn_xy=spawn_xy, yaw_rad=yaw_rad)

        # Let object settle on table while holding robot pose
        n_settle = int(round(settle_time / self.dt))
        hold_kp = np.concatenate([np.full(7, 200.0), np.full(20, 0.8)])
        hold_kd = np.concatenate([np.full(7, 20.0), np.full(20, 0.05)])
        for _ in range(n_settle):
            q, qd = self.get_robot_state()
            tau = hold_kp * (self.default_q - q) - hold_kd * qd
            tau[:7] += self.data.qfrc_bias[self.qvel_ids[:7]]
            self.data.ctrl[self.actuator_ids] = tau
            mj.mj_step(self.model, self.data)

    def reset_object(
        self,
        spawn_xy: tuple[float, float] = (0.54, 0.04),
        yaw_rad: float = 0.0,
        drop_clearance: float = 0.015,
    ):
        """Place the object upright so its visual centroid sits at ``spawn_xy``."""
        rot = Rotation.from_euler("z", yaw_rad)
        R_mat = rot.as_matrix()
        q_xyzw = rot.as_quat()
        quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

        offset_xy = (R_mat @ self._mesh_centroid)[:2]
        x = float(spawn_xy[0]) - float(offset_xy[0])
        y = float(spawn_xy[1]) - float(offset_xy[1])
        z = self.table_surface_z - self._mesh_z_min + float(drop_clearance)

        self.data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3] = [x, y, z]
        self.data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = quat_wxyz
        self.data.qvel[self.obj_qvel_adr : self.obj_qvel_adr + 6] = 0.0
        mj.mj_forward(self.model, self.data)

    def step(
        self,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        tau_ff: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
    ):
        """Apply PD + feedforward torque and advance MuJoCo by one physics step."""
        q, qd = self.get_robot_state()
        tau = kp * (q_des - q) + kd * (qd_des - qd) + tau_ff
        self.data.ctrl[self.actuator_ids] = tau
        mj.mj_step(self.model, self.data)

    @staticmethod
    def add_contact_force_overlays(
        scene: mj.MjvScene,
        points_world: np.ndarray,
        forces_world: np.ndarray,
        force_scale: float = 0.025,
    ):
        """Append 3D contact spheres and allocated force arrows to a MuJoCo scene."""
        identity_mat = np.eye(3, dtype=np.float64).ravel()

        if points_world is not None and len(points_world) > 0:
            for p, f in zip(points_world, forces_world):
                if scene.ngeom + 2 >= scene.maxgeom:
                    break
                g_pt = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    g_pt,
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.0045, 0.0, 0.0]),
                    np.asarray(p, dtype=np.float64),
                    identity_mat,
                    np.array([0.15, 0.85, 0.35, 0.95], dtype=np.float32),
                )
                scene.ngeom += 1

                # Arrow pushing inward from outside the object surface
                f_norm = float(np.linalg.norm(f))
                if f_norm > 0.05:
                    p_arr = np.asarray(p, dtype=np.float64)
                    f_arr = np.asarray(f, dtype=np.float64)
                    p_start = p_arr - f_arr * force_scale
                    g_arr = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(
                        g_arr,
                        mj.mjtGeom.mjGEOM_ARROW,
                        np.zeros(3),
                        np.zeros(3),
                        identity_mat,
                        np.array([1.0, 0.35, 0.1, 0.92], dtype=np.float32),
                    )
                    mj.mjv_connector(
                        g_arr,
                        mj.mjtGeom.mjGEOM_ARROW,
                        0.003,
                        p_start,
                        p_arr,
                    )
                    scene.ngeom += 1
