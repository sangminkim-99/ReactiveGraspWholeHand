#!/usr/bin/env python3
"""Adapter between upstream JYChen18/Dexonomy and ReactiveGraspWholeHand."""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_pregrasp import (
    DEFAULT_HAND_URDF,
    DEFAULT_SPHERES_YAML,
    _load_finger_spheres,
    _load_mesh,
    generate_pregrasp_offsets,
)
from whole_hand_force.kinematics import PinocchioKinematics
from whole_hand_force.udf_contact import UDFGrid

_ACTUATOR_PREFIX_RE = re.compile(r"^a\d+_")
_HAND_JOINTS = [
    "finger_r_joint_1_thumb1", "finger_r_joint_1_thumb2",
    "finger_r_joint_1_thumb3", "finger_r_joint_1_thumb4",
    "finger_r_joint_2_index1", "finger_r_joint_2_index2",
    "finger_r_joint_2_index3", "finger_r_joint_2_index4",
    "finger_r_joint_3_middle1", "finger_r_joint_3_middle2",
    "finger_r_joint_3_middle3", "finger_r_joint_3_middle4",
    "finger_r_joint_4_ring1", "finger_r_joint_4_ring2",
    "finger_r_joint_4_ring3", "finger_r_joint_4_ring4",
    "finger_r_joint_5_little1", "finger_r_joint_5_little2",
    "finger_r_joint_5_little3", "finger_r_joint_5_little4",
]


def export_hx5_d20_mujoco_xml(out_xml: Path, mesh_prefix: str | None = None) -> None:
    src_xml = REPO_ROOT / "assets/robot/Rizon4_new_hand_robot.xml"
    tree = ET.parse(src_xml)
    root = tree.getroot()

    palm = None
    for body in root.iter("body"):
        if body.get("name") == "palm":
            palm = body
            break
    if palm is None:
        raise ValueError(f"Could not find 'palm' body in {src_xml}")

    palm.set("pos", "0.0 0.0 0.0")
    palm.set("quat", "1.0 0.0 0.0 0.0")

    mesh_names: set[str] = set()

    def _rewrite(elem: ET.Element):
        if elem.tag == "joint" and elem.get("name"):
            elem.set("name", _ACTUATOR_PREFIX_RE.sub("", elem.get("name")))
        if elem.tag == "geom":
            elem.set("class", "contact")
            if elem.get("mesh"):
                mesh_names.add(elem.get("mesh"))
        for child in elem:
            _rewrite(child)

    _rewrite(palm)

    excludes: list[tuple[str, str]] = []

    def _collect_excludes(elem: ET.Element, parent: str | None = None):
        if elem.tag == "body":
            name = elem.get("name")
            if parent is not None and name is not None:
                excludes.append((parent, name))
            parent = name
        for child in elem:
            _collect_excludes(child, parent)

    _collect_excludes(palm)

    mesh_dir = (
        mesh_prefix
        if mesh_prefix is not None
        else str((REPO_ROOT / "assets/robot/robotis5f/meshes/rh_5_right_2").resolve())
    )
    mesh_lines = "\n".join(
        f'    <mesh name="{m}" content_type="model/stl" '
        f'file="{mesh_dir}/{m}.stl" scale="0.001 0.001 0.001"/>'
        for m in sorted(mesh_names)
    )
    exclude_lines = "\n".join(
        f'    <exclude body1="{a}" body2="{b}"/>' for a, b in excludes
    )
    actuator_lines = "\n".join(
        f'    <motor name="{j}_act" joint="{j}" gear="1" '
        f'ctrllimited="true" ctrlrange="-0.2 0.2"/>'
        for j in _HAND_JOINTS
    )
    palm_str = ET.tostring(palm, encoding="unicode")

    xml = f"""<mujoco model="hx5_d20">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" integrator="Euler" iterations="5" ls_iterations="8">
    <flag eulerdamp="disable"/>
  </option>
  <default class="main">
    <default class="contact">
      <geom conaffinity="1" contype="1" condim="3" priority="1"
            friction="0.7 0.05 0.0002" solimp="0.95 0.99 0.001 0.5 2" solref="0.005 1"/>
    </default>
  </default>
  <asset>
{mesh_lines}
  </asset>
  <contact>
{exclude_lines}
  </contact>
  <worldbody>
{palm_str}
  </worldbody>
  <actuator>
{actuator_lines}
  </actuator>
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml)
    print(f"[convert_dexonomy] Exported standalone HX5-D20 XML to {out_xml}")


def _pose7_wxyz_to_se3(pose7: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = pose7[:3]
    qw, qx, qy, qz = pose7[3:7]
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    return T


def _parse_obj_pose(obj_pose: np.ndarray) -> np.ndarray:
    arr = np.asarray(obj_pose, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (7,):
        return _pose7_wxyz_to_se3(arr)
    raise ValueError(f"Unsupported obj_pose shape {arr.shape}; expected (4,4) or (7,)")


def _extract_grasps_from_npy(npy_path: Path) -> list[np.ndarray]:
    raw = np.load(npy_path, allow_pickle=True)
    if raw.ndim == 0 and isinstance(raw.item(), dict):
        data = raw.item()
        qpos_key = next(
            (k for k in ("grasp_qpos", "hand_pose", "qpos") if k in data), None
        )
        if qpos_key is None:
            raise KeyError(
                f"{npy_path}: expected one of grasp_qpos/hand_pose/qpos in keys {list(data.keys())}"
            )
        qpos = np.asarray(data[qpos_key], dtype=np.float64)
        if qpos.ndim == 1:
            qpos = qpos[None, :]

        obj_key = next((k for k in ("obj_pose", "object_pose") if k in data), None)
        obj_poses = data[obj_key] if obj_key is not None else None
        scale = float(data.get("obj_scale", data.get("scale", 1.0)))

        rows: list[np.ndarray] = []
        for idx in range(qpos.shape[0]):
            qp = qpos[idx]
            if qp.shape[0] < 27:
                raise ValueError(
                    f"{npy_path}: expected >=27 dims [pos(3), wxyz(4), q(20)], got {qp.shape[0]}"
                )
            T_palm_world = _pose7_wxyz_to_se3(qp[:7])
            q_hand = qp[7:27]
            if obj_poses is not None:
                op = np.asarray(obj_poses)
                T_obj_world = _parse_obj_pose(op[idx] if op.ndim > 2 or (op.ndim == 2 and op.shape[1] == 7) else op)
                T_palm_cad = np.linalg.inv(T_obj_world) @ T_palm_world
            else:
                T_palm_cad = T_palm_world
            T_palm_cad[:3, 3] /= scale
            row = np.concatenate(
                [q_hand, T_palm_cad[:3, 3], T_palm_cad[:3, :3].reshape(9)]
            )
            rows.append(row)
        return rows

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 32:
        return [arr[i] for i in range(arr.shape[0])]
    if arr.shape[1] == 27:
        rows = []
        for i in range(arr.shape[0]):
            T = _pose7_wxyz_to_se3(arr[i, :7])
            rows.append(np.concatenate([arr[i, 7:27], T[:3, 3], T[:3, :3].reshape(9)]))
        return rows
    raise ValueError(f"{npy_path}: unsupported array shape {arr.shape}")


def _estimate_contact_counts(
    sdf: UDFGrid,
    grasp_poses: np.ndarray,
    se3_grasp_in_palm: np.ndarray,
    contact_threshold: float = 0.008,
) -> np.ndarray:
    hand_kin = PinocchioKinematics(str(DEFAULT_HAND_URDF))
    se3_palm_in_grasp = np.linalg.inv(se3_grasp_in_palm)
    spheres = _load_finger_spheres(DEFAULT_SPHERES_YAML)

    hand_kin.update(np.zeros(hand_kin.model.nq, dtype=np.float64))
    T_palm_u_inv = np.linalg.inv(hand_kin.link_pose("palm"))

    counts = np.zeros(len(grasp_poses), dtype=np.int64)
    for i, gp in enumerate(grasp_poses):
        T_g = np.eye(4, dtype=np.float64)
        T_g[:3, 3] = gp[20:23]
        T_g[:3, :3] = gp[23:32].reshape(3, 3)
        T_p = T_g @ se3_palm_in_grasp

        hand_kin.update(gp[:20])
        pts = np.empty((len(spheres), 3), dtype=np.float64)
        radii = np.empty(len(spheres), dtype=np.float64)
        for s_idx, (link_name, offset, radius) in enumerate(spheres):
            T_l = hand_kin.link_pose(link_name)
            p_u = T_l[:3, 3] + T_l[:3, :3] @ offset
            p_palm = T_palm_u_inv[:3, :3] @ p_u + T_palm_u_inv[:3, 3]
            pts[s_idx] = T_p[:3, :3] @ p_palm + T_p[:3, 3]
            radii[s_idx] = radius
        d, _ = sdf.query(pts)
        counts[i] = int(np.sum((d - radii) <= contact_threshold))
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Convert upstream Dexonomy grasps to ReactiveGraspWholeHand format."
    )
    parser.add_argument(
        "--export-hand-xml",
        type=str,
        default=None,
        help="Export standalone HX5-D20 MuJoCo XML to this path and exit.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Dexonomy .npy file or directory of .npy files.",
    )
    parser.add_argument(
        "--mesh",
        type=str,
        default=None,
        help="Target object mesh (.obj/.ply) for contact count & pregrasp computation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination grasp_predictions/ directory.",
    )
    parser.add_argument(
        "--no-pregrasp",
        action="store_true",
        help="Skip computing pregrasp offsets.",
    )
    args = parser.parse_args()

    if args.export_hand_xml:
        export_hx5_d20_mujoco_xml(Path(args.export_hand_xml))
        if not args.input:
            return

    if not args.input or not args.output_dir:
        parser.error("Provide --input and --output-dir (or --export-hand-xml).")

    in_path = Path(args.input)
    npy_files = sorted(in_path.rglob("*.npy")) if in_path.is_dir() else [in_path]
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found under {in_path}")

    rows: list[np.ndarray] = []
    for f in npy_files:
        rows.extend(_extract_grasps_from_npy(f))
    grasp_poses = np.asarray(rows, dtype=np.float32)
    se3_grasp_in_palm = np.eye(4, dtype=np.float64)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "grasp_poses.npy", grasp_poses)
    np.save(out_dir / "SE3_grasp_pose_in_palm_frame.npy", se3_grasp_in_palm)
    print(f"[convert_dexonomy] Saved {len(grasp_poses)} grasps to {out_dir}")

    if args.mesh:
        sdf = UDFGrid(_load_mesh(args.mesh), resolution=128, padding=0.10)
        counts = _estimate_contact_counts(
            sdf, grasp_poses, se3_grasp_in_palm
        )
        np.save(out_dir / "num_contacts.npy", counts)
        print(
            f"[convert_dexonomy] Estimated contacts: min={counts.min()}, "
            f"median={int(np.median(counts))}, max={counts.max()}"
        )

        if not args.no_pregrasp:
            q_off, palm_off = generate_pregrasp_offsets(
                mesh_path=args.mesh,
                grasp_poses=grasp_poses,
                se3_grasp_in_palm=se3_grasp_in_palm,
                sdf=sdf,
            )
            np.save(out_dir / "pregrasp_offset_q_gripper.npy", q_off)
            np.save(out_dir / "pregrasp_palm_offset_in_palm_frame.npy", palm_off)
            print(
                f"[convert_dexonomy] Computed pregrasp offsets: "
                f"max|dq|={np.abs(q_off).max():.3f} rad, "
                f"max|palm|={np.linalg.norm(palm_off, axis=1).max():.4f} m"
            )


if __name__ == "__main__":
    main()
