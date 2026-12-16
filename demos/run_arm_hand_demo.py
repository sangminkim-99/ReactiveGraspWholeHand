#!/usr/bin/env python3
"""27-DoF Flexiv Rizon 4 + Robotis HX5-D20 reactive whole-hand grasping demo."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.arm_hand_env import ArmHandGraspEnv
from sim.controller import JointPositionBaselineController, ReactiveArmHandController

OBJECT_ALIASES = {
    "mustard": "assets/objects/ycb_006_mustard_bottle",
    "ycb_006_mustard_bottle": "assets/objects/ycb_006_mustard_bottle",
    "soup_can": "assets/objects/ycb_005_tomato_soup_can",
    "ycb_005_tomato_soup_can": "assets/objects/ycb_005_tomato_soup_can",
    "rubiks_cube": "assets/objects/ycb_077_rubiks_cube",
    "ycb_077_rubiks_cube": "assets/objects/ycb_077_rubiks_cube",
}


def resolve_object_dir(obj_arg: str) -> Path:
    rel = OBJECT_ALIASES.get(obj_arg, obj_arg)
    path = Path(rel)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_dir():
        raise FileNotFoundError(
            f"Object directory not found: {path}. "
            f"Available shortcuts: {sorted({k for k in OBJECT_ALIASES if not k.startswith('ycb_')})}"
        )
    return path


def resolve_config_paths(cfg: dict) -> dict:
    rob = cfg["robot"]
    for key in ("scene_xml", "urdf", "hand_urdf", "hand_mesh_dir", "collision_spheres"):
        if key in rob and rob[key]:
            p = Path(rob[key])
            if not p.is_absolute():
                rob[key] = str(REPO_ROOT / p)
    return cfg


def build_controller(
    method: str,
    cfg: dict,
    env: ArmHandGraspEnv,
    grasp_dir: Path | None,
    device: str,
):
    kwargs = dict(grasp_dir=grasp_dir, device=device)
    if method == "reactive":
        return ReactiveArmHandController(cfg, env.object_mesh, env.object_mass, **kwargs)
    if method == "fingertip":
        return ReactiveArmHandController(
            cfg, env.object_mesh, env.object_mass, fingertip_only=True, **kwargs
        )
    if method == "no_achievable":
        return ReactiveArmHandController(
            cfg, env.object_mesh, env.object_mass, enable_achievable_force=False, **kwargs
        )
    if method == "baseline":
        return JointPositionBaselineController(cfg, env.object_mesh, env.object_mass, **kwargs)
    raise ValueError(f"Unknown method: {method}")


def make_camera() -> mj.MjvCamera:
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.48, 0.04, 0.14]
    cam.distance = 0.78
    cam.azimuth = 225.0
    cam.elevation = -20.0
    return cam


def main():
    parser = argparse.ArgumentParser(
        description="27-DoF Flexiv Rizon 4 + Robotis HX5-D20 reactive whole-hand grasping demo"
    )
    parser.add_argument(
        "--object",
        default="mustard",
        help="Object shortcut (mustard, soup_can, rubiks_cube) or path to object folder",
    )
    parser.add_argument(
        "--method",
        default="reactive",
        choices=["reactive", "fingertip", "no_achievable", "baseline"],
        help="Controller mode (default: reactive)",
    )
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs/arm_hand_default.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for spawn")
    parser.add_argument(
        "--random-spawn",
        action="store_true",
        help="Randomize object xy inside workspace_2d and yaw",
    )
    parser.add_argument(
        "--yaw-deg", type=float, default=0.0, help="Initial object yaw [deg]"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Simulation duration [s] (default: unlimited in interactive viewer, 12.0s in headless mode)",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run without interactive viewer"
    )
    parser.add_argument(
        "--record",
        type=str,
        default="",
        help="Optional output MP4 path (renders offscreen with contact force arrows)",
    )
    parser.add_argument(
        "--grasp-dir",
        type=str,
        default="",
        help="Optional grasp_predictions directory (defaults to <object>/grasp_predictions if present)",
    )
    parser.add_argument(
        "--no-grasp-poses",
        action="store_true",
        help="Ignore grasp_predictions/ and use the top-down heuristic palm approach",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Warp device for SDF grid precomputation (cuda:0 or cpu)",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = resolve_config_paths(yaml.safe_load(f))

    obj_dir = resolve_object_dir(args.object)
    sim_cfg = cfg["sim"]

    print(f"[Demo] Object : {obj_dir.name}")
    print(f"[Demo] Method : {args.method}")

    env = ArmHandGraspEnv(
        scene_xml=cfg["robot"]["scene_xml"],
        object_dir=str(obj_dir),
        default_q=np.asarray(cfg["robot"]["default_q"], dtype=np.float64),
        table_surface_z=float(sim_cfg["table_surface_z"]),
        object_density=float(sim_cfg["object_density"]),
        texture_size=tuple(sim_cfg["texture_size"]),
    )

    rng = np.random.default_rng(args.seed)
    if args.random_spawn:
        ws = sim_cfg["workspace_2d"]
        spawn_xy = (
            float(rng.uniform(ws[0][0], ws[0][1])),
            float(rng.uniform(ws[1][0], ws[1][1])),
        )
        yaw_rad = float(rng.uniform(-np.pi, np.pi))
    else:
        spawn_xy = tuple(sim_cfg["default_spawn_xy"])
        yaw_rad = float(np.deg2rad(args.yaw_deg))

    env.reset(
        spawn_xy=spawn_xy,
        yaw_rad=yaw_rad,
        settle_time=float(sim_cfg.get("settle_time", 0.4)),
    )
    z_rest = float(env.get_object_center_world()[2])

    grasp_dir = None
    if not args.no_grasp_poses:
        cand = Path(args.grasp_dir) if args.grasp_dir else (obj_dir / "grasp_predictions")
        if cand.is_dir() and (cand / "grasp_poses.npy").is_file():
            grasp_dir = cand

    controller = build_controller(
        args.method, cfg, env, grasp_dir=grasp_dir, device=args.device
    )

    sim_steps_per_ctrl = max(
        1, int(round((1.0 / float(sim_cfg["ctrl_freq"])) / env.dt))
    )
    duration = args.duration if args.duration is not None else (12.0 if args.headless else None)
    n_total_steps = int(round(duration / env.dt)) if duration is not None else None
    ctrl_period = sim_steps_per_ctrl * env.dt

    renderer = None
    video_frames = []
    record_fps = 30
    render_every = max(1, int(round((1.0 / record_fps) / env.dt)))
    cam = make_camera()
    if args.record:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mj.Renderer(env.model, height=720, width=960)

    viewer = None
    if not args.headless:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        viewer.cam.lookat[:] = cam.lookat
        viewer.cam.distance = cam.distance
        viewer.cam.azimuth = cam.azimuth
        viewer.cam.elevation = cam.elevation

    q_des = env.default_q.copy()
    qd_des = np.zeros_like(q_des)
    tau_ff = np.zeros_like(q_des)
    kp = np.asarray(cfg["gains"]["default_kp"], dtype=np.float64)
    kd = np.asarray(cfg["gains"]["default_kd"], dtype=np.float64)

    max_lift = 0.0
    solve_times_ms = []
    contact_counts = []
    last_log_t = -1.0
    t_wall_prev = time.perf_counter()

    try:
        step_idx = 0
        while n_total_steps is None or step_idx < n_total_steps:
            if viewer is not None and not viewer.is_running():
                break

            t_sim = step_idx * env.dt

            if step_idx % sim_steps_per_ctrl == 0:
                q, qd = env.get_robot_state()
                T_obj = env.get_object_pose()
                q_des, qd_des, tau_ff, kp, kd = controller.compute_control(
                    t_sim, q, qd, T_obj
                )
                if controller.state in ("closing_gripper", "stable_grasp"):
                    if controller.last_solve_ms > 0.0:
                        solve_times_ms.append(controller.last_solve_ms)
                    contact_counts.append(controller.last_n_contacts)

            env.step(q_des, qd_des, tau_ff, kp, kd)

            obj_center = env.get_object_center_world()
            lift = float(obj_center[2]) - z_rest
            if lift > max_lift:
                max_lift = lift

            if t_sim - last_log_t >= 1.0:
                last_log_t = t_sim
                print(
                    f"[t={t_sim:5.2f}s] state={controller.state:<15s} "
                    f"contacts={controller.last_n_contacts:2d} "
                    f"lift={lift*100:+5.1f}cm "
                    f"qp={controller.last_solve_ms:4.1f}ms"
                )

            if viewer is not None and step_idx % render_every == 0:
                viewer.user_scn.ngeom = 0
                env.add_contact_force_overlays(
                    viewer.user_scn,
                    controller.last_contacts_world,
                    controller.last_forces_world,
                )
                viewer.sync()
                target_wall = t_wall_prev + (render_every * env.dt)
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)
                t_wall_prev = time.perf_counter()

            if renderer is not None and step_idx % render_every == 0:
                renderer.update_scene(env.data, camera=cam)
                env.add_contact_force_overlays(
                    renderer.scene,
                    controller.last_contacts_world,
                    controller.last_forces_world,
                )
                video_frames.append(renderer.render().copy())

            step_idx += 1

    finally:
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()

    final_lift = float(env.get_object_center_world()[2]) - z_rest
    success = controller.state == "stable_grasp" and final_lift >= 0.05
    mean_ms = float(np.mean(solve_times_ms)) if solve_times_ms else 0.0
    mean_c = float(np.mean(contact_counts)) if contact_counts else 0.0

    print("\n=== Summary ===")
    print(f"Object        : {obj_dir.name} (mass={env.object_mass*1e3:.0f} g)")
    print(f"Method        : {args.method}")
    print(f"Final state   : {controller.state} (regrasps={controller.restart_count})")
    print(f"Lift (final)  : {final_lift*100:.1f} cm (max={max_lift*100:.1f} cm)")
    print(f"Held >= 5cm   : {'YES' if success else 'NO'}")
    if solve_times_ms:
        print(f"Force loop    : {mean_ms:.2f} ms/solve ({1e3/max(mean_ms,1e-6):.1f} Hz), mean contacts={mean_c:.1f}")

    if args.record and video_frames:
        import cv2

        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = video_frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), record_fps, (w, h)
        )
        for frame in video_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"Saved video   : {out_path} ({len(video_frames)} frames @ {record_fps} fps)")


if __name__ == "__main__":
    main()
