"""Minimal Pinocchio kinematics, Lie-group, and velocity-field utilities."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from pinocchio import FrameType, ReferenceFrame


def skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def so3_logvee(R_err: np.ndarray) -> np.ndarray:
    cos_theta = np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-12:
        w_hat = 0.5 * (R_err - R_err.T)
    else:
        w_hat = (theta / (2.0 * np.sin(theta))) * (R_err - R_err.T)
    return np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]], dtype=np.float64)


def get_point_jacobian(
    R: np.ndarray, J_p: np.ndarray, J_R: np.ndarray, delta_local: np.ndarray
) -> np.ndarray:
    return J_p - skew(R @ delta_local) @ J_R


def goto_x_des_clamped(
    x: np.ndarray, x_des: np.ndarray, v_max: float, eps: float, dt: float
) -> np.ndarray:
    diff = x_des - x
    err = float(np.linalg.norm(diff))
    if err < 1e-12:
        return np.zeros_like(x)
    u = diff / err
    speed = v_max if err >= eps else v_max * (err / eps)
    if speed * dt > err:
        speed = err / dt
    return speed * u


def goto_R_des_clamped_world(
    R: np.ndarray, R_des: np.ndarray, omega_max: float, eps: float, dt: float
) -> np.ndarray:
    phi = so3_logvee(R_des @ R.T)
    theta = float(np.linalg.norm(phi))
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64)
    u = phi / theta
    speed = omega_max if theta >= eps else omega_max * (theta / eps)
    if speed * dt > theta:
        speed = theta / dt
    return speed * u


class PinocchioKinematics:
    """Lightweight Pinocchio wrapper with cached body-frame IDs."""

    def __init__(self, urdf_path: str):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.body_frame_ids = {
            frame.name: fid
            for fid, frame in enumerate(self.model.frames)
            if frame.type == FrameType.BODY
        }

    def update(self, q: np.ndarray, qd: np.ndarray | None = None):
        pin.forwardKinematics(self.model, self.data, q)
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        if qd is not None:
            pin.computeCoriolisMatrix(self.model, self.data, q, qd)

    def link_pose(self, link_name: str) -> np.ndarray:
        oMf = self.data.oMf[self.body_frame_ids[link_name]]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = oMf.rotation
        T[:3, 3] = oMf.translation
        return T

    def link_jacobian(self, link_name: str) -> np.ndarray:
        """6xN world-aligned Jacobian ordered as [J_rot; J_pos]."""
        J = pin.getFrameJacobian(
            self.model,
            self.data,
            self.body_frame_ids[link_name],
            ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        return np.vstack((J[3:, :], J[:3, :]))

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        return pin.computeGeneralizedGravity(self.model, self.data, q).copy()

    def coriolis_torque(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        pin.computeCoriolisMatrix(self.model, self.data, q, qd)
        return (self.data.C @ qd).copy()

    def fk_poses(self, q: np.ndarray, link_names: list[str]) -> list[np.ndarray]:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return [self.link_pose(name) for name in link_names]
