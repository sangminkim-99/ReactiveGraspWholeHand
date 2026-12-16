"""3D heuristic + batched OSQP SQP detour path planner for reaching."""

from __future__ import annotations

import numpy as np
import osqp
import scipy.sparse as sparse

from whole_hand_force.udf_contact import UDFGrid


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
    theta = np.pi * (1.0 + 5.0**0.5) * i
    return np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)],
        axis=1,
    )


def _constant_speed_2seg(
    x0: np.ndarray, x1: np.ndarray, x2: np.ndarray, n_pts: int
) -> np.ndarray:
    l1 = float(np.linalg.norm(x1 - x0))
    l2 = float(np.linalg.norm(x2 - x1))
    total = l1 + l2
    if total < 1e-12:
        return np.repeat(x0[None, :], n_pts, axis=0)
    if l1 < 1e-12:
        t = np.linspace(0.0, 1.0, n_pts)[:, None]
        return x1 + (x2 - x1) * t
    if l2 < 1e-12:
        t = np.linspace(0.0, 1.0, n_pts)[:, None]
        return x0 + (x1 - x0) * t

    t = np.linspace(0.0, 1.0, n_pts)
    split = l1 / total
    pts = np.empty((n_pts, 3), dtype=np.float64)
    m1 = t <= split
    pts[m1] = x0 + (x1 - x0) * ((t[m1] * total) / l1)[:, None]
    pts[~m1] = x1 + (x2 - x1) * (((t[~m1] - split) * total) / l2)[:, None]
    return pts


def _query_world_sdf(
    pts_world: np.ndarray, udf_grid: UDFGrid, T_cad2world: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    R_c2w = T_cad2world[:3, :3]
    t_c2w = T_cad2world[:3, 3]
    pts_cad = (R_c2w.T @ (pts_world - t_c2w).T).T
    dists, normals_cad = udf_grid.query(pts_cad)
    normals_world = (R_c2w @ normals_cad.T).T
    return dists, normals_world


def heuristic_path_init(
    x_init: np.ndarray,
    x_goal: np.ndarray,
    udf_grid: UDFGrid,
    T_cad2world: np.ndarray,
    margins: np.ndarray,
    num_samples: int = 48,
    traj_length: int = 20,
    via_length: float = 0.08,
    table_z: float | None = None,
    table_margin: float = 0.015,
) -> tuple[np.ndarray, bool]:
    """Initialize 3D detour trajectories ``(K, traj_length+2, 3)``."""
    K = x_init.shape[0]
    T_out = traj_length + 2
    t = np.linspace(0.0, 1.0, T_out).reshape(1, -1, 1)
    linear_trajs = (1.0 - t) * x_init[:, None, :] + t * x_goal[:, None, :]

    dists, _ = _query_world_sdf(linear_trajs.reshape(-1, 3), udf_grid, T_cad2world)
    dists = dists.reshape(K, T_out)
    obj_viol = (dists[:, 1:-1] < margins[:, None]).sum(axis=1)
    tbl_viol = np.zeros(K, dtype=int)
    if table_z is not None:
        tbl_viol = (linear_trajs[:, 1:-1, 2] < (table_z + table_margin)).sum(axis=1)
    total_linear_viol = obj_viol + tbl_viol

    if int(total_linear_viol.sum()) == 0:
        return linear_trajs, False

    u = _fibonacci_sphere(num_samples)
    mid = 0.5 * (x_init + x_goal)
    via_mid = mid[None, :, :] + u[:, None, :] * via_length
    via_goal = x_goal[None, :, :] + u[:, None, :] * via_length
    via_all = np.concatenate([via_mid, via_goal], axis=0)

    S = via_all.shape[0]
    T_half = traj_length // 2 + 1
    t_half = np.linspace(0.0, 1.0, T_half).reshape(1, 1, -1, 1)

    trajs = linear_trajs.copy()
    blocked_indices = np.where(total_linear_viol > 0)[0]

    for k in blocked_indices:
        x0 = x_init[k].reshape(1, 1, 3)
        x2 = x_goal[k].reshape(1, 1, 3)
        x1 = via_all[:, k, :].reshape(S, 1, 3)

        seg1 = (1.0 - t_half[0]) * x0 + t_half[0] * x1
        seg2 = (1.0 - t_half[0]) * x1 + t_half[0] * x2
        cands = np.concatenate([seg1, seg2[:, 1:, :]], axis=1)  # (S, 2*Th-1, 3)

        T_c = cands.shape[1]
        c_dists, _ = _query_world_sdf(cands.reshape(-1, 3), udf_grid, T_cad2world)
        c_dists = c_dists.reshape(S, T_c)
        viol = (c_dists[:, 1:-1] < margins[k]).sum(axis=1)
        if table_z is not None:
            viol = viol + (cands[:, 1:-1, 2] < (table_z + table_margin)).sum(axis=1)

        min_v = int(viol.min())
        best_idxs = np.where(viol == min_v)[0]
        via_k = via_all[best_idxs, k, :]
        lengths = np.linalg.norm(via_k - x_init[k][None, :], axis=1) + np.linalg.norm(
            x_goal[k][None, :] - via_k, axis=1
        )
        best_via = via_k[int(np.argmin(lengths))]
        trajs[k] = _constant_speed_2seg(x_init[k], best_via, x_goal[k], T_out)

    return trajs, True


def smooth_trajs_sqp(
    init_trajs: np.ndarray,
    udf_grid: UDFGrid,
    T_cad2world: np.ndarray,
    margins: np.ndarray,
    num_iters: int = 3,
    table_z: float | None = None,
    table_margin: float = 0.015,
) -> np.ndarray:
    """Smooth ``(K, T+2, 3)`` trajectories via batched OSQP SQP."""
    K = init_trajs.shape[0]
    n_int = init_trajs.shape[1] - 2
    trajs = init_trajs.copy()
    if n_int <= 0 or num_iters <= 0:
        return trajs

    main_diag = 2.0 * np.ones(n_int)
    off_diag = -1.0 * np.ones(n_int - 1)
    P_1d = sparse.diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csc")
    P_single = sparse.kron(P_1d, sparse.eye(3, format="csc"), format="csc")
    P = sparse.kron(sparse.eye(K, format="csc"), P_single, format="csc")

    n_rows = K * n_int
    row_idx = np.repeat(np.arange(n_rows), 3)
    col_idx = 3 * np.repeat(np.arange(n_rows), 3) + np.tile(np.arange(3), n_rows)
    margins_flat = np.repeat(margins, n_int)

    if table_z is not None:
        z_rows = np.arange(n_rows)
        z_cols = 3 * z_rows + 2
        A_tbl = sparse.coo_matrix(
            (np.ones(n_rows), (z_rows, z_cols)), shape=(n_rows, 3 * n_rows)
        ).tocsc()
        u_tbl = np.full(n_rows, np.inf)
    else:
        A_tbl = None

    for _ in range(num_iters):
        g = 2.0 * trajs[:, 1:-1, :] - trajs[:, :-2, :] - trajs[:, 2:, :]
        q = g.reshape(-1)

        x_cat = trajs[:, 1:-1, :].reshape(-1, 3)
        f_obj, grad_obj = _query_world_sdf(x_cat, udf_grid, T_cad2world)

        A_obj = sparse.coo_matrix(
            (grad_obj.reshape(-1), (row_idx, col_idx)), shape=(n_rows, 3 * n_rows)
        ).tocsc()
        l_obj = margins_flat - f_obj
        u_obj = np.full(n_rows, np.inf)

        if A_tbl is not None:
            l_tbl = (table_z + table_margin) - x_cat[:, 2]
            A = sparse.vstack([A_obj, A_tbl], format="csc")
            l = np.hstack([l_obj, l_tbl])
            u = np.hstack([u_obj, u_tbl])
        else:
            A, l, u = A_obj, l_obj, u_obj

        solver = osqp.OSQP()
        solver.setup(P=P, q=q, A=A, l=l, u=u, verbose=False, max_iter=200, polish=False)
        res = solver.solve()
        if res.info.status_val not in (1, 2) or res.x is None:
            break

        trajs[:, 1:-1, :] += res.x.reshape(K, n_int, 3)

    return trajs


def compute_sqp_velocities(
    x_init: np.ndarray,
    x_goal: np.ndarray,
    udf_grid: UDFGrid,
    T_cad2world: np.ndarray,
    v_max: np.ndarray,
    v_eps: np.ndarray,
    dt: float,
    margins: np.ndarray,
    num_samples: int = 48,
    traj_length: int = 20,
    via_length: float = 0.08,
    num_sqp_iters: int = 3,
    table_z: float | None = None,
    table_margin: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute collision-free detour velocities ``(K, 3)`` via heuristic + SQP."""
    trajs, needs_sqp = heuristic_path_init(
        x_init=x_init,
        x_goal=x_goal,
        udf_grid=udf_grid,
        T_cad2world=T_cad2world,
        margins=margins,
        num_samples=num_samples,
        traj_length=traj_length,
        via_length=via_length,
        table_z=table_z,
        table_margin=table_margin,
    )
    if needs_sqp:
        trajs = smooth_trajs_sqp(
            init_trajs=trajs,
            udf_grid=udf_grid,
            T_cad2world=T_cad2world,
            margins=margins,
            num_iters=num_sqp_iters,
            table_z=table_z,
            table_margin=table_margin,
        )

    dirs = trajs[:, 1, :] - trajs[:, 0, :]
    dir_norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(dir_norms, 1e-6)

    errs = np.linalg.norm(x_goal - x_init, axis=1)
    speeds = np.where(errs >= v_eps, v_max, v_max * (errs / np.maximum(v_eps, 1e-6)))
    speeds = np.minimum(speeds, errs / max(dt, 1e-6))
    speeds = np.where(errs < 1e-9, 0.0, speeds)

    return speeds[:, None] * dirs, trajs
