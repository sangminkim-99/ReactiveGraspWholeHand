"""Real-time convex QP contact-force allocation."""

from __future__ import annotations

import numpy as np
import osqp
import scipy.sparse as sparse


def compute_contact_frame(n: np.ndarray, c: np.ndarray, Jr: np.ndarray):
    """Build local (n, t1, t2) frames, grasp map Jo, and projected Jr."""
    N, P = n.shape[0], n.shape[1]

    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    e1 = np.zeros_like(n)
    e1[..., 0] = 1.0
    e2 = np.zeros_like(n)
    e2[..., 1] = 1.0

    use_e2 = np.abs(np.sum(n * e1, axis=-1, keepdims=True)) > 0.9
    ref = np.where(use_e2, e2, e1)

    t1 = np.cross(ref, n, axis=-1)
    t1 = t1 / np.maximum(np.linalg.norm(t1, axis=-1, keepdims=True), 1e-8)
    t2 = np.cross(n, t1, axis=-1)
    t2 = t2 / np.maximum(np.linalg.norm(t2, axis=-1, keepdims=True), 1e-8)

    Jr_n = (Jr * n.reshape(N, P, 3, 1)).sum(axis=-2, keepdims=True)
    Jr_t1 = (Jr * t1.reshape(N, P, 3, 1)).sum(axis=-2, keepdims=True)
    Jr_t2 = (Jr * t2.reshape(N, P, 3, 1)).sum(axis=-2, keepdims=True)
    Jr_contact = np.concatenate([Jr_n, Jr_t1, Jr_t2], axis=-2)

    Jo = np.zeros((N, P, 3, 6), dtype=np.float64)
    Jo[:, :, 0, :3] = n
    Jo[:, :, 1, :3] = t1
    Jo[:, :, 2, :3] = t2
    Jo[:, :, 0, 3:] = np.cross(c, n, axis=-1)
    Jo[:, :, 1, 3:] = np.cross(c, t1, axis=-1)
    Jo[:, :, 2, 3:] = np.cross(c, t2, axis=-1)
    return Jo, Jr_contact, n, t1, t2


def generate_contact_forces(
    Jo: np.ndarray,
    Jr_contact: np.ndarray,
    torque_limit: np.ndarray,
    min_fn: float,
    mu: float,
    null_space_margin: float = 1.0,
    enable_torque_limit: bool = True,
    enable_achievable_force: bool = True,
    gravity_wrench: np.ndarray | None = None,
    actuated_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Solve rank-6 lifted force-regulation QP (w = G f) via OSQP."""
    P = Jo.shape[0]
    nq = Jr_contact.shape[2]
    n_f = 3 * P
    n_w = 6
    n_var = n_f + n_w

    P_sparse = sparse.block_diag(
        [sparse.csc_matrix((n_f, n_f)), sparse.eye(n_w, format="csc")],
        format="csc",
    )

    if gravity_wrench is None:
        q = np.zeros(n_var, dtype=np.float64)
    else:
        g_w = np.asarray(gravity_wrench, dtype=np.float64)
        q = np.concatenate([np.zeros(n_f, dtype=np.float64), g_w])

    def pad(A_f):
        return sparse.hstack(
            [A_f, sparse.csc_matrix((A_f.shape[0], n_w))], format="csc"
        )

    list_A = []
    list_l = []
    list_u = []

    G = Jo.reshape(-1, 6).T
    A_coupling = sparse.hstack(
        [sparse.csc_matrix(G), -sparse.eye(n_w, format="csc")], format="csc"
    )
    list_A.append(A_coupling)
    list_l.append(np.zeros(n_w, dtype=np.float64))
    list_u.append(np.zeros(n_w, dtype=np.float64))

    if enable_torque_limit:
        A_torque = sparse.csc_matrix(Jr_contact.reshape(n_f, nq).T)
        list_A.append(pad(A_torque))
        list_l.append(-np.asarray(torque_limit, dtype=np.float64))
        list_u.append(np.asarray(torque_limit, dtype=np.float64))

    cols = 3 * np.arange(P)
    A_min_fn = sparse.csc_matrix(
        (np.ones(P), (np.zeros(P, dtype=int), cols)), shape=(1, n_f)
    )
    list_A.append(pad(A_min_fn))
    list_l.append(np.array([min_fn], dtype=np.float64))
    list_u.append(np.array([np.inf], dtype=np.float64))

    rows = np.arange(P)
    A_pos_fn = sparse.csc_matrix((np.ones(P), (rows, 3 * rows)), shape=(P, n_f))
    list_A.append(pad(A_pos_fn))
    list_l.append(np.zeros(P, dtype=np.float64))
    list_u.append(np.full(P, np.inf, dtype=np.float64))

    # Friction pyramid: |ft1| + |ft2| <= mu * fn
    k = np.arange(P)
    fn_idx = 3 * k
    ft1_idx = 3 * k + 1
    ft2_idx = 3 * k + 2

    rows = np.repeat(4 * k, 3)
    rows = np.concatenate([rows + 0, rows + 1, rows + 2, rows + 3])
    cols = np.concatenate(
        [
            np.stack([fn_idx, ft1_idx, ft2_idx], axis=1),
            np.stack([fn_idx, ft1_idx, ft2_idx], axis=1),
            np.stack([fn_idx, ft1_idx, ft2_idx], axis=1),
            np.stack([fn_idx, ft1_idx, ft2_idx], axis=1),
        ]
    ).ravel()
    data = np.concatenate(
        [
            np.tile([-mu, +1.0, +1.0], P),
            np.tile([-mu, +1.0, -1.0], P),
            np.tile([-mu, -1.0, +1.0], P),
            np.tile([-mu, -1.0, -1.0], P),
        ]
    )
    A_fric = sparse.csc_matrix((data, (rows, cols)), shape=(4 * P, n_f))
    list_A.append(pad(A_fric))
    list_l.append(np.full(4 * P, -np.inf, dtype=np.float64))
    list_u.append(np.zeros(4 * P, dtype=np.float64))

    # Actuation consistency: N^T f_act in [-margin, margin]
    if enable_achievable_force:
        if actuated_mask is not None:
            act_idx = np.where(actuated_mask)[0]
            if len(act_idx) > 0:
                act_rows = np.concatenate([3 * act_idx + d for d in range(3)])
                act_rows.sort()
            else:
                act_rows = np.zeros((0,), dtype=int)
        else:
            act_rows = np.arange(n_f)

        if len(act_rows) > 0:
            Jr_act = Jr_contact.reshape(n_f, nq)[act_rows]
            U, s, _ = np.linalg.svd(Jr_act, full_matrices=True)
            rank = int(np.sum(s > 1e-6))
            N = U[:, rank:]
            if N.shape[1] > 0:
                N_full = np.zeros((N.shape[1], n_f), dtype=np.float64)
                N_full[:, act_rows] = N.T
                list_A.append(pad(sparse.csc_matrix(N_full)))
                list_l.append(-null_space_margin * np.ones(N.shape[1]))
                list_u.append(null_space_margin * np.ones(N.shape[1]))

    A_sparse = sparse.vstack(list_A, format="csc")
    l = np.hstack(list_l)
    u = np.hstack(list_u)

    solver = osqp.OSQP()
    solver.setup(
        P=P_sparse, q=q, A=A_sparse, l=l, u=u, verbose=False, max_iter=1000, polish=False
    )
    res = solver.solve()

    solved = res.info.status_val in (1, 2)
    if not solved or res.x is None:
        return np.zeros((P, 3), dtype=np.float64), False

    return res.x[:n_f].reshape(P, 3), True
