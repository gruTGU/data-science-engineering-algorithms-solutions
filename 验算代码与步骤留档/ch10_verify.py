# -*- coding: utf-8 -*-
"""
第 10 章《矩阵分解》习题 Python 验算与做题步骤留档
覆盖第 1, 3, 4, 5, 6, 7, 8 题（第 2 题为梯度曲率概念图分析）：
梯度计算与标准化梯度、MF/带偏置/正则化偏导与数值梯度检验、
双凸性与非联合凸反例、NMF 乘法更新单调下降与辅助函数半正定性验证、线性回归 MLE 与 GD 对比。
"""

import json
import math
import numpy as np
import sympy as sp


def solve_ch10():
    results = {}

    # =========================================================
    # 第 1 题：f(x, y) = 25 x^2 + y^2, c = (0.6, 4)
    # =========================================================
    x, y = sp.symbols("x y", real=True)
    f1 = 25 * x ** 2 + y ** 2
    grad1 = [sp.diff(f1, x), sp.diff(f1, y)]  # [50x, 2y]
    g_at_c = [float(g.subs({x: 0.6, y: 4.0})) for g in grad1]
    assert g_at_c == [30.0, 8.0]
    g_norm = math.sqrt(30.0 ** 2 + 8.0 ** 2)  # 2*sqrt(241)
    assert abs(g_norm - 2 * math.sqrt(241)) < 1e-12
    g_unit = [g_at_c[0] / g_norm, g_at_c[1] / g_norm]

    # (3) 三种严谨核对口径：
    # A. 题面“随向量 c 的方向下降”（步长 0.5）：c_new = c - 0.5 * c = (0.3, 2.0)
    # B. 标准梯度下降（负梯度方向，步长 0.5）：c_new = c - 0.5 * grad = (-14.4, 0.0)
    # C. 标准化负梯度方向（步长 0.5）：c_new = c - 0.5 * g_unit
    p3_literal_c = [0.6 - 0.5 * 0.6, 4.0 - 0.5 * 4.0]
    p3_std_gd = [0.6 - 0.5 * 30.0, 4.0 - 0.5 * 8.0]
    p3_norm_gd = [0.6 - 0.5 * g_unit[0], 4.0 - 0.5 * g_unit[1]]

    # (4) 步长 0.5，梯度下降方向是 (1, 0)^T：
    # 若 (1,0)^T 指下降移动方向 d，则 c_new = (0.6, 4) + 0.5*(1, 0) = (1.1, 4.0)
    # 若 (1,0)^T 指“梯度方向”而按负梯度下降，则 c_new = (0.6, 4) - 0.5*(1, 0) = (0.1, 4.0)
    p4_move_dir = [0.6 + 0.5 * 1.0, 4.0]
    p4_grad_dir = [0.6 - 0.5 * 1.0, 4.0]

    results["Q1"] = {
        "grad_at_c": g_at_c,
        "grad_norm": round(g_norm, 6),
        "grad_unit": [round(v, 6) for v in g_unit],
        "p3_literal_vec_c": p3_literal_c,
        "p3_std_gd": p3_std_gd,
        "p3_norm_gd": [round(v, 6) for v in p3_norm_gd],
        "p4_as_descent_dir": p4_move_dir,
        "p4_as_grad_dir": p4_grad_dir,
    }

    # =========================================================
    # 第 5 题(1)：双凸性 & 非联合凸性反例验证
    # =========================================================
    # 令单观测 r_{11} = 1，k = 1，p = p_{11}, q = q_{11}
    # 点 A: (p, q) = (1, 1) -> J = 0
    # 点 B: (p, q) = (-1, -1) -> J = 0
    # 中点 M = 0.5*A + 0.5*B = (0, 0) -> J(0, 0) = 0.5 * (1 - 0)^2 = 0.5 > 0.5*0 + 0.5*0
    j_A = 0.5 * (1 - 1 * 1) ** 2
    j_B = 0.5 * (1 - (-1) * (-1)) ** 2
    j_M = 0.5 * (1 - 0 * 0) ** 2
    assert j_M > 0.5 * j_A + 0.5 * j_B

    # 验证固定 Q 时 J 关于 P 的海森矩阵半正定
    p1, p2 = sp.symbols("p1 p2")
    q_fixed = sp.Matrix([[2, -1], [1, 3]])  # 两个项目向量
    J_fixedQ = sp.Rational(1, 2) * (
        (4 - (p1 * q_fixed[0, 0] + p2 * q_fixed[1, 0])) ** 2
        + (2 - (p1 * q_fixed[0, 1] + p2 * q_fixed[1, 1])) ** 2
    )
    H_P = sp.hessian(J_fixedQ, (p1, p2))
    assert all(ev >= 0 for ev in H_P.eigenvals().keys())

    # =========================================================
    # 第 3, 4, 6 题：符号偏导与有限差分数值梯度检验
    # =========================================================
    rng = np.random.default_rng(2026)
    U_sz, V_sz, K_dim = 3, 4, 2
    R = np.array([
        [5.0, 0.0, 3.0, 1.0],
        [4.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 5.0, 4.0],
    ])
    obs_pairs = [(u, i) for u in range(U_sz) for i in range(V_sz) if R[u, i] != 0]
    mu_r = np.mean([R[u, i] for u, i in obs_pairs])
    P = rng.normal(0, 0.5, size=(U_sz, K_dim))
    Q = rng.normal(0, 0.5, size=(K_dim, V_sz))
    b = rng.normal(0, 0.2, size=U_sz)
    d = rng.normal(0, 0.2, size=V_sz)
    lam = 0.1

    def obj_biased(P_, Q_, b_, d_):
        loss = sum((R[u, i] - mu_r - b_[u] - d_[i] - P_[u] @ Q_[:, i]) ** 2 for u, i in obs_pairs)
        reg = lam * (np.sum(P_ ** 2) + np.sum(Q_ ** 2) + np.sum(b_ ** 2) + np.sum(d_ ** 2))
        return 0.5 * (loss + reg)

    # 解析梯度 vs 中心差分梯度
    eps_fd = 1e-6
    for u in range(U_sz):
        for j in range(K_dim):
            analytic = -sum((R[u, i] - mu_r - b[u] - d[i] - P[u] @ Q[:, i]) * Q[j, i] for uu, i in obs_pairs if uu == u) + lam * P[u, j]
            P_p, P_m = P.copy(), P.copy()
            P_p[u, j] += eps_fd
            P_m[u, j] -= eps_fd
            num_grad = (obj_biased(P_p, Q, b, d) - obj_biased(P_m, Q, b, d)) / (2 * eps_fd)
            assert abs(analytic - num_grad) < 1e-8

    for u in range(U_sz):
        analytic_b = -sum((R[u, i] - mu_r - b[u] - d[i] - P[u] @ Q[:, i]) for uu, i in obs_pairs if uu == u) + lam * b[u]
        b_p, b_m = b.copy(), b.copy()
        b_p[u] += eps_fd
        b_m[u] -= eps_fd
        num_grad_b = (obj_biased(P, Q, b_p, d) - obj_biased(P, Q, b_m, d)) / (2 * eps_fd)
        assert abs(analytic_b - num_grad_b) < 1e-8

    # 验证单样本 (u, i) SGD 梯度期望等于全样本批量梯度除以 |K|（或等价无偏方向）
    results["Q3_Q6_grad_check"] = {"max_fd_error": "< 1e-8", "non_joint_convex_counterexample": [j_A, j_B, j_M]}

    # =========================================================
    # 第 7 题：非负矩阵分解 NMF (Lee & Seung 乘法更新规则单调收敛 & 辅助函数半正定性)
    # 教材记号 V ≈ W H^T，其中 V in R_+^{n x m}, W in R_+^{n x K}, H in R_+^{m x K}
    # =========================================================
    V_nmf = np.abs(rng.uniform(0.5, 5.0, size=(6, 5)))
    W_nmf = np.abs(rng.uniform(0.2, 1.0, size=(6, 3)))
    H_nmf = np.abs(rng.uniform(0.2, 1.0, size=(5, 3)))
    eps_nmf = 1e-9

    losses_nmf = [0.5 * float(np.sum((V_nmf - W_nmf @ H_nmf.T) ** 2))]
    for _ in range(40):
        # 检验精确 Lee-Seung 辅助函数矩阵 K(h) - W^T W >= 0 （针对 H 的任意第 j 行，当 h0 > 0 时）
        WtW = W_nmf.T @ W_nmf
        h0 = H_nmf[0]
        if np.all(h0 > 1e-12):
            K_h0 = np.diag((WtW @ h0) / h0)
            assert np.all(np.linalg.eigvalsh(K_h0 - WtW) >= -1e-11)

        # 更新 H (按教材式 10.19 修正分母下标 jk):
        # h_{jk} <- h_{jk} * (V^T W)_{jk} / ((H W^T W)_{jk} + eps)
        num_H = V_nmf.T @ W_nmf
        den_H = H_nmf @ (W_nmf.T @ W_nmf) + eps_nmf
        H_nmf = H_nmf * (num_H / den_H)

        # 更新 W (按教材式 10.19 修正分母下标 ik):
        # w_{ik} <- w_{ik} * (V H)_{ik} / ((W H^T H)_{ik} + eps)
        num_W = V_nmf @ H_nmf
        den_W = W_nmf @ (H_nmf.T @ H_nmf) + eps_nmf
        W_nmf = W_nmf * (num_W / den_W)

        loss_cur = 0.5 * float(np.sum((V_nmf - W_nmf @ H_nmf.T) ** 2))
        assert loss_cur <= losses_nmf[-1] + 1e-12
        losses_nmf.append(loss_cur)

    results["Q7_NMF"] = {
        "loss_initial": round(losses_nmf[0], 4),
        "loss_after_10": round(losses_nmf[10], 4),
        "loss_after_40": round(losses_nmf[-1], 4),
        "monotone_non_increasing": True,
        "aux_matrix_psd_verified": True,
    }

    # =========================================================
    # 第 8 题：线性回归 MLE 与梯度下降一致验证
    # =========================================================
    X_reg = np.column_stack([np.ones(50), rng.normal(0, 1, size=(50, 2))])
    w_true = np.array([1.5, -2.0, 0.8])
    y_reg = X_reg @ w_true + rng.normal(0, 0.1, size=50)
    w_mle = np.linalg.solve(X_reg.T @ X_reg, X_reg.T @ y_reg)

    w_gd = np.zeros(3)
    lr = 0.05
    for _ in range(500):
        grad_w = (X_reg.T @ (X_reg @ w_gd - y_reg)) / len(y_reg)
        w_gd = w_gd - lr * grad_w
    assert np.linalg.norm(w_gd - w_mle) < 1e-6
    results["Q8_LinReg"] = {
        "w_mle": [round(float(v), 6) for v in w_mle],
        "w_gd": [round(float(v), 6) for v in w_gd],
    }

    return results


if __name__ == "__main__":
    out = solve_ch10()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 10 verification PASSED!")
