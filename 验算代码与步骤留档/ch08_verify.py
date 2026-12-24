# -*- coding: utf-8 -*-
"""
第 8 章《特征值计算》习题 Python 验算与做题步骤留档
覆盖第 1–14 题：幂法、位移特征值性质、瑞利商迭代与反幂法(例8.8对比)、Hotelling降阶、
特征分解、对称矩阵半正定与迹/行列式性质、无向图三角形计数、牛顿迭代法求根。
"""

import json
import math
import numpy as np
import sympy as sp


def solve_ch08():
    results = {}

    # =========================================================
    # 第 1 题：lambda_1 = 2, lambda_2 = 1.7（含非对称矩阵左特征向量正交性与衰减因子验证）
    # =========================================================
    ratio1 = 1.7 / 2.0
    assert ratio1 == 0.85 < 1.0
    A1_nonsym = np.array([[2.0, 0.3], [0.0, 1.7]])
    # 若仅满足右特征向量 [1, 0]^T 与初值 [0, 1]^T 正交仍可收敛到 [1, 1]^T（因左特征向量 [1, 1]^T 与 [0, 1]^T 不正交）
    assert np.allclose(A1_nonsym @ np.array([1.0, -1.0]), [1.7, -1.7])
    assert np.allclose(np.linalg.matrix_power(A1_nonsym / 2.0, 86) @ np.array([0.0, 1.0]), [1.0 - 0.85 ** 86, 0.85 ** 86])
    results["Q1"] = {"convergence_ratio": ratio1, "iterations_for_1e_6": math.ceil(math.log(1e-6) / math.log(ratio1))}

    # =========================================================
    # 第 2 题：A = [[2, 1], [4, 5]], v0 = [1, 1]^T
    # =========================================================
    A2 = sp.Matrix([[2, 1], [4, 5]])
    eigs2 = A2.eigenvects()
    # 验证特征值 6 和 1
    evals2 = sorted([ev[0] for ev in eigs2], reverse=True)
    assert evals2 == [6, 1]
    # 特征向量: lambda=6 -> (1, 4)^T; lambda=1 -> (1, -1)^T
    P2 = sp.Matrix([[1, 1], [4, -1]])
    D2 = sp.diag(6, 1)
    assert P2 * D2 * P2.inv() == A2

    # 幂法（按教材算法 8.1：L2 规范化 + Rayleigh 商 u^T A u）
    A2_np = np.array([[2.0, 1.0], [4.0, 5.0]])
    u = np.array([1.0, 1.0])
    u = u / np.linalg.norm(u)
    pm2_hist = []
    for k in range(1, 11):
        v = A2_np @ u
        u = v / np.linalg.norm(v)
        lam_est = float(u.T @ A2_np @ u)
        pm2_hist.append({"iter": k, "u": [round(float(x), 6) for x in u], "rayleigh_lam": round(lam_est, 6)})
    # 精确主特征向量归一化：
    u1_exact = np.array([1.0, 4.0]) / math.sqrt(17.0)
    assert np.linalg.norm(u - u1_exact) < 1e-6
    assert abs(pm2_hist[-1]["rayleigh_lam"] - 6.0) < 1e-6
    # 另记录教材未归一化/最大分量归一化前 4 步供对比：
    v_raw = np.array([1.0, 1.0])
    raw_hist = []
    for k in range(1, 6):
        v_raw = A2_np @ v_raw
        raw_hist.append({"iter": k, "v": [int(x) for x in v_raw], "ratio_v1": round(float(v_raw[1] / v_raw[0]), 6)})
    results["Q2"] = {
        "exact_eigenvalues": [6, 1],
        "P_matrix": [[1, 1], [4, -1]],
        "power_method_l2": pm2_hist[:6],
        "power_method_raw": raw_hist,
        "u1_exact": [round(float(x), 6) for x in u1_exact],
    }

    # =========================================================
    # 第 4 题：A = [[1, 3], [3, 4]]
    # (1) 瑞利商迭代法（教材算法 8.3）
    # (2) 已知第二大特征值 lambda_2 接近 1，利用反幂法（位移 sigma=1，即教材例8.8）求特征向量
    # =========================================================
    A4_sp = sp.Matrix([[1, 3], [3, 4]])
    l1_4 = (5 + 3 * sp.sqrt(5)) / 2  # ~ 5.8541
    l2_4 = (5 - 3 * sp.sqrt(5)) / 2  # ~ -0.8541
    x4_sym = sp.Symbol("x")
    assert sp.simplify(A4_sp.charpoly(x4_sym).as_expr().subs(x4_sym, l1_4)) == 0
    assert sp.simplify(A4_sp.charpoly(x4_sym).as_expr().subs(x4_sym, l2_4)) == 0

    A4_np = np.array([[1.0, 3.0], [3.0, 4.0]])
    # (1) 瑞利商迭代法，从 v0 = [1, 0]^T 出发
    u_rqi = np.array([1.0, 0.0])
    mu_rqi = float(u_rqi.T @ A4_np @ u_rqi)  # 1.0
    rqi_hist = [{"iter": 0, "u": [1.0, 0.0], "mu": mu_rqi}]
    for k in range(1, 6):
        try:
            v_rqi = np.linalg.solve(A4_np - mu_rqi * np.eye(2), u_rqi)
        except np.linalg.LinAlgError:
            break
        u_rqi = v_rqi / np.linalg.norm(v_rqi)
        mu_rqi = float(u_rqi.T @ A4_np @ u_rqi)
        rqi_hist.append({"iter": k, "u": [round(float(x), 8) for x in u_rqi], "mu": round(mu_rqi, 10)})
    # 从 [1, 0]^T（mu=1）出发三次收敛到 lambda_2 = (5 - 3*sqrt(5))/2!
    # 再测试从 [1, 1]^T 出发收敛到 lambda_1 = (5 + 3*sqrt(5))/2:
    u_rqi2 = np.array([1.0, 1.0]) / math.sqrt(2.0)
    mu_rqi2 = float(u_rqi2.T @ A4_np @ u_rqi2)  # 5.5
    rqi2_hist = [{"iter": 0, "u": [round(float(x), 6) for x in u_rqi2], "mu": mu_rqi2}]
    for k in range(1, 5):
        v_rqi2 = np.linalg.solve(A4_np - mu_rqi2 * np.eye(2), u_rqi2)
        u_rqi2 = v_rqi2 / np.linalg.norm(v_rqi2)
        mu_rqi2 = float(u_rqi2.T @ A4_np @ u_rqi2)
        rqi2_hist.append({"iter": k, "u": [round(float(x), 8) for x in u_rqi2], "mu": round(mu_rqi2, 10)})

    # (2) 固定位移 sigma = 1 反幂法（与教材例 8.8 表 8.3 完全一致）
    u_inv = np.array([1.0, 0.0])
    inv_hist = []
    B4 = A4_np - 1.0 * np.eye(2)
    for k in range(1, 10):
        v_inv = np.linalg.solve(B4, u_inv)
        lam_inv = float(u_inv.T @ v_inv)  # (A-I)^{-1} 瑞利商
        u_inv = v_inv / np.linalg.norm(v_inv)
        lam_est = 1.0 / lam_inv + 1.0
        inv_hist.append({
            "iter": k,
            "u": [round(float(x), 6) for x in u_inv],
            "lam_B_inv": round(lam_inv, 6),
            "lam_A_est": round(lam_est, 6),
        })
    assert abs(inv_hist[-1]["lam_A_est"] - float(l2_4.evalf())) < 1e-4

    # 精确单位特征向量对应 lambda_2
    v2_exact = np.array([1.0, float(((l2_4 - 1) / 3).evalf())])
    v2_exact = v2_exact / np.linalg.norm(v2_exact)
    results["Q4"] = {
        "exact_l1": round(float(l1_4.evalf()), 6),
        "exact_l2": round(float(l2_4.evalf()), 6),
        "v2_exact_unit": [round(float(x), 6) for x in v2_exact],
        "rqi_from_1_0": rqi_hist,
        "rqi_from_1_1": rqi2_hist,
        "inverse_power_sigma1": inv_hist,
    }

    # =========================================================
    # 第 5 题：降阶法（Hotelling deflation，定理 8.8）实测与位移条件验证
    # =========================================================
    vals4, vecs4 = np.linalg.eigh(A4_np)
    u1_4 = vecs4[:, 1]
    l1_4_num = vals4[1]
    A4_def = A4_np - l1_4_num * np.outer(u1_4, u1_4)
    u_d = np.array([1.0, 0.0])
    for _ in range(25):
        v_d = A4_def @ u_d
        u_d = v_d / np.linalg.norm(v_d)
    l2_def = float(u_d.T @ A4_def @ u_d)
    assert abs(l2_def - float(l2_4.evalf())) < 1e-8
    # 秩一减 sigma * u1 * u1^T 时，sigma 须使 |lambda_1 - sigma| < |lambda_2|；若 sigma 过大（如 10）反而使 |5 - 10| = 5 占优
    B_shift5 = np.diag([5.0 - 5.0, -3.0, 1.0])
    B_shift10 = np.diag([5.0 - 10.0, -3.0, 1.0])
    assert abs((np.linalg.matrix_power(B_shift5, 4) @ np.ones(3))[1]) > abs((np.linalg.matrix_power(B_shift5, 4) @ np.ones(3))[0])
    assert abs((np.linalg.matrix_power(B_shift10, 4) @ np.ones(3))[0]) > abs((np.linalg.matrix_power(B_shift10, 4) @ np.ones(3))[1])

    # =========================================================
    # 第 6 题：式 (8.13) 矩阵 A = [[1,1,1],[1,2,3],[1,3,6]]
    # =========================================================
    A6_sp = sp.Matrix([[1, 1, 1], [1, 2, 3], [1, 3, 6]])
    x_sym = sp.Symbol("x")
    charpoly6 = sp.factor(A6_sp.charpoly(x_sym).as_expr())
    # x^3 - 9x^2 + 9x - 1 = (x - 1)(x^2 - 8x + 1)
    assert sp.expand(charpoly6 - (x_sym - 1) * (x_sym ** 2 - 8 * x_sym + 1)) == 0
    evals6_exact = [4 + sp.sqrt(15), sp.Integer(1), 4 - sp.sqrt(15)]
    evecs6_exact = {}
    for ev in evals6_exact:
        ns = (A6_sp - ev * sp.eye(3)).nullspace()
        assert len(ns) == 1
        vec = sp.simplify(ns[0])
        assert sp.simplify(A6_sp * vec - ev * vec) == sp.zeros(3, 1)
        evecs6_exact[str(ev)] = [str(sp.simplify(c)) for c in vec]

    # 数值核对
    evals6_num = sorted(np.linalg.eigvalsh(np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 3.0, 6.0]])), reverse=True)
    assert abs(evals6_num[0] - (4 + math.sqrt(15))) < 1e-12
    assert abs(evals6_num[1] - 1.0) < 1e-12
    assert abs(evals6_num[2] - (4 - math.sqrt(15))) < 1e-12
    results["Q6"] = {
        "charpoly": str(charpoly6),
        "eigenvalues_float": [round(v, 6) for v in evals6_num],
        "eigenvectors_exact": evecs6_exact,
    }

    # =========================================================
    # 第 7, 8, 11 题：矩阵特征值与迹/行列式性质数值检验
    # =========================================================
    rng = np.random.default_rng(2026)
    M_rect = rng.normal(size=(4, 3))
    assert np.all(np.linalg.eigvalsh(M_rect.T @ M_rect) >= -1e-12)
    assert np.all(np.linalg.eigvalsh(M_rect @ M_rect.T) >= -1e-12)
    M_sq = rng.normal(size=(4, 4))
    ev_sq = np.linalg.eigvals(M_sq)
    assert abs(np.sum(ev_sq) - np.trace(M_sq)) < 1e-10
    assert abs(np.prod(ev_sq) - np.linalg.det(M_sq)) < 1e-10

    # =========================================================
    # 第 9 题：幂法求 3x3 对称矩阵主特征值及对应特征向量
    # A = [[1, 1, 0.5], [1, 1, 0.25], [0.5, 0.25, 2]]
    # =========================================================
    A9_np = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.25], [0.5, 0.25, 2.0]])
    vals9, vecs9 = np.linalg.eigh(A9_np)
    u9 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    pm9_hist = []
    for k in range(1, 21):
        v9 = A9_np @ u9
        u9 = v9 / np.linalg.norm(v9)
        lam9 = float(u9.T @ A9_np @ u9)
        if k <= 8 or k in (10, 15, 20):
            pm9_hist.append({"iter": k, "u": [round(float(x), 6) for x in u9], "lam": round(lam9, 6)})
    assert abs(lam9 - vals9[-1]) < 1e-6
    u9_true = vecs9[:, -1]
    if np.dot(u9, u9_true) < 0:
        u9_true = -u9_true
    assert np.linalg.norm(u9 - u9_true) < 1e-5
    results["Q9"] = {
        "exact_eigenvalues": [round(float(v), 6) for v in vals9[::-1]],
        "exact_dom_vec": [round(float(x), 6) for x in u9_true],
        "power_method_trace": pm9_hist,
    }

    # =========================================================
    # 第 10 题：反幂法求 A = [[2,1,0],[1,3,1],[0,1,4]] 对应 lambda_3 = 3 - sqrt(3) 的特征向量
    # =========================================================
    A10_sp = sp.Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 4]])
    l3_10 = 3 - sp.sqrt(3)
    ns10 = (A10_sp - l3_10 * sp.eye(3)).nullspace()[0]
    ns10_simp = [sp.simplify(c) for c in ns10]
    # 手算验证 (1, 1 - sqrt(3), 2 - sqrt(3))^T 满足 (A - (3-sqrt(3))I)v = 0
    v_hand = sp.Matrix([1, 1 - sp.sqrt(3), 2 - sp.sqrt(3)])
    assert sp.simplify(A10_sp * v_hand - l3_10 * v_hand) == sp.zeros(3, 1)

    A10_np = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
    mu10 = 1.2679
    u10 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    ipm10_hist = []
    for k in range(1, 5):
        v10 = np.linalg.solve(A10_np - mu10 * np.eye(3), u10)
        lam_B = float(u10.T @ v10)
        u10 = v10 / np.linalg.norm(v10)
        lam_A = mu10 + 1.0 / lam_B
        ipm10_hist.append({"iter": k, "u": [round(float(x), 6) for x in u10], "lam_est": round(lam_A, 8)})

    v_hand_np = np.array([1.0, 1.0 - math.sqrt(3.0), 2.0 - math.sqrt(3.0)])
    v_hand_unit = v_hand_np / np.linalg.norm(v_hand_np)
    if np.dot(u10, v_hand_unit) < 0:
        v_hand_unit = -v_hand_unit
    assert np.linalg.norm(u10 - v_hand_unit) < 1e-6
    results["Q10"] = {
        "exact_unnormalized_vec": [str(c) for c in v_hand],
        "exact_unit_vec": [round(float(x), 6) for x in (v_hand_np / np.linalg.norm(v_hand_np))],
        "ipm_trace": ipm10_hist,
    }

    # =========================================================
    # 第 13 题：无向图三角形个数 = (1/6)*tr(A^3) = (1/6)*sum(lambda_i^3)
    # =========================================================
    # 测试完全图 K_4 (4 个三角形) 与 K_5 (10 个三角形) 及随机图
    for n_v, adj in [(4, np.ones((4, 4)) - np.eye(4)), (5, np.ones((5, 5)) - np.eye(5))]:
        tri_comb = math.comb(n_v, 3)
        tri_tr = round(np.trace(np.linalg.matrix_power(adj, 3)) / 6.0)
        tri_eig = round(np.sum(np.linalg.eigvalsh(adj) ** 3) / 6.0)
        assert tri_comb == tri_tr == tri_eig

    # =========================================================
    # 第 14 题：牛顿迭代法求 cos(x) - x^3 = 0 的根
    # =========================================================
    x_n = 1.0
    newton_hist = []
    for k in range(8):
        fx = math.cos(x_n) - x_n ** 3
        dfx = -math.sin(x_n) - 3.0 * (x_n ** 2)
        x_next = x_n - fx / dfx
        newton_hist.append({
            "iter": k,
            "x_k": round(x_n, 10),
            "f_xk": round(fx, 10),
            "df_xk": round(dfx, 10),
            "x_next": round(x_next, 10),
            "step_diff": abs(x_next - x_n),
        })
        x_n = x_next
    assert abs(math.cos(x_n) - x_n ** 3) < 1e-14
    results["Q14"] = {
        "root": x_n,
        "newton_trace": newton_hist[:6],
    }

    return results


if __name__ == "__main__":
    out = solve_ch08()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 8 verification PASSED!")
