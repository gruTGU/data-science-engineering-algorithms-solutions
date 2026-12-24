# -*- coding: utf-8 -*-
"""
第 9 章《奇异值分解与主成分分析》习题 Python 验算与做题步骤留档
覆盖第 1–12 题：SVD、协方差矩阵与 PCA (严格采用教材式 9.5 分母 n-1)、特征值分解、
可对角化判定、A^T A 与 A A^T 共同正特征值、A^10 幂次求解。
"""

import json
import math
import numpy as np
import sympy as sp


def solve_ch09():
    results = {}

    # =========================================================
    # 第 1 题：A = [[1, 1], [2, 2], [0, 0]] 的奇异值与奇异值分解
    # =========================================================
    A1 = sp.Matrix([[1, 1], [2, 2], [0, 0]])
    AtA1 = A1.T * A1  # [[5, 5], [5, 5]] -> eigenvalues 10, 0
    assert AtA1 == sp.Matrix([[5, 5], [5, 5]])
    s1 = sp.sqrt(10)
    U1 = sp.Matrix([
        [1 / sp.sqrt(5), -2 / sp.sqrt(5), 0],
        [2 / sp.sqrt(5), 1 / sp.sqrt(5), 0],
        [0, 0, 1],
    ])
    Sigma1 = sp.Matrix([
        [s1, 0],
        [0, 0],
        [0, 0],
    ])
    V1 = sp.Matrix([
        [1 / sp.sqrt(2), -1 / sp.sqrt(2)],
        [1 / sp.sqrt(2), 1 / sp.sqrt(2)],
    ])
    assert sp.simplify(U1.T * U1) == sp.eye(3)
    assert sp.simplify(V1.T * V1) == sp.eye(2)
    assert sp.simplify(U1 * Sigma1 * V1.T - A1) == sp.zeros(3, 2)
    results["Q1"] = {
        "singular_values": ["sqrt(10) (~3.162278)", "0"],
        "s1_float": round(float(s1.evalf()), 6),
    }

    # =========================================================
    # 第 2, 9, 10 题：表 9.4 与表 9.6 同一三维数据集（3 个样本，3 维）
    #   x = [1, -1, 4], y = [2, 1, 3], z = [1, 3, -1]
    # 严格按教材式 (9.5) 与算法 9.1 使用样本协方差分母 n - 1 = 2
    # =========================================================
    X_raw = sp.Matrix([
        [1, -1, 4],
        [2, 1, 3],
        [1, 3, -1],
    ])  # 每行为一个特征维度，每列为一个样本 (d=3, n=3)
    means2 = [sum(X_raw.row(i)) / sp.Integer(3) for i in range(3)]
    assert means2 == [sp.Rational(4, 3), sp.Integer(2), sp.Integer(1)]
    Y2 = sp.Matrix(3, 3, lambda i, j: X_raw[i, j] - means2[i])
    Sigma2 = (Y2 * Y2.T) / sp.Integer(2)  # 分母 n - 1 = 2
    expected_Sigma2 = sp.Matrix([
        [sp.Rational(19, 3), sp.Rational(5, 2), -5],
        [sp.Rational(5, 2), 1, -2],
        [-5, -2, 4],
    ])
    assert Sigma2 == expected_Sigma2

    # 数值特征值与主成分（及投影）
    Sigma2_np = np.array(Sigma2.tolist(), dtype=float)
    evals2, evecs2 = np.linalg.eigh(Sigma2_np)
    idx2 = np.argsort(evals2)[::-1]
    evals2 = evals2[idx2]
    evecs2 = evecs2[:, idx2]
    # 统一符号约定：首非零分量为正
    for j in range(3):
        if evecs2[0, j] < 0:
            evecs2[:, j] *= -1
    assert abs(evals2[2]) < 1e-12  # 3个样本中心化后秩<=2，lambda_3 = 0
    total_var2 = float(np.sum(evals2))
    ratios2 = [float(v / total_var2) for v in evals2]
    Y2_np = np.array(Y2.tolist(), dtype=float)
    proj_1d = evecs2[:, :1].T @ Y2_np
    proj_2d = evecs2[:, :2].T @ Y2_np

    # 也附上总体协方差（分母 n=3）对照（特征向量完全相同，特征值乘以 2/3）
    Sigma2_pop_np = Sigma2_np * (2.0 / 3.0)
    evals2_pop = np.sort(np.linalg.eigvalsh(Sigma2_pop_np))[::-1]

    results["Q2_Q9_Q10"] = {
        "means": [str(m) for m in means2],
        "cov_sample_n_minus_1": [[str(Sigma2[i, j]) for j in range(3)] for i in range(3)],
        "cov_sample_float": np.round(Sigma2_np, 6).tolist(),
        "eigenvalues": [round(float(v), 6) for v in evals2],
        "explained_variance_ratio": [round(r, 6) for r in ratios2],
        "principal_axes_cols": np.round(evecs2, 6).tolist(),
        "proj_1d": np.round(proj_1d, 6).tolist(),
        "proj_2d": np.round(proj_2d, 6).tolist(),
        "eigenvalues_pop_n_note": [round(float(v), 6) for v in evals2_pop],
    }

    # =========================================================
    # 第 3 题：A = [[0, 2, 4], [1/2, 0, 2], [1/4, 1/2, 0]] 的特征值分解
    # =========================================================
    A3 = sp.Matrix([
        [0, 2, 4],
        [sp.Rational(1, 2), 0, 2],
        [sp.Rational(1, 4), sp.Rational(1, 2), 0],
    ])
    x_sym = sp.Symbol("x")
    cp3 = sp.factor(A3.charpoly(x_sym).as_expr())
    # (x - 2)(x + 1)^2
    assert sp.expand(cp3 - (x_sym - 2) * (x_sym + 1) ** 2) == 0
    ns3_2 = (A3 - 2 * sp.eye(3)).nullspace()
    ns3_m1 = (A3 + sp.eye(3)).nullspace()
    assert len(ns3_2) == 1 and len(ns3_m1) == 2
    P3 = sp.Matrix.hstack(ns3_2[0], ns3_m1[0], ns3_m1[1])
    D3 = sp.diag(2, -1, -1)
    assert P3.det() != 0
    assert sp.simplify(P3 * D3 * P3.inv() - A3) == sp.zeros(3, 3)
    results["Q3"] = {
        "charpoly": str(cp3),
        "P": [[str(P3[i, j]) for j in range(3)] for i in range(3)],
        "D": [2, -1, -1],
    }

    # =========================================================
    # 第 6 题（定理 9.4）：A^T A 与 A A^T 具有相同非零正特征值验证
    # =========================================================
    rng = np.random.default_rng(2026)
    A_rect = rng.normal(size=(5, 3))
    ev_ata = np.sort(np.linalg.eigvalsh(A_rect.T @ A_rect))[::-1]
    ev_aat = np.sort(np.linalg.eigvalsh(A_rect @ A_rect.T))[::-1]
    assert np.allclose(ev_ata[:3], ev_aat[:3], atol=1e-10)
    assert np.allclose(ev_aat[3:], 0.0, atol=1e-10)

    # =========================================================
    # 第 7 题：判断 A, B 是否可对角化
    # =========================================================
    A7 = sp.Matrix([[1, -1], [3, -3]])
    B7 = sp.Matrix([[2, 0, 0], [0, 5, -2], [0, 6, -2]])
    # A7: trace = -2, det = 0 -> eigenvalues 0, -2 (不同特征值 -> 可对角化)
    assert A7.is_diagonalizable()
    # B7: charpoly (x-2)((x-5)(x+2)+12) = (x-2)(x^2-3x+2) = (x-2)^2(x-1)
    # 检查 lambda=2 的几何重数：rank(B7 - 2I) = rank([[0,0,0],[0,3,-2],[0,6,-4]]) = 1 -> 几何重数 3 - 1 = 2 == 代数重数 2！
    assert B7.is_diagonalizable()
    P_A7, D_A7 = A7.diagonalize()
    P_B7, D_B7 = B7.diagonalize()
    assert sp.simplify(P_A7 * D_A7 * P_A7.inv() - A7) == sp.zeros(2, 2)
    assert sp.simplify(P_B7 * D_B7 * P_B7.inv() - B7) == sp.zeros(3, 3)
    results["Q7"] = {
        "A_diagonalizable": True,
        "A_eigenvalues": [0, -2],
        "B_diagonalizable": True,
        "B_eigenvalues": [2, 2, 1],
        "B_rank_B_minus_2I": int((B7 - 2 * sp.eye(3)).rank()),
    }

    # =========================================================
    # 第 8 题：表 9.5 数据集协方差与相关性（n = 5，分母 n - 1 = 4）
    # =========================================================
    X8 = [10, 39, 19, 23, 48]
    Y8 = [43, 13, 32, 21, 20]
    mx8 = sp.Rational(sum(X8), 5)  # 139/5 = 27.8
    my8 = sp.Rational(sum(Y8), 5)  # 129/5 = 25.8
    sxy8 = sum((x - mx8) * (y - my8) for x, y in zip(X8, Y8))
    sxx8 = sum((x - mx8) ** 2 for x in X8)
    syy8 = sum((y - my8) ** 2 for y in Y8)
    cov8 = sxy8 / 4
    varx8 = sxx8 / 4
    vary8 = syy8 / 4
    corr8 = float(cov8 / sp.sqrt(varx8 * vary8))
    assert cov8 == sp.Rational(-2991, 20)  # -149.55
    assert abs(float(cov8) - float(np.cov(X8, Y8, ddof=1)[0, 1])) < 1e-12
    assert abs(corr8 - np.corrcoef(X8, Y8)[0, 1]) < 1e-12
    results["Q8"] = {
        "mean_X": float(mx8), "mean_Y": float(my8),
        "cov_sample": float(cov8), "var_X": float(varx8), "var_Y": float(vary8),
        "pearson_r": round(corr8, 6),
        "cov_pop_n_note": float(sxy8 / 5),
    }

    # =========================================================
    # 第 11 题：对 X^T X 特征分解实现 PCA 降维等价性验证
    # 设 X in R^{d x m} 为已中心化矩阵（列为样本）
    # =========================================================
    X_c = Y2_np  # 3x3，再试一个 d=5, m=4 高维少样本情形
    X_hi = rng.normal(size=(6, 4))
    X_hi -= X_hi.mean(axis=1, keepdims=True)
    # 方法一：C = X X^T / (m-1) 特征分解得左特征向量 U
    evals_xxt, U_xxt = np.linalg.eigh(X_hi @ X_hi.T)
    idx_hi = np.argsort(evals_xxt)[::-1][:2]
    U_k = U_xxt[:, idx_hi]
    Z_std = U_k.T @ X_hi  # (2, 4)

    # 方法二：对 X^T X 特征分解（右奇异向量 V）
    evals_xtx, V_xtx = np.linalg.eigh(X_hi.T @ X_hi)
    idx_v = np.argsort(evals_xtx)[::-1][:2]
    sig_k = np.sqrt(evals_xtx[idx_v])
    V_k = V_xtx[:, idx_v]
    # 恢复左奇异向量 u_i = X v_i / sigma_i，及投影 Z = diag(sig_k) @ V_k.T
    U_rec = (X_hi @ V_k) / sig_k
    Z_via_xtx = U_rec.T @ X_hi  # = np.diag(sig_k) @ V_k.T
    assert np.allclose(np.diag(sig_k) @ V_k.T, Z_via_xtx, atol=1e-10)
    # 比较两种降维矩阵的 Gram 矩阵 Z^T Z（消除符号自由度）
    assert np.allclose(Z_std.T @ Z_std, Z_via_xtx.T @ Z_via_xtx, atol=1e-10)

    # =========================================================
    # 第 12 题：A = [[1, 0], [1, -2]], 求 A^10
    # =========================================================
    A12 = sp.Matrix([[1, 0], [1, -2]])
    P12, D12 = A12.diagonalize()
    A12_pow10_diag = sp.simplify(P12 * (D12 ** 10) * P12.inv())
    A12_pow10_direct = A12 ** 10
    assert A12_pow10_diag == A12_pow10_direct == sp.Matrix([[1, 0], [-341, 1024]])
    results["Q12"] = {"A_10": [[1, 0], [-341, 1024]]}

    return results


if __name__ == "__main__":
    out = solve_ch09()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 9 verification PASSED!")
