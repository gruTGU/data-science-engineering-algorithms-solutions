# -*- coding: utf-8 -*-
"""
第 6 章《EM 算法》习题 Python 验算与做题步骤留档
覆盖第 2–8 题：SymPy 符号求 MLE 与二阶导凹性验证，以及 1D 异方差/同方差 GMM 的 EM 单调收敛验证。
"""

import json
import math
import random
import numpy as np
import sympy as sp


def solve_ch06():
    results = {}

    # =========================================================
    # 第 2 题：几何分布 P(X=k) = p(1-p)^{k-1}
    # =========================================================
    p, S, n = sp.symbols("p S n", positive=True)
    logL2 = n * sp.ln(p) + (S - n) * sp.ln(1 - p)
    d1_2 = sp.simplify(sp.diff(logL2, p))
    mle2 = sp.solve(d1_2, p)[0]
    d2_2 = sp.simplify(sp.diff(d1_2, p))
    assert sp.simplify(mle2 - n / S) == 0
    # 当 p = n/S 且 S >= n 时，二阶导数 < 0
    d2_at_opt = sp.simplify(d2_2.subs(p, n / S))
    assert sp.simplify(d2_at_opt.subs({n: 10, S: 25})) < 0
    results["Q2"] = {"mle": str(mle2)}

    # =========================================================
    # 第 3 题：指数分布 f(x) = lam * exp(-lam * x)
    # =========================================================
    lam = sp.Symbol("lam", positive=True)
    logL3 = n * sp.ln(lam) - lam * S
    d1_3 = sp.diff(logL3, lam)
    mle3 = sp.solve(d1_3, lam)[0]
    d2_3 = sp.diff(d1_3, lam)
    assert sp.simplify(mle3 - n / S) == 0
    assert sp.simplify(d2_3.subs({n: 10, lam: 0.5})) < 0
    results["Q3"] = {"mle": str(mle3)}

    # =========================================================
    # 第 4 题：Gamma(alpha, beta)，alpha 已知，求 beta 的 MLE
    # f(x) = beta^alpha / Gamma(alpha) * x^{alpha-1} * exp(-beta * x)
    # =========================================================
    alpha, beta = sp.symbols("alpha beta", positive=True)
    logL4 = n * alpha * sp.ln(beta) - beta * S  # 省略与 beta 无关项
    d1_4 = sp.diff(logL4, beta)
    mle4 = sp.solve(d1_4, beta)[0]
    d2_4 = sp.diff(d1_4, beta)
    assert sp.simplify(mle4 - n * alpha / S) == 0
    assert sp.simplify(d2_4.subs({n: 10, alpha: 2, beta: 1})) < 0
    results["Q4"] = {"mle": str(mle4)}

    # =========================================================
    # 第 5 题：Beta(alpha, 1) 密度 f(x|alpha) = Gamma(alpha+1)/(Gamma(alpha)Gamma(1)) * x^{alpha-1} = alpha * x^{alpha-1}
    # =========================================================
    # Gamma(alpha+1)/(Gamma(alpha)*Gamma(1)) = alpha
    assert sp.simplify(sp.gamma(alpha + 1) / (sp.gamma(alpha) * sp.gamma(1)) - alpha) == 0
    sum_lnx = sp.Symbol("L_sum", negative=True)  # sum_{i=1}^n ln(x_i) < 0 (因 x_i in (0, 1])
    logL5 = n * sp.ln(alpha) + (alpha - 1) * sum_lnx
    mle5 = sp.solve(sp.diff(logL5, alpha), alpha)[0]
    assert sp.simplify(mle5 + n / sum_lnx) == 0
    results["Q5"] = {"simplified_density": "alpha * x**(alpha - 1)", "mle": "-n / sum(ln(x_i))"}

    # =========================================================
    # 第 6 题：离散分布四分类估计
    # 观测样本：(3, 0, 2, 1, 3, 2, 1, 0, 2, 1)
    # =========================================================
    obs6 = [3, 0, 2, 1, 3, 2, 1, 0, 2, 1]
    cnt6 = {v: obs6.count(v) for v in range(4)}
    assert cnt6 == {0: 2, 1: 3, 2: 3, 3: 2}
    theta = sp.Symbol("theta", positive=True)
    logL6 = (cnt6[0] + cnt6[1]) * sp.ln(theta) + (cnt6[2] + cnt6[3]) * sp.ln(1 - theta)
    mle6 = sp.solve(sp.diff(logL6, theta), theta)[0]
    d2_6 = sp.diff(logL6, theta, 2).subs(theta, mle6)
    assert mle6 == sp.Rational(1, 2)
    assert float(d2_6) < 0
    results["Q6"] = {"counts": cnt6, "mle_theta": str(mle6), "mle_theta_float": float(mle6)}

    # =========================================================
    # 第 7 & 8 题：1D GMM EM 算法验证（异方差 vs 同方差）
    # =========================================================
    rng = np.random.default_rng(2026)
    # 生成两组混合样本（L = 2）
    z_true = rng.choice([0, 1], size=300, p=[0.4, 0.6])
    x_data = np.where(z_true == 0, rng.normal(-2.0, 0.8, 300), rng.normal(2.5, 1.4, 300))

    def norm_pdf(x, mu, var):
        return (1.0 / np.sqrt(2.0 * np.pi * var)) * np.exp(-0.5 * ((x - mu) ** 2) / var)

    def run_em(x, L=2, tied_var=False, max_iter=40):
        n_obs = len(x)
        pi = np.array([0.5, 0.5])
        mu = np.array([-1.0, 1.0])
        var = np.array([1.0, 1.0])
        lls = []
        for it in range(max_iter + 1):
            # 在对数域计算边际密度与对数似然（含第 40 次更新之后的状态）
            log_terms = np.log(pi)[None, :] - 0.5 * (
                np.log(2.0 * np.pi * var)[None, :] + ((x[:, None] - mu[None, :]) ** 2) / var[None, :]
            )
            log_marg = np.logaddexp.reduce(log_terms, axis=1)
            lls.append(float(np.sum(log_marg)))
            if it == max_iter:
                break
            gamma = np.exp(log_terms - log_marg[:, None])  # (n, L)
            nk = gamma.sum(axis=0)
            pi = nk / n_obs
            mu = (x @ gamma) / nk
            if tied_var:
                pooled = np.sum(gamma * ((x[:, None] - mu[None, :]) ** 2)) / n_obs
                var = np.full(L, pooled)
            else:
                var = np.sum(gamma * ((x[:, None] - mu[None, :]) ** 2), axis=0) / nk
        return pi, mu, var, lls

    # 同均值对称初值是 EM 的不动点但未必是局部极大值（反例验证：s=0 处对称但 ll(0.1) > ll(0.0)）
    def sym_ll(s):
        v = 1.0 - s * s
        return -math.log(v) + 2.0 * math.log(
            0.5 * (math.exp(-((1.0 - s) ** 2) / (2.0 * v)) + math.exp(-((1.0 + s) ** 2) / (2.0 * v)))
        )
    assert sym_ll(0.1) > sym_ll(0.0)

    pi7, mu7, var7, ll7 = run_em(x_data, L=2, tied_var=False, max_iter=40)
    pi8, mu8, var8, ll8 = run_em(x_data, L=2, tied_var=True, max_iter=40)

    # 断言 EM 对数似然单调非减
    assert all(ll7[i + 1] >= ll7[i] - 1e-12 for i in range(len(ll7) - 1))
    assert all(ll8[i + 1] >= ll8[i] - 1e-12 for i in range(len(ll8) - 1))
    # 断言均值接近真实生成中心
    assert abs(mu7[0] - (-2.0)) < 0.3 and abs(mu7[1] - 2.5) < 0.3
    assert abs(var8[0] - var8[1]) < 1e-12

    results["Q7_EM_heteroscedastic"] = {
        "pi": [round(float(v), 4) for v in pi7],
        "mu": [round(float(v), 4) for v in mu7],
        "var": [round(float(v), 4) for v in var7],
        "ll_initial": round(ll7[0], 4),
        "ll_final": round(ll7[-1], 4),
    }
    results["Q8_EM_homoscedastic"] = {
        "pi": [round(float(v), 4) for v in pi8],
        "mu": [round(float(v), 4) for v in mu8],
        "sigma2": round(float(var8[0]), 4),
        "ll_initial": round(ll8[0], 4),
        "ll_final": round(ll8[-1], 4),
    }
    return results


if __name__ == "__main__":
    out = solve_ch06()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 6 verification PASSED!")
