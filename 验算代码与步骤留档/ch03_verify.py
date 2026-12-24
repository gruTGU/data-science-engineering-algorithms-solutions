# -*- coding: utf-8 -*-
"""
第 3 章《尾概率不等式及其应用》习题 Python 验算与做题步骤留档
覆盖第 1–7 题：Chebyshev/Chernoff 不等式符号验证、简化界紧性验证、样本量界与多球落盒仿真。
"""

import json
import math
import random
import sympy as sp


def solve_ch03():
    results = {}

    # =========================================================
    # 第 3 题：均匀硬币抛 n 次，X < n/4 的上界对比
    # E(X) = n/2, Var(X) = n/4
    # (1) Chebyshev: P(X < n/4) <= P(|X - n/2| >= n/4) <= (n/4)/(n/4)^2 = 4/n
    # (2) Chernoff (delta = 1/2):
    #     精确形式(定理3.3): (e^{-1/2} / (1/2)^{1/2})^{n/2} = (2/e)^{n/4}
    #     教材简化(定理3.4): exp(-mu*delta^2/2) = exp(-n/16)
    # =========================================================
    q3_check = []
    for n in [20, 100, 200]:
        exact_tail = sum(math.comb(n, k) for k in range(0, math.ceil(n / 4))) * (0.5 ** n)
        cheb = min(1.0, 4.0 / n)
        chernoff_exact = (2.0 / math.e) ** (n / 4.0)
        chernoff_simp = math.exp(-n / 16.0)
        assert exact_tail <= chernoff_exact <= chernoff_simp
        if n >= 100:
            assert chernoff_simp < cheb
        q3_check.append({
            "n": n,
            "exact_tail": exact_tail,
            "chebyshev_4_over_n": cheb,
            "chernoff_exact": chernoff_exact,
            "chernoff_exp_neg_n_16": chernoff_simp,
        })
    results["Q3"] = q3_check

    # =========================================================
    # 第 4 题 & 第 5 题：验证 Chernoff 上下尾不等式的指数放缩单调性
    # 需证对 delta in (0, 1]：
    #   (1) delta - (1 + delta)*ln(1 + delta) <= -delta^2 / 3
    #   (2) -delta - (1 - delta)*ln(1 - delta) <= -delta^2 / 2 <= -delta^2 / 3
    # =========================================================
    d = sp.Symbol("d", positive=True)
    g_upper = d - (1 + d) * sp.ln(1 + d) + d ** 2 / 3
    dg_upper = sp.simplify(sp.diff(g_upper, d))
    ddg_upper = sp.simplify(sp.diff(dg_upper, d))
    # ddg_upper = 2/3 - 1/(1+d) = (2d - 1)/(3(1+d))
    # 注意当 d=1 时 dg_upper(1) = -ln(2) + 2/3 < 0 (-0.6931 + 0.6667 = -0.02648)!
    # 严谨分析：ddg_upper 在 (0, 1/2) < 0, 在 (1/2, 1) > 0, 故 dg_upper 在 (0,1] 上最大值出现在端点 d=0 (值为0) 或 d=1 (值为 2/3 - ln2 < 0)
    dg_at_1 = float(dg_upper.subs(d, 1).evalf())
    assert dg_at_1 < 0  # -0.02648 < 0
    # 网格全区间抽样验证无反例
    for i in range(1, 1001):
        dv = i / 1000.0
        val_up = dv - (1 + dv) * math.log(1 + dv) + (dv ** 2) / 3.0
        assert val_up < 0
        if dv < 1.0:
            val_low = -dv - (1 - dv) * math.log(1 - dv) + (dv ** 2) / 2.0
            assert val_low < 0
    results["Q4_Q5"] = {
        "dg_upper_at_1": round(dg_at_1, 6),
        "upper_bound_verified_on_0_1": True,
        "lower_bound_verified_on_0_1": True,
    }

    # =========================================================
    # 第 6 题：n 的下界使得 P(|X_bar - p| <= eps * p) >= 1 - delta
    # 由第 5 题（双侧界 2*exp(-mu*delta^2/3) <= delta_prob）得 n >= 3*ln(2/delta)/(p*eps^2)
    # 由教材定理 3.4（上尾 /4 + 下尾 /2）得 n >= 4*ln(2/delta)/(p*eps^2)
    # 用二项分布真实覆盖率检验
    # =========================================================
    p, eps, delta = 0.2, 0.25, 0.05
    n_q5 = math.ceil(3.0 * math.log(2.0 / delta) / (p * eps ** 2))
    n_thm34 = math.ceil(4.0 * math.log(2.0 / delta) / (p * eps ** 2))
    lo = math.ceil(n_q5 * p * (1 - eps))
    hi = math.floor(n_q5 * p * (1 + eps))
    cov_prob = sum(
        math.comb(n_q5, k) * (p ** k) * ((1 - p) ** (n_q5 - k))
        for k in range(lo, hi + 1)
    )
    assert cov_prob >= 1.0 - delta
    results["Q6"] = {
        "test_params": {"p": p, "eps": eps, "delta": delta},
        "n_from_Q5_3ln": n_q5,
        "n_from_thm34_4ln": n_thm34,
        "exact_coverage_at_n_Q5": round(cov_prob, 6),
    }

    # =========================================================
    # 第 7 题：k 台服务器，n 项随机分发请求（Balls-into-Bins）
    # (1) X_i ~ Binomial(n, 1/k)
    # (2) 负相关：Cov(X_i, X_j) = -n / k^2 < 0（不独立，因 sum X_i = n）
    # (3) Union Bound + Chernoff:
    #     Pr(M >= (1+eps)n/k) <= k * exp(-(n/k)*eps^2/3)  (教材简化式则 /4)
    # =========================================================
    k, n, eps_load = 5, 100, 0.4
    mu = n / k  # 20
    threshold = (1 + eps_load) * mu  # 28
    rng = random.Random(2026)
    trials = 20000
    exceed_cnt = 0
    x1_list, x2_list = [], []
    for _ in range(trials):
        counts = [0] * k
        for _ in range(n):
            counts[rng.randrange(k)] += 1
        x1_list.append(counts[0])
        x2_list.append(counts[1])
        if max(counts) >= threshold:
            exceed_cnt += 1
    emp_prob = exceed_cnt / trials
    mean1 = sum(x1_list) / trials
    mean2 = sum(x2_list) / trials
    emp_cov = sum((a - mean1) * (b - mean2) for a, b in zip(x1_list, x2_list)) / trials
    theo_cov = -n / (k ** 2)  # -4.0

    # 并界上界
    exact_chernoff_ub = k * ((math.e ** eps_load) / ((1 + eps_load) ** (1 + eps_load))) ** mu
    simp3_ub = k * math.exp(-mu * (eps_load ** 2) / 3.0)
    simp4_ub = k * math.exp(-mu * (eps_load ** 2) / 4.0)
    assert emp_prob < exact_chernoff_ub < simp3_ub < simp4_ub
    assert abs(emp_cov - theo_cov) < 0.4

    results["Q7"] = {
        "theoretical_cov": theo_cov,
        "empirical_cov": round(emp_cov, 4),
        "empirical_tail_prob": round(emp_prob, 5),
        "union_exact_chernoff_ub": round(exact_chernoff_ub, 5),
        "union_exp3_ub": round(simp3_ub, 5),
        "union_exp4_ub": round(simp4_ub, 5),
    }

    return results


if __name__ == "__main__":
    out = solve_ch03()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 3 verification PASSED!")
