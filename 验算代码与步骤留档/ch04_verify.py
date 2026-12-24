# -*- coding: utf-8 -*-
"""
第 4 章《哈希技术》习题 Python 验算与做题步骤留档
覆盖计算题与定量题：Q1, Q2, Q5, Q6, Q9, Q10(含例4.11原数据), Q11, Q12。
"""

import json
import math
import random
from fractions import Fraction
import sympy as sp


def solve_ch04():
    results = {}

    # =========================================================
    # 第 1 题：布隆过滤器误判率
    # m = 8e9 位，n = 1e9 个元素 -> m/n = 8
    # 教材式 (4.1): f = (1 - exp(-k*n/m))^k
    # =========================================================
    m, n = 8e9, 1e9
    ratio = m / n  # 8
    f3 = (1.0 - math.exp(-3.0 / ratio)) ** 3
    f4 = (1.0 - math.exp(-4.0 / ratio)) ** 4
    k_opt = ratio * math.log(2.0)
    f_opt = 0.5 ** k_opt
    assert abs(f3 - 0.03063) < 1e-4
    assert abs(f4 - 0.02397) < 1e-4
    results["Q1"] = {
        "m_over_n": ratio,
        "f_k3": round(f3, 6),
        "f_k4": round(f4, 6),
        "k_opt": round(k_opt, 4),
        "f_opt": round(f_opt, 6),
    }

    # =========================================================
    # 第 2 题：分组 n 位内存（k 组，每组 n/k 位）vs 标准布隆过滤器精确假阳性概率
    # 使用第二类斯特林数 + 容斥原理计算标准 BF 的真实精确误判率 E[(Z/n)^k]
    # =========================================================
    def exact_std_bloom(n_val, m_val, k_val):
        # S(k, j): k 个查询位置映入 j 个互异槽位
        st = [1] + [0] * k_val
        for _ in range(k_val):
            st = [0] + [j * st[j] + st[j - 1] for j in range(1, k_val + 1)]
        numer = 0
        for j in range(1, k_val + 1):
            hit = sum(((-1) ** i) * math.comb(j, i) * ((n_val - i) ** (k_val * m_val)) for i in range(j + 1))
            numer += math.perm(n_val, j) * st[j] * hit
        return Fraction(numer, n_val ** (k_val * m_val + k_val))

    # 小规模穷举验证：n=4, m=1, k=2 -> 52/256 = 13/64 > (1 - 9/16)^2 = 49/256
    assert exact_std_bloom(4, 1, 2) == Fraction(13, 64)

    n_bits, m_elem, k_grp = 8000, 1000, 4
    p_std_jensen_lower = (1.0 - (1.0 - 1.0 / n_bits) ** (k_grp * m_elem)) ** k_grp
    p_std_exact = float(exact_std_bloom(n_bits, m_elem, k_grp))
    p_part_exact = (1.0 - (1.0 - k_grp / n_bits) ** m_elem) ** k_grp
    p_same_offset = 1.0 - (1.0 - k_grp / n_bits) ** m_elem
    p_asymp = (1.0 - math.exp(-k_grp * m_elem / n_bits)) ** k_grp
    # 严格序链：大样本渐近近似 < 标准 BF 的 Jensen 独立下界 < 标准 BF 真实精确值 < 分区 BF 精确值 < 同偏移退化
    assert p_asymp < p_std_jensen_lower < p_std_exact < p_part_exact < p_same_offset
    assert abs(p_part_exact - p_asymp) < 1e-3
    results["Q2"] = {
        "demo_n": n_bits, "demo_m": m_elem, "demo_k": k_grp,
        "p_std_jensen_lower": round(p_std_jensen_lower, 6),
        "p_std_exact": round(p_std_exact, 6),
        "p_partitioned_exact": round(p_part_exact, 6),
        "p_asymptotic": round(p_asymp, 6),
        "p_same_offset": round(p_same_offset, 6),
        "mini_exact_4_1_2": str(exact_std_bloom(4, 1, 2)),
    }

    # =========================================================
    # 第 5 题：三个集合两两之间的 Jaccard 相似度
    # =========================================================
    S1 = {1, 2, 3, 4}
    S2 = {2, 3, 5, 7}
    S3 = {2, 4, 6}

    def jacc(A, B):
        return Fraction(len(A & B), len(A | B))

    j12, j13, j23 = jacc(S1, S2), jacc(S1, S3), jacc(S2, S3)
    assert j12 == Fraction(1, 3)
    assert j13 == Fraction(2, 5)
    assert j23 == Fraction(1, 6)
    results["Q5"] = {"J12": str(j12), "J13": str(j13), "J23": str(j23)}

    # =========================================================
    # 第 6 题：从 n 元全集中随机抽取两个大小均为 m 的子集 A1, A2 的期望相似度
    # 精确超几何分布公式：
    #   E[J(A1, A2)] = sum_{k=max(0,2m-n)}^{m} (k/(2m-k)) * C(m,k)*C(n-m,m-k) / C(n,m)
    # 常见近似（按期望交集替代）：E[|A1∩A2|] = m^2/n -> m^2/n / (2m - m^2/n) = m/(2n-m)
    # 验证蒙特卡洛模拟、精确公式以及 Jensen 下界 E[J] >= m/(2n-m)
    # =========================================================
    n6, m6 = 20, 6
    exact_ej = Fraction(0, 1)
    denom = math.comb(n6, m6)
    for k in range(max(0, 2 * m6 - n6), m6 + 1):
        if k > 0:
            prob_k = Fraction(math.comb(m6, k) * math.comb(n6 - m6, m6 - k), denom)
            exact_ej += Fraction(k, 2 * m6 - k) * prob_k
    jensen_approx = Fraction(m6, 2 * n6 - m6)
    # 蒙特卡洛检验
    rng = random.Random(2026)
    univ = list(range(n6))
    mc_sum = 0.0
    trials = 30000
    for _ in range(trials):
        A1 = set(rng.sample(univ, m6))
        A2 = set(rng.sample(univ, m6))
        mc_sum += len(A1 & A2) / len(A1 | A2)
    mc_mean = mc_sum / trials
    assert float(exact_ej) > float(jensen_approx)  # 因为 f(k)=k/(2m-k) 是严格凸函数！
    assert abs(mc_mean - float(exact_ej)) < 0.005
    results["Q6"] = {
        "demo_n": n6, "demo_m": m6,
        "exact_E_J": str(exact_ej), "exact_E_J_float": round(float(exact_ej), 6),
        "mc_E_J": round(mc_mean, 6),
        "ratio_of_expectations_approx": str(jensen_approx),
        "ratio_of_expectations_float": round(float(jensen_approx), 6),
    }

    # =========================================================
    # 第 9 题：图 4.17 特征矩阵（行号 0..5，3 列 S1, S2, S3）
    # =========================================================
    M9 = {
        "S1": [1, 0, 1, 0, 1, 0],  # 行 {0, 2, 4}
        "S2": [1, 1, 0, 0, 0, 0],  # 行 {0, 1}
        "S3": [0, 0, 0, 1, 1, 0],  # 行 {3, 4}
    }
    sets9 = {name: {r for r, v in enumerate(col) if v == 1} for name, col in M9.items()}
    j9_12 = jacc(sets9["S1"], sets9["S2"])
    j9_13 = jacc(sets9["S1"], sets9["S3"])
    j9_23 = jacc(sets9["S2"], sets9["S3"])
    assert j9_12 == Fraction(1, 4)
    assert j9_13 == Fraction(1, 4)
    assert j9_23 == Fraction(0, 1)

    h9_funcs = {
        "h1": [(7 * x + 1) % 6 for x in range(6)],   # [1, 2, 3, 4, 5, 0]
        "h2": [(11 * x + 2) % 6 for x in range(6)],  # [2, 1, 0, 5, 4, 3]
        "h3": [(5 * x + 2) % 6 for x in range(6)],   # [2, 1, 0, 5, 4, 3]
    }
    # 注意 11 ≡ 5 (mod 6)，故 h2 与 h3 是完全相同的排列！
    assert h9_funcs["h2"] == h9_funcs["h3"]

    sig9 = {}
    for hname, perm in h9_funcs.items():
        sig9[hname] = {cname: min(perm[r] for r in sets9[cname]) for cname in ["S1", "S2", "S3"]}

    assert sig9["h1"] == {"S1": 1, "S2": 1, "S3": 4}
    assert sig9["h2"] == {"S1": 0, "S2": 1, "S3": 4}
    assert sig9["h3"] == {"S1": 0, "S2": 1, "S3": 4}
    results["Q9"] = {
        "true_jaccard": {"S1_S2": str(j9_12), "S1_S3": str(j9_13), "S2_S3": str(j9_23)},
        "hash_maps": h9_funcs,
        "signature_matrix": sig9,
    }

    # =========================================================
    # 第 10 题：基于例 4.11 的数据（图 4.9 / 图 4.11，行号 0..4）
    #   d1 = {0, 1, 2, 3}, d2 = {0}, d3 = {1, 2, 3}, d4 = {0, 3, 4}
    # 两个哈希函数：h1(x) = (4x + 1) mod 5, h2(x) = (2x + 3) mod 5
    # =========================================================
    M10 = {
        "d1": [1, 1, 1, 1, 0],
        "d2": [1, 0, 0, 0, 0],
        "d3": [0, 1, 1, 1, 0],
        "d4": [1, 0, 0, 1, 1],
    }
    sets10 = {name: {r for r, v in enumerate(col) if v == 1} for name, col in M10.items()}
    h10_funcs = {
        "h1": [(4 * x + 1) % 5 for x in range(5)],  # [1, 0, 4, 3, 2]
        "h2": [(2 * x + 3) % 5 for x in range(5)],  # [3, 0, 2, 4, 1]
    }
    sig10 = {}
    for hname, perm in h10_funcs.items():
        sig10[hname] = {cname: min(perm[r] for r in sets10[cname]) for cname in ["d1", "d2", "d3", "d4"]}

    pairs10 = [("d1", "d2"), ("d1", "d3"), ("d1", "d4"), ("d2", "d3"), ("d2", "d4"), ("d3", "d4")]
    comp10 = {}
    for a, b in pairs10:
        true_j = jacc(sets10[a], sets10[b])
        est_j = Fraction(sum(1 for h in ["h1", "h2"] if sig10[h][a] == sig10[h][b]), 2)
        comp10[f"{a}_{b}"] = {
            "true_J": str(true_j), "true_J_float": round(float(true_j), 4),
            "est_J": str(est_j), "est_J_float": round(float(est_j), 4),
            "abs_err": round(abs(float(est_j) - float(true_j)), 4),
        }
    assert sig10["h1"] == {"d1": 0, "d2": 1, "d3": 0, "d4": 1}
    assert sig10["h2"] == {"d1": 0, "d2": 3, "d3": 0, "d4": 1}
    results["Q10"] = {
        "hash_maps": h10_funcs,
        "signature_matrix": sig10,
        "pair_comparison": comp10,
    }

    # =========================================================
    # 第 11 题：LSH 阈值 t，使 1 - (1 - t^r)^b = 1/2
    # =========================================================
    t_sym, b_sym, r_sym = sp.symbols("t b r", positive=True)
    sol_t = sp.solve(1 - (1 - t_sym ** r_sym) ** b_sym - sp.Rational(1, 2), t_sym)
    # 精确解 t = (1 - 2^(-1/b))^(1/r)，大 b 近似 (ln 2 / b)^(1/r)，教材常用粗近似 (1/b)^(1/r)
    assert len(sol_t) >= 1
    results["Q11"] = {
        "exact_formula": "(1 - 2**(-1/b))**(1/r)",
        "taylor_approx_formula": "(ln(2)/b)**(1/r)",
        "textbook_approx_formula": "(1/b)**(1/r)",
    }

    # =========================================================
    # 第 12 题：S 曲线值计算 s = 0.1, 0.2, ..., 1.0
    # =========================================================
    configs12 = [(3, 20), (5, 20), (5, 30)]
    s_vals = [round(0.1 * i, 1) for i in range(1, 11)]
    scurve = {}
    for r_val, b_val in configs12:
        key = f"r={r_val},b={b_val}"
        vals = [1.0 - (1.0 - s ** r_val) ** b_val for s in s_vals]
        t_exact = (1.0 - 2.0 ** (-1.0 / b_val)) ** (1.0 / r_val)
        t_ln2 = (math.log(2.0) / b_val) ** (1.0 / r_val)
        t_book = (1.0 / b_val) ** (1.0 / r_val)
        scurve[key] = {
            "probs": [round(v, 6) for v in vals],
            "t_exact": round(t_exact, 4),
            "t_ln2": round(t_ln2, 4),
            "t_book_approx": round(t_book, 4),
        }
    # 校验 s = 0.9, r = 5, b = 20 漏报率 (1 - 0.9^5)^20 ≈ 1.759e-8
    miss_09 = (1.0 - 0.9 ** 5) ** 20
    assert abs(miss_09 - 1.759098786e-8) < 1e-13
    results["Q12"] = {"s": s_vals, "curves": scurve, "miss_r5_b20_s09": miss_09}

    return results


if __name__ == "__main__":
    out = solve_ch04()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 4 verification PASSED!")
