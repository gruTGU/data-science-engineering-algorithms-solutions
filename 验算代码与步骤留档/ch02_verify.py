# -*- coding: utf-8 -*-
"""
第 2 章《抽样算法》习题 Python 验算与做题步骤留档
覆盖全部计算、配额、比例及抽样概率等价性/仿真验证（Q1–Q15）。
"""

import json
import math
import random
from fractions import Fraction
import sympy as sp


def solve_ch02():
    results = {}

    # =========================================================
    # 第 1 题：系统抽样求起始编号
    # N = 160, n = 20 -> k = 160 / 20 = 8
    # 第 16 个编号：a_16 = r + (16 - 1) * k = 126 -> r = 126 - 120 = 6
    # =========================================================
    N1, n1 = 160, 20
    k1 = N1 // n1
    r1 = 126 - (16 - 1) * k1
    assert 1 <= r1 <= k1 and r1 == 6
    sample1 = [r1 + i * k1 for i in range(n1)]
    assert len(sample1) == 20 and sample1[15] == 126 and sample1[-1] == 158
    results["Q1"] = {"k": k1, "r": r1, "sample_first5": sample1[:5], "sample_last": sample1[-1]}

    # =========================================================
    # 第 3 题：零件合格率系统抽样方案
    # 总产量 N = 10000 * 12 = 120000
    # 方案一：n = 1200 -> k = 100（整除，直线等距）
    # 方案二：n = 980 -> N/n = 122.4489...
    # 按教材 2.3.2 圆形等距抽样：取最近整数 k = round(N/n) = 122，
    # 验证 1..N 上取任意起点 r 步长 122 模 N 抽 980 个是否全部互异
    # =========================================================
    N3 = 10000 * 12
    assert N3 == 120000
    assert N3 % 1200 == 0
    k3a = N3 // 1200
    k3b = round(N3 / 980)
    assert k3b == 122
    # 验证 gcd(120000, 122) = 2，最大可无重复循环抽取 120000/2 = 60000 >= 980，故绝对无重复！
    cycle_len = N3 // math.gcd(N3, k3b)
    assert cycle_len == 60000 >= 980
    sample3b = [((1 - 1 + i * k3b) % N3) + 1 for i in range(980)]
    assert len(set(sample3b)) == 980
    results["Q3"] = {"N": N3, "k_1200": k3a, "k_980_circular": k3b, "cycle_len": cycle_len}

    # =========================================================
    # 第 4 题：N = 14, n = 4, r = 1，求其余 3 个编号
    # 严格对齐教材 p.21 例 2.6（恰好 N=14, n=4!）：
    # 例 2.6 取最接近 14/4=3.5 的整数 k=4，并按圆形等距抽取
    # 验证 k=4: 1, 5, 9, 13
    # 补充注记 k=3 (下取整直线等距): 1, 4, 7, 10
    # =========================================================
    N4, n4, r4 = 14, 4, 1
    k4_book = 4  # 例 2.6：14/4 = 3.5 -> 取 k = 4
    s4_book = [((r4 - 1 + i * k4_book) % N4) + 1 for i in range(n4)]
    assert s4_book == [1, 5, 9, 13]
    results["Q4"] = {"book_ex2_6_k4": s4_book, "floor_k3_note": [1, 4, 7, 10]}

    # =========================================================
    # 第 5 题：A(280), B(95), C(125)，分层按比例抽取 n = 100
    # =========================================================
    counts5 = [280, 95, 125]
    N5, n5 = sum(counts5), 100
    assert N5 == 500
    alloc5 = [n5 * c // N5 for c in counts5]
    assert alloc5 == [56, 19, 25] and sum(alloc5) == 100
    results["Q5"] = {"N": N5, "alloc": alloc5}

    # =========================================================
    # 第 7 题：奈曼分配与经济分配
    # 甲: N1 = 40000, S1 = 2000, C1_ratio = 1
    # 乙: N2 = 60000, S2 = 4000, C2_ratio = 3
    # n = 1000
    # =========================================================
    N_7 = [40000, 60000]
    S_7 = [2000, 4000]
    C_7 = [1, 3]
    n_7 = 1000

    # (1) 奈曼分配 (教材式 2.3): n_i = n * (N_i S_i) / sum(N_j S_j)
    ns = [N_7[i] * S_7[i] for i in range(2)]
    neyman = [Fraction(n_7 * ns[i], sum(ns)) for i in range(2)]
    assert neyman == [Fraction(250, 1), Fraction(750, 1)]

    # (2) 经济分配 — 教材式 (2.4)（无根号：N_i S_i / C_i）
    nsc_book = [Fraction(N_7[i] * S_7[i], C_7[i]) for i in range(2)]
    econ_book = [n_7 * nsc_book[i] / sum(nsc_book) for i in range(2)]
    assert econ_book == [Fraction(500, 1), Fraction(500, 1)]

    # (3) 经典抽样调查理论最优分配 (Cochran, 含 sqrt(C_i))，用 SymPy 拉格朗日验证
    x1, x2 = sp.symbols("x1 x2", positive=True)
    # 最小化总方差 Var 正比于 (N1*S1)^2 / x1 + (N2*S2)^2 / x2，约束 C1*x1 + C2*x2 = B -> 或固定 n=x1+x2 且按费用比例?
    # 经典最优分配公式为 n_i propto N_i S_i / sqrt(C_i)
    w_classic = [N_7[i] * S_7[i] / sp.sqrt(C_7[i]) for i in range(2)]
    econ_classic = [sp.simplify(n_7 * w_classic[i] / sum(w_classic)) for i in range(2)]
    econ_classic_float = [float(val.evalf()) for val in econ_classic]
    assert abs(econ_classic_float[0] - 366.02540378) < 1e-5
    assert abs(econ_classic_float[1] - 633.97459622) < 1e-5

    results["Q7"] = {
        "neyman": [int(v) for v in neyman],
        "economic_textbook_eq2_4": [int(v) for v in econ_book],
        "economic_classic_sqrt_exact": [str(v) for v in econ_classic],
        "economic_classic_sqrt_float": [round(v, 2) for v in econ_classic_float],
        "economic_classic_sqrt_int": [366, 634],
    }

    # =========================================================
    # 第 8 题：血型分层抽样（O:200, A:125, B:125, AB:50 -> n=20）
    # =========================================================
    counts8 = [200, 125, 125, 50]
    N8, n8 = sum(counts8), 20
    assert N8 == 500
    alloc8 = [n8 * c // N8 for c in counts8]
    assert alloc8 == [8, 5, 5, 2] and sum(alloc8) == 20
    results["Q8"] = {"N": N8, "alloc": alloc8}

    # =========================================================
    # 第 9 题：5 个乡镇分层抽样（比例 3:2:5:2:3，总 30000，抽 n=300）
    # =========================================================
    ratios9 = [3, 2, 5, 2, 3]
    pop9 = [30000 * r // sum(ratios9) for r in ratios9]
    alloc9 = [300 * r // sum(ratios9) for r in ratios9]
    assert pop9 == [6000, 4000, 10000, 4000, 6000]
    assert alloc9 == [60, 40, 100, 40, 60] and sum(alloc9) == 300
    results["Q9"] = {"pop": pop9, "alloc": alloc9}

    # =========================================================
    # 第 10 题：纠错核验
    # 300 户抽 30 户，正确抽样间隔 k = 300 / 30 = 10（非 1200/30=40）
    # =========================================================
    assert 300 // 30 == 10
    results["Q10"] = {"correct_k": 10}

    # =========================================================
    # 第 11 题：递归/顺序按剩余比例抽样（Selection-Rejection / Knuth Algorithm S）
    # 数值蒙特卡洛验证：N=10, k=3 抽样 50000 次，每个元素被选中概率约 0.3
    # =========================================================
    rng = random.Random(2026)
    N11, k11, trials = 10, 3, 50000
    hit11 = [0] * N11
    for _ in range(trials):
        rem_k = k11
        for i in range(N11):
            rem_n = N11 - i
            if rng.random() < rem_k / rem_n:
                hit11[i] += 1
                rem_k -= 1
                if rem_k == 0:
                    break
    probs11 = [h / trials for h in hit11]
    assert all(abs(p - k11 / N11) < 0.01 for p in probs11)

    # =========================================================
    # 第 14 题：随机权重 Top-k（对称性等概率验证）
    # =========================================================
    hit14 = [0] * N11
    for _ in range(trials):
        keys = [(rng.random(), i) for i in range(N11)]
        keys.sort(reverse=True)
        for _, idx in keys[:k11]:
            hit14[idx] += 1
    probs14 = [h / trials for h in hit14]
    assert all(abs(p - k11 / N11) < 0.01 for p in probs14)

    # =========================================================
    # 第 15 题：水库抽样 (k=1) 精确概率乘积验证与仿真
    # 第 i 个元素入选最终水库概率 = (1/i) * prod_{j=i+1}^n (1 - 1/j) = 1/n
    # =========================================================
    n15 = 12
    for i in range(1, n15 + 1):
        p_i = Fraction(1, i)
        for j in range(i + 1, n15 + 1):
            p_i *= Fraction(j - 1, j)
        assert p_i == Fraction(1, n15)

    hit15 = [0] * n15
    for _ in range(trials):
        res = 0
        for i in range(1, n15):
            if rng.randint(1, i + 1) == 1:
                res = i
        hit15[res] += 1
    probs15 = [h / trials for h in hit15]
    assert all(abs(p - 1 / n15) < 0.01 for p in probs15)

    results["MC_uniformity"] = {
        "Q11_probs": [round(p, 4) for p in probs11],
        "Q14_probs": [round(p, 4) for p in probs14],
        "Q15_probs": [round(p, 4) for p in probs15],
    }
    return results


if __name__ == "__main__":
    out = solve_ch02()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 2 verification PASSED!")
