# -*- coding: utf-8 -*-
"""
第 5 章《数据流模型及频繁项挖掘》习题 Python 验算与做题步骤留档
覆盖第 1–7 题：Misra-Gries 性质验证与逐步模拟、Count Sketch 失败概率与均值对比、
CM Sketch 矩阵追踪及频繁项挖掘对比。
"""

import json
import math
import random


def misra_gries_trace_book_ex57(stream, k):
    """
    严格按教材例 5.7 / 表 5.1 / 定理 5.1 语义实现：
    容量为 k；先尝试插入（第 k 个空位亦可先插入），若此时计数器个数达到 k，
    立即将所有 k 个计数器减 1 并删除计数为 0 的元素。
    返回逐步记录列表与减操作次数。
    """
    counters = {}
    decrements = 0
    steps = []
    for idx, x in enumerate(stream, start=1):
        action = ""
        if x in counters:
            counters[x] += 1
            action = f"命中，{x} 加 1"
        else:
            counters[x] = 1
            if len(counters) < k:
                action = f"未满({len(counters)}<{k})，插入 ({x}, 1)"
            else:
                action = f"插入 ({x}, 1) 后达 {k} 个，全部减 1 并删 0"
                decrements += 1
                to_del = []
                for key in list(counters.keys()):
                    counters[key] -= 1
                    if counters[key] == 0:
                        to_del.append(key)
                for key in to_del:
                    del counters[key]
        steps.append({
            "step": idx,
            "item": x,
            "action": action,
            "counters": dict(counters),
        })
    return steps, counters, decrements


def misra_gries_trace_alg51_literal(stream, k):
    """
    严格按教材算法 5.1 伪代码字面逻辑（第 7 行 |keys(F)| <= k - 1 插入，否则不插入并全体减 1）。
    """
    counters = {}
    decrements = 0
    steps = []
    for idx, x in enumerate(stream, start=1):
        if x in counters:
            counters[x] += 1
            action = f"命中，{x} 加 1"
        elif len(counters) <= k - 1:
            counters[x] = 1
            action = f"槽位未满(|F|<={k-1})，插入 ({x}, 1)"
        else:
            action = f"已达 {k} 个槽位，不插入 {x}，现有计数器全减 1 并删 0"
            decrements += 1
            for key in list(counters.keys()):
                counters[key] -= 1
                if counters[key] == 0:
                    del counters[key]
        steps.append({
            "step": idx,
            "item": x,
            "action": action,
            "counters": dict(counters),
        })
    return steps, counters, decrements


def solve_ch05():
    results = {}

    # =========================================================
    # 第 1, 2 题：批量随机流验证 Misra-Gries 减操作上界 m/k 及 ψ-频繁项必检出性
    # =========================================================
    rng = random.Random(2026)
    for trial in range(20):
        m_len = 200
        psi = 0.15
        k_val = math.ceil(1.0 / psi)  # 7
        stream = [rng.choice(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]) for _ in range(m_len)]
        # 人为确保 'A' 出现 > psi * m_len
        for pos in range(0, 35):
            stream[pos] = "A"
        _, res_book, dec_book = misra_gries_trace_book_ex57(stream, k_val)
        _, res_lit, dec_lit = misra_gries_trace_alg51_literal(stream, k_val)
        m_prime = sum(res_book.values())
        assert dec_book == (m_len - m_prime) // k_val
        assert dec_book <= m_len // k_val
        assert dec_lit <= m_len // k_val
        # 检验所有 > psi * m 的频繁项均在输出集合中
        freq_true = {}
        for item in stream:
            freq_true[item] = freq_true.get(item, 0) + 1
        for item, f in freq_true.items():
            if f > psi * m_len:
                assert item in res_book and item in res_lit

    # =========================================================
    # 第 3 题：输入流 <b, a, c, a, d, e, a, f, a, d>, k = 3
    # =========================================================
    stream3 = ["b", "a", "c", "a", "d", "e", "a", "f", "a", "d"]
    steps3_book, final3_book, dec3_book = misra_gries_trace_book_ex57(stream3, 3)
    steps3_lit, final3_lit, dec3_lit = misra_gries_trace_alg51_literal(stream3, 3)
    # 检查真实频数：a=4, d=2, b=1, c=1, e=1, f=1, m=10
    assert stream3.count("a") == 4 and stream3.count("d") == 2
    assert "a" in final3_book and "a" in final3_lit
    results["Q3"] = {
        "stream": stream3,
        "book_ex57_steps": steps3_book,
        "book_ex57_final": final3_book,
        "book_ex57_decrements": dec3_book,
        "alg51_literal_steps": steps3_lit,
        "alg51_literal_final": final3_lit,
        "alg51_literal_decrements": dec3_lit,
    }

    # =========================================================
    # 第 4, 5 题：Count Sketch 中位数 vs 均值（仿真比较失败概率与均方误差）
    # 设真实频数向量含重尾，验证中位数以指数级衰减且抗极值污染，而均值仅切比雪夫多项式衰减
    # =========================================================
    t_rows, width_w = 15, 20
    # 构造 50 个元素，元素 0 频数为 50，元素 1 为重尾干扰项频数 40，其余频数为 1..2
    freqs = {0: 50, 1: 40}
    for j in range(2, 50):
        freqs[j] = 1
    f_rest_l2 = math.sqrt(sum(v ** 2 for k, v in freqs.items() if k != 0))
    eps_cs = 0.5
    tol = eps_cs * f_rest_l2

    med_fail, mean_fail = 0, 0
    trials_cs = 2000
    for _ in range(trials_cs):
        row_ests = []
        for _ in range(t_rows):
            bucket_a = rng.randrange(width_w)
            g_a = rng.choice([-1, 1])
            c_val = freqs[0] * g_a
            for j, fj in freqs.items():
                if j == 0:
                    continue
                if rng.randrange(width_w) == bucket_a:
                    c_val += fj * rng.choice([-1, 1])
            row_ests.append(g_a * c_val)
        row_ests_sorted = sorted(row_ests)
        est_med = row_ests_sorted[t_rows // 2]
        est_mean = sum(row_ests) / t_rows
        if abs(est_med - freqs[0]) >= tol:
            med_fail += 1
        if abs(est_mean - freqs[0]) >= tol:
            mean_fail += 1
    # 理论上独立均值同样具有 O(1/t) 方差收敛，但在非亚高斯/单行高方差时中位数在指数尾界下更稳健（尤其有恶意碰撞时）
    results["Q4_Q5"] = {
        "trials": trials_cs, "t": t_rows, "w": width_w,
        "median_fail_rate": round(med_fail / trials_cs, 4),
        "mean_fail_rate": round(mean_fail / trials_cs, 4),
    }

    # =========================================================
    # 第 6 题：CM Sketch 逐步追踪
    # 数据流：<4, 1, 3, 5, 1, 3, 2, 6, 7, 0, 9>（m = 11）
    # 哈希函数 (w = 8，桶编号 0..7)：
    #   h1(x) = (3x + 2) mod 8
    #   h2(x) = (7x + 5) mod 8
    #   h3(x) = (5x + 3) mod 8
    # =========================================================
    stream6 = [4, 1, 3, 5, 1, 3, 2, 6, 7, 0, 9]
    hashes6 = [
        lambda x: (3 * x + 2) % 8,
        lambda x: (7 * x + 5) % 8,
        lambda x: (5 * x + 3) % 8,
    ]
    C6 = [[0] * 8 for _ in range(3)]
    for x in stream6:
        for i, h in enumerate(hashes6):
            C6[i][h(x)] += 1

    distinct6 = sorted(set(stream6))
    est6 = {}
    for x in distinct6:
        true_f = stream6.count(x)
        vals = [C6[i][hashes6[i](x)] for i in range(3)]
        est_f = min(vals)
        assert est_f >= true_f  # CM Sketch 永远不会低估（cash-register 模型）
        est6[str(x)] = {
            "true": true_f,
            "buckets": [hashes6[i](x) for i in range(3)],
            "row_counts": vals,
            "cm_est": est_f,
            "overestimation": est_f - true_f,
        }
    results["Q6"] = {"C_matrix": C6, "estimates": est6, "m": len(stream6)}

    # =========================================================
    # 第 7 题：数据流 <7, 15, 8, 12, 45, 7, 12, 8, 67, 43, 7, 12>
    # m = 12, 精确统计：7(3), 12(3), 8(2), 15(1), 45(1), 67(1), 43(1)
    # 若取 k = 4 (阈值 >= m/k = 3)，频繁元素为 7 和 12
    # =========================================================
    stream7 = [7, 15, 8, 12, 45, 7, 12, 8, 67, 43, 7, 12]
    exact7 = {}
    for x in stream7:
        exact7[x] = exact7.get(x, 0) + 1
    assert exact7[7] == 3 and exact7[12] == 3 and exact7[8] == 2
    steps7_mg_k4, final7_mg_k4, dec7_mg_k4 = misra_gries_trace_book_ex57(stream7, 4)
    # 边界现象验证：stream7 共 12 项，恰好分成 3 组各含 4 个互异元素，k=4 时发生 3 次减 1，导致 f=3=m/k 的 7 和 12 恰好归零！
    assert final7_mg_k4 == {} and dec7_mg_k4 == 3
    # 若要保证检出 f >= 3 (即 f > m/5 = 2.4)，需取 k = 5（或取 psi = 0.2, k = ceil(1/0.2) = 5）
    steps7_mg_k5, final7_mg_k5, dec7_mg_k5 = misra_gries_trace_book_ex57(stream7, 5)
    assert 7 in final7_mg_k5 and 12 in final7_mg_k5
    results["Q7"] = {
        "m": len(stream7),
        "exact_freq": exact7,
        "mg_k4_steps": steps7_mg_k4,
        "mg_k4_final": final7_mg_k4,
        "mg_k5_steps": steps7_mg_k5,
        "mg_k5_final": final7_mg_k5,
    }

    return results


if __name__ == "__main__":
    out = solve_ch05()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 5 verification PASSED!")
