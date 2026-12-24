# -*- coding: utf-8 -*-
"""
第 1 章《绪论》习题 Python 验算与做题步骤留档
覆盖题号：习题 1 第 2, 3, 4, 5, 6 题（第 1 题为概念列举题，无数值计算）
严格依据《数据科学算法基础》第 1 章（教材 pp. 9–16）定义核对计算。
"""

import json
import math
from fractions import Fraction


def solve_ch01():
    results = {}

    # =========================================================
    # 第 2 题：混淆矩阵（表 1.4）
    # 教材表 1.4：
    #              真实正例    真实负例
    #   预测正例     25          5
    #   预测负例     25         45
    # 注意：教材 p.10 将 Precision 称为“准确率”（即查准率 TP/(TP+FP)），
    #       将 Recall 称为“召回率”（即查全率 TP/(TP+FN)）。
    # =========================================================
    tp, fp = 25, 5
    fn, tn = 25, 45

    # (1) 预测正例（将“正例”视为目标正类）
    r_pos = Fraction(tp, tp + fn)          # 25 / 50 = 1/2
    p_pos = Fraction(tp, tp + fp)          # 25 / 30 = 5/6
    f1_pos = 2 * p_pos * r_pos / (p_pos + r_pos)  # 5/8

    # (2) 预测负例（将“负例”视为目标类：真负例=45, 假负例=25, 漏判负例=5）
    r_neg = Fraction(tn, tn + fp)          # 45 / 50 = 9/10
    p_neg = Fraction(tn, tn + fn)          # 45 / 70 = 9/14
    f1_neg = 2 * p_neg * r_neg / (p_neg + r_neg)  # 3/4

    # 整体准确率 (Overall Accuracy) 补充参考
    overall_acc = Fraction(tp + tn, tp + fp + fn + tn)  # 70/100 = 7/10

    assert r_pos == Fraction(1, 2)
    assert p_pos == Fraction(5, 6)
    assert f1_pos == Fraction(5, 8)
    assert r_neg == Fraction(9, 10)
    assert p_neg == Fraction(9, 14)
    assert f1_neg == Fraction(3, 4)
    assert overall_acc == Fraction(7, 10)

    results["Q2"] = {
        "pos": {"recall": str(r_pos), "recall_float": float(r_pos),
                "precision": str(p_pos), "precision_float": round(float(p_pos), 6),
                "F1": str(f1_pos), "F1_float": float(f1_pos)},
        "neg": {"recall": str(r_neg), "recall_float": float(r_neg),
                "precision": str(p_neg), "precision_float": round(float(p_neg), 6),
                "F1": str(f1_neg), "F1_float": float(f1_neg)},
        "overall_accuracy": float(overall_acc),
    }

    # =========================================================
    # 第 3 题：回归模型误差指标（表 1.5，10 个样本）
    # =========================================================
    y_true = [32, 35, 26, 29, 54, 43, 44, 47, 36, 39]
    y_pred1 = [29, 37, 28, 34, 50, 46, 47, 44, 38, 40]
    y_pred2 = [31, 37, 29, 30, 52, 42, 43, 48, 34, 39]
    n = len(y_true)
    assert n == 10

    def reg_metrics(yt, yp):
        abs_errs = [abs(a - b) for a, b in zip(yt, yp)]
        sq_errs = [(a - b) ** 2 for a, b in zip(yt, yp)]
        mae = Fraction(sum(abs_errs), len(yt))
        mse = Fraction(sum(sq_errs), len(yt))
        rmse = math.sqrt(float(mse))
        return abs_errs, sq_errs, mae, mse, rmse

    ae1, se1, mae1, mse1, rmse1 = reg_metrics(y_true, y_pred1)
    ae2, se2, mae2, mse2, rmse2 = reg_metrics(y_true, y_pred2)

    assert sum(ae1) == 28 and mae1 == Fraction(14, 5)
    assert sum(se1) == 90 and mse1 == Fraction(9, 1)
    assert abs(rmse1 - 3.0) < 1e-12

    assert sum(ae2) == 14 and mae2 == Fraction(7, 5)
    assert sum(se2) == 26 and mse2 == Fraction(13, 5)
    assert abs(rmse2 - math.sqrt(2.6)) < 1e-12
    assert mae2 < mae1 and mse2 < mse1 and rmse2 < rmse1

    results["Q3"] = {
        "model1": {"abs_errs": ae1, "sq_errs": se1,
                   "MAE": float(mae1), "MSE": float(mse1), "RMSE": round(rmse1, 6)},
        "model2": {"abs_errs": ae2, "sq_errs": se2,
                   "MAE": float(mae2), "MSE": float(mse2), "RMSE": round(rmse2, 6)},
    }

    # =========================================================
    # 第 4 题：平均精度均值 MAP
    # 查询 1：4 个相关网页，排序 1, 2, 4, 7 -> n_1 = 4
    # 查询 2：5 个相关网页，返回 3 个，排序 1, 3, 5 -> 总相关数 n_2 = 5
    # 教材 p.12 公式：AveP(q_i) = (1/n_i) * sum_{j} j / r_{ij}
    # =========================================================
    ap1 = Fraction(1, 4) * (Fraction(1, 1) + Fraction(2, 2) + Fraction(3, 4) + Fraction(4, 7))
    ap2_by_total = Fraction(1, 5) * (Fraction(1, 1) + Fraction(2, 3) + Fraction(3, 5))
    map_total = (ap1 + ap2_by_total) / 2

    # 补充对照：若仅对检索出的 3 个相关网页求平均（即分母取 3）
    ap2_by_ret = Fraction(1, 3) * (Fraction(1, 1) + Fraction(2, 3) + Fraction(3, 5))
    map_ret = (ap1 + ap2_by_ret) / 2

    assert ap1 == Fraction(93, 112)
    assert ap2_by_total == Fraction(34, 75)
    assert map_total == Fraction(10783, 16800)

    results["Q4"] = {
        "AP1": str(ap1), "AP1_float": round(float(ap1), 6),
        "AP2_standard": str(ap2_by_total), "AP2_standard_float": round(float(ap2_by_total), 6),
        "MAP_standard": str(map_total), "MAP_standard_float": round(float(map_total), 6),
        "AP2_retrieved_only": str(ap2_by_ret), "MAP_retrieved_only_float": round(float(map_ret), 6),
    }

    # =========================================================
    # 第 5 题：归一化折损累计增益 NDCG
    # 严格按教材 p.12-13 定义：
    #   DCG_K = sum_{i=1}^K (2^{rel_i} - 1) / log2(i + 1)
    # 两个推荐算法 Top 5 相关程度：
    #   A = [3, 2, 0, 1, 2], B = [2, 3, 1, 2, 1]
    # =========================================================
    def dcg_textbook(rels):
        return sum((2 ** r - 1) / math.log2(i + 1) for i, r in enumerate(rels, start=1))

    def dcg_linear(rels):
        # 线性增益对照组（部分文献版本）：rel_1 + sum_{i>=2} rel_i / log2(i)
        return rels[0] + sum(r / math.log2(i) for i, r in enumerate(rels[1:], start=2))

    relA = [3, 2, 0, 1, 2]
    relB = [2, 3, 1, 2, 1]
    idealA = sorted(relA, reverse=True)  # [3, 2, 2, 1, 0]
    idealB = sorted(relB, reverse=True)  # [3, 2, 2, 1, 1]

    dcgA = dcg_textbook(relA)
    idcgA = dcg_textbook(idealA)
    ndcgA = dcgA / idcgA

    dcgB = dcg_textbook(relB)
    idcgB = dcg_textbook(idealB)
    ndcgB = dcgB / idcgB

    # 若共享全局同一理想排序（例如假设已知最高等级与总数相同，通常各列表对自身 Top5 排序算 IDCG）
    assert ndcgA > ndcgB  # 约 0.9488 vs 0.8926

    # 线性对照
    ndcgA_lin = dcg_linear(relA) / dcg_linear(idealA)
    ndcgB_lin = dcg_linear(relB) / dcg_linear(idealB)

    results["Q5"] = {
        "textbook_exp_gain": {
            "A_DCG": round(dcgA, 6), "A_IDCG": round(idcgA, 6), "A_NDCG": round(ndcgA, 6),
            "B_DCG": round(dcgB, 6), "B_IDCG": round(idcgB, 6), "B_NDCG": round(ndcgB, 6),
            "A_terms": [round((2 ** r - 1) / math.log2(i + 1), 6) for i, r in enumerate(relA, 1)],
            "A_ideal_terms": [round((2 ** r - 1) / math.log2(i + 1), 6) for i, r in enumerate(idealA, 1)],
            "B_terms": [round((2 ** r - 1) / math.log2(i + 1), 6) for i, r in enumerate(relB, 1)],
            "B_ideal_terms": [round((2 ** r - 1) / math.log2(i + 1), 6) for i, r in enumerate(idealB, 1)],
        },
        "linear_gain_note": {
            "A_NDCG": round(ndcgA_lin, 6), "B_NDCG": round(ndcgB_lin, 6)
        }
    }

    # =========================================================
    # 第 6 题：排序倒数均值 MRR
    # 第一个正确答案排名分别为 1, 3, 4, 2
    # =========================================================
    ranks = [1, 3, 4, 2]
    mrr = Fraction(1, len(ranks)) * sum(Fraction(1, r) for r in ranks)
    assert mrr == Fraction(25, 48)

    results["Q6"] = {
        "MRR": str(mrr),
        "MRR_float": round(float(mrr), 6),
    }

    return results


if __name__ == "__main__":
    out = solve_ch01()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Chapter 1 verification PASSED!")
