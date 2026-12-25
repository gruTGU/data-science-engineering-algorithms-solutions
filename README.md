# 《数据科学与工程算法基础》（高明著）课后习题精讲

本仓库收录《数据科学与工程算法基础》（高明 著）**第 1—10 章全部 103 道课后习题**的详细数学推导、算法解答（Word 排版成品 + PDF 成品 + Markdown 分章源码）以及对应的 **Python 分步验算代码**，适合课程作业参考、期末复习与算法数学基础巩固。

## 仓库目录结构

```text
.
├── 数据科学算法基础_第1-10章课后习题详解.docx   # 最终排版成品（Word 原生 OMML 公式，含插图/三线表/附录公式速查表）
├── 数据科学算法基础_第1-10章课后习题详解.pdf    # 最终版 PDF（Word 导出，283 页，适合直接在线预览与打印）
├── 验算代码与步骤留档/                          # 最新版每章 Python 独立验算脚本与汇总结果
│   ├── README.md                               # 验算环境说明、文件清单与教材口径备忘
│   ├── ch01_verify.py ~ ch10_verify.py         # 第 1—10 章定量计算、符号推导、数值迭代与反例校验脚本
│   ├── run_all_verifications.py                # 一键全量校验入口
│   └── verification_summary.json               # 10 章全部校验汇总输出
└── 详解源码_Git变更审阅/                        # 第 1—10 章与附录 Markdown 源码（支持 GitHub 在线阅读与差异对比）
    ├── front_matter.md
    ├── ch01.md ~ ch10.md
    └── back_matter.md                          # 参考文献与附录 A（核心公式速查表）
```

## 章节覆盖清单（共 103 题）

| 章节 | 核心主题 | 题量 | 在线阅读（Markdown） | 验算代码 |
| :--- | :--- | :---: | :--- | :--- |
| 第 1 章 | 评价指标（Precision/Recall/F1、MAE/MSE/RMSE、MAP、NDCG、MRR） | 6 | [ch01.md](详解源码_Git变更审阅/ch01.md) | [ch01_verify.py](验算代码与步骤留档/ch01_verify.py) |
| 第 2 章 | 抽样算法（系统抽样、分层分配、水库抽样与 Top-k 抽样） | 15 | [ch02.md](详解源码_Git变更审阅/ch02.md) | [ch02_verify.py](验算代码与步骤留档/ch02_verify.py) |
| 第 3 章 | 尾概率不等式（Markov、Chebyshev、Chernoff 与负载均衡） | 7 | [ch03.md](详解源码_Git变更审阅/ch03.md) | [ch03_verify.py](验算代码与步骤留档/ch03_verify.py) |
| 第 4 章 | 哈希技术（布隆过滤器精确概率、Min-Hashing、LSH S 曲线） | 14 | [ch04.md](详解源码_Git变更审阅/ch04.md) | [ch04_verify.py](验算代码与步骤留档/ch04_verify.py) |
| 第 5 章 | 数据流算法（Misra-Gries、Count Sketch、Count-Min Sketch） | 7 | [ch05.md](详解源码_Git变更审阅/ch05.md) | [ch05_verify.py](验算代码与步骤留档/ch05_verify.py) |
| 第 6 章 | 参数估计（极大似然估计 MLE、异方差与同方差 GMM-EM） | 8 | [ch06.md](详解源码_Git变更审阅/ch06.md) | [ch06_verify.py](验算代码与步骤留档/ch06_verify.py) |
| 第 7 章 | 随机游走（马尔可夫链平稳分布、周期性、PageRank 与 HITS） | 12 | [ch07.md](详解源码_Git变更审阅/ch07.md) | [ch07_verify.py](验算代码与步骤留档/ch07_verify.py) |
| 第 8 章 | 特征值计算（幂法、位移反幂法、瑞利商迭代、降阶法与牛顿法） | 14 | [ch08.md](详解源码_Git变更审阅/ch08.md) | [ch08_verify.py](验算代码与步骤留档/ch08_verify.py) |
| 第 9 章 | 降维算法（奇异值分解 SVD、协方差矩阵、主成分分析 PCA） | 12 | [ch09.md](详解源码_Git变更审阅/ch09.md) | [ch09_verify.py](验算代码与步骤留档/ch09_verify.py) |
| 第 10 章 | 矩阵分解（梯度下降、正则化/偏置 MF、NMF 辅助函数收敛性） | 8 | [ch10.md](详解源码_Git变更审阅/ch10.md) | [ch10_verify.py](验算代码与步骤留档/ch10_verify.py) |
| 附录 | 参考文献与第 1—10 章核心数学公式速查表（表 A-1） | — | [back_matter.md](详解源码_Git变更审阅/back_matter.md) | — |

## 运行 Python 验算代码

需要 Python 3.10+ 及常用科学计算依赖（`numpy`、`scipy`、`sympy`）：

```bash
pip install numpy scipy sympy
python3 验算代码与步骤留档/run_all_verifications.py
```

全部 10 章内部断言通过后退出码为 `0`，并同步刷新 `验算代码与步骤留档/verification_summary.json`。

## 说明

- 解答紧扣教材原文定义与符号口径，并对教材中少量印刷笔误或与经典文献存在口径差异处（如第 2 章式 2.4 经济分配、第 4 章布隆过滤器精确概率与近似下界、第 5 章 Misra-Gries 伪代码口径、第 10 章正则化分摊与 NMF 交替更新等）均在对应题目中做了明确标注与补充推导。
- 本仓库仅包含个人整理的习题解答与验算代码，不包含任何教材原书电子版 PDF。
