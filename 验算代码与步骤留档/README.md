# 《数据科学算法基础》第 1—10 章课后习题 Python 验算与做题步骤留档

本目录保留第 1—10 章全部定量计算、符号推导、矩阵运算与蒙特卡洛仿真的可运行 Python 脚本，供交叉核验全部习题答案的正确性。

## 一、运行环境与执行命令

推荐使用已配置好 `sympy`、`numpy`、`scipy`、`matplotlib` 的 Python 3.12 环境运行：

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 run_all_verifications.py
```

也可单独运行任意单章脚本（例如 `ch08_verify.py`）。全部脚本通过内部 `assert` 断言校验后退出码为 `0`，并生成汇总结果 `verification_summary.json`。

## 二、文件清单

| 文件名 | 覆盖范围 | 核心验算与验证内容 |
| :--- | :--- | :--- |
| `ch01_verify.py` | 习题 1 (Q2–Q6) | 混淆矩阵正/负例 Precision（教材称“准确率”）、Recall、$F_1$；MAE/MSE/RMSE；MAP；指数增益 NDCG（严格采用教材 p.12–13 公式 $\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)}$）；MRR |
| `ch02_verify.py` | 习题 2 (Q1–Q15) | 系统抽样（含例 2.6 圆形等距 $N=14,n=4,k=4$）、分层比例分配、奈曼分配（式 2.3）、经济分配（教材式 2.4 无根号口径及 Cochran $\sqrt{C_i}$ 对照口径）、Selection-Rejection / Top-$k$ / 水库抽样等概率蒙特卡洛验证 |
| `ch03_verify.py` | 习题 3 (Q1–Q7) | Chebyshev vs Chernoff 精确界与简化界对比、Chernoff 指数放缩单调性 SymPy 证明检验、样本量界二项真实覆盖率检验、多球落盒负相关性 $\mathrm{Cov}=-n/k^2$ 与并界仿真 |
| `ch04_verify.py` | 习题 4 (Q1–Q14) | 布隆过滤器误判率（式 4.1 与表 4.1 核对）、分组对比不等式、Jaccard 集合相似度、超几何期望相似度与蒙特卡洛验证、图 4.17 与例 4.11（图 4.9/4.11）MinHash 签名矩阵、LSH 精确阈值与 S 曲线数值表 |
| `ch05_verify.py` | 习题 5 (Q1–Q7) | Misra-Gries 教材例 5.7/表 5.1 语义与算法 5.1 字面语义双追踪及 $\psi$-频繁项检出检验、Count Sketch 中位数 vs 均值失败率仿真、CM Sketch $3\times 8$ 矩阵追踪与误差验证 |
| `ch06_verify.py` | 习题 6 (Q2–Q8) | 几何/指数/Gamma/Beta/离散四分类分布的 SymPy MLE 求解与二阶导严格负性校验、1D 异方差与同方差 GMM 的 EM 算法单调似然收敛验证 |
| `ch07_verify.py` | 习题 7 (Q1–Q12) | 马氏链有限步分布与通项验证、惰性链平稳分布不变性、未知转移参数求解、题图 7.5/7.6 周期与反周期矩阵幂检验、题图 7.10 行随机 PageRank（无阻尼基础版与 $\beta=0.85$ 阻尼版精确分数及幂迭代校验） |
| `ch08_verify.py` | 习题 8 (Q1–Q14) | 幂法 L2 规范化与 Rayleigh 商迭代追踪、瑞利商迭代法与固定位移反幂法（例 8.8 $\sigma=1$）、Hotelling 降阶法、式 (8.13) 与第 9/10 题精确特征值/特征向量校验、无向图三角形个数迹公式检验、牛顿迭代法求 $\cos(x)-x^3=0$ |
| `ch09_verify.py` | 习题 9 (Q1–Q12) | SVD 正交分解还原校验、表 9.4/9.5/9.6 样本协方差（教材式 9.5 分母 $n-1$）与 PCA 主成分/投影、特征值分解、矩阵 $A, B$ 可对角化验证（$B$ 的 $\lambda=2$ 几何重数为 2）、$X^{\mathrm{T}}X$ 降维等价性、$A^{10}$ 验证 |
| `ch10_verify.py` | 习题 10 (Q1–Q8) | 梯度/标准化梯度与下降步检验、MF/正则化/偏置项解析偏导与有限差分比对（误差 $<10^{-8}$）、双凸性与非联合凸性反例验证、NMF 乘法更新（修正式 10.19 分母下标）单调非增与辅助矩阵半正定检验、线性回归 MLE 与 GD 一致性 |
| `run_all_verifications.py` | 全部 10 章 | 总控运行器，输出 `verification_summary.json` |

## 三、教材口径差异与勘误对照备忘

1. **Ch1 Q2**：“准确率”在教材 p.10–11 明确指 Precision（$\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$）。
2. **Ch1 Q5**：教材 p.12–13 的 $\mathrm{DCG}_K = \sum_{i=1}^K \frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)}$ 采用指数增益。
3. **Ch2 Q4**：教材 p.21 例 2.6 对 $N=14, n=4$ 取最接近整数 $k=4$ 进行圆形等距抽样。
4. **Ch2 Q7**：教材 p.23 式 (2.4) 经济分配法按 $N_i S_i / C_i$（不含根号）分配得 $500, 500$；经典 Cochran 理论按 $N_i S_i / \sqrt{C_i}$ 分配得 $366, 634$，验算脚本两者均已核验。
5. **Ch5 Q3**：教材表 5.1（例 5.7）与定理 5.1 语义为“允许先插入第 $k$ 个计数器后再整体减 1”，而算法 5.1 伪代码第 7 行字面条件为 `<= k-1`，验算脚本同时追踪两种语义。
6. **Ch8 Q13(2)**：原书习题求和上限误印为 $3$，应为 $n$。
7. **Ch9 Q6（定理 9.4）**：教材 p.156 定理 9.4 文字误印为“从小到大”，实际排列为从大到小 $\lambda_1 \geqslant \cdots \geqslant \lambda_r > 0$。
8. **Ch10 Q5(1) & Q7**：$J(\boldsymbol{R}; \boldsymbol{P}, \boldsymbol{Q})$ 为双凸而非联合凸；教材式 (10.19) 分母下标误印为 $ij$（应为 $ik$ 与 $jk$），且“唯一性”陈述在一般非负矩阵分解下不成立。
