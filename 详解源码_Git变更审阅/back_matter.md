# 参考文献

[1] 《数据科学算法基础》教材第 1—10 章正文、例题、定理及章末习题汇编（第 1—194 页）.

[2] Broder A Z. On the resemblance and containment of documents[C]//Proceedings of Compression and Complexity of SEQUENCES 1997. IEEE, 1997: 21-29.

[3] Misra J, Gries D. Finding repeated elements[J]. Science of Computer Programming, 1982, 2(2): 143-152.

[4] Charikar M, Chen K, Farach-Colton M. Finding frequent items in data streams[C]//International Colloquium on Automata, Languages, and Programming (ICALP). Springer, 2002: 693-703.

[5] Cormode G, Muthukrishnan S. An improved data stream summary: the count-min sketch and its applications[J]. Journal of Algorithms, 2005, 55(1): 58-75.

[6] Dempster A P, Laird N M, Rubin D B. Maximum likelihood from incomplete data via the EM algorithm[J]. Journal of the Royal Statistical Society: Series B (Methodological), 1977, 39(1): 1-22.

[7] Page L, Brin S, Motwani R, et al. The PageRank citation ranking: bringing order to the web[R]. Stanford InfoLab Technical Report, 1999.

[8] Kleinberg J M. Authoritative sources in a hyperlinked environment[J]. Journal of the ACM, 1999, 46(5): 604-632.

[9] Golub G H, Van Loan C F. Matrix Computations[M]. 4th ed. Baltimore: Johns Hopkins University Press, 2013.

[10] Lee D D, Seung H S. Learning the parts of objects by non-negative matrix factorization[J]. Nature, 1999, 401(6755): 788-791.

[11] Lee D D, Seung H S. Algorithms for non-negative matrix factorization[C]//Advances in Neural Information Processing Systems (NeurIPS), 2001: 556-562.

# 附　　录

## 附录 A　第 1—10 章核心数学公式与算法复杂度速查表

为了便于考前与专题复习时横向对照各章核心数学工具、假设条件与时间/空间复杂度，表 A-1 对全十章的高频公式与核心结论进行集中汇总。

**表 A-1  第 1—10 章核心数学公式、适用条件与复杂度速查表**

| 章节 | 核心算法 / 定理 | 关键公式或核心结论 | 适用条件 / 复杂度要点 |
| :--- | :--- | :--- | :--- |
| 第 1 章 | 分类与排序评价 | $F_1 = \frac{2PR}{P+R}$<br>$\mathrm{DCG}_K = \sum_{i=1}^K \frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)}$ | 教材“准确率”指 Precision<br>$\mathrm{NDCG}_K = \frac{\mathrm{DCG}_K}{\mathrm{IDCG}_K}$ |
| 第 2 章 | 分层与水库抽样 | 经济分配（教材式 2.4）：$n_i = n\frac{N_i S_i/C_i}{\sum N_j S_j/C_j}$<br>水库替换概率：$\frac{k}{i}$ | 直线系统抽样需 $N=nk$<br>水库单遍 $O(n)$ 时间、$O(k)$ 空间 |
| 第 3 章 | 三大尾概率不等式 | Markov：$\frac{E(X)}{a}$<br>Chebyshev：$\frac{\mathrm{Var}(X)}{r^2}$<br>Chernoff：$\mathrm{e}^{-\mu\delta^2/3}$（$0<\delta\leqslant 1$） | 依次需非负与期望、期望与方差、独立伯努利和；收紧常数 $\to$ 多项式 $\to$ 指数 |
| 第 4 章 | 布隆过滤器与 LSH | $f \approx (1-\mathrm{e}^{-kn/m})^k$（大容量近似），$k^* = \frac{m}{n}\ln 2$<br>LSH：$P = 1-(1-s^r)^b$ | $\Pr[\mathrm{mh}(S_1)=\mathrm{mh}(S_2)]=\mathrm{JS}$<br>阈值 $t=(1-2^{-1/b})^{1/r}\approx (\frac{1}{b})^{\frac{1}{r}}$ |
| 第 5 章 | 数据流频繁项概要 | MG：$f_a-\frac{m-m'}{k}\leqslant \widehat{f}_a\leqslant f_a$<br>CM：$\widehat{f}_a\leqslant f_a+\epsilon\|f_{-a}\|_1$ | MG 空间 $O(k)$；Count Sketch 空间 $O(\frac{\ln(1/\delta)}{\epsilon^2})$ 单行无偏<br>CM Sketch $O(\frac{\ln(1/\delta)}{\epsilon})$（非负流，$\geqslant 1-\delta$ 概率） |
| 第 6 章 | MLE 与 GMM-EM | $\gamma_{il} = \frac{\pi_l \mathcal{N}(x_i\mid \mu_l,\sigma_l^2)}{\sum_j \pi_j \mathcal{N}(x_i\mid \mu_j,\sigma_j^2)}$<br>$\mu_l = \frac{\sum_i \gamma_{il} x_i}{\sum_i \gamma_{il}}$ | 似然与对数似然单调等价<br>EM 经 Jensen 下界保证似然单调非减 |
| 第 7 章 | 马氏链与 PageRank | $\boldsymbol{\pi}\boldsymbol{P}=\boldsymbol{\pi}$<br>$\widetilde{\boldsymbol{P}}=\beta\boldsymbol{P}'+\frac{1-\beta}{n}\boldsymbol{e}\boldsymbol{e}^{\mathrm{T}}$（$\beta=0.85$） | 有限不可约反周期则收敛唯一稳态<br>全零行替换消除死胡同泄露 |
| 第 8 章 | 特征值迭代计算 | 幂法收敛速率 $|\lambda_2/\lambda_1|$<br>瑞利商迭代局部三次收敛（对称简单特征值）<br>Hotelling 降阶 $\boldsymbol{A}_1=\boldsymbol{A}-\lambda_1\boldsymbol{u}_1\boldsymbol{u}_1^{\mathrm{T}}$ | 幂法要求 $|\lambda_1|>|\lambda_2|$<br>位移反幂法 $(\boldsymbol{A}-\mu\boldsymbol{I})\boldsymbol{v}=\boldsymbol{u}$ 加速收敛至邻近 $\mu$ 特征值 |
| 第 9 章 | SVD 与 PCA 降维 | $\boldsymbol{A}=\boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^{\mathrm{T}}$<br>$\boldsymbol{\Sigma}=\frac{1}{n-1}\boldsymbol{Y}\boldsymbol{Y}^{\mathrm{T}}=\boldsymbol{U}\boldsymbol{\Lambda}\boldsymbol{U}^{\mathrm{T}}$ | 充要条件：$n$ 个线性无关特征向量 $\Leftrightarrow$ 几何与代数重数相等；$\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 与 $\boldsymbol{A}\boldsymbol{A}^{\mathrm{T}}$ 正特征值相同 |
| 第 10 章 | 梯度下降、MF 与 NMF | SGD：$\boldsymbol{p}_u\leftarrow \boldsymbol{p}_u+\epsilon(e_{ui}\boldsymbol{q}_i-\frac{\lambda}{n_u}\boldsymbol{p}_u)$<br>NMF 交替乘法更新保持非负且目标值单调收敛 | MF 对 $(\boldsymbol{P},\boldsymbol{Q})$ 分别凸非联合凸<br>NMF 借对角辅助函数证目标单调有下界收敛 |
