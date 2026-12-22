# v2.2.1 · 软约束原始对偶实验

输入由四个随机得分经 Softmax 生成，辅助信道使用带随机初始偏移的 Sigmoid。无掩码。计算每个分支时减去 log(P(z|x)/P(z))，使用实际分支概率进行归一化。目标为修正后的互信息差减去乘子乘以 Σ P_X(x)(P(g|x)-目标有效概率)^2。乘子初值 10，按 --dual-lr 1.0 更新。有限步不保证独立性，也不强制输出精确零概率。

默认使用 p=0.1，按 00、01、10、11 排列，固定目标有效概率 (1-p)^2+p^2。白板解与其对称解仅用于比较。使用 python bsc.py --device cuda --p 0.1 --seed 42 --out results/run42，每次指定空目录。python -m unittest 验证。建议多次更换随机种子。两个实验均沿用 v2.2 信道，改用四符号均匀分布预训练单 MINE（--warmup 1000），再冻结并动态归一化。策略每步按输入分层采样 Y，按当前输入概率加权求和，通过自动微分保留概率与归一化项的梯度。每个分层使用 floor(batch/4) 个样本。已知 V 用于采样、条件分支概率和验证。

每隔 --eval-every 25 步评估，保留 trace.csv、summary.json、last.pt 和三张图 policies.png、convergence.png、independence.png。W 的另一列为 1-Wg，CSV 中同时保存。best_feasible 只做事后比较，要求加权平方残差不超过 1e-8 且 I(X;Z) 不超过 1e-6 bit，未达标时为 null。真实互信息差超过参考时务必核对泄露和分支概率。原论文两个例子仍用 experiment.py。
