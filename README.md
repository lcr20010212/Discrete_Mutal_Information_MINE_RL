# v2.2 · 两次独立二元对称信道实验

main 保留 v2.1 的论文示例，dev/v2.2 使用新入口。安装依赖后运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -u bsc.py --p 0.1 --device auto --out results/bsc01
# 已跑完的目录可离线重绘
python bsc_plot.py --out results/bsc01
```

每次使用空输出目录。--p 是每一位独立翻转的概率。行列统一顺序 00、01、10、11（白板上方矩阵的中间两列按符号重新排列），V 为两个 BSC 的 Kronecker 积。p=0 或 1 时无效分支概率为零，p=0.5 时输出与输入独立且所有目标均为零。程序排除这些退化情形和过于接近它们的 float32 不稳定区间。

## 验证设计

白板输入 P_X=(0.5,0,0,0.5)，有效列 Wg=(1,0,0,1)，固定有效概率 g=(1-p)^2+p^2。无效分支上 01 与 10 等概率且与输入无关。有效分支为交叉概率 p^2/g 的二元对称信道。已知解 J=1-h₂(p²/g) bit，按每对比特计。它用于对照，不用作训练标签或理论上界。

当 p≠0.5 时 V 可逆，四行同时要求 V Wg=g·1 只有常数解，J 恒为零。白板策略在未使用的 01、10 上有效概率为 1-g。按统计独立性，只需对正概率输入施加约束。外层枚举 6 对、4 个三元组、1 个全集，单元素输入的 J 恒为零。每组使用对应 V 子矩阵重新训练 v2.1 的 MINE 和两个策略网络。组外输入固定为零，组内输入概率和可行顶点混合权重由网络学习。各组种子为基础种子加支撑集合的位掩码。固定 g 下比较所有组的真实结果属于事后诊断，不能证明全局最优，也未搜索其他 g。01、10 等概率且奇校验输出为有效分支是对称解。

## 读图

每次运行结束后只生成三张图。

- policies.png 对照白板答案和全部输入集合的最终输入概率、辅助信道两列概率，按真实差值排序。
- convergence.png 对比白板参考值、00-11 组的真实差值及 MINE 估计值，并展示其他组中最终真实差值最高的一组的轨迹。
- independence.png 绘制 00-11 组的 I(X;Z) 和逐评估点所有组的最大值，单位为 bit。

- 默认目标差在 ±0.001 bit 内且两种策略每项概率绝对误差不超过 0.02 时标记 reference fit 或 symmetric fit。高于参考超过容差标记 above reference。使用 --gap-tol 和 --prob-tol 调整。精确差值 delta_bit 始终记录在 CSV 和 summary.json。
- 每组目录保存 trace.csv 和最终权重 last.pt。CSV 的 I_XZ 和 residual 在所选支撑上计算。默认每 25 步和最终步评估。最佳观测值仅保存概率，不保存该轮网络。
- 本地短程测试可用 `python bsc.py --steps 400 --warmup 120 --critic-steps 2 --batch 1024 --eval-batch 4096 --eval-every 10 --out results/bsc_p01`。正式实验建议多种 --seed、--p 分目录重复运行。

---

# v2.1 · 单 MINE 与两个神经网络策略

使用 Python 3.10+。在服务器上进入本目录，先按服务器驱动选择合适的 PyTorch 构建。已有兼容 PyTorch 的环境可直接执行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --device auto --out results/seed42 --seed 42
```

自动选择顺序为 CUDA、MPS、CPU。指定 GPU 可用 `CUDA_VISIBLE_DEVICES=0 python experiment.py --device cuda --channel V2 --out results/v2_42`。默认依次运行 V1、V2，V2 的种子为基础种子加一，单独运行也相同。每次使用新的空目录，避免覆盖历史结果。可用 `python experiment.py --help` 查看参数。

## 训练时看图

默认在预训练结束、此后每隔 250 个策略步的下一个评估点以及最后一步自动刷新 V1_dashboard.png 或 V2_dashboard.png。两个信道依次训练。通过远程文件浏览器打开对应图片，刷新预览即可看到最新快照。训练全部完成后自动生成 convergence.png。无需桌面环境。

- 左上图显示 MINE 的训练过程。浅色线是每批更新前的 DV 得分，橙线为最近 50 批均值，紫色底纹标记预训练。蓝线是真实 I(X;Y)，绿线是用已知分布精确计算的当前网络 DV 目标。两线在评估点越接近，表明网络越能跟上变化的输入分布。单批得分可因采样误差超过真实值。
- 右上图对比条件互信息差的 MINE 估计、真实差值与全局数值上界。只有左上横轴使用 MINE 更新次数，其余三张图按策略步数绘制。
- 左下图蓝线为上界减真实差值，橙线为估计绝对误差。蓝线在多次评估中稳定低于 0.0001 bit 表明接近数值最优。水平参考线仅用于观察，不触发提前停止。真实差值趋稳但蓝线仍高，可能存在局部收敛。
- 右下图显示 I(X;Z) 与条件概率最大残差。红线只对应残差阈值。下排纵轴采用对称对数刻度，零附近为线性。

使用 --plot-every 25 --eval-every 25 可在每次评估后绘图。频繁渲染会增加耗时，--plot-every 0 可关闭自动绘图并保留 CSV。训练完成后运行 `python plot.py --out results/seed42` 可重绘。v2.0 的完整结果目录仍能生成 convergence.png，旧日志没有逐批得分，无法还原新四联图。

V1_mine.csv、V2_mine.csv 逐批记录 update、所属策略步 step、loss_nat 和 dv_batch_bit（负损失除以 ln 2），每次评估时写入磁盘。对应 trace 文件新增 update、dv_eval、true_xy。所有新增精确指标只用于核验，不参与求梯度或选解。

## 训练

- `model.py` 定义两个固定信道与三个独立的两隐藏层 SiLU 网络，宽度默认 64。输入网络给每个符号的 one-hot 向量打分，softmax 得到 P_X。辅助网络给每个可行顶点打分，softmax 混合得到 W 的有效分支列，另一列取补。每个顶点均满足 V W(g) = P_Z(g) 1，混合后也满足。V1、V2 固定有效分支概率分别为 0.8、0.5。有限 logits 下边界最优策略一般只能逼近。
- 采样 X ~ P_X、Y ~ V(·|X)。单个 MINE 网络输入拼接的 x、y 独热向量，最大化 mean T(X,Y) − log mean exp T(X′,Y)，其中 X′ 从当前 P_X 独立抽取。每批仅对不同符号对前向计算一次，按样本索引取值。网络参数跨轮保留。小批量对数带来有限样本偏差。
- 第 0 轮预训练 MINE 300 批。之后每次用新批次对两策略联合更新一次，再用更新后的分布训练 MINE 5 批。默认 3000 次策略更新，每批 4096。Adam 学习率由 --mine-lr、--x-lr、--w-lr 分别控制。
- 固定当前 MINE 和输入分布计算 d(x,y) = T(x,y) − log Σᵤ P_X(u) exp T(u,y)。令 r = d(x,y) [W(g|y)/P_Z(g) − W(e|y)/P_Z(e)]。输入策略采用 REINFORCE，基线为同批其余样本的平均奖励。辅助策略对 r 中的 W 直接求导，相当于对二元 Z 的策略梯度求条件期望。两者均停止对 d 求导。理想密度下，输入梯度中被忽略的归一化导数因可行约束抵消。近似 MINE 下属于近似策略梯度，不能保证全局收敛。
- 已知 V 用于采样、构造可行域及评估。顶点枚举仅适合当前小信道。全局界和真实目标不参与策略梯度、选模或停止判断。训练采用 float32，核验时转为 float64。

## 输出

默认每 25 步使用新抽取的 65536 个样本估计差值。建议使用多个 --seed 分别运行，检查对初始化和采样的敏感性。

- V1_trace.csv、V2_trace.csv 记录 MINE 估计、真实分支互信息、差值、I_XZ、最大约束残差 residual、距数值上界的 gap_upper 和策略坐标。互信息单位为 bit。残差超过 2e-6 时停止并报错。
- summary.json 保存配置、信道、最终指标及 bounds.py 独立计算的全局数值区间。该区间基于双精度分支定界。
- V1.pt、V2.pt 为最终模型 state_dict，包含三个网络和固定缓冲区，不含优化器状态。
- plot.py 无需图形界面，读取对应输出目录生成 convergence.png。估计差可能超过上界，应以真实差值核验最优性。

## 版本与后续开发

| 版本 | 内容 |
| --- | --- |
| [v1.0](https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL/tree/v1.0) | 离散参数表、投影更新及两组基准实验结果 |
| [v2.0](https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL/tree/v2.0) | MLP 估计器、双神经网络策略、在线采样及测试代码 |
| [v2.1](https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL/tree/v2.1) | MINE 训练记录、自动刷新四联图与收敛对照 |

[比较两个版本](https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL/compare/v2.0...v2.1)。main 用于维护最新代码，已发布标签保持不变。旧版实验结果保存在 v1.0 标签中。新版运行时请将输出放在 results/ 下，该目录已被 Git 忽略。

在服务器上固定使用本版代码运行实验：

```bash
git clone --branch v2.1 https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL.git mine-v2
cd mine-v2
```

后续修改可在本地开发目录从 main 创建分支。以下以调整奖励函数为例：

```bash
git switch main
git pull --ff-only
git switch -c feature/reward
# 修改代码后，运行测试并检查差异
python -m unittest -v
git diff
git add -p
git commit -m "Adjust policy reward"
git push -u origin feature/reward
```

通过 Pull Request 合并回 main。需要复现实验时记录 git rev-parse HEAD、运行参数及随机种子。
