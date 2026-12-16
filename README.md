# v2.0 · 单 MINE 与两个神经网络策略

使用 Python 3.10+。在服务器上进入本目录，先按服务器驱动选择合适的 PyTorch 构建。已有兼容 PyTorch 的环境可直接执行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --device auto --out results/seed42 --seed 42
python plot.py --out results/seed42
```

自动选择顺序为 CUDA、MPS、CPU。指定 GPU 可用 `CUDA_VISIBLE_DEVICES=0 python experiment.py --device cuda --channel V2 --out results/v2_42`。默认依次运行 V1、V2，V2 的种子为基础种子加一，单独运行也相同。每次使用新的空目录，避免覆盖历史结果。可用 `python experiment.py --help` 查看参数。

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

[比较两个版本](https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL/compare/v1.0...v2.0)。main 用于维护最新代码，已发布标签保持不变。旧版实验结果保存在 v1.0 标签中。新版运行时请将输出放在 results/ 下，该目录已被 Git 忽略。

在服务器上固定使用本版代码运行实验：

```bash
git clone --branch v2.0 https://github.com/lcr20010212/Discrete_Mutal_Information_MINE_RL.git mine-v2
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
